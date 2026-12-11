"""Run ONE collar YOLO experiment end to end (the vision twin of scripts/run_experiment.py).

  .venv-vision/bin/python vision/tools/scripts/run_experiment.py --config vision/tools/configs/train.yaml \\
      --hypothesis "<short hypothesis>" [--force] [--device 1] [--timeout 10800]

Steps (each in its own subprocess, so a crash or OOM in one is caught and reported):
  1. validate the config against vision/tools/configs/search_space.yaml (anything else -> REJECTED)
  2. train Ultralytics YOLO from COCO weights on split train (Ultralytics' own val = split val)
  3. export best.pt -> ONNX (static 1x3xSxS, opset from search_space fixed, FP16 if export_half)
  4. vision/tools/scripts/eval.py on that ONNX: --set val (DECISION set) and --set gt (FROZEN, report only)
  5. vision/tools/scripts/benchmark.py on that ONNX (fresh process, ORT CUDA, GPU `bench_gpu`)
  6. write vision/runs/exp/<run>/summary.json + vision/runs/last_run_summary.json and finish the MLflow
     run: metrics val_* / gt_* / bench_* / train_*, artifacts, status FINISHED / FAILED / KILLED.

MLflow (experiment collar-autotrain, one run per experiment, run name = <run>): the run is created
BEFORE training (params, config, hypothesis tag, tag status=RUNNING; id in <run>/mlflow_run_id.txt),
the training worker logs per-epoch curves into it live (epoch_* metrics, step = epoch 1..N, so progress
is visible in the UI while training), and the driver finally logs the results into the same run and
ends it. MLflow errors never stop training; they are reported in summary.json (`mlflow`).
SIGTERM/SIGINT/SIGHUP stop the running stage (whole process group), write summary.json with status
INTERRUPTED (failed_stage = stage reached) and end the MLflow run as KILLED.

Training reuse: if an earlier SUCCESS run has the same train_hash (config + fixed settings except
export-only keys export_half / onnx_opset / onnx_simplify), its best.pt is copied and training is
skipped (e.g. an export_half experiment costs ~1 min). --reuse-train DIR forces a specific source run
(its training config must match). --force retrains anyway.

Benchmark: candidate -> current best (vision/runs/best/model.onnx) -> candidate, back to back on the
same GPU, because absolute latency drifts with GPU clock/temperature. bench.paired holds the
same-session ratios; decision_hint uses them.

Run name: exp_<NN>_<8-char hash of config + fixed settings + data>. If a SUCCESS summary exists for
the same hash, it is printed and nothing is trained (use --force to train again).
status: SUCCESS | OOM | FAILED | TIMEOUT | INTERRUPTED (failed_stage says where) | REJECTED (invalid config).
Exit code 0 only for SUCCESS (128+signal for INTERRUPTED).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # vision/
from collar import paths                                       # noqa: E402  (loads vision/.env)

import yaml                                                    # noqa: E402

V = paths.ROOT
PY = sys.executable
SCRIPTS = V / "scripts"
EXP_ROOT = V / "runs" / "exp"
LAST = V / "runs" / "last_run_summary.json"
BEST = V / "runs" / "best"
SEARCH_SPACE = V / "configs" / "search_space.yaml"
FLOOR = {"precision": 0.80, "recall": 0.80}       # val @ score 0.4, IoU 0.5
OOM_RE = re.compile(r"OutOfMemoryError|CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED|"
                    r"CUDNN_STATUS_ALLOC_FAILED|Failed to allocate memory|cudaErrorMemoryAllocation", re.I)
WB_KEYS = {"<32": "w_lt32", "32-64": "w32_64", "64-128": "w64_128", ">=128": "w_ge128"}
HASH_EXCLUDE = {"device", "bench_gpu", "train_timeout_s"}   # do not change what is trained
EXPORT_ONLY = {"export_half", "onnx_opset", "onnx_simplify"}   # change the ONNX, not the training
MLFLOW_ID_FILE = "mlflow_run_id.txt"            # in the run dir; shared by the driver and the train worker
EPOCH_LOG_FILE = "mlflow_epoch_log.json"        # written by the train worker after every epoch (counts/errors)
# Ultralytics per-epoch keys (results.csv columns) -> MLflow metric names. lr/pgN -> epoch_lr_pgN.
EPOCH_METRICS = {
    "train/box_loss": "epoch_train_box_loss", "train/cls_loss": "epoch_train_cls_loss",
    "train/dfl_loss": "epoch_train_dfl_loss",
    "val/box_loss": "epoch_val_box_loss", "val/cls_loss": "epoch_val_cls_loss", "val/dfl_loss": "epoch_val_dfl_loss",
    "metrics/precision(B)": "epoch_val_precision", "metrics/recall(B)": "epoch_val_recall",
    "metrics/mAP50(B)": "epoch_val_mAP50", "metrics/mAP50-95(B)": "epoch_val_mAP50_95",
}
MLFLOW_TERMINAL = {"SUCCESS": "FINISHED", "INTERRUPTED": "KILLED"}   # anything else -> FAILED
# Backend (search space `fixed.backend`): "ultralytics" (AGPL-3.0: banned for new training by THE LICENSE RULE,
# kept to reproduce exp_01..exp_11) or "mmdet" (RTMDet, Apache-2.0). Set in main() from the search space.
BACKEND = {"name": "ultralytics", "weights_file": "best.pt", "run_prefix": "exp"}
# a dead MLflow server must not stall training for minutes per call (mlflow default: 7 retries, 120 s)
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "15")


class Interrupted(BaseException):
    """Raised in the driver by SIGTERM/SIGINT/SIGHUP (BaseException: not swallowed by `except Exception`)."""

    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


def _raise_interrupted(signum, _frame):
    raise Interrupted(signum)


def epoch_metric_name(key: str) -> str | None:
    """MLflow name for an Ultralytics per-epoch key, None if it is not logged per epoch."""
    if key in EPOCH_METRICS:
        return EPOCH_METRICS[key]
    if key.startswith("lr/"):
        return "epoch_" + re.sub(r"[^0-9A-Za-z_.-]+", "_", key).strip("_")
    return None


# ---------------------------------------------------------------- helpers

def tail(path: Path, n: int = 40) -> str:
    if not path.exists():
        return ""
    lines = [l for l in path.read_text(errors="replace").replace("\r", "\n").splitlines() if l.strip()]
    return "\n".join(lines[-n:])[-8000:]


def resolve(p: str) -> Path:
    q = Path(p).expanduser()
    if q.is_absolute():
        return q
    return (Path.cwd() / q) if (Path.cwd() / q).exists() else (paths.REPO_ROOT / q)


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def same(a, b) -> bool:
    """Whitelist membership without yaml's bool/int confusion (true == 1)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-12
    return a == b


def validate(cfg, space: dict) -> list[str]:
    errs = []
    if not isinstance(cfg, dict):
        return [f"config must be a mapping, got {type(cfg).__name__}"]
    search = space["search"]
    for k in cfg:
        if k not in search:
            errs.append(f"key '{k}' is not searchable (allowed keys: {', '.join(search)}; "
                        f"fixed settings live in search_space.yaml and cannot be set here)")
    for k, allowed in search.items():
        if k not in cfg:
            errs.append(f"missing key '{k}' (allowed values: {allowed})")
        elif not any(same(cfg[k], a) for a in allowed):
            errs.append(f"{k}={cfg[k]!r} is not in the whitelist {allowed}")
    return errs


def gpu_snapshot() -> list[dict]:
    try:
        import pynvml
        pynvml.nvmlInit()
        out = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            m = pynvml.nvmlDeviceGetMemoryInfo(h)
            out.append({"index": i, "used_mb": round(m.used / 2**20), "free_mb": round(m.free / 2**20),
                        "util_pct": pynvml.nvmlDeviceGetUtilizationRates(h).gpu,
                        "temp_c": pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)})
        pynvml.nvmlShutdown()
        return out
    except Exception as e:                                       # noqa: BLE001
        return [{"error": str(e)}]


class GPUMonitor:
    """Peak per-process (pid) and device-level used memory + temperature on one physical GPU."""

    def __init__(self, gpu: int, interval: float = 2.0):
        self.gpu, self.interval = gpu, interval
        self.pid = None
        self.peak_proc_mb = 0.0
        self.peak_dev_mb = 0.0
        self.peak_temp_c = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._poll, daemon=True)

    def _poll(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(self.gpu)
            while not self._stop.is_set():
                self.peak_dev_mb = max(self.peak_dev_mb, pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20)
                self.peak_temp_c = max(self.peak_temp_c, pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
                if self.pid:
                    for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                        if p.pid == self.pid and p.usedGpuMemory:
                            self.peak_proc_mb = max(self.peak_proc_mb, p.usedGpuMemory / 2**20)
                self._stop.wait(self.interval)
            pynvml.nvmlShutdown()
        except Exception:                                        # noqa: BLE001
            pass

    def start(self):
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join(timeout=10)


CURRENT = {"stage": "setup"}       # stage the driver is in (failed_stage of an INTERRUPTED run)


def kill_group(proc: subprocess.Popen, grace: float):
    """SIGTERM the stage's process group, SIGKILL whatever is left after `grace` s, reap the leader."""
    def _sig(sig):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
    if grace > 0:
        _sig(signal.SIGTERM)
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
    _sig(signal.SIGKILL)
    proc.wait()


def run_stage(name: str, cmd: list[str], log: Path, env: dict, timeout: int, monitor: GPUMonitor | None = None):
    """Run a subprocess (own process group), stdout+stderr -> log. Returns (status, rc, seconds)."""
    CURRENT["stage"] = name
    t0 = time.time()
    with open(log, "w") as lf:
        lf.write(f"$ {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=str(paths.REPO_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
                                start_new_session=True)
        if monitor:
            monitor.pid = proc.pid

        def _forward(signum, _frame):                          # do not orphan the stage on Ctrl-C / kill
            for s_ in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(s_, signal.SIG_IGN)              # a 2nd signal must not cut the cleanup short
            print(f"[{name}] {signal.Signals(signum).name}: stopping stage (process group {proc.pid})",
                  flush=True)
            kill_group(proc, 30)
            raise Interrupted(signum)
        old = {s_: signal.signal(s_, _forward) for s_ in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
        try:
            rc = proc.wait(timeout=timeout)
            status = "SUCCESS" if rc == 0 else "FAILED"
            kill_group(proc, 0)                                # stray dataloader workers, if any
        except subprocess.TimeoutExpired:
            kill_group(proc, 60)
            rc, status = 124, "TIMEOUT"
        finally:
            for s_, h in old.items():
                signal.signal(s_, h)
    if status == "FAILED" and OOM_RE.search(log.read_text(errors="replace")):
        status = "OOM"
    print(f"[{name}] {status} rc={rc} in {time.time() - t0:.0f}s (log {log})", flush=True)
    return status, rc, round(time.time() - t0, 1)


def stage_env(gpu: int) -> dict:
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
               YOLO_AUTOINSTALL="False",   # never pip install from inside Ultralytics
               YOLO_OFFLINE="1",           # no hub/analytics/downloads inside the workers
               PYTHONUNBUFFERED="1")
    return env


# ---------------------------------------------------------------- workers (run in subprocesses)

def _quiet_ultralytics():
    """No Ultralytics integrations (its own MLflow run, etc.) and no analytics; in memory only."""
    from ultralytics.utils import SETTINGS
    for k in ("clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb", "sync"):
        dict.__setitem__(SETTINGS, k, False)


def worker_train(rt: dict):
    if rt["fixed"].get("backend") == "mmdet":
        from collar import mmdet_backend
        idf = Path(rt["run_dir"]) / MLFLOW_ID_FILE
        rid = idf.read_text().strip() if idf.exists() and idf.read_text().strip() else None
        return mmdet_backend.train(rt, rid, EPOCH_LOG_FILE)
    _quiet_ultralytics()
    from ultralytics import YOLO
    c, f = rt["config"], rt["fixed"]
    print("ultralytics train:", json.dumps({"weights": rt["weights"], **c}), flush=True)
    model = YOLO(rt["weights"])
    model.add_callback("on_fit_epoch_end", _epoch_logger(Path(rt["run_dir"])))
    model.train(data=rt["data"], epochs=c["epochs"], imgsz=c["imgsz"], batch=c["batch"], lr0=c["lr0"],
                mosaic=c["mosaic"], scale=c["scale"], copy_paste=c["copy_paste"], close_mosaic=c["close_mosaic"],
                optimizer=f["optimizer"], seed=f["seed"], deterministic=f["deterministic"], patience=f["patience"],
                workers=f["workers"], device=0, project=rt["run_dir"], name="train", exist_ok=True,
                pretrained=True, plots=True, verbose=True)


def _epoch_logger(run_dir: Path):
    """Ultralytics on_fit_epoch_end callback: per-epoch metrics -> the driver's MLflow run (by run id).

    Never raises: failures are counted in <run_dir>/mlflow_epoch_log.json, which the driver puts in
    summary.json. step = epoch number as in results.csv (1..N)."""
    state = {"run_id": None, "epochs_logged": 0, "epochs_failed": 0, "values_logged": 0, "values_failed": 0,
             "last_epoch": None, "last_error": ""}
    out = run_dir / EPOCH_LOG_FILE
    idf = run_dir / MLFLOW_ID_FILE
    client = None
    if idf.exists() and idf.read_text().strip():
        state["run_id"] = idf.read_text().strip()
        try:
            from mlflow.tracking import MlflowClient
            client = MlflowClient(os.environ.get("MLFLOW_TRACKING_URI"))
        except Exception as e:                                   # noqa: BLE001
            state["last_error"] = f"MlflowClient: {type(e).__name__}: {e}"
    else:
        state["last_error"] = f"no {MLFLOW_ID_FILE} (MLflow run was not created): per-epoch logging disabled"

    def _save():
        try:
            out.write_text(json.dumps(state, indent=2))
        except Exception:                                        # noqa: BLE001
            pass
    _save()

    def on_fit_epoch_end(trainer):
        if "val/box_loss" not in (trainer.metrics or {}):
            return      # final_eval() re-validates best.pt (no val losses): not a training epoch
        step = int(trainer.epoch) + 1
        n = 0
        try:
            from mlflow.entities import Metric
            vals = {**trainer.label_loss_items(trainer.tloss, prefix="train"), **trainer.metrics,
                    **(getattr(trainer, "lr", None) or {})}
            ts = int(time.time() * 1000)
            ms = [Metric(epoch_metric_name(k), float(v), ts, step) for k, v in vals.items()
                  if epoch_metric_name(k) and v is not None]
            n = len(ms)
            if client is None:
                raise RuntimeError(state["last_error"] or "no MLflow client")
            client.log_batch(state["run_id"], metrics=ms)
            state["epochs_logged"] += 1
            state["values_logged"] += n
        except Exception as e:                                   # noqa: BLE001  (never break training)
            state["epochs_failed"] += 1
            state["values_failed"] += n or len(EPOCH_METRICS)
            state["last_error"] = f"epoch {step}: {type(e).__name__}: {str(e)[:300]}"
            print(f"WARNING: MLflow per-epoch logging failed: {state['last_error']}", flush=True)
        state["last_epoch"] = step
        _save()
    return on_fit_epoch_end


def worker_export(rt: dict):
    if rt["fixed"].get("backend") == "mmdet":
        from collar import mmdet_backend
        c, f, rd = rt["config"], rt["fixed"], Path(rt["run_dir"])
        if c.get("export_half"):
            raise SystemExit("export_half is not supported by the mmdet backend")
        info = mmdet_backend.export_onnx(rd / "train" / "config.py", rd / "train" / "weights" / "best.pth",
                                         rd / "model.onnx", (int(c["imgsz"]), int(c["imgsz"])), int(f["onnx_opset"]))
        (rd / "export.json").write_text(json.dumps(info, indent=2))
        print("export:", json.dumps(info), flush=True)
        return
    _quiet_ultralytics()
    import onnx
    from ultralytics import YOLO
    c, f = rt["config"], rt["fixed"]
    best = Path(rt["run_dir"]) / "train" / "weights" / "best.pt"
    out = YOLO(str(best)).export(format="onnx", imgsz=c["imgsz"], half=bool(c["export_half"]), dynamic=False,
                                 simplify=bool(f["onnx_simplify"]), opset=int(f["onnx_opset"]), batch=1,
                                 nms=False, device=0)
    dst = Path(rt["run_dir"]) / "model.onnx"
    shutil.move(str(out), dst)
    m = onnx.load(str(dst))
    onnx.checker.check_model(m)
    inp = m.graph.input[0]
    shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    elem = onnx.TensorProto.DataType.Name(inp.type.tensor_type.elem_type)
    want = [1, 3, c["imgsz"], c["imgsz"]]
    if shape != want:
        raise SystemExit(f"exported input shape {shape} != {want}")
    if (elem == "FLOAT16") != bool(c["export_half"]):
        raise SystemExit(f"exported input dtype {elem} does not match export_half={c['export_half']}")
    info = {"onnx": str(dst), "input": inp.name, "shape": shape, "dtype": elem,
            "opset": [o.version for o in m.opset_import if o.domain in ("", "ai.onnx")][0],
            "size_mb": round(dst.stat().st_size / 2**20, 2), "simplified": bool(f["onnx_simplify"])}
    (Path(rt["run_dir"]) / "export.json").write_text(json.dumps(info, indent=2))
    print("export:", json.dumps(info), flush=True)


# ---------------------------------------------------------------- result parsing

def read_results_csv(p: Path) -> dict:
    if not p.exists():
        return {}
    rows = list(csv.DictReader(open(p)))
    if not rows:
        return {}
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    fl = lambda r, k: float(r[k]) if r.get(k, "") not in ("", None) else None   # noqa: E731
    best = max(rows, key=lambda r: fl(r, "metrics/mAP50-95(B)") or -1)   # = Ultralytics fitness in 8.4
    return {"epochs_done": len(rows), "best_epoch": int(float(best["epoch"])),
            "ul_val_mAP50": fl(best, "metrics/mAP50(B)"), "ul_val_mAP50_95": fl(best, "metrics/mAP50-95(B)"),
            "ul_val_P": fl(best, "metrics/precision(B)"), "ul_val_R": fl(best, "metrics/recall(B)"),
            "final_train_box_loss": fl(rows[-1], "train/box_loss"),
            "final_val_box_loss": fl(rows[-1], "val/box_loss")}


def read_train_results(run_dir: Path) -> dict:
    if BACKEND["name"] == "mmdet":
        from collar import mmdet_backend
        return mmdet_backend.read_epochs_csv(run_dir / "train" / "epochs.csv")
    return read_results_csv(run_dir / "train" / "results.csv")


def eval_block(d: Path) -> dict:
    mj = d / "metrics.json"
    if not mj.exists():
        return {}
    m = json.loads(mj.read_text())
    t4 = m["thresholds"]["0.4"]
    rb = m["recall_by_size@0.4"]
    out = {"n_images": m["n_images"], "n_gt": m["n_gt_collar"],
           "precision": t4["precision"], "recall": t4["recall"], "f1": t4["f1"],
           "tp": t4["tp"], "fp": t4["fp"], "fn": t4["fn"], "fp_per_img": t4["fp_per_image"],
           "mAP50": m["coco"]["mAP50"], "mAP50_95": m["coco"]["mAP50_95"],
           "recall_by_width@0.4": {b: {"recall": rb[f"width {b}"]["recall"], "tp": rb[f"width {b}"]["tp"],
                                       "count": rb[f"width {b}"]["count"]} for b in WB_KEYS},
           "prf_by_threshold": {t: {k: round(v[k], 4) for k in ("precision", "recall", "f1")}
                                for t, v in m["thresholds"].items()},
           "metrics_json": str(mj)}
    idx = d / "errors" / "index.csv"
    if idx.exists():
        rows = list(csv.DictReader(open(idx)))
        pick = lambda t: [{k: r[k] for k in ("file", "sample_id", "width", "score", "iou")}   # noqa: E731
                          for r in rows if r["type"] == t][:15]
        out["errors"] = {"index_csv": str(idx), "crops_dir": str(d / "errors"),
                         "fn": pick("FN"), "fp": pick("FP")}
    return out


def flat_metrics(summary: dict) -> dict:
    out = {}
    for pre in ("val", "gt"):
        e = summary.get(pre) or {}
        for k in ("precision", "recall", "f1", "mAP50", "mAP50_95", "fp_per_img", "tp", "fp", "fn"):
            if e.get(k) is not None:
                out[f"{pre}_{k}"] = e[k]
        for b, key in WB_KEYS.items():
            r = (e.get("recall_by_width@0.4") or {}).get(b, {}).get("recall")
            if r is not None:
                out[f"{pre}_recall_{key}"] = r
    b = summary.get("bench") or {}
    for k in ("e2e_median_ms", "e2e_p90_ms", "run_median_ms", "run_p90_ms", "vram_steady_mb", "vram_peak_mb",
              "onnx_size_mb"):
        if b.get(k) is not None:
            out[f"bench_{k}"] = b[k]
    for k, v in ((b.get("paired") or {}) if isinstance(b.get("paired"), dict) else {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"bench_paired_{k}"] = v
    for k, v in (summary.get("train") or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None:
            out[f"train_{k}"] = v
    for k, v in (summary.get("timing_s") or {}).items():
        out[f"time_{k}_s"] = v
    out["passes_floor"] = float(bool(summary.get("passes_floor")))
    return out


def decision_hint(summary: dict) -> dict:
    """Same rule as vision/AGENT_INSTRUCTIONS.md, computed for convenience. The agent decides."""
    if summary["status"] != "SUCCESS":
        return {"hint": "REVERT", "why": f"status {summary['status']}"}
    if not summary["passes_floor"]:
        return {"hint": "REVERT", "why": "val P or R below 0.80"}
    bj = BEST / "summary.json"
    if not bj.exists():
        return {"hint": "KEEP", "why": "no current best (vision/runs/best/summary.json missing)"}
    best = json.loads(bj.read_text())
    if best.get("config_hash") == summary["config_hash"]:
        return {"hint": "SAME_AS_BEST", "why": "identical config hash"}
    pr = summary["bench"].get("paired")
    if pr:      # same-session numbers (preferred: absolute latency drifts with GPU clock)
        d_lat, d_vr = pr["e2e_ratio"] - 1, pr["vram_ratio"] - 1
    else:
        lat, lat0 = summary["bench"]["e2e_median_ms"], best["bench"]["e2e_median_ms"]
        vr, vr0 = summary["bench"]["vram_steady_mb"], best["bench"]["vram_steady_mb"]
        d_lat, d_vr = (lat - lat0) / lat0, (vr - vr0) / vr0
    cmp = {"best_run": best["run_name"], "same_session": bool(pr), "latency_delta_pct": round(100 * d_lat, 1),
           "vram_delta_pct": round(100 * d_vr, 1), "val_f1": summary["val"]["f1"], "best_val_f1": best["val"]["f1"]}
    if d_lat <= -0.05:
        return {"hint": "KEEP", "why": "e2e latency >=5% lower", **cmp}
    if abs(d_lat) < 0.05 and d_vr <= -0.10:
        return {"hint": "KEEP", "why": "latency within 5% and VRAM >=10% lower", **cmp}
    if abs(d_lat) < 0.05 and abs(d_vr) < 0.10 and summary["val"]["f1"] > best["val"]["f1"]:
        return {"hint": "KEEP", "why": "cost tie, higher val F1", **cmp}
    return {"hint": "REVERT", "why": "not cheaper than current best", **cmp}


# ---------------------------------------------------------------- mlflow

def mlflow_ok(uri: str) -> tuple[bool, str]:
    if not uri.startswith("http"):
        return True, ""
    try:
        with urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=5) as r:
            return r.status == 200, r.read().decode()[:50]
    except Exception as e:                                       # noqa: BLE001
        return False, str(e)


def _client():
    from mlflow.tracking import MlflowClient
    return MlflowClient(os.environ["MLFLOW_TRACKING_URI"])


def mlflow_start(summary: dict, run_dir: Path, cfg_path: Path, hypothesis: str, mlflow_name: str,
                 extra_tags: dict) -> tuple[str | None, str]:
    """Create the experiment's MLflow run before training (status RUNNING); id -> run_dir/mlflow_run_id.txt."""
    try:
        from mlflow.entities import Param
        c = _client()
        name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "collar-autotrain")
        exp = c.get_experiment_by_name(name)
        exp_id = exp.experiment_id if exp else c.create_experiment(name)
        tags = {"status": "RUNNING", "hypothesis": hypothesis[:5000], "track": "vision-" + BACKEND["name"],
                "config_hash": summary["config_hash"], "train_hash": summary["train_hash"],
                "gt_rule": "GT metrics are report-only; never used for KEEP/REVERT", **extra_tags}
        run = c.create_run(exp_id, run_name=mlflow_name, tags=tags)
        rid = run.info.run_id
        (run_dir / MLFLOW_ID_FILE).write_text(rid + "\n")
        summary["mlflow"]["url"] = f"{os.environ['MLFLOW_TRACKING_URI'].rstrip('/')}/#/experiments/{exp_id}/runs/{rid}"
        params = dict(summary["config"])
        params.update({f"fixed_{k}": v for k, v in summary["fixed"].items()})
        params.update(config_hash=summary["config_hash"], run_name=summary["run_name"],
                      weights=Path(summary["paths"]["weights_init"]).name, backend=BACKEND["name"],
                      **(summary.get("licenses") or {}))
        c.log_batch(rid, params=[Param(k, str(v)[:250]) for k, v in params.items()])
        c.log_artifact(rid, str(cfg_path), artifact_path="config")
        c.log_artifact(rid, str(SEARCH_SPACE), artifact_path="config")
        return rid, ""
    except Exception as e:                                       # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def mlflow_log_history(run_id: str, results_csv: Path) -> tuple[int, str]:
    """Back-fill epoch_* curves from a results.csv (reused training). Returns (#values, error)."""
    try:
        from mlflow.entities import Metric
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(results_csv))]
        name = (lambda k: k if k.startswith("epoch_") else None) if results_csv.name == "epochs.csv" \
            else epoch_metric_name
        ms = [Metric(name(k), float(v), 0, int(float(r["epoch"])))
              for r in rows for k, v in r.items() if name(k) and v not in ("", None)]
        c = _client()
        for i in range(0, len(ms), 1000):
            c.log_batch(run_id, metrics=ms[i:i + 1000])
        return len(ms), ""
    except Exception as e:                                       # noqa: BLE001
        return 0, f"{type(e).__name__}: {e}"


def mlflow_finish(run_id: str, summary: dict, run_dir: Path) -> str:
    """Final metrics/tags/artifacts into the same run, then end it (FINISHED / FAILED / KILLED)."""
    errs = []
    try:
        from mlflow.entities import Metric, RunTag
        c = _client()
        ts = int(time.time() * 1000)
        c.log_batch(run_id, metrics=[Metric(k, float(v), ts, 0) for k, v in flat_metrics(summary).items()],
                    tags=[RunTag(k, str(v)) for k, v in {
                        "status": summary["status"], "passes_floor": summary["passes_floor"],
                        "failed_stage": summary.get("failed_stage") or "",
                        "decision_hint": summary["decision_hint"]["hint"],
                        "epoch_log_failures": (summary.get("mlflow") or {}).get("epoch_log_failures", 0)}.items()])
        c.log_artifact(run_id, str(run_dir / "summary.json"))
        for sub in ("eval_val", "eval_gt"):
            for f in (run_dir / sub / "errors" / "index.csv", run_dir / sub / "metrics.json"):
                if f.exists():
                    c.log_artifact(run_id, str(f), artifact_path=sub)
        for f in ("bench.json", "bench_best.json", "bench_again.json", "export.json", "train/results.csv",
                  "train/args.yaml", "train/results.png", "train/epochs.csv", "train/config.py"):
            if (run_dir / f).exists():
                c.log_artifact(run_id, str(run_dir / f), artifact_path="run")
        for f in sorted(run_dir.glob("*.log")):
            c.log_artifact(run_id, str(f), artifact_path="logs")
    except Exception as e:                                       # noqa: BLE001
        errs.append(f"final logging: {type(e).__name__}: {e}")
    try:                                                         # always try to close the run
        _client().set_terminated(run_id, MLFLOW_TERMINAL.get(summary["status"], "FAILED"))
    except Exception as e:                                       # noqa: BLE001
        errs.append(f"set_terminated: {type(e).__name__}: {e}")
    return "; ".join(errs)


# ---------------------------------------------------------------- main

def write_summary(summary: dict, run_dir: Path | None, last: bool = True):
    txt = json.dumps(summary, indent=2, default=str)
    if run_dir:
        (run_dir / "summary.json").write_text(txt + "\n")
    if not last:
        return
    LAST.parent.mkdir(parents=True, exist_ok=True)
    LAST.write_text(txt + "\n")


def main():
    global EXP_ROOT, LAST, BEST, SEARCH_SPACE   # rebound by --search-space / --smoke-epochs
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="vision/tools/configs/train.yaml")
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--search-space", default=str(SEARCH_SPACE),
                    help="whitelist + fixed settings (selects the backend); vision/tools/configs/search_space_rtmdet.yaml "
                         "for the RTMDet (Apache-2.0) loop")
    ap.add_argument("--force", action="store_true", help="train even if this exact config already succeeded")
    ap.add_argument("--device", type=int, help="physical GPU for train/export/eval (default: search_space fixed.device)")
    ap.add_argument("--timeout", type=int, help="training timeout in seconds (default: fixed.train_timeout_s)")
    ap.add_argument("--allow-agpl", action="store_true",
                    help="allow the AGPL-3.0 Ultralytics backend (only to reproduce the old prototype runs)")
    ap.add_argument("--worker", choices=["train", "export"], help=argparse.SUPPRESS)
    ap.add_argument("--run-dir", help=argparse.SUPPRESS)
    ap.add_argument("--reuse-train", help="run dir whose train/weights/best.pt to reuse (training config must match)")
    # Debug only, deliberately hidden and NOT for the loop: train N epochs instead of the config's,
    # write everything under runs/exp/_smoke/ (own numbering and last_run_summary.json), no skip/auto-reuse,
    # MLflow run tagged smoke=true. Used to test this script's plumbing.
    ap.add_argument("--smoke-epochs", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.worker:
        rt = json.loads((Path(a.run_dir) / "runtime.json").read_text())
        return {"train": worker_train, "export": worker_export}[a.worker](rt)

    cfg_path = resolve(a.config)
    SEARCH_SPACE = resolve(a.search_space)
    space = yaml.safe_load(SEARCH_SPACE.read_text())
    fixed = dict(space["fixed"])
    BACKEND["name"] = fixed.get("backend", "ultralytics")
    if BACKEND["name"] == "mmdet":
        BACKEND.update(weights_file="best.pth", run_prefix=fixed["run_prefix"])
        BEST = V / fixed["best_dir"]
        LAST = V / "runs" / f"last_{fixed['run_prefix']}_summary.json"
    elif BACKEND["name"] != "ultralytics":
        print(f"unknown backend {BACKEND['name']}", file=sys.stderr)
        sys.exit(2)
    elif not a.allow_agpl and not a.worker:
        print("REFUSED: the Ultralytics backend is AGPL-3.0 and THE LICENSE RULE (vision/AGENT_INSTRUCTIONS.md) "
              "bans it for new training. Use --search-space vision/tools/configs/search_space_rtmdet.yaml. "
              "--allow-agpl only reproduces the old AGPL prototype runs.", file=sys.stderr)
        sys.exit(2)
    if a.device is not None:
        fixed["device"] = a.device
    if a.timeout:
        fixed["train_timeout_s"] = a.timeout

    def reject(msgs):
        print("REJECTED: config is outside vision/tools/configs/search_space.yaml:\n  - " + "\n  - ".join(msgs),
              file=sys.stderr)
        write_summary({"status": "REJECTED", "config_path": str(cfg_path), "errors": msgs,
                       "hypothesis": a.hypothesis, "passes_floor": False,
                       "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, None)
        sys.exit(2)

    if not cfg_path.exists():
        reject([f"config not found: {cfg_path}"])
    cfg = yaml.safe_load(cfg_path.read_text())
    errs = validate(cfg, space)
    if errs:
        reject(errs)
    cfg = {k: cfg[k] for k in space["search"]}               # canonical key order
    smoke = a.smoke_epochs is not None
    if smoke:
        EXP_ROOT = EXP_ROOT / "_smoke"
        LAST = EXP_ROOT / "last_run_summary.json"
        cfg["epochs"] = int(a.smoke_epochs)
        print(f"SMOKE MODE: epochs={cfg['epochs']}, outputs under {EXP_ROOT}", flush=True)

    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    ok, msg = mlflow_ok(uri)
    if not ok:
        print(f"ERROR: MLflow at {uri} is not healthy ({msg}). Start it with ./scripts/start_mlflow_ui.sh "
              "(do not start a second one if it is already running) and retry. Nothing was trained.", file=sys.stderr)
        sys.exit(3)

    data_yaml = V / fixed["data"]
    coco = None
    if BACKEND["name"] == "mmdet":
        from collar import data as cdata
        coco = {k: str(v) for k, v in cdata.write_coco_files(fixed["split"]).items()}
        data_yaml = Path(coco["train"])
    elif not data_yaml.exists():
        print(f"{data_yaml} missing: rebuilding with make_yolo_dataset.py", flush=True)
        subprocess.run([PY, str(SCRIPTS / "make_yolo_dataset.py"), "--split", fixed["split"]], check=True)
    split_json = paths.SPLITS / f"{fixed['split']}.json"
    hash_src = {"config": cfg, "fixed": {k: v for k, v in fixed.items() if k not in HASH_EXCLUDE},
                "split_md5": md5(split_json), **({"smoke": True} if smoke else {})}
    chash = hashlib.sha1(json.dumps(hash_src, sort_keys=True).encode()).hexdigest()[:8]
    train_src = {"config": {k: v for k, v in cfg.items() if k not in EXPORT_ONLY},
                 "fixed": {k: v for k, v in fixed.items() if k not in HASH_EXCLUDE | EXPORT_ONLY},
                 "split_md5": hash_src["split_md5"]}
    thash = hashlib.sha1(json.dumps(train_src, sort_keys=True).encode()).hexdigest()[:8]

    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    existing = sorted(d for d in EXP_ROOT.iterdir() if d.is_dir() and re.fullmatch(BACKEND["run_prefix"] + r"_\d+_[0-9a-f]{8}", d.name))
    if not a.force and not smoke:
        for d in existing:
            if d.name.endswith("_" + chash) and (d / "summary.json").exists():
                s = json.loads((d / "summary.json").read_text())
                if s.get("status") == "SUCCESS":
                    print(f"SKIPPED: identical config already finished as {d.name} (use --force to retrain). "
                          f"Its summary (also copied to {LAST}):", flush=True)
                    LAST.write_text(json.dumps(s, indent=2) + "\n")
                    print(json.dumps(s, indent=2))
                    return
    reuse = None
    if a.reuse_train:
        src = resolve(a.reuse_train)
        rt0 = json.loads((src / "runtime.json").read_text())
        mism = [k for k in train_src["config"] if rt0["config"].get(k) != cfg[k]]
        mism += [f"fixed.{k}" for k in train_src["fixed"] if rt0["fixed"].get(k) != fixed[k]]
        if mism or not (src / "train" / "weights" / BACKEND["weights_file"]).exists():
            print(f"ERROR: --reuse-train {src}: training config differs ({mism}) or best.pt missing", file=sys.stderr)
            sys.exit(2)
        reuse = src
    elif not a.force and not smoke:
        for d in reversed(existing):
            sj = d / "summary.json"
            if sj.exists() and (d / "train" / "weights" / BACKEND["weights_file"]).exists():
                s0 = json.loads(sj.read_text())
                if s0.get("status") == "SUCCESS" and s0.get("train_hash") == thash:
                    reuse = d
                    break
    nn = 1 + max([int(d.name.split("_")[1]) for d in existing if d.name.split("_")[1].isdigit()] or [0])
    run_name = f"{BACKEND['run_prefix']}_{nn:02d}_{chash}"
    run_dir = EXP_ROOT / run_name
    run_dir.mkdir(parents=True)
    shutil.copy(cfg_path, run_dir / "config.yaml")
    licenses = None
    if BACKEND["name"] == "mmdet":
        from collar import mmdet_backend
        weights = mmdet_backend.weights_path(cfg["model"])
        licenses = dict(mmdet_backend.LICENSES)
    else:
        weights = V / fixed["weights_dir"] / f"{cfg['model']}.pt"
    rt = {"config": cfg, "fixed": fixed, "data": str(data_yaml), "weights": str(weights), "run_dir": str(run_dir),
          "coco": coco}
    (run_dir / "runtime.json").write_text(json.dumps(rt, indent=2))

    gpu = int(fixed["device"])
    print(f"=== {run_name}: {json.dumps(cfg)} on GPU {gpu}\n    hypothesis: {a.hypothesis}", flush=True)
    summary = {"run_name": run_name, "status": "RUNNING", "failed_stage": None, "hypothesis": a.hypothesis,
               "config_hash": chash, "train_hash": thash, "train_reused_from": str(reuse) if reuse else None, "config": cfg, "fixed": fixed, "passes_floor": False,
               "floor": {"set": "val", "score_thr": 0.4, "iou": 0.5, **FLOOR},
               "val": {}, "gt": {}, "bench": {}, "train": {}, "export": {}, "timing_s": {},
               "gpu_before": gpu_snapshot(),
               "paths": {"run_dir": str(run_dir), "config": str(cfg_path), "weights_init": str(weights),
                         "data": str(data_yaml)},
               "error_tail": "", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "backend": BACKEND["name"],
               "licenses": licenses,
               "mlflow": {"run_id": None, "ok": True, "errors": [], "epoch_log_failures": 0}}
    if smoke:
        summary["smoke"] = {"epochs": cfg["epochs"], "note": "debug run (--smoke-epochs), not a loop experiment"}
    t_all = time.time()
    for s_ in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # from here on a signal -> INTERRUPTED summary
        signal.signal(s_, _raise_interrupted)

    def mlflow_problem(msg: str):
        summary["mlflow"]["ok"] = False
        summary["mlflow"]["errors"].append(msg)
        summary["mlflow_error"] = "; ".join(summary["mlflow"]["errors"])
        print(f"WARNING: MLFLOW PROBLEM ({msg}). Training continues; see summary.json `mlflow`.",
              file=sys.stderr, flush=True)

    # MLflow run first (status RUNNING), so the UI shows the run and its epoch curves while it trains
    extra_tags = {"train_reused_from": str(reuse) if reuse else ""}
    if smoke:
        extra_tags["smoke"] = "true"
    run_id = None
    try:
        write_summary(summary, run_dir, last=False)
        run_id, err = mlflow_start(summary, run_dir, cfg_path, a.hypothesis,
                                   ("smoke_" if smoke else "") + run_name, extra_tags)
    except Interrupted:
        err = "interrupted while creating the MLflow run"
    summary["mlflow"]["run_id"] = summary["mlflow_run_id"] = run_id
    if err:
        mlflow_problem(f"could not create the MLflow run at start: {err}")
    else:
        print(f"MLflow run {run_id} (RUNNING, live epoch_* curves): {summary['mlflow'].get('url')}", flush=True)

    def fail(stage: str, status: str, log: Path):
        summary.update(status=status, failed_stage=stage, error_tail=tail(log))

    env = stage_env(gpu)
    me = [PY, str(Path(__file__).resolve())]

    def stages():
        # 0. COCO weights (only yolo11{n,s,m}.pt, downloaded into cache/weights when missing)
        if not weights.exists():
            log = run_dir / "weights.log"
            if BACKEND["name"] == "mmdet":
                from collar import mmdet_backend
                cmd = [PY, "-c", "import sys, urllib.request as u; u.urlretrieve(sys.argv[1], sys.argv[2]); "
                       "print(sys.argv[2])", mmdet_backend.weights_url(cfg["model"]), str(weights)]
            else:
                cmd = [PY, "-c", "import sys; from ultralytics.utils.downloads import "
                       "attempt_download_asset as d; print(d(sys.argv[1]))", str(weights)]
            st, _, _ = run_stage("weights", cmd, log, {**os.environ, "YOLO_AUTOINSTALL": "False"}, 900)
            if st != "SUCCESS" or not weights.exists():
                fail("weights", "FAILED", log)

        # 1. train (or reuse an identical training)
        if summary["status"] == "RUNNING" and reuse:
            shutil.copytree(reuse / "train", run_dir / "train")
            s0 = json.loads((reuse / "summary.json").read_text()) if (reuse / "summary.json").exists() else {}
            summary["train"] = {**(s0.get("train") or read_train_results(run_dir)),
                                "reused_from": str(reuse)}
            summary["timing_s"]["train"] = 0.0
            summary["timing_s"]["train_original"] = (s0.get("timing_s") or {}).get("train")
            summary["paths"]["best_pt"] = str(run_dir / "train" / "weights" / BACKEND["weights_file"])
            print(f"[train] REUSED from {reuse} (identical training config)", flush=True)
            hist = run_dir / "train" / ("epochs.csv" if BACKEND["name"] == "mmdet" else "results.csv")
            if run_id and hist.exists():   # epoch curves of the reused training
                n, err = mlflow_log_history(run_id, hist)
                summary["mlflow"]["epoch_values_backfilled"] = n
                if err:
                    mlflow_problem(f"epoch history back-fill: {err}")
        elif summary["status"] == "RUNNING":
            log = run_dir / "train.log"
            mon = GPUMonitor(gpu)
            mon.start()
            st, rc, secs = run_stage("train", me + ["--worker", "train", "--run-dir", str(run_dir)], log, env,
                                     int(fixed["train_timeout_s"]), mon)
            mon.stop()
            summary["timing_s"]["train"] = secs
            summary["train"] = {"peak_proc_vram_mb": round(mon.peak_proc_mb), "peak_device_vram_mb": round(mon.peak_dev_mb),
                                "peak_temp_c": mon.peak_temp_c, "return_code": rc,
                                **read_train_results(run_dir)}
            best_pt = run_dir / "train" / "weights" / BACKEND["weights_file"]
            summary["paths"]["best_pt"] = str(best_pt)
            if st != "SUCCESS":
                fail("train", st, log)
            elif not best_pt.exists():
                fail("train", "FAILED", log)
                summary["error_tail"] += f"\n({BACKEND['weights_file']} missing after training)"

        # 2. export
        if summary["status"] == "RUNNING":
            log = run_dir / "export.log"
            st, rc, secs = run_stage("export", me + ["--worker", "export", "--run-dir", str(run_dir)], log, env, 1800)
            summary["timing_s"]["export"] = secs
            if st != "SUCCESS" or not (run_dir / "export.json").exists():
                fail("export", "FAILED" if st == "SUCCESS" else st, log)
            else:
                summary["export"] = json.loads((run_dir / "export.json").read_text())
                summary["paths"]["onnx"] = summary["export"]["onnx"]

        # 3. eval on val (decision) and GT (report only)
        for set_, key in (("val", "val"), ("gt", "gt")):
            if summary["status"] != "RUNNING":
                break
            log = run_dir / f"eval_{set_}.log"
            cmd = [PY, str(SCRIPTS / "eval.py"), "--model", str(run_dir / "model.onnx"), "--kind", "yolo",
                   "--set", set_, "--split", fixed["split"], "--name", f"{run_name}_{set_}",
                   "--out", str(run_dir / f"eval_{set_}"), "--gpu", "0"]
            st, rc, secs = run_stage(f"eval_{set_}", cmd, log, env, 1800)
            summary["timing_s"][f"eval_{set_}"] = secs
            summary[key] = eval_block(run_dir / f"eval_{set_}")
            if st != "SUCCESS" or not summary[key]:
                fail(f"eval_{set_}", "FAILED" if st == "SUCCESS" else st, log)
        if summary["gt"]:
            summary["gt"]["note"] = "FROZEN GT set: report only, never used for KEEP/REVERT"

        # 4. benchmark (fresh process each, bench GPU): candidate -> best -> candidate
        if summary["status"] == "RUNNING":
            benv = stage_env(int(fixed["bench_gpu"]))

            def bench(model: Path, tag: str):
                out = run_dir / f"{tag}.json"
                cmd = [PY, str(SCRIPTS / "benchmark.py"), "--model", str(model), "--gpu", str(fixed["bench_gpu"]),
                       "--out", str(out)]
                if fixed.get("bench_conf") is not None:   # deploy pre-NMS threshold (detections >= 0.4 unchanged)
                    cmd += ["--conf", str(fixed["bench_conf"])]
                st, _, secs = run_stage(tag, cmd, run_dir / f"{tag}.log", benv, 1800)
                summary["timing_s"][tag] = secs
                return (json.loads(out.read_text()) if st == "SUCCESS" and out.exists() else None), st

            b, st = bench(run_dir / "model.onnx", "bench")
            best_onnx = BEST / "model.onnx"
            best_sum = json.loads((BEST / "summary.json").read_text()) if (BEST / "summary.json").exists() else {}
            paired = None
            if b and best_onnx.exists() and best_sum.get("config_hash") != chash:
                bb, _ = bench(best_onnx, "bench_best")
                b2, _ = bench(run_dir / "model.onnx", "bench_again")
                if bb and b2:
                    e2e = (b["e2e"]["median_ms"] + b2["e2e"]["median_ms"]) / 2
                    run_ms = (b["session_run"]["median_ms"] + b2["session_run"]["median_ms"]) / 2
                    paired = {"best_run": best_sum.get("run_name"),
                              "cand_e2e_median_ms": round(e2e, 3), "best_e2e_median_ms": bb["e2e"]["median_ms"],
                              "cand_run_median_ms": round(run_ms, 3), "best_run_median_ms": bb["session_run"]["median_ms"],
                              "cand_vram_steady_mb": b["vram_steady_mb"], "best_vram_steady_mb": bb["vram_steady_mb"],
                              "e2e_ratio": round(e2e / bb["e2e"]["median_ms"], 4),
                              "vram_ratio": round(b["vram_steady_mb"] / bb["vram_steady_mb"], 4),
                              "cand_repeat_spread_pct": round(100 * abs(b["e2e"]["median_ms"] - b2["e2e"]["median_ms"])
                                                              / e2e, 2),
                              "sm_clock_mhz": [b.get("sm_clock_median_mhz"), bb.get("sm_clock_median_mhz"),
                                               b2.get("sm_clock_median_mhz")],
                              "note": "same-session comparison (cand, best, cand); use these ratios for KEEP/REVERT"}
            if not b:
                fail("bench", "FAILED" if st == "SUCCESS" else st, run_dir / "bench.log")
            else:
                summary["bench"] = {"e2e_median_ms": b["e2e"]["median_ms"], "e2e_p90_ms": b["e2e"]["p90_ms"],
                                    "run_median_ms": b["session_run"]["median_ms"], "run_p90_ms": b["session_run"]["p90_ms"],
                                    "vram_steady_mb": b["vram_steady_mb"], "vram_peak_mb": b["vram_peak_mb"],
                                    "onnx_size_mb": b["onnx_size_mb"], "input_size": b["input_size"],
                                    "input_dtype": b["input_dtype"], "gpu_index": b["gpu_index"], "gpu_name": b["gpu_name"],
                                    "gpu_shared": b["gpu_shared"], "other_processes": b["other_processes"],
                                    "gpu_util_before_pct": b["gpu_util_before_pct"],
                                    "cpu_loadavg_1m_before": b.get("cpu_loadavg_1m_before"),
                                    "gpu_temp_before_c": b.get("gpu_temp_before_c"),
                                    "sm_clock_median_mhz": b.get("sm_clock_median_mhz"),
                                    "bench_json": str(run_dir / "bench.json"), "paired": paired}

    interrupted = None
    try:
        stages()
    except Interrupted as e:
        interrupted = e.signum
    for s_ in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # finish writing summary + MLflow first
        signal.signal(s_, signal.SIG_IGN)
    if interrupted is not None:
        sname = signal.Signals(interrupted).name
        stage = CURRENT["stage"]
        print(f"INTERRUPTED by {sname} during stage '{stage}'", file=sys.stderr, flush=True)
        if stage == "train" and not summary["train"]:
            summary["train"] = read_train_results(run_dir)
        summary.update(status="INTERRUPTED", failed_stage=stage,
                       interrupted={"signal": sname, "stage": stage},
                       error_tail=f"driver received {sname} during stage '{stage}'; the stage's process group "
                                  f"was terminated\n" + tail(run_dir / f"{stage}.log", 10))

    el = run_dir / EPOCH_LOG_FILE
    if el.exists():
        ep = json.loads(el.read_text())
        summary["mlflow"]["epoch_log"] = ep
        summary["mlflow"]["epoch_log_failures"] = ep.get("values_failed", 0)
        if ep.get("values_failed"):
            mlflow_problem(f"{ep['values_failed']} per-epoch metric values failed to log "
                           f"({ep['epochs_failed']} epochs); last error: {ep.get('last_error')}")

    if summary["status"] == "RUNNING":
        summary["status"] = "SUCCESS"
    v = summary["val"]
    summary["passes_floor"] = bool(summary["status"] == "SUCCESS" and v.get("precision", 0) >= FLOOR["precision"]
                                   and v.get("recall", 0) >= FLOOR["recall"])
    summary["timing_s"]["total"] = round(time.time() - t_all, 1)
    summary["decision_hint"] = (decision_hint(summary) if interrupted is None else
                                {"hint": "RERUN", "why": f"interrupted ({summary['interrupted']['signal']}): no result"})
    write_summary(summary, run_dir)
    if not run_id:      # creating it at start failed: try once more so the results are not lost
        run_id, err = mlflow_start(summary, run_dir, run_dir / "config.yaml", a.hypothesis,
                                   ("smoke_" if smoke else "") + run_name, {**extra_tags, "created_late": "true"})
        summary["mlflow"]["run_id"] = summary["mlflow_run_id"] = run_id
        if err:
            mlflow_problem(f"could not create the MLflow run at the end either: {err}")
    if run_id:
        err = mlflow_finish(run_id, summary, run_dir)
        summary["mlflow"]["terminal_status"] = None if err and "set_terminated" in err else \
            MLFLOW_TERMINAL.get(summary["status"], "FAILED")
        if err:
            mlflow_problem(err)
    write_summary(summary, run_dir)
    print(json.dumps({k: summary[k] for k in ("run_name", "status", "failed_stage", "passes_floor",
                                              "decision_hint", "mlflow_run_id")}, indent=2))
    print(f"val: P {v.get('precision')} R {v.get('recall')} mAP50 {v.get('mAP50')} | "
          f"bench: {summary['bench'].get('e2e_median_ms')} ms, {summary['bench'].get('vram_steady_mb')} MB | "
          f"summary: {run_dir / 'summary.json'}")
    if not summary["mlflow"]["ok"]:
        print("WARNING: MLflow problems in this run:\n  - " + "\n  - ".join(summary["mlflow"]["errors"]),
              file=sys.stderr)
    if summary["error_tail"]:
        print("error_tail:\n" + summary["error_tail"], file=sys.stderr)
    if interrupted is not None:
        sys.exit(128 + interrupted)
    sys.exit(0 if summary["status"] == "SUCCESS" else 1)


if __name__ == "__main__":
    main()
