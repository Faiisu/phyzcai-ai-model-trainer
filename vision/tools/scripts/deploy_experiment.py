"""Deployment-phase experiment (no retraining): one candidate deploy config vs a reference config.

  .venv-vision/bin/python vision/tools/scripts/deploy_experiment.py --name D1_heuristic \
      --model vision/runs/best/model.onnx --args "--cuda-opt cudnn_conv_algo_search=HEURISTIC" \
      --ref-model vision/runs/best/model.onnx [--ref-args ""] [--rounds 3] --hypothesis "..."

--args / --ref-args are passed verbatim to BOTH eval.py and benchmark.py (deploy flags: --conf,
--cuda-opt KEY=VALUE, --gpu-pre). Steps, all in fresh subprocesses:
  1. eval.py --set val for candidate and reference (GPU --eval-gpu, default 1), plus --set gt for the
     candidate (REPORT ONLY, never used to decide); compares the candidate's detections >= 0.4 with
     the reference's (count / max box difference in px) -> val.same_dets_at_0.4.
  2. benchmark.py on --bench-gpu (default 0), alternating cand/ref for --rounds rounds
     (order AB, BA, AB, ... to cancel drift). Reports per-config median of the per-process medians,
     spread = (max - min) / median of those medians, steady / peak VRAM and session load time.
  3. writes runs/deploy/<name>/summary.json and logs an MLflow run "deploy_<name>" in collar-autotrain
     with tag phase=deploy (params = deploy options, metrics val_* / gt_* / bench_*).
The KEEP/REVERT decision is made by the operator from val + bench (see experiments.md).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # vision/
from collar import paths                                       # noqa: E402  (loads vision/.env)

import numpy as np                                             # noqa: E402

PY = sys.executable
SCRIPTS = Path(__file__).resolve().parent
OUT_ROOT = paths.RUNS / "deploy"
THR = 0.4


def sh(cmd: list[str], log: Path, env: dict) -> None:
    with open(log, "a") as fh:
        fh.write(f"\n$ {shlex.join(cmd)}\n")
        fh.flush()
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    if r.returncode:
        raise SystemExit(f"command failed ({r.returncode}), see {log}: {shlex.join(cmd)}")


def env_for(gpu: int) -> dict:
    e = os.environ.copy()
    e.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    return e


def eval_block(d: Path) -> dict:
    m = json.loads((d / "metrics.json").read_text())
    t = m["thresholds"]["0.4"]
    return {"precision": t["precision"], "recall": t["recall"], "f1": t["f1"], "tp": t["tp"], "fp": t["fp"],
            "fn": t["fn"], "mAP50": m["coco"]["mAP50"], "mAP50_95": m["coco"]["mAP50_95"],
            "n_predictions": m["n_predictions"], "input_size": m["input_size"],
            "input_dtype": m.get("input_dtype"), "ms_per_img_median": m.get("ms_per_img_median"),
            "metrics_json": str(d / "metrics.json")}


def compare_dets(a: Path, b: Path, thr: float = THR) -> dict:
    """Detections >= thr of two predictions.json on the same images: identical set?"""
    pa, pb = json.loads(a.read_text()), json.loads(b.read_text())
    if [p["sample_id"] for p in pa] != [p["sample_id"] for p in pb]:
        return {"comparable": False}
    n_diff_count, max_px, max_score = 0, 0.0, 0.0
    na = nb = 0
    for x, y in zip(pa, pb):
        def sel(p):
            s = np.asarray(p["scores"], float)
            k = s >= thr
            bx = np.asarray(p["boxes"], float).reshape(-1, 4)[k]
            o = np.lexsort((bx[:, 0], -s[k])) if k.any() else np.zeros(0, int)
            return bx[o], s[k][o], np.asarray(p["labels"])[k][o]
        bx, sx, lx = sel(x)
        by, sy, ly = sel(y)
        na, nb = na + len(sx), nb + len(sy)
        if len(sx) != len(sy) or (len(lx) and (lx != ly).any()):
            n_diff_count += 1
            continue
        if len(sx):
            max_px = max(max_px, float(np.abs(bx - by).max()))
            max_score = max(max_score, float(np.abs(sx - sy).max()))
    return {"comparable": True, "n_cand": na, "n_ref": nb, "images_with_different_count_or_labels": n_diff_count,
            "max_box_diff_px": round(max_px, 3), "max_score_diff": round(max_score, 5),
            "identical": n_diff_count == 0 and max_px <= 0.01 and max_score <= 1e-5}


def med_block(runs: list[dict]) -> dict:
    def agg(vals):
        v = np.asarray(vals, float)
        med = float(np.median(v))
        return {"median": round(med, 3), "values": [round(float(x), 3) for x in v],
                "spread_pct": round(float((v.max() - v.min()) / med * 100), 2) if med else None}
    return {"e2e_ms": agg([r["e2e"]["median_ms"] for r in runs]),
            "e2e_p90_ms": agg([r["e2e"]["p90_ms"] for r in runs]),
            "run_ms": agg([r["session_run"]["median_ms"] for r in runs]),
            "vram_steady_mb": agg([r["vram_steady_mb"] for r in runs]),
            "vram_peak_mb": agg([r["vram_peak_mb"] for r in runs]),
            "load_s": agg([r["session_load_ms"] / 1000 for r in runs]),
            "sm_clock_mhz": [r["sm_clock_median_mhz"] for r in runs],
            "gpu_temp_c": [r["gpu_temp_before_c"] for r in runs],
            "cpu_load_1m": [r["cpu_loadavg_1m_before"] for r in runs],
            "gpu_util_before_pct": [r["gpu_util_before_pct"] for r in runs]}


def flat(summary: dict) -> dict:
    m = {}
    for s in ("val", "gt"):
        for k in ("precision", "recall", "f1", "tp", "fp", "fn", "mAP50", "mAP50_95"):
            if summary.get(s) and summary[s].get(k) is not None:
                m[f"{s}_{k}"] = summary[s][k]
    if summary.get("ref_val"):
        m["ref_val_tp"], m["ref_val_fp"] = summary["ref_val"]["tp"], summary["ref_val"]["fp"]
    b = summary["bench"]
    for side in ("cand", "ref"):
        for k in ("e2e_ms", "run_ms", "vram_steady_mb", "vram_peak_mb", "load_s"):
            pre = "bench_" if side == "cand" else "bench_ref_"
            m[f"{pre}{k}"] = b[side][k]["median"]
        m[f"bench_{side}_e2e_spread_pct"] = b[side]["e2e_ms"]["spread_pct"]
    for k, v in b["ratios"].items():
        m[f"bench_{k}"] = v
    m["passes_floor"] = float(summary["passes_floor"])
    return m


def mlflow_log(summary: dict, out: Path) -> str:
    try:
        from mlflow.entities import Metric, Param
        from mlflow.tracking import MlflowClient
        c = MlflowClient(os.environ["MLFLOW_TRACKING_URI"])
        name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "collar-autotrain")
        exp = c.get_experiment_by_name(name)
        exp_id = exp.experiment_id if exp else c.create_experiment(name)
        tags = {"phase": "deploy", "track": "vision-yolo", "hypothesis": summary["hypothesis"][:5000],
                "base_weights": "exp_07_998e4ea1 (no retraining)", "passes_floor": str(summary["passes_floor"]),
                "same_dets_at_0.4_as_ref": str(summary["val"]["same_dets_at_0.4"].get("identical")),
                "gt_rule": "GT metrics are report-only; never used for KEEP/REVERT"}
        run = c.create_run(exp_id, run_name=f"deploy_{summary['name']}", tags=tags)
        rid = run.info.run_id
        d = summary["deploy"]
        params = {"model": summary["model"], "input_size": "x".join(map(str, summary["val"]["input_size"])),
                  "input_dtype": summary["val"]["input_dtype"], "pre_nms_conf": d.get("pre_nms_conf"),
                  "gpu_pre": d.get("gpu_pre"), "cuda_opts": json.dumps(d.get("cuda_opts", {}), sort_keys=True),
                  "args": summary["args"], "ref_model": summary["ref_model"], "ref_args": summary["ref_args"],
                  "rounds": summary["rounds"], "score_thr": THR}
        for k, v in (d.get("cuda_opts") or {}).items():
            params[f"cuda_{k}"] = v
        ts = int(time.time() * 1000)
        c.log_batch(rid, params=[Param(k, str(v)[:250]) for k, v in params.items()],
                    metrics=[Metric(k, float(v), ts, 0) for k, v in flat(summary).items() if v is not None])
        c.log_artifact(rid, str(out / "summary.json"))
        c.set_terminated(rid, "FINISHED")
        return rid
    except Exception as e:                                       # noqa: BLE001
        return f"ERROR {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--args", default="")
    ap.add_argument("--ref-model", required=True)
    ap.add_argument("--ref-args", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--bench-gpu", type=int, default=0)
    ap.add_argument("--eval-gpu", type=int, default=1)
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()

    out = OUT_ROOT / a.name
    out.mkdir(parents=True, exist_ok=True)
    log = out / "run.log"
    model, ref_model = str(Path(a.model).resolve()), str(Path(a.ref_model).resolve())
    cargs, rargs = shlex.split(a.args), shlex.split(a.ref_args)
    ev = env_for(a.eval_gpu)

    def evaluate(m, extra, sset, d):
        sh([PY, str(SCRIPTS / "eval.py"), "--model", m, "--kind", "yolo", "--set", sset, "--name", d.name,
            "--out", str(d), "--gpu", "0", "--max-crops", "20", *extra], log, ev)

    t0 = time.time()
    evaluate(model, cargs, "val", out / "eval_val")
    evaluate(ref_model, rargs, "val", out / "ref_eval_val")
    evaluate(model, cargs, "gt", out / "eval_gt")
    val, ref_val, gt = eval_block(out / "eval_val"), eval_block(out / "ref_eval_val"), eval_block(out / "eval_gt")
    val["same_dets_at_0.4"] = compare_dets(out / "eval_val" / "predictions.json",
                                           out / "ref_eval_val" / "predictions.json")
    gt["note"] = "FROZEN GT set: report only, never used for KEEP/REVERT"

    be = env_for(a.bench_gpu)
    res = {"cand": [], "ref": []}
    for r in range(a.rounds):
        order = [("cand", model, cargs), ("ref", ref_model, rargs)]
        if r % 2:
            order.reverse()
        for tag, m, extra in order:
            f = out / f"bench_{tag}_{r}.json"
            sh([PY, str(SCRIPTS / "benchmark.py"), "--model", m, "--gpu", "0", "--out", str(f), *extra], log, be)
            res[tag].append(json.loads(f.read_text()))
    cand_b, ref_b = med_block(res["cand"]), med_block(res["ref"])
    ratios = {k + "_ratio": round(cand_b[k]["median"] / ref_b[k]["median"], 4)
              for k in ("e2e_ms", "run_ms", "vram_steady_mb", "vram_peak_mb", "load_s") if ref_b[k]["median"]}
    passes = val["precision"] >= 0.80 and val["recall"] >= 0.80
    summary = {"name": a.name, "hypothesis": a.hypothesis, "model": model, "args": a.args,
               "ref_model": ref_model, "ref_args": a.ref_args, "rounds": a.rounds,
               "deploy": res["cand"][0].get("deploy", {}), "ref_deploy": res["ref"][0].get("deploy", {}),
               "passes_floor": passes, "val": val, "ref_val": ref_val, "gt": gt,
               "bench": {"cand": cand_b, "ref": ref_b, "ratios": ratios,
                         "gpu": res["cand"][0]["gpu_name"], "other_processes": res["cand"][0]["other_processes"]},
               "elapsed_s": round(time.time() - t0, 1), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not a.no_mlflow:
        summary["mlflow_run_id"] = mlflow_log(summary, out)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    v, rv, s = val, ref_val, val["same_dets_at_0.4"]
    print(f"[{a.name}] val P {v['precision']:.3f} R {v['recall']:.3f} TP {v['tp']} FP {v['fp']} "
          f"(ref TP {rv['tp']} FP {rv['fp']}; same dets@0.4: {s.get('identical')}, "
          f"maxdiff {s.get('max_box_diff_px')} px) mAP50 {v['mAP50']:.3f} | gt R {gt['recall']:.3f} (report only)")
    for k in ("e2e_ms", "run_ms", "vram_steady_mb", "vram_peak_mb", "load_s"):
        print(f"  {k:15s} cand {cand_b[k]['median']:>9} {cand_b[k]['values']} (spread {cand_b[k]['spread_pct']}%) | "
              f"ref {ref_b[k]['median']:>9} {ref_b[k]['values']} (spread {ref_b[k]['spread_pct']}%) | "
              f"ratio {ratios.get(k + '_ratio')}")
    print(f"  mlflow: {summary.get('mlflow_run_id')}  -> {out / 'summary.json'}")


if __name__ == "__main__":
    main()
