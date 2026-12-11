"""Inference-cost benchmark for a YOLO collar ONNX model on one GPU (ORT CUDA, batch 1).

  .venv-vision/bin/python vision/tools/scripts/benchmark.py --model <onnx> [--gpu 0] [--out bench.json]

Run it as its own process (run_experiment.py does) so the VRAM reading is this model only.
Uses real GT images (decoded up front, decode not timed), at the model's static input size:
  warmup --warmup iterations, then --iters iterations of
  (a) e2e:  collar.infer YoloOnnx.predict (letterbox preprocess + session.run + NMS postprocess)
  (b) run:  session.run only, on pre-built input tensors (includes host<->device copies)
Reports median / p90 / mean ms for both, GPU memory of THIS process (NVML per-process used
memory, sampled every --sample-ms in a thread) as two numbers:
  vram_steady_mb  peak during the timed iterations (after warmup)  <- the loop's VRAM metric
  vram_peak_mb    peak over the whole process incl. session load + warmup. With ORT 1.18 CUDA EP
                  defaults (cudnn_conv_algo_search EXHAUSTIVE, cudnn_conv_use_max_workspace) the
                  first runs try cuDNN algorithms with huge workspaces, so this transient can be
                  many GB and says little about the model; it is reported, not used for decisions.
plus the device-level used-memory delta,
ONNX file size, GPU name, and the other processes that were on the GPU (they share the SMs,
so a busy neighbour inflates latency: check `other_processes` / `gpu_util_before_pct`).

Latency depends on the GPU's boost clock, which drifts with temperature (measured: the same model
ran 13.7 ms session.run at ~50 C and 18.8 ms at ~70 C, SM clock 2.2-2.3 GHz of 3.1 GHz max, no throttle
flag). Absolute numbers from different times are NOT comparable: compare models benchmarked back to
back (run_experiment.py does candidate -> best -> candidate). sm_clock_median_mhz is recorded.

--gpu is the PHYSICAL index (nvidia-smi / PCI order); CUDA_VISIBLE_DEVICES is set to it
before onnxruntime/torch load, so ORT always sees it as device 0.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path


def _args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="YOLO ONNX (Ultralytics export, static 1x3xSxS)")
    ap.add_argument("--gpu", type=int, default=0, help="physical GPU index (nvidia-smi order)")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--sample-ms", type=float, default=10.0, help="NVML sampling period")
    ap.add_argument("--out", help="write the JSON result here too")
    # deployment options (same flags as eval.py; defaults = training-loop setup)
    ap.add_argument("--conf", type=float, default=0.001, help="YOLO pre-NMS confidence")
    ap.add_argument("--cuda-opt", action="append", default=[], metavar="KEY=VALUE",
                    help="extra ORT CUDA EP provider option (repeatable)")
    ap.add_argument("--gpu-pre", default="off", choices=["off", "resize_cpu", "full", "ort"])
    return ap.parse_args()


A = _args()
# must happen before torch / onnxruntime are imported (collar.paths' .env loader uses setdefault)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(A.gpu)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # vision/
from collar import paths, data                                 # noqa: E402  (paths loads vision/.env)
from collar import infer                                       # noqa: E402

import cv2                                                     # noqa: E402
import numpy as np                                             # noqa: E402
import pynvml                                                  # noqa: E402


def die(msg: str):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(2)


class ProcMemSampler:
    """Peak NVML used memory of this pid on one GPU + device-level used memory."""

    def __init__(self, handle, pid: int, period_s: float):
        self.h, self.pid, self.period = handle, pid, period_s
        self.peak_proc = 0
        self.peak_dev = 0
        self.n = 0
        self.sm_mhz = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def reset(self):
        self.peak_proc = self.peak_dev = 0
        self.sm_mhz = []

    def sample(self):
        used = 0
        for fn in (pynvml.nvmlDeviceGetComputeRunningProcesses, pynvml.nvmlDeviceGetGraphicsRunningProcesses):
            try:
                for p in fn(self.h):
                    if p.pid == self.pid and p.usedGpuMemory is not None:
                        used = max(used, int(p.usedGpuMemory))
            except pynvml.NVMLError:
                pass
        self.peak_proc = max(self.peak_proc, used)
        self.peak_dev = max(self.peak_dev, int(pynvml.nvmlDeviceGetMemoryInfo(self.h).used))
        try:
            self.sm_mhz.append(pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_SM))
        except pynvml.NVMLError:
            pass
        self.n += 1
        return used

    def _run(self):
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.period)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=5)
        self.sample()


def _proc_name(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[0].decode(errors="replace")[-80:]
    except OSError:
        return "?"


def _stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"median_ms": round(float(np.median(a)), 3), "p90_ms": round(float(np.percentile(a, 90)), 3),
            "mean_ms": round(float(a.mean()), 3), "min_ms": round(float(a.min()), 3), "n": len(a)}


def main():
    model = Path(A.model).expanduser().resolve()
    if not model.exists():
        die(f"model not found: {model}")
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(A.gpu)
    name = pynvml.nvmlDeviceGetName(h)
    name = name.decode() if isinstance(name, bytes) else name
    me = os.getpid()
    others = []
    for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
        if p.pid != me:
            others.append({"pid": p.pid, "used_mb": round((p.usedGpuMemory or 0) / 2**20, 1),
                           "cmd": _proc_name(p.pid)})
    util_before = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
    temp_before = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
    sm_max = pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM)
    load_before = round(os.getloadavg()[0], 2)   # e2e includes CPU pre/post: a loaded CPU inflates it
    dev_used_before = int(pynvml.nvmlDeviceGetMemoryInfo(h).used)

    # real GT images, decoded once (decode is not part of the timed work)
    samples = data.load(paths.GT)
    n_img = min(len(samples), A.iters)
    imgs = []
    for s in samples[:n_img]:
        im = cv2.imread(str(s.image), cv2.IMREAD_COLOR)
        if im is None:
            die(f"unreadable image {s.image}")
        imgs.append(im)

    sampler = ProcMemSampler(h, me, A.sample_ms / 1000)
    with sampler:
        t_load = time.perf_counter()
        backend = infer.make_backend(model, "yolo", None, "bench", device=0, **infer.deploy_kwargs(A))
        load_ms = (time.perf_counter() - t_load) * 1000
        desc = backend.describe()
        if desc["providers"][0] != "CUDAExecutionProvider":
            die(f"not on CUDA: {desc['providers']}")
        sess, in_name = backend.sess, backend.in_name

        gpu_pre = desc.get("gpu_pre", "off") != "off"
        for i in range(A.warmup):
            backend.predict(imgs[i % n_img])
        if gpu_pre:      # input already sits in the bound device buffer: time run_with_iobinding + D2H
            xs = [None]
            run_once = lambda _x: backend.run_only()           # noqa: E731
        else:
            xs = [backend._prep(im)[0] for im in imgs[: min(n_img, 50)]]
            run_once = lambda x: sess.run(None, {in_name: x})  # noqa: E731
        for i in range(A.warmup):
            run_once(xs[i % len(xs)])
        time.sleep(3 * A.sample_ms / 1000)
        warm_peak_proc, warm_peak_dev = sampler.peak_proc, sampler.peak_dev
        sampler.reset()
        e2e = []
        for i in range(A.iters):
            im = imgs[i % n_img]
            t0 = time.perf_counter()
            backend.predict(im)
            e2e.append((time.perf_counter() - t0) * 1000)

        run = []
        for i in range(A.iters):
            x = xs[i % len(xs)]
            t0 = time.perf_counter()
            run_once(x)
            run.append((time.perf_counter() - t0) * 1000)
        peak_proc_steady = sampler.sample()
        sm_timed = list(sampler.sm_mhz)

    util_after = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
    res = {
        "model": str(model),
        "onnx_size_mb": round(model.stat().st_size / 2**20, 2),
        "input_size": desc["input_size"],
        "input_dtype": desc.get("input_dtype", "float32"),
        "providers": desc["providers"],
        "gpu_index": A.gpu,
        "gpu_name": name,
        "batch": 1,
        "warmup": A.warmup,
        "iters": A.iters,
        "n_distinct_images": n_img,
        "images": "frozen GT set (decode excluded)",
        "session_load_ms": round(load_ms, 1),
        "deploy": {"pre_nms_conf": desc.get("pre_nms_conf"), "cuda_opts": desc.get("cuda_opts", {}),
                   "gpu_pre": desc.get("gpu_pre", "off")},
        "e2e": _stats(e2e) | {"what": "YoloOnnx.predict: letterbox+to-tensor, session.run, NMS + rescale"},
        "session_run": _stats(run) | {"what": "session.run only on prebuilt input (incl. H2D/D2H copies)"
                                      if not gpu_pre else
                                      "run_with_iobinding on the bound device input + D2H of the output"},
        "vram_steady_mb": round(sampler.peak_proc / 2**20, 1),
        "vram_peak_mb": round(max(warm_peak_proc, sampler.peak_proc) / 2**20, 1),
        "vram_end_mb": round(peak_proc_steady / 2**20, 1),
        "device_used_before_mb": round(dev_used_before / 2**20, 1),
        "device_delta_steady_mb": round((sampler.peak_dev - dev_used_before) / 2**20, 1),
        "device_delta_peak_mb": round((max(warm_peak_dev, sampler.peak_dev) - dev_used_before) / 2**20, 1),
        "nvml_samples": sampler.n,
        "other_processes": others,
        "gpu_shared": bool(others),
        "gpu_util_before_pct": util_before,
        "cpu_loadavg_1m_before": load_before,
        "gpu_temp_before_c": temp_before,
        "gpu_temp_after_c": pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
        "sm_clock_median_mhz": int(np.median(sm_timed)) if sm_timed else None,
        "sm_clock_max_mhz": sm_max,
        "cpu_loadavg_1m_after": round(os.getloadavg()[0], 2),
        "gpu_util_after_pct": util_after,
        "note": "vram_* = NVML per-process used memory (CUDA context + ORT arena + cuDNN workspace), ORT CUDA "
                "EP defaults. vram_steady_mb = peak during timed iterations (decision metric); vram_peak_mb "
                "includes session load + warmup (cuDNN exhaustive algo search transient).",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    pynvml.nvmlShutdown()
    if res["vram_steady_mb"] == 0:
        print("WARNING: NVML reported no per-process memory for this pid; use device_delta_steady_mb", file=sys.stderr)
    txt = json.dumps(res, indent=2)
    if A.out:
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        Path(A.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
