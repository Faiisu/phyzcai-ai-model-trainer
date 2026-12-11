"""ONNX export and GPU/CPU latency benchmarking utilities for KWS models."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def export_model_onnx(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    onnx_path: Path,
    input_name: str = "input",
    output_name: str = "logits",
) -> float:
    """Export a PyTorch model to ONNX and return its file size in MB."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().to("cpu").float()
    x_cpu = dummy_input.detach().to("cpu").float()

    with torch.no_grad():
        try:
            torch.onnx.export(
                model_cpu,
                (x_cpu,),
                str(onnx_path),
                input_names=[input_name],
                output_names=[output_name],
                dynamic_axes={input_name: {0: "batch"}, output_name: {0: "batch"}},
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        except Exception:
            torch.onnx.export(
                model_cpu,
                (x_cpu,),
                str(onnx_path),
                input_names=[input_name],
                output_names=[output_name],
                opset_version=18,
            )

    # Sum main .onnx + any external data file if created
    size_bytes = onnx_path.stat().st_size
    ext_data = Path(str(onnx_path) + ".data")
    if ext_data.exists():
        size_bytes += ext_data.stat().st_size
    return round(size_bytes / (1024 * 1024), 3)


def benchmark_pytorch_gpu(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    n_warmup: int = 20,
    n_iters: int = 80,
    use_bf16: bool = False,
) -> float:
    """Measure single-window PyTorch GPU latency in ms (batch=1)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().to(device)
    x = dummy_input.to(device)

    with torch.no_grad():
        for _ in range(n_warmup):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    return round(float(elapsed_ms), 3)


def benchmark_onnx_runtime(
    onnx_path: Path,
    dummy_np: np.ndarray,
    input_name: str = "input",
    n_warmup: int = 15,
    n_iters: int = 60,
) -> Dict[str, Optional[float]]:
    """Measure ONNXRuntime single-window latency (ms) on both GPU and CPU."""
    out: Dict[str, Optional[float]] = {"ort_gpu_latency_ms": None, "ort_cpu_latency_ms": None}
    x = np.asarray(dummy_np, dtype=np.float32)

    # 1. ORT GPU
    if "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            sess_opt = ort.SessionOptions()
            sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opt,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            if "CUDAExecutionProvider" in sess.get_providers():
                for _ in range(n_warmup):
                    sess.run(None, {input_name: x})
                t0 = time.perf_counter()
                for _ in range(n_iters):
                    sess.run(None, {input_name: x})
                out["ort_gpu_latency_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_iters, 3)
            del sess
        except Exception:
            out["ort_gpu_latency_ms"] = None

    # 2. ORT CPU (4 threads, realistic edge/server CPU profile)
    try:
        sess_opt = ort.SessionOptions()
        sess_opt.intra_op_num_threads = 4
        sess_opt.inter_op_num_threads = 1
        sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opt,
            providers=["CPUExecutionProvider"],
        )
        cpu_iters = min(n_iters, 35)
        for _ in range(min(n_warmup, 8)):
            sess.run(None, {input_name: x})
        t0 = time.perf_counter()
        for _ in range(cpu_iters):
            sess.run(None, {input_name: x})
        out["ort_cpu_latency_ms"] = round((time.perf_counter() - t0) * 1000.0 / cpu_iters, 3)
        del sess
    except Exception:
        out["ort_cpu_latency_ms"] = None

    return out
