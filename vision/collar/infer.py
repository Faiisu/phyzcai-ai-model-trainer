"""Inference backends for collar detectors.

Every backend exposes ``predict(image_bgr) -> (boxes Nx4 float32 [x1,y1,x2,y2] in ORIGINAL
image px, scores N float32, labels N int64)`` plus a ``describe()`` dict for metrics.json.
New backends (e.g. an mmdet checkpoint backend) only need to implement the same two methods
and be wired into ``make_backend``.

Backends
- RTMDetOnnx: mmdeploy end2end ONNX (input ``input`` 1x3xSxS, outputs ``dets`` [1,N,5] in
  network-input px + ``labels`` [1,N]; NMS baked in). Preprocess ``letterbox`` = mmdet
  keep-ratio Resize + Pad bottom/right 114 (what pipeline.json says), or ``stretch`` = plain
  resize to SxS (what namcfg.json ``resize_method: FILL`` might mean). Normalize BGR
  mean/std from pipeline.json.
- YoloOnnx: Ultralytics export without NMS (input ``images`` 1x3xSxS, output ``output0``
  [1,4+nc,A] = cx,cy,w,h,cls scores in input px). Centered letterbox 114, BGR->RGB, /255;
  post = best class per anchor, conf>=0.001, class-aware NMS IoU 0.7, max 300 dets.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from . import paths

RTM_MEAN = np.array([103.53, 116.28, 123.675], np.float32)
RTM_STD = np.array([57.375, 57.12, 58.395], np.float32)


_CUDA_PRELOADED = False


def preload_cuda_libs() -> None:
    """Load the CUDA 12 / cuDNN 8.9 libs that onnxruntime-gpu 1.18.0 (CUDA-12 build) needs,
    from the venv only (never /usr/local/cuda), with RTLD_GLOBAL so ORT's CUDA EP resolves them
    by soname when it dlopens libonnxruntime_providers_cuda.so.

    - libcudnn.so.8 (8.9.2), libcublas.so.12, libcublasLt.so.12: bundled in torch/lib, loaded
      by ``import torch`` (libtorch_cuda.so NEEDs them); also preloaded explicitly below.
    - libcudart.so.12, libcurand.so.10, libcufft.so.11: pip wheels nvidia-cuda-runtime-cu12 /
      nvidia-curand-cu12 / nvidia-cufft-cu12 (site-packages/nvidia/*/lib), pinned in the lock.
    """
    global _CUDA_PRELOADED
    if _CUDA_PRELOADED:
        return
    import ctypes
    import importlib.util
    import torch  # noqa: F401  (loads torch/lib cuDNN 8 + cuBLAS 12)
    torch_lib = Path(torch.__file__).parent / "lib"
    nv = Path(importlib.util.find_spec("nvidia").submodule_search_locations[0])
    libs = [nv / "cuda_runtime/lib/libcudart.so.12", nv / "curand/lib/libcurand.so.10",
            nv / "cufft/lib/libcufft.so.11", torch_lib / "libcublasLt.so.12", torch_lib / "libcublas.so.12",
            *sorted(torch_lib.glob("libcudnn*.so.8"))]
    for lib in libs:
        if not lib.exists():
            raise RuntimeError(f"CUDA lib for onnxruntime missing: {lib} (rebuild with vision/setup_env.sh)")
        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
    _CUDA_PRELOADED = True


def _session(onnx_path: Path, device: int = 0):
    """ONNX Runtime session on CUDA GPU ``device``; ``device < 0`` = CPU only (eval.py --gpu -1).

    Raises if CUDA was requested but the session would run CPU-only (no silent fallback).
    """
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if device < 0:
        return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    preload_cuda_libs()
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(f"CUDA requested (device {device}) but onnxruntime {ort.__version__} has no "
                           f"CUDAExecutionProvider ({ort.get_available_providers()}); use --gpu -1 for CPU")
    providers = [("CUDAExecutionProvider", {"device_id": device}), "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA requested (device {device}) but session fell back to {sess.get_providers()} "
                           "(CUDA EP failed to load: check cuDNN/cuBLAS libs); use --gpu -1 for CPU")
    return sess


def _static_hw(shape) -> tuple[int, int]:
    h, w = shape[2], shape[3]
    if not isinstance(h, int) or not isinstance(w, int):
        raise ValueError(f"expected a static NCHW input shape, got {shape}")
    return h, w


def _empty():
    return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)


def _clip(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes


class RTMDetOnnx:
    kind = "rtmdet"

    def __init__(self, onnx_path: Path, preprocess: str = "letterbox", device: int = 0):
        if preprocess not in ("letterbox", "stretch"):
            raise ValueError(f"rtmdet preprocess must be letterbox|stretch, got {preprocess}")
        self.path, self.preprocess = Path(onnx_path), preprocess
        self.sess = _session(self.path, device)
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        self.in_h, self.in_w = _static_hw(inp.shape)
        self.providers = self.sess.get_providers()

    def describe(self) -> dict:
        pp = ("mmdet keep-ratio Resize (int(x*s+0.5), cv2 INTER_LINEAR) + Pad bottom/right 114"
              if self.preprocess == "letterbox" else "stretch resize to input size (cv2 INTER_LINEAR)")
        return {"kind": self.kind, "model": str(self.path), "input_size": [self.in_h, self.in_w],
                "preprocess": self.preprocess,
                "preprocess_detail": pp + "; BGR; normalize mean [103.53,116.28,123.675] std [57.375,57.12,58.395]",
                "postprocess": "NMS in graph (score 0.05, IoU 0.5, keep_top_k 100)",
                "providers": self.providers}

    def _prep(self, img: np.ndarray):
        h, w = img.shape[:2]
        if self.preprocess == "letterbox":
            s = min(self.in_w / w, self.in_h / h)
            nw, nh = int(w * s + 0.5), int(h * s + 0.5)
            r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((self.in_h, self.in_w, 3), 114, np.uint8)
            canvas[:nh, :nw] = r
            sx, sy = nw / w, nh / h
        else:
            canvas = cv2.resize(img, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
            sx, sy = self.in_w / w, self.in_h / h
        x = (canvas.astype(np.float32) - RTM_MEAN) / RTM_STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        return x, sx, sy

    def predict(self, img: np.ndarray):
        h, w = img.shape[:2]
        x, sx, sy = self._prep(img)
        dets, labels = self.sess.run(None, {self.in_name: x})
        if dets.ndim != 3 or dets.shape[-1] != 5:
            raise RuntimeError(f"unexpected dets shape {dets.shape} from {self.path}")
        dets, labels = dets[0], labels[0].astype(np.int64)
        keep = dets[:, 4] > 0
        dets, labels = dets[keep], labels[keep]
        if not len(dets):
            return _empty()
        boxes = dets[:, :4].astype(np.float32).copy()
        boxes[:, [0, 2]] /= sx
        boxes[:, [1, 3]] /= sy
        return _clip(boxes, w, h), dets[:, 4].astype(np.float32), labels


class YoloOnnx:
    kind = "yolo"

    def __init__(self, onnx_path: Path, conf: float = 0.001, iou: float = 0.7, max_det: int = 300,
                 device: int = 0):
        import torch  # noqa: F401  (torchvision NMS)
        self.path = Path(onnx_path)
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.sess = _session(self.path, device)
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        self.in_h, self.in_w = _static_hw(inp.shape)
        # FP16 export (Ultralytics half=True) takes a float16 input; FP32 export float32
        self.in_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        self.providers = self.sess.get_providers()

    def describe(self) -> dict:
        return {"kind": self.kind, "model": str(self.path), "input_size": [self.in_h, self.in_w],
                "input_dtype": np.dtype(self.in_dtype).name,
                "preprocess": "letterbox",
                "preprocess_detail": "Ultralytics centered letterbox (round, pad split, 114), BGR->RGB, /255",
                "postprocess": f"best class per anchor, conf>={self.conf}, class-aware NMS IoU {self.iou}, "
                               f"max_det {self.max_det}",
                "providers": self.providers}

    def _prep(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = min(self.in_h / h, self.in_w / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (self.in_w - nw) / 2, (self.in_h - nh) / 2
        if (w, h) != (nw, nh):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        if img.shape[:2] != (self.in_h, self.in_w):
            raise RuntimeError(f"letterbox produced {img.shape[:2]}, expected {(self.in_h, self.in_w)}")
        if self.in_dtype == np.float16:
            # numpy's float32->float16 cast is slow (~14 ms at 1280); torch converts uint8->half fast
            import torch
            t = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1)[None]
            return (t.half() / 255).contiguous().numpy(), r, left, top
        x = img[:, :, ::-1].astype(np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        return x, r, left, top

    def predict(self, img: np.ndarray):
        import torch
        import torchvision
        h, w = img.shape[:2]
        x, r, padx, pady = self._prep(img)
        out = self.sess.run(None, {self.in_name: x})[0].astype(np.float32, copy=False)
        if out.ndim != 3 or out.shape[1] < 5:
            raise RuntimeError(f"unexpected output shape {out.shape} from {self.path}")
        p = out[0].T                                   # [A, 4+nc]
        cls_scores = p[:, 4:]
        labels = cls_scores.argmax(1)
        scores = cls_scores[np.arange(len(p)), labels]
        keep = scores >= self.conf
        p, scores, labels = p[keep], scores[keep], labels[keep]
        if not len(p):
            return _empty()
        if len(p) > 30000:                             # ultralytics max_nms
            o = np.argsort(-scores)[:30000]
            p, scores, labels = p[o], scores[o], labels[o]
        cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1).astype(np.float32)
        k = torchvision.ops.batched_nms(torch.from_numpy(boxes), torch.from_numpy(scores.astype(np.float32)),
                                        torch.from_numpy(labels.astype(np.int64)), self.iou)
        k = k[: self.max_det].numpy()
        boxes, scores, labels = boxes[k], scores[k], labels[k]
        boxes[:, [0, 2]] -= padx
        boxes[:, [1, 3]] -= pady
        boxes /= r
        return _clip(boxes, w, h), scores.astype(np.float32), labels.astype(np.int64)


# ---------------------------------------------------------------- factory

def extract_nam(nam: Path, name: str) -> Path:
    """Unzip a .nam package to vision/cache/nam/<name>/ and return its ONNX model path."""
    dst = paths.CACHE / "nam" / name
    if not (dst / "namcfg.json").exists():
        dst.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(nam) as z:
            for m in z.namelist():                     # refuse path traversal
                if m.startswith("/") or ".." in Path(m).parts:
                    raise RuntimeError(f"unsafe member {m!r} in {nam}")
            z.extractall(dst)
    cfgs = list(dst.rglob("namcfg.json"))
    if not cfgs:
        raise RuntimeError(f"{nam}: no namcfg.json inside")
    cfg = json.loads(cfgs[0].read_text())
    onnx = cfgs[0].parent / cfg.get("model_file", "end2end.onnx")
    if not onnx.exists():
        raise RuntimeError(f"{nam}: model file {onnx.name} missing after extraction")
    return onnx


def detect_kind(onnx_path: Path) -> str:
    import onnx
    m = onnx.load(str(onnx_path), load_external_data=False)
    ins = [i.name for i in m.graph.input]
    outs = [o.name for o in m.graph.output]
    if "dets" in outs and "labels" in outs:
        return "rtmdet"
    if ins == ["images"] and outs == ["output0"]:
        return "yolo"
    raise ValueError(f"cannot auto-detect model kind from I/O names inputs={ins} outputs={outs}; pass --kind")


def make_backend(model: Path, kind: str = "auto", preprocess: str | None = None, name: str = "model",
                 device: int = 0):
    model = Path(model).expanduser().resolve()
    if not model.exists():
        raise FileNotFoundError(f"model not found: {model}")
    if model.suffix == ".nam":
        model = extract_nam(model, name)
    if kind == "auto":
        kind = detect_kind(model)
    if kind == "rtmdet":
        return RTMDetOnnx(model, preprocess or "letterbox", device=device)
    if kind == "yolo":
        if preprocess not in (None, "letterbox"):
            raise ValueError("yolo backend supports only letterbox preprocessing")
        return YoloOnnx(model, device=device)
    raise ValueError(f"unknown kind {kind}")
