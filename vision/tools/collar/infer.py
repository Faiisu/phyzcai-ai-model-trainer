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

Deployment options (YoloOnnx; all default OFF so earlier results reproduce exactly):
- ``cuda_opts``: extra ORT CUDA EP provider options (strings), e.g.
  ``{"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"}``.
  Default = ORT 1.18 defaults (EXHAUSTIVE algo search, kNextPowerOfTwo arena, max cuDNN workspace).
- ``conf``: pre-NMS confidence. 0.001 (mAP mode) by default; a deploy mode may use any value
  <= the deploy score threshold (0.4): greedy NMS never lets a lower-score box suppress a
  higher-score one, so the boxes >= 0.4 are identical by construction (mAP drops, irrelevant).
- ``gpu_pre``: ``off`` (CPU letterbox + to-tensor, numpy feed), ``resize_cpu`` (cv2 resize on
  CPU in uint8, upload the small uint8 image, pad / BGR->RGB / scale / cast on GPU with torch,
  feed ORT through IOBinding on preallocated device buffers: bit-identical preprocessing to
  ``off``), or ``full`` (upload the full uint8 frame, resize on GPU with torch bilinear,
  align_corners=False, rounded to uint8 like cv2; not bit-identical to cv2 INTER_LINEAR).
  ``ort``: no torch on the GPU: CPU letterbox, the input is copied into a fixed ORT OrtValue on
  the device (``update_inplace``) and the output is read from a fixed device OrtValue (IOBinding).
  Meant for models with the preprocessing fused into the graph (``export_deploy.py --fuse-pre``:
  input ``images_u8`` uint8 [1,H,W,3] BGR letterboxed, graph does BGR->RGB, NCHW, cast, /255), so
  only the uint8 image crosses PCIe; works with plain float models too.
  With IOBinding (any gpu_pre != off), ``cuda_opts={"enable_cuda_graph": "1"}`` can also be used.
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
            raise RuntimeError(f"CUDA lib for onnxruntime missing: {lib} (rebuild with vision/tools/setup_env.sh)")
        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
    _CUDA_PRELOADED = True


def parse_kv(items) -> dict:
    """["k=v", ...] -> {"k": "v"} (ORT provider options are strings)."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"expected KEY=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def add_deploy_args(ap) -> None:
    """argparse flags shared by eval.py / benchmark.py for the YOLO deployment options."""
    ap.add_argument("--conf", type=float, default=0.001,
                    help="YOLO pre-NMS confidence (0.001 = mAP mode, default; deploy mode e.g. 0.25 <= 0.4)")
    ap.add_argument("--cuda-opt", action="append", default=[], metavar="KEY=VALUE",
                    help="extra ORT CUDA EP provider option (repeatable), e.g. cudnn_conv_algo_search=HEURISTIC")
    ap.add_argument("--gpu-pre", default="off", choices=["off", "resize_cpu", "full", "ort"],
                    help="YOLO preprocessing on GPU + IOBinding (default off = CPU numpy path)")


def deploy_kwargs(a) -> dict:
    return {"conf": a.conf, "cuda_opts": parse_kv(a.cuda_opt), "gpu_pre": a.gpu_pre}


def _session(onnx_path: Path, device: int = 0, cuda_opts: dict | None = None):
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
    providers = [("CUDAExecutionProvider", {"device_id": device, **(cuda_opts or {})}), "CPUExecutionProvider"]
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

    def __init__(self, onnx_path: Path, preprocess: str = "letterbox", device: int = 0,
                 cuda_opts: dict | None = None):
        if preprocess not in ("letterbox", "stretch"):
            raise ValueError(f"rtmdet preprocess must be letterbox|stretch, got {preprocess}")
        self.path, self.preprocess = Path(onnx_path), preprocess
        self.sess = _session(self.path, device, cuda_opts)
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
                 device: int = 0, cuda_opts: dict | None = None, gpu_pre: str = "off"):
        import torch  # noqa: F401  (torchvision NMS)
        if gpu_pre not in ("off", "resize_cpu", "full", "ort"):
            raise ValueError(f"gpu_pre must be off|resize_cpu|full|ort, got {gpu_pre}")
        if gpu_pre != "off" and device < 0:
            raise ValueError("gpu_pre needs a CUDA device")
        self.path = Path(onnx_path)
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.cuda_opts, self.gpu_pre, self.device = dict(cuda_opts or {}), gpu_pre, device
        self.sess = _session(self.path, device, self.cuda_opts)
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        # preprocessing fused into the graph (export_deploy.py --fuse-pre): uint8 NHWC BGR letterboxed input
        self.fused_pre = inp.type == "tensor(uint8)"
        if self.fused_pre:
            if len(inp.shape) != 4 or inp.shape[3] != 3 or not all(isinstance(d, int) for d in inp.shape):
                raise ValueError(f"fused-pre model needs a static [1,H,W,3] uint8 input, got {inp.shape}")
            self.in_h, self.in_w = inp.shape[1], inp.shape[2]
            self.in_dtype = np.uint8
            if gpu_pre in ("resize_cpu", "full"):
                raise ValueError("fused-pre models take uint8 input: use gpu_pre off or ort")
        else:
            self.in_h, self.in_w = _static_hw(inp.shape)
            # FP16 export (Ultralytics half=True) takes a float16 input; FP32 export float32
            self.in_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        self.providers = self.sess.get_providers()
        if gpu_pre in ("resize_cpu", "full"):
            self._init_gpu()
        elif gpu_pre == "ort":
            self._init_ort_binding()

    def describe(self) -> dict:
        pre = {"off": "CPU: cv2 resize + copyMakeBorder, numpy to-tensor, numpy feed",
               "ort": "CPU letterbox (+ to-tensor unless fused in graph); copy into fixed device OrtValue; "
                      "IOBinding (no torch on GPU)",
               "resize_cpu": "cv2 resize on CPU (uint8); upload uint8; pad/RGB/scale/cast on GPU (torch); IOBinding",
               "full": "upload full uint8 frame; resize (torch bilinear, rounded) + pad/RGB/scale/cast on GPU; "
                       "IOBinding"}[self.gpu_pre]
        return {"kind": self.kind, "model": str(self.path), "input_size": [self.in_h, self.in_w],
                "input_dtype": np.dtype(self.in_dtype).name,
                "preprocess": "letterbox",
                "preprocess_detail": "Ultralytics centered letterbox (round, pad split, 114), BGR->RGB, /255",
                "postprocess": f"best class per anchor, conf>={self.conf}, class-aware NMS IoU {self.iou}, "
                               f"max_det {self.max_det}",
                "fused_pre": self.fused_pre,
                "pre_nms_conf": self.conf, "cuda_opts": self.cuda_opts, "gpu_pre": self.gpu_pre,
                "gpu_pre_detail": pre,
                "providers": self.providers}

    def _geom(self, h: int, w: int):
        """Ultralytics letterbox geometry: ratio, resized (nw, nh), pads (left, top, right, bottom)."""
        r = min(self.in_h / h, self.in_w / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (self.in_w - nw) / 2, (self.in_h - nh) / 2
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        if (nh + top + bottom, nw + left + right) != (self.in_h, self.in_w):
            raise RuntimeError(f"letterbox produced {(nh + top + bottom, nw + left + right)}, "
                               f"expected {(self.in_h, self.in_w)}")
        return r, nw, nh, left, top, right, bottom

    def _prep(self, img: np.ndarray):
        h, w = img.shape[:2]
        r, nw, nh, left, top, right, bottom = self._geom(h, w)
        if (w, h) != (nw, nh):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        if self.fused_pre:                             # graph does BGR->RGB, NCHW, cast, /255
            return np.ascontiguousarray(img[None]), r, left, top
        if self.in_dtype == np.float16:
            # numpy's float32->float16 cast is slow (~14 ms at 1280); torch converts uint8->half fast
            import torch
            t = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1)[None]
            return (t.half() / 255).contiguous().numpy(), r, left, top
        x = img[:, :, ::-1].astype(np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        return x, r, left, top

    # ------------------------------------------------------------ GPU preprocessing + IOBinding
    def _init_gpu(self):
        import torch
        self.torch = torch
        self.tdev = torch.device("cuda", self.device)
        tdt = torch.float16 if self.in_dtype == np.float16 else torch.float32
        # fixed device buffers bound once (stable addresses: required for enable_cuda_graph)
        self.x_gpu = torch.full((1, 3, self.in_h, self.in_w), 114.0 / 255.0, dtype=tdt, device=self.tdev)
        out = self.sess.get_outputs()[0]
        oshape = [int(d) for d in out.shape]
        odt = torch.float16 if out.type == "tensor(float16)" else torch.float32
        self.y_gpu = torch.empty(oshape, dtype=odt, device=self.tdev)
        self.y_host = torch.empty(oshape, dtype=odt).pin_memory()
        self.out_name = out.name
        b = self.sess.io_binding()
        b.bind_input(self.in_name, "cuda", self.device, self.in_dtype, list(self.x_gpu.shape), self.x_gpu.data_ptr())
        b.bind_output(self.out_name, "cuda", self.device, np.float16 if odt == torch.float16 else np.float32,
                      oshape, self.y_gpu.data_ptr())
        self.binding = b
        self._last_geom = None

    def _init_ort_binding(self):
        import onnxruntime as ort
        out = self.sess.get_outputs()[0]
        self.out_name = out.name
        oshape = [int(d) for d in out.shape]
        odt = np.float16 if out.type == "tensor(float16)" else np.float32
        ishape = [1, self.in_h, self.in_w, 3] if self.fused_pre else [1, 3, self.in_h, self.in_w]
        self.x_ort = ort.OrtValue.ortvalue_from_shape_and_type(ishape, self.in_dtype, "cuda", self.device)
        self.y_ort = ort.OrtValue.ortvalue_from_shape_and_type(oshape, odt, "cuda", self.device)
        b = self.sess.io_binding()
        b.bind_ortvalue_input(self.in_name, self.x_ort)
        b.bind_ortvalue_output(self.out_name, self.y_ort)
        self.binding = b

    def _run_ort(self) -> np.ndarray:
        self.sess.run_with_iobinding(self.binding)
        return self.y_ort.numpy()

    def _prep_gpu(self, img: np.ndarray):
        """Fill self.x_gpu in place; returns (r, left, top)."""
        torch = self.torch
        h, w = img.shape[:2]
        r, nw, nh, left, top, right, bottom = self._geom(h, w)
        if self._last_geom != (h, w):                  # (re)paint the pad border once per frame size
            self.x_gpu.fill_(114.0 / 255.0)
            self._last_geom = (h, w)
        if self.gpu_pre == "resize_cpu":
            if (w, h) != (nw, nh):
                img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(img).to(self.tdev, non_blocking=False)          # uint8 HWC BGR
            t = t.flip(2).permute(2, 0, 1)                                       # RGB CHW uint8
        else:                                                                    # full
            t = torch.from_numpy(img).to(self.tdev, non_blocking=False)
            t = t.permute(2, 0, 1)[None].float()
            if (w, h) != (nw, nh):
                t = torch.nn.functional.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False)
                t = t.round_().clamp_(0, 255)
            t = t[0].flip(0)
        dst = self.x_gpu[0, :, top:top + nh, left:left + nw]
        if self.in_dtype == np.float16:
            # same rounding as the CPU FP16 path: uint8 -> half, then / 255 in half
            dst.copy_(t.half() / 255)
        else:
            dst.copy_(t.float() / 255.0)
        return r, left, top

    def _run_gpu(self) -> np.ndarray:
        self.torch.cuda.current_stream(self.tdev).synchronize()     # x_gpu written on torch's stream
        self.sess.run_with_iobinding(self.binding)                   # ORT syncs its stream at the end of Run
        self.y_host.copy_(self.y_gpu)
        return self.y_host.numpy()

    def run_only(self):
        """session run on the already-prepared input (benchmark 'session_run' for the GPU path)."""
        return self._run_ort() if self.gpu_pre == "ort" else self._run_gpu()

    def _post(self, out: np.ndarray, r: float, padx: int, pady: int, w: int, h: int):
        import torch
        import torchvision
        out = out.astype(np.float32, copy=False)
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

    def predict(self, img: np.ndarray):
        h, w = img.shape[:2]
        if self.gpu_pre == "ort":
            x, r, padx, pady = self._prep(img)
            self.x_ort.update_inplace(x)               # synchronous H2D into the bound buffer
            out = self._run_ort()
        elif self.gpu_pre != "off":
            r, padx, pady = self._prep_gpu(img)
            out = self._run_gpu()
        else:
            x, r, padx, pady = self._prep(img)
            out = self.sess.run(None, {self.in_name: x})[0]
        return self._post(out, r, padx, pady, w, h)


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


def load_deploy(deploy_dir: Path, device: int = 0) -> "YoloOnnx":
    """Backend configured from <deploy_dir>/deploy.json (e.g. vision/runs/best_deploy)."""
    d = Path(deploy_dir)
    cfg = json.loads((d / "deploy.json").read_text())
    return YoloOnnx(d / cfg["model_file"], conf=cfg["postprocess"]["pre_nms_conf"],
                    iou=cfg["postprocess"]["nms_iou"], max_det=cfg["postprocess"]["max_det"], device=device,
                    cuda_opts=cfg["ort"]["cuda_provider_options"], gpu_pre=cfg["runtime"]["gpu_pre"])


def make_backend(model: Path, kind: str = "auto", preprocess: str | None = None, name: str = "model",
                 device: int = 0, conf: float = 0.001, cuda_opts: dict | None = None, gpu_pre: str = "off"):
    """``conf`` / ``cuda_opts`` / ``gpu_pre``: YOLO deployment options (see module docstring);
    defaults reproduce the training-loop numbers. ``cuda_opts`` also applies to rtmdet."""
    model = Path(model).expanduser().resolve()
    if not model.exists():
        raise FileNotFoundError(f"model not found: {model}")
    if model.suffix == ".nam":
        model = extract_nam(model, name)
    if kind == "auto":
        kind = detect_kind(model)
    if kind == "rtmdet":
        if conf != 0.001 or gpu_pre != "off":
            raise ValueError("conf / gpu_pre are YOLO-only options")
        return RTMDetOnnx(model, preprocess or "letterbox", device=device, cuda_opts=cuda_opts)
    if kind == "yolo":
        if preprocess not in (None, "letterbox"):
            raise ValueError("yolo backend supports only letterbox preprocessing")
        return YoloOnnx(model, conf=conf, device=device, cuda_opts=cuda_opts, gpu_pre=gpu_pre)
    raise ValueError(f"unknown kind {kind}")
