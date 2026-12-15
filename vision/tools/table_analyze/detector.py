"""ONNX Runtime detectors for people (active zone) and tableware (tabletop crops).

Uses the commercial-safe Apache-2.0 COCO-pretrained RF-DETR Small ONNX model
already packaged at vision/model/subway-cctv-person-detector/onnx/rfdetr-small.onnx.
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from PIL import Image

from .geometry import point_in_polygon
from .schema import TableROI

RES = 512
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

COCO_PERSON_ID = 1
COCO_TABLEWARE_NAMES: dict[int, str] = {
    44: "bottle",
    46: "wine glass",
    47: "cup",
    48: "fork",
    49: "knife",
    50: "spoon",
    51: "bowl",
    52: "banana",
    53: "apple",
    54: "sandwich",
    55: "orange",
    56: "broccoli",
    57: "carrot",
    58: "hot dog",
    59: "pizza",
    60: "donut",
    61: "cake",
}


def preload_cuda_libs_if_available() -> None:
    """Preload venv CUDA/cuDNN shared libraries so ORT CUDAExecutionProvider initializes cleanly."""
    try:
        vision_tools = Path(__file__).resolve().parents[1]
        if str(vision_tools) not in sys.path:
            sys.path.insert(0, str(vision_tools))
        from collar.infer import preload_cuda_libs  # type: ignore[import-not-found]

        preload_cuda_libs()
        return
    except Exception:
        pass

    # Fallback: best-effort preload of torch/nvidia libs inside current venv
    site_pkgs = [Path(p) for p in sys.path if "site-packages" in p and Path(p).is_dir()]
    for sp in site_pkgs:
        for pat in (
            "torch/lib/libcudnn*.so.8",
            "torch/lib/libcublas*.so.12",
            "nvidia/cuda_runtime/lib/libcudart.so.12",
            "nvidia/curand/lib/libcurand.so.10",
            "nvidia/cufft/lib/libcufft.so.11",
        ):
            for lib in sorted(glob.glob(str(sp / pat))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    score: float
    bbox: tuple[float, float, float, float]  # normalized [x1, y1, x2, y2] in full-frame coords


class DirtyTableDetector(Protocol):
    """Pluggable interface for dirty/tableware detection on a table ROI crop."""

    def detect_tableware(self, frame: Image.Image, table: TableROI) -> list[Detection]: ...


class RFDETROnnxDetector:
    """Single-model RF-DETR Small ONNX wrapper for both person and tabletop tableware detection."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda",
        person_thr: float = 0.42,
        tableware_thr: float = 0.30,
        crop_pad_frac: float = 0.08,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        self.person_thr = float(person_thr)
        self.tableware_thr = float(tableware_thr)
        self.crop_pad_frac = float(crop_pad_frac)

        if device == "cuda":
            preload_cuda_libs_if_available()

        import onnxruntime as ort

        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(self.model_path), sess_options=sess_opts, providers=providers)
        self.active_providers = self.sess.get_providers()
        self.input_name = self.sess.get_inputs()[0].name
        self.inference_times_ms: list[float] = []

    def _run_raw(self, img: Image.Image, thr: float, keep_classes: set[int]) -> list[tuple[int, float, tuple[float, float, float, float]]]:
        """Run RF-DETR on PIL image and return (class_id, score, norm_bbox_in_img)."""
        t0 = time.perf_counter()
        x = np.asarray(img.convert("RGB").resize((RES, RES), Image.BILINEAR), dtype=np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        boxes, logits = self.sess.run(None, {self.input_name: x})
        self.inference_times_ms.append((time.perf_counter() - t0) * 1000.0)

        p = 1.0 / (1.0 + np.exp(-logits[0]))
        flat = p.reshape(-1)
        idx = np.argsort(-flat)[:300]
        q = idx // p.shape[1]
        c = idx % p.shape[1]
        scores = flat[idx]

        out: list[tuple[int, float, tuple[float, float, float, float]]] = []
        for qi, ci, s in zip(q, c, scores):
            if float(s) < thr:
                break
            ci_int = int(ci)
            if ci_int not in keep_classes:
                continue
            cx, cy, w, h = boxes[0, qi]
            x1 = float(max(0.0, min(1.0, cx - w / 2.0)))
            y1 = float(max(0.0, min(1.0, cy - h / 2.0)))
            x2 = float(max(0.0, min(1.0, cx + w / 2.0)))
            y2 = float(max(0.0, min(1.0, cy + h / 2.0)))
            out.append((ci_int, float(s), (x1, y1, x2, y2)))
        return out

    def detect_persons(
        self,
        frame: Image.Image,
        active_zone: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    ) -> list[Detection]:
        """Detect persons inside active_zone and project boxes back to full-frame normalized coords."""
        W, H = frame.size
        zx1, zy1, zx2, zy2 = active_zone
        px1, py1, px2, py2 = int(round(zx1 * W)), int(round(zy1 * H)), int(round(zx2 * W)), int(round(zy2 * H))
        crop = frame.crop((px1, py1, px2, py2))
        zw, zh = zx2 - zx1, zy2 - zy1

        raw = self._run_raw(crop, thr=self.person_thr, keep_classes={COCO_PERSON_ID})
        dets: list[Detection] = []
        for ci, s, (bx1, by1, bx2, by2) in raw:
            fx1 = zx1 + bx1 * zw
            fy1 = zy1 + by1 * zh
            fx2 = zx1 + bx2 * zw
            fy2 = zy1 + by2 * zh
            dets.append(Detection(class_id=ci, class_name="person", score=s, bbox=(fx1, fy1, fx2, fy2)))
        return dets

    def detect_tableware(self, frame: Image.Image, table: TableROI) -> list[Detection]:
        """Crop table's tabletop bbox (+padding), detect COCO tableware, filter to tabletop polygon."""
        W, H = frame.size
        tx1, ty1, tx2, ty2 = table.tabletop_bbox()
        tw, th = tx2 - tx1, ty2 - ty1
        cx1 = max(0.0, tx1 - tw * self.crop_pad_frac)
        cy1 = max(0.0, ty1 - th * self.crop_pad_frac)
        cx2 = min(1.0, tx2 + tw * self.crop_pad_frac)
        cy2 = min(1.0, ty2 + th * self.crop_pad_frac)
        crop = frame.crop((int(round(cx1 * W)), int(round(cy1 * H)), int(round(cx2 * W)), int(round(cy2 * H))))
        cw, ch = cx2 - cx1, cy2 - cy1

        raw = self._run_raw(crop, thr=self.tableware_thr, keep_classes=set(COCO_TABLEWARE_NAMES.keys()))
        dets: list[Detection] = []
        for ci, s, (bx1, by1, bx2, by2) in raw:
            fx1 = cx1 + bx1 * cw
            fy1 = cy1 + by1 * ch
            fx2 = cx1 + bx2 * cw
            fy2 = cy1 + by2 * ch
            mx, my = 0.5 * (fx1 + fx2), 0.5 * (fy1 + fy2)
            if point_in_polygon(mx, my, table.tabletop_polygon):
                dets.append(
                    Detection(
                        class_id=ci,
                        class_name=COCO_TABLEWARE_NAMES.get(ci, str(ci)),
                        score=s,
                        bbox=(fx1, fy1, fx2, fy2),
                    )
                )
        return dets

    def latency_summary(self) -> dict[str, float]:
        if not self.inference_times_ms:
            return {"count": 0, "median_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0}
        arr = np.asarray(self.inference_times_ms, dtype=np.float64)
        return {
            "count": int(arr.size),
            "median_ms": round(float(np.median(arr)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }
