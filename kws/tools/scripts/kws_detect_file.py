#!/usr/bin/env python3
"""Run KWS v4 on audio file(s): load -> 2 s windows (stride 0.25 s) -> ONNX -> detection events for review.

Writes a review session folder that kws/tools/scripts/kws_review_server.py serves:
    <root>/<session>/events.json     one row per event (detected, or near-miss below the threshold)
    <root>/<session>/clips/*.wav     audio of each event (16 kHz mono, with padding) for listening
    <root>/<session>/labels.json     written by the review UI (human TP / FP / TN / FN)

Usage:
    .venv-kws/bin/python -I kws/tools/scripts/kws_detect_file.py --session demo path/to/a.wav path/to/b.wav

Do not use this to tune thresholds on kws/dataset/ground_truth (frozen GT policy).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

REPO = Path(__file__).resolve().parents[3]
MODEL = REPO / "kws/model/subway-greeting-kws/v4/soup3/model_fp16.onnx"
ROOT = REPO / "kws/dataset/review_sessions"
SR, WIN = 16000, 32000
HEADS = ["subway", "sawasdee", "subway_sawasdee"]
THR = {"subway_sawasdee": 0.93, "sawasdee": 0.85, "subway": 0.48}  # from v4 deploy.json (val split)


def load_16k(path: Path) -> np.ndarray:
    w, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != SR:
        g = math.gcd(sr, SR)
        w = resample_poly(w, SR // g, sr // g).astype(np.float32)
    return np.nan_to_num(w).astype(np.float32)


def windows(w: np.ndarray, stride: float):
    """Return (N, 32000) windows and their start times. Short audio is centred in one zero-padded window."""
    if len(w) <= WIN:
        x = np.zeros(WIN, np.float32)
        o = (WIN - len(w)) // 2
        x[o:o + len(w)] = w
        return x[None], np.array([-o / SR])
    hop = int(stride * SR)
    starts = list(range(0, len(w) - WIN + 1, hop))
    if starts[-1] != len(w) - WIN:
        starts.append(len(w) - WIN)  # cover the tail
    return np.stack([w[s:s + WIN] for s in starts]), np.array(starts) / SR


def merge(mask: np.ndarray, starts: np.ndarray, probs: np.ndarray):
    """Merge runs of consecutive flagged windows into (t0, t1, max_prob, n_windows)."""
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            out.append((float(starts[i]), float(starts[j]) + 2.0, float(probs[i:j + 1].max()), j - i + 1))
            i = j + 1
        else:
            i += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--session", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--stride", type=float, default=0.25)
    ap.add_argument("--heads", default="subway_sawasdee,sawasdee", help="comma list of heads to report")
    ap.add_argument("--near-miss-floor", type=float, default=0.30,
                    help="also list events whose max score is in [floor, threshold) as 'not detected' for review")
    ap.add_argument("--pad", type=float, default=0.5, help="seconds of audio kept around each event clip")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", a.session):
        raise SystemExit("session name: letters, digits, . _ - only")

    out = a.root / a.session
    (out / "clips").mkdir(parents=True, exist_ok=True)
    prov = ["CPUExecutionProvider"] if a.cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    try:
        if not a.cpu and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # pick up CUDA / cuDNN from the pip nvidia-* wheels
        sess = ort.InferenceSession(str(a.model), providers=prov)
    except Exception as e:  # noqa: BLE001 - GPU runtime missing: CPU is fine (~23 ms per window)
        print(f"GPU session failed ({type(e).__name__}); using CPU")
        sess = ort.InferenceSession(str(a.model), providers=["CPUExecutionProvider"])
    print("providers:", sess.get_providers())
    heads = [h for h in a.heads.split(",") if h in HEADS]
    events, files_meta = [], []

    for fi, path in enumerate(a.files):
        w = load_16k(path)
        X, starts = windows(w, a.stride)
        t0 = time.time()
        logits = np.concatenate([sess.run(None, {"audio": X[i:i + 32]})[0] for i in range(0, len(X), 32)])
        P = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
        files_meta.append({"file": str(path), "duration_sec": round(len(w) / SR, 2), "n_windows": len(X),
                           "infer_sec": round(time.time() - t0, 2)})
        found = []
        for h in heads:
            p = P[:, HEADS.index(h)]
            det = merge(p >= THR[h], starts, p)
            # near-miss = run of windows in [floor, threshold); skip ones that are mostly the edge of a detection
            lo = (p >= a.near_miss_floor) & (p < THR[h])
            near = [e for e in merge(lo, starts, p)
                    if not any(min(e[1], d[1]) - max(e[0], d[0]) > 0.5 * (e[1] - e[0]) for d in det)]
            found += [(h, True, e) for e in det] + [(h, False, e) for e in near]
        # a compound detection already covers "สวัสดี": drop sawasdee events that overlap one
        comp = [e for h, d, e in found if h == "subway_sawasdee" and d]
        found = [(h, d, e) for h, d, e in found
                 if not (h == "sawasdee" and any(e[0] < c[1] and c[0] < e[1] for c in comp))]
        for h, d, (s, t, score, n) in sorted(found, key=lambda x: x[2][0]):
            c0, c1 = max(0.0, s - a.pad), min(len(w) / SR, t + a.pad)
            eid = f"f{fi:03d}_{h}_{int(max(s, 0) * 1000):08d}"
            sf.write(str(out / "clips" / f"{eid}.wav"), w[int(c0 * SR):int(c1 * SR)], SR, subtype="PCM_16")
            events.append({"id": eid, "file": str(path), "file_name": path.name, "keyword": h, "detected": d,
                           "score": round(score, 4), "threshold": THR[h], "start_sec": round(max(s, 0), 2),
                           "end_sec": round(min(t, len(w) / SR), 2), "n_windows": n,
                           "clip": f"clips/{eid}.wav", "clip_start_sec": round(c0, 2), "clip_end_sec": round(c1, 2)})
        print(f"[{fi + 1}/{len(a.files)}] {path.name}: {len(w) / SR:.1f}s, {len(X)} windows, "
              f"{sum(e['detected'] for e in events if e['file'] == str(path))} detected", flush=True)

    meta = {"session": a.session, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "model": str(a.model),
            "stride_sec": a.stride, "thresholds": {h: THR[h] for h in heads}, "near_miss_floor": a.near_miss_floor,
            "files": files_meta}
    (out / "events.json").write_text(json.dumps({"meta": meta, "events": events}, ensure_ascii=False, indent=1))
    print(f"{len(events)} events ({sum(e['detected'] for e in events)} detected) -> {out}")


if __name__ == "__main__":
    main()
