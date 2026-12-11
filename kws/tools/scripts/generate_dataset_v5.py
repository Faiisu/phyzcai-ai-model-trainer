#!/usr/bin/env python3
"""Generate the v5 dataset: v4 data + REAL store audio.

Real audio added to TRAIN only:
  1. Store recordings (kws/dataset/ground_truth, MOSS conversation format) from the TRAIN dates
     20261101, 20261102 (= the 20 clips used to fine-tune OpenMOSS), 20261120, 20261122.
     Labels come from the human transcripts.
  2. Deployment clips with human labels (kws/dataset/deploy_clips/*/labels.json):
     subway_sawasdee -> [1,1,1]; noise / other_speech -> [0,0,0]; unsure -> dropped.

HELD OUT: ground-truth date 20261123 (758 clips, 33 "Subway สวัสดี") is never read here.
It is the new frozen test set for v4 vs v5.

Each real clip becomes several 2.0 s training windows:
  - short clips (<= 2 s): random placement, background = silence or a crop of a real store-noise clip;
  - long clips / 6 s deployment clips: positives are cropped around the window where the v4 model
    scores highest for the labelled head (+-0.15 s jitter); negatives are random 2 s crops.
VAL is the unchanged v4 validation split, so checkpoint and threshold selection stay comparable with v4.

    .venv-kws/bin/python -I kws/tools/scripts/generate_dataset_v5.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from kws.tools.core.audio import load_audio, save_audio  # noqa: E402
from kws.tools.core.paths import DATA_DIR, SAMPLE_RATE  # noqa: E402

SR, WIN = SAMPLE_RATE, 32000
V4_DIR = DATA_DIR / "v4_synth"
OUT_REL = "v5_real/clips"
GT = DATA_DIR / "ground_truth/streams/voices.subway.data"
DEPLOY = sorted(p.parent for p in (DATA_DIR / "deploy_clips").glob("*/labels.json"))
TRAIN_DATES = {"20261101", "20261102", "20261120", "20261122"}
TEST_DATES = {"20261123"}
MODEL = Path(__file__).resolve().parents[2] / "model/subway-greeting-kws/v4/soup3/model_fp16.onnx"
TAG = re.compile(r"\[\d+\.\d+\]|\[S\d+\]")
SUB = re.compile(r"(subway|ซับเวย์|ซับเว|สับเวย์|ซัพเวย์|ซัพเว)", re.I)
SAW = re.compile(r"(สวัสดี|หวัดดี|สวัดดี|sawasdee|sawadee)", re.I)
K_POS, K_NEG, K_DEPLOY_NEG = 12, 4, 16
_ap = argparse.ArgumentParser()
_ap.add_argument("--no-deploy", action="store_true",
                 help="leave out the labelled deployment clips entirely (also as noise backgrounds), "
                      "so they can be used as a held-out test set; writes manifest_*_v5nd.jsonl")
ARGS = _ap.parse_args()
if ARGS.no_deploy:
    DEPLOY = []
    OUT_REL = "v5nd_real/clips"
MTAG = "_v5nd" if ARGS.no_deploy else "_v5"
rng = np.random.default_rng(5050)

sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def scores(w: np.ndarray, hop: int = 800) -> tuple[np.ndarray, np.ndarray]:
    st = np.arange(0, max(len(w) - WIN, 0) + 1, hop)
    X = np.stack([w[s:s + WIN] for s in st])
    lg = np.concatenate([sess.run(None, {"audio": X[i:i + 64]})[0] for i in range(0, len(X), 64)])
    return 1 / (1 + np.exp(-lg.astype(np.float64))), st


def place(w: np.ndarray, bg: np.ndarray | None) -> np.ndarray:
    out = np.zeros(WIN, np.float32) if bg is None else bg.copy()
    o = int(rng.integers(0, WIN - len(w) + 1))
    out[o:o + len(w)] += w
    return np.clip(out, -1, 1)


def crop_at(w: np.ndarray, start: int) -> np.ndarray:
    start = int(np.clip(start + rng.integers(-2400, 2401), 0, len(w) - WIN))
    return w[start:start + WIN]


rows, idx = [], 0
def emit(w: np.ndarray, y: tuple[int, int, int], subtype: str, src: str) -> None:
    global idx
    rel = f"{OUT_REL}/{idx:05d}_{y[0]}{y[1]}{y[2]}.wav"
    save_audio(DATA_DIR / rel, w.astype(np.float32), SR)
    rows.append({"id": f"v5_real_{idx:05d}", "audio_path": rel, "y_subway": y[0], "y_sawasdee": y[1],
                 "y_subway_sawasdee": y[2], "subtype": subtype, "source": src, "snr_db": None})
    idx += 1


# ---- real store-noise backgrounds (deployment clips a human labelled "noise") ----
noise_bg = []
for d in DEPLOY:
    for name, v in json.loads((d / "labels.json").read_text())["items"].items():
        if v["label"] == "noise":
            noise_bg.append(load_audio(d / name, SR))
def background() -> np.ndarray | None:
    if not noise_bg or rng.random() < 0.5:
        return None
    n = noise_bg[int(rng.integers(len(noise_bg)))]
    s = int(rng.integers(0, len(n) - WIN + 1))
    return n[s:s + WIN] * float(rng.uniform(0.5, 1.5))


def add_clip(w: np.ndarray, y: tuple[int, int, int], subtype: str, src: str, k: int, k_neg_crop: int) -> None:
    pos = any(y)
    if len(w) <= WIN:
        for _ in range(k if pos else k_neg_crop):
            emit(place(w, background()), y, subtype, src)
        return
    if pos:  # crop around the best-scoring window of the labelled head
        head = 2 if y[2] else (1 if y[1] else 0)
        P, st = scores(w)
        best = int(st[int(P[:, head].argmax())])
        for _ in range(k):
            emit(crop_at(w, best), y, subtype, src)
    else:
        for _ in range(k_neg_crop):
            s = int(rng.integers(0, len(w) - WIN + 1))
            emit(w[s:s + WIN], y, subtype, src)


# ---- 1. store recordings, train dates only ----
gt_stats = {"used": 0, "skipped_test_date": 0}
for line in (GT / "dataset.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    date = r["source"]["run"][4:12]
    if date in TEST_DATES or date not in TRAIN_DATES:
        gt_stats["skipped_test_date"] += 1
        continue
    c = r["conversation"]
    t = TAG.sub("", next(m["content"] for m in c if m["role"] == "assistant"))
    s, a = int(bool(SUB.search(t))), int(bool(SAW.search(t)))
    w = load_audio(GT / next(m["content"] for m in c if m["message_type"] == "audio"), SR)
    sub = "real_gt_compound" if s and a else "real_gt_sawasdee" if a else "real_gt_subway" if s else "real_gt_neg"
    add_clip(w, (s, a, s * a), sub, f"gt:{r['source']['run']}/{r['source']['utterance']}", K_POS, K_NEG)
    gt_stats["used"] += 1

# ---- 2. labelled deployment clips ----
MAP = {"subway_sawasdee": (1, 1, 1), "noise": (0, 0, 0), "other_speech": (0, 0, 0),
       "subway_only": (1, 0, 0), "sawasdee_only": (0, 1, 0)}
dep_stats = {}
for d in DEPLOY:
    for name, v in sorted(json.loads((d / "labels.json").read_text())["items"].items()):
        if v["label"] not in MAP:
            continue
        w = load_audio(d / name, SR)
        add_clip(w, MAP[v["label"]], f"real_deploy_{v['label']}", f"deploy:{d.name}/{name}", K_POS, K_DEPLOY_NEG)
        dep_stats[v["label"]] = dep_stats.get(v["label"], 0) + 1

# ---- manifests: v4 train (minus cv_subway_other, as in v4) + real; val = v4 val ----
v4_train = [json.loads(l) for l in (V4_DIR / "manifest_train.jsonl").read_text().splitlines() if l.strip()]
v4_train = [r for r in v4_train if r["subtype"] != "cv_subway_other"]
(V4_DIR / f"manifest_train{MTAG}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in v4_train + rows))
(V4_DIR / f"manifest_val{MTAG}.jsonl").write_text((V4_DIR / "manifest_val.jsonl").read_text())

from collections import Counter  # noqa: E402
summary = {"gt_clips": gt_stats, "deploy_clips": dep_stats, "real_windows": len(rows),
           "real_by_subtype": dict(Counter(r["subtype"] for r in rows)),
           "real_pos_windows_cmp": sum(r["y_subway_sawasdee"] for r in rows),
           "train_total": len(v4_train) + len(rows), "deploy_clips_used": bool(DEPLOY), "train_dates": sorted(TRAIN_DATES), "test_dates_held_out": sorted(TEST_DATES)}
(DATA_DIR / OUT_REL.split("/")[0] / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
print(json.dumps(summary, indent=1, ensure_ascii=False))
