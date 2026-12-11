#!/usr/bin/env python3
"""v4.1 additions on top of v4: SHORT real-speech hard negatives + SHORT real "สวัสดี" positives.

Why: error analysis of v4_base_ws_nosubother showed the "สวัสดี" head firing (0.86-0.97) on short
single-word real utterances ("ใช่", "โอเค", "Okay.", "ทำไม", "ขอบคุณค่ะ"). v4 real negatives were
0.8-2.0s sentence crops, so isolated short real words were missing.

Adds (Common Voice 17 Thai, CC0, same speaker split as v4):
  cv_neg_short       [0,0,0]  one voiced segment (0.2-0.9s) cut from a non-greeting CV sentence
  cv_sawasdee_short  [0,1,0]  0.6-0.9s crop from speech onset of a CV sentence starting with สวัสดี

Writes v4_synth/manifest_{split}_v41.jsonl = v4 manifest + additions.
STRICTLY ZERO access to kws/dataset/ground_truth/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from kws.tools.core.audio import rms_normalize, save_audio
from kws.tools.core.paths import DATA_DIR, SAMPLE_RATE
from kws.tools.scripts.generate_dataset_v35 import augment_v35_clip
from kws.tools.scripts.generate_dataset_v4 import (
    SAW_ANY_RE, SAW_START_RE, SUB_RE, V4_DIR, load_cv_audio, onset_crop, read_tsv,
)


def short_segment(w: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    iv = librosa.effects.split(w, top_db=28, frame_length=512, hop_length=128)
    cands = [(s, e) for s, e in iv if 0.2 * SAMPLE_RATE <= e - s <= 0.9 * SAMPLE_RATE]
    if cands:
        s, e = cands[int(rng.integers(0, len(cands)))]
    else:  # fall back to a random short chunk of voiced audio
        if len(iv) == 0:
            return None
        s0, e0 = iv[int(rng.integers(0, len(iv)))]
        L = int(rng.uniform(0.25, 0.8) * SAMPLE_RATE)
        if e0 - s0 <= L:
            s, e = s0, e0
        else:
            s = int(rng.integers(s0, e0 - L)); e = s + L
    seg = w[max(0, s - 400): e + 400].copy()
    f = min(240, len(seg) // 4)
    seg[:f] *= np.linspace(0, 1, f, dtype=np.float32); seg[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return seg


def main():
    rng = np.random.default_rng(4141)
    splits = {s: read_tsv(s) for s in ["train", "dev", "test", "other"]}
    val_rows = splits["dev"] + splits["test"]
    val_spk = {r["client_id"] for r in val_rows}
    train_rows = [r for r in splits["train"] + splits["other"] if r["client_id"] not in val_spk]

    def pick_rows(rows, n_neg):
        saw = [r for r in rows if SAW_START_RE.search(r["sentence"])]
        neg = [r for r in rows if not SAW_ANY_RE.search(r["sentence"]) and not SUB_RE.search(r["sentence"])]
        idx = rng.permutation(len(neg))[:n_neg]
        return saw, [neg[i] for i in idx]

    tr_saw, tr_neg = pick_rows(train_rows, 2500)
    va_saw, va_neg = pick_rows(val_rows, 400)
    audio = load_cv_audio({r["path"]: "x" for r in tr_saw + tr_neg + va_saw + va_neg})

    for split, saw, neg, n_short, n_saw_short, seed in [
        ("train", tr_saw, tr_neg, 1800, 500, 4141), ("val", va_saw, va_neg, 300, 60, 4196)
    ]:
        r = np.random.default_rng(seed)
        saw_w = [audio[x["path"]] for x in saw if x["path"] in audio]
        neg_w = [audio[x["path"]] for x in neg if x["path"] in audio]
        out = []
        d = V4_DIR / "clips" / f"{split}_v41"; d.mkdir(parents=True, exist_ok=True)

        def emit(w, y, sub, snr):
            rel = f"v4_synth/clips/{split}_v41/{len(out):05d}_{y[0]}{y[1]}{y[2]}.wav"
            save_audio(DATA_DIR / rel, w, SAMPLE_RATE)
            out.append({"id": f"v41_{split}_{len(out):05d}", "audio_path": rel, "y_subway": y[0], "y_sawasdee": y[1],
                        "y_subway_sawasdee": y[2], "subtype": sub, "snr_db": snr})

        for _ in tqdm(range(n_short), desc=f"{split} cv_neg_short", ncols=90):
            seg = None
            while seg is None:
                seg = short_segment(neg_w[int(r.integers(0, len(neg_w)))], r)
            w, snr = augment_v35_clip(rms_normalize(seg, 0.08), r, is_positive=False)
            emit(w, (0, 0, 0), "cv_neg_short", snr)
        for _ in tqdm(range(n_saw_short), desc=f"{split} cv_sawasdee_short", ncols=90):
            seg = None
            while seg is None:
                seg = onset_crop(saw_w[int(r.integers(0, len(saw_w)))], r, 0.6, 0.9)
            w, snr = augment_v35_clip(rms_normalize(seg, 0.08), r, is_positive=True)
            emit(w, (0, 1, 0), "cv_sawasdee_short", snr)

        base = (V4_DIR / f"manifest_{split}.jsonl").read_text(encoding="utf-8").splitlines()
        with (V4_DIR / f"manifest_{split}_v41.jsonl").open("w", encoding="utf-8") as f:
            for l in base:
                if l.strip():
                    f.write(l + "\n")
            for row in out:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"v4.1 {split}: {len(base)} v4 + {len(out)} new")


if __name__ == "__main__":
    main()
