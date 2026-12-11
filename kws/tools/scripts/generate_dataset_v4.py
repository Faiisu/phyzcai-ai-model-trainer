#!/usr/bin/env python3
"""Generate v4 dataset: v3.5 synthetic TTS + REAL human Thai speech from Common Voice 17 (CC0).

Goal: make the standalone "สวัสดี" head and the "Subway สวัสดี" compound head robust on real voices.

Why: v3.5 was trained on 4 Thai TTS voices only. On the real store GT its standalone "สวัสดี"
scores were low (real "สวัสดีค่ะ" said alone) and ordinary real Thai/English speech fired the
"สวัสดี" head (52 FP at best F1). Common Voice Thai gives thousands of real speakers.

License: Common Voice 17.0 Thai is CC0-1.0 (public domain) -> commercial-safe.
Source used: HF mirror `fsicoli/common_voice_17_0` (transcript/th + audio/th/{train,dev,test,other}).

Added categories (all augmented with the v3.5 retail/far-field pipeline):
  cv_sawasdee       [0,1,0]  real CV utterances STARTING with สวัสดี/หวัดดี, cropped from speech onset
  cv_compound       [1,1,1]  synthetic "Subway"/"ซับเวย์" (Kokoro/Vachana) + real CV สวัสดี onset crop
  cv_subway_other   [1,0,0]  synthetic "Subway" + real CV non-greeting speech (compound hard negative)
  cv_neg            [0,0,0]  random 2s crops of real CV speech without สวัสดี/หวัดดี
  cv_neg_overlap    [0,0,0]  two real CV speakers overlapped (store chatter)

Speaker split: CV dev+test speakers -> val only; train+other (minus dev/test speakers) -> train.
STRICTLY ZERO access to kws/dataset/ground_truth/ (frozen).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from kws.tools.core.audio import load_audio, place_in_window, rms_normalize, save_audio, trim_silence
from kws.tools.core.paths import CLIP_SAMPLES, DATA_DIR, SAMPLE_RATE
from kws.tools.scripts.generate_dataset_v2 import stitch_code_switched
from kws.tools.scripts.generate_dataset_v35 import augment_v35_clip

CV_DIR = DATA_DIR / "cv17_th"
V3_RAW = DATA_DIR / "v3_synth" / "raw_tts"
V35_DIR = DATA_DIR / "v35_synth"
V4_DIR = DATA_DIR / "v4_synth"

SAW_START_RE = re.compile(r"^\s*(สวัสดี|หวัดดี)(?!การ|ภาพ)")
SAW_ANY_RE = re.compile(r"(สวัสดี|หวัดดี|สวัดดี)")
SUB_RE = re.compile(r"(ซับเวย์|ซัพเวย์|subway)", re.IGNORECASE)


def read_tsv(name: str) -> List[Dict]:
    csv.field_size_limit(10**9)
    p = CV_DIR / "transcript" / "th" / f"{name}.tsv"
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def load_cv_audio(needed: Dict[str, str]) -> Dict[str, np.ndarray]:
    """needed: {mp3 filename -> split}. Streams tars once, decodes only needed clips to 16 kHz."""
    out: Dict[str, np.ndarray] = {}
    tars = sorted((CV_DIR / "audio" / "th").glob("*/*.tar"))
    for tp in tars:
        with tarfile.open(tp) as tf:
            for m in tqdm(tf, desc=f"decode {tp.name}", ncols=90):
                name = Path(m.name).name
                if not m.isfile() or name not in needed or name in out:
                    continue
                data = tf.extractfile(m).read()
                try:
                    w, sr = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
                except Exception:
                    continue
                if len(w) < 0.4 * SAMPLE_RATE:
                    continue
                out[name] = w.astype(np.float32)
    return out


def onset_crop(w: np.ndarray, rng: np.random.Generator, min_s: float = 0.85, max_s: float = 1.6) -> np.ndarray | None:
    """Crop from speech onset (utterance starts with สวัสดี) so the greeting is inside the crop."""
    idx = librosa.effects.split(w, top_db=32, frame_length=512, hop_length=128)
    if len(idx) == 0:
        return None
    start = max(0, int(idx[0][0]) - int(0.04 * SAMPLE_RATE))
    L = int(rng.uniform(min_s, max_s) * SAMPLE_RATE)
    seg = w[start : start + L]
    if len(seg) < int(0.5 * SAMPLE_RATE):
        return None
    fade = min(int(0.03 * SAMPLE_RATE), len(seg) // 4)
    seg = seg.copy()
    seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return seg


def random_crop(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    w = trim_silence(w, top_db=35.0) if len(w) > SAMPLE_RATE else w
    L = int(rng.uniform(0.8, 2.0) * SAMPLE_RATE)
    if len(w) <= L:
        return w
    s = int(rng.integers(0, len(w) - L + 1))
    return w[s : s + L]


def load_bank(split: str) -> Dict[str, List[np.ndarray]]:
    meta = json.loads((V3_RAW / split / "bank.json").read_text(encoding="utf-8"))
    return {cat: [load_audio(p) for p in paths] for cat, paths in meta.items()}


def build_split(
    split: str,
    saw_clips: List[np.ndarray],
    neg_clips: List[np.ndarray],
    bank: Dict[str, List[np.ndarray]],
    n_saw: int,
    n_comp: int,
    n_sub_other: int,
    n_neg: int,
    n_overlap: int,
    seed: int,
) -> List[Dict]:
    rng = np.random.default_rng(seed)
    out_dir = V4_DIR / "clips" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []
    idx = 0
    neg_pool_tts = bank["neg_th"] + bank["neg_en"]
    sub_pools = [bank["subway_en_short"], bank["subway_en"], bank["subway_th"]]

    def emit(w: np.ndarray, y: Tuple[int, int, int], subtype: str, snr: float):
        nonlocal idx
        rel = f"v4_synth/clips/{split}/{idx:05d}_{y[0]}{y[1]}{y[2]}.wav"
        save_audio(DATA_DIR / rel, w, SAMPLE_RATE)
        rows.append({
            "id": f"v4_{split}_{idx:05d}", "audio_path": rel,
            "y_subway": y[0], "y_sawasdee": y[1], "y_subway_sawasdee": y[2],
            "subtype": subtype, "snr_db": snr,
        })
        idx += 1

    def pick(lst):
        return lst[int(rng.integers(0, len(lst)))]

    def real_neg_pool():
        return [random_crop(pick(neg_clips), rng) for _ in range(1)]

    for _ in tqdm(range(n_saw), desc=f"v4 [{split}/cv_sawasdee]", ncols=90):
        seg = None
        while seg is None:
            seg = onset_crop(pick(saw_clips), rng)
        w, snr = augment_v35_clip(rms_normalize(seg, 0.08), rng, neg_pool=real_neg_pool() + [pick(neg_pool_tts)], is_positive=True)
        emit(w, (0, 1, 0), "cv_sawasdee", snr)

    for _ in tqdm(range(n_comp), desc=f"v4 [{split}/cv_compound]", ncols=90):
        seg = None
        while seg is None:
            seg = onset_crop(pick(saw_clips), rng, 0.7, 1.3)
        sub = pick(sub_pools[0] if rng.random() < 0.6 else sub_pools[2])
        raw = stitch_code_switched(sub, seg, rng)
        w, snr = augment_v35_clip(raw, rng, neg_pool=real_neg_pool(), is_positive=True)
        emit(w, (1, 1, 1), "cv_compound", snr)

    for _ in tqdm(range(n_sub_other), desc=f"v4 [{split}/cv_subway_other]", ncols=90):
        other = random_crop(pick(neg_clips), rng)[: int(rng.uniform(0.6, 1.2) * SAMPLE_RATE)]
        sub = pick(pick(sub_pools))
        raw = stitch_code_switched(sub, other, rng)
        w, snr = augment_v35_clip(raw, rng, is_positive=False)
        emit(w, (1, 0, 0), "cv_subway_other", snr)

    for _ in tqdm(range(n_neg), desc=f"v4 [{split}/cv_neg]", ncols=90):
        raw = rms_normalize(random_crop(pick(neg_clips), rng), 0.08)
        w, snr = augment_v35_clip(raw, rng, is_positive=False)
        emit(w, (0, 0, 0), "cv_neg", snr)

    for _ in tqdm(range(n_overlap), desc=f"v4 [{split}/cv_neg_overlap]", ncols=90):
        w1, _ = augment_v35_clip(rms_normalize(random_crop(pick(neg_clips), rng), 0.08), rng, is_positive=False)
        w2, snr = augment_v35_clip(rms_normalize(random_crop(pick(neg_clips), rng), 0.08), rng, is_positive=False)
        w = np.clip(0.65 * w1 + 0.55 * w2, -1.0, 1.0).astype(np.float32)
        emit(w, (0, 0, 0), "cv_neg_overlap", snr)

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg-clips-train", type=int, default=5000)
    ap.add_argument("--neg-clips-val", type=int, default=800)
    ap.add_argument("--seed", type=int, default=4040)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    splits = {s: read_tsv(s) for s in ["train", "dev", "test", "other"]}
    val_rows = splits["dev"] + splits["test"]
    val_spk = {r["client_id"] for r in val_rows}
    train_rows = [r for r in splits["train"] + splits["other"] if r["client_id"] not in val_spk]

    def select(rows: List[Dict], n_neg: int):
        saw = [r for r in rows if SAW_START_RE.search(r["sentence"])]
        neg_cands = [r for r in rows if not SAW_ANY_RE.search(r["sentence"]) and not SUB_RE.search(r["sentence"])]
        # cap clips per speaker so a few heavy contributors don't dominate
        rng.shuffle(neg_cands)
        per_spk: Dict[str, int] = {}
        neg = []
        for r in neg_cands:
            c = per_spk.get(r["client_id"], 0)
            if c >= 8:
                continue
            per_spk[r["client_id"]] = c + 1
            neg.append(r)
            if len(neg) >= n_neg:
                break
        return saw, neg

    tr_saw, tr_neg = select(train_rows, args.neg_clips_train)
    va_saw, va_neg = select(val_rows, args.neg_clips_val)
    print(f"CV train: saw={len(tr_saw)} ({len({r['client_id'] for r in tr_saw})} spk) neg={len(tr_neg)} ({len({r['client_id'] for r in tr_neg})} spk)")
    print(f"CV val  : saw={len(va_saw)} ({len({r['client_id'] for r in va_saw})} spk) neg={len(va_neg)} ({len({r['client_id'] for r in va_neg})} spk)")

    needed = {r["path"]: "x" for r in tr_saw + tr_neg + va_saw + va_neg}
    audio = load_cv_audio(needed)
    print(f"decoded {len(audio)}/{len(needed)} clips")

    def wavs(rows):
        return [audio[r["path"]] for r in rows if r["path"] in audio]

    V4_DIR.mkdir(parents=True, exist_ok=True)
    tr_bank, va_bank = load_bank("train"), load_bank("val")
    m_tr = build_split("train", wavs(tr_saw), wavs(tr_neg), tr_bank,
                       n_saw=1400, n_comp=900, n_sub_other=500, n_neg=2200, n_overlap=500, seed=args.seed)
    m_va = build_split("val", wavs(va_saw), wavs(va_neg), va_bank,
                       n_saw=200, n_comp=120, n_sub_other=80, n_neg=400, n_overlap=80, seed=args.seed + 55)

    # v4 manifest = v3.5 synthetic + CV additions
    for split, add in [("train", m_tr), ("val", m_va)]:
        base = [json.loads(l) for l in (V35_DIR / f"manifest_{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        with (V4_DIR / f"manifest_{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in base + add:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"v4 {split}: {len(base)} v3.5 + {len(add)} CV = {len(base) + len(add)}")
    (V4_DIR / "cv_selection.json").write_text(json.dumps({
        "source": "fsicoli/common_voice_17_0 (Common Voice 17.0 Thai, CC0-1.0)",
        "train_saw": [r["path"] for r in tr_saw], "val_saw": [r["path"] for r in va_saw],
        "train_neg_n": len(tr_neg), "val_neg_n": len(va_neg),
    }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
