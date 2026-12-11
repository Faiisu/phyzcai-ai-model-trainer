#!/usr/bin/env python3
"""Generate v3.5 synthetic dataset: Thai tone-safe + heavy noisy/overlapping greetings to minimize FN.

100% Open-Source Commercial-Safe (VachanaTTS MIT + Kokoro Apache-2.0).
STRICTLY ZERO access to kws/dataset/ground_truth/ (100% frozen).

Key v3.5 refinements over v3:
  1. Tone-safe pitch shift (±1.2 semitones max, 25% prob) -> fixes v3's standalone "สวัสดี" drop
     while keeping natural voice diversity.
  2. Natural-to-fast retail cadence (0.90x - 1.38x) + explicit short/slurred variants.
  3. Hard-Positive (Lower-FN) augmentations:
     - Distant/muffled mic (lowpass 1800-3500Hz + stronger reverb)
     - Overlapping background speech DURING positive greetings (customer/staff talking over greeting!)
     - Low SNR down to -3 dB so soft/noisy greetings still trigger confidently.
  4. Balanced 3-label targets [y_subway, y_sawasdee, y_subway_sawasdee] with clean brand-only
     and greeting-only hard negatives.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import scipy.signal as spsig
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from kws.tools.core.audio import (
    apply_rir,
    load_audio,
    mix_at_snr,
    place_in_window,
    rms_normalize,
    save_audio,
    speed_perturb,
    synthesize_store_noise,
)
from kws.tools.core.paths import CACHE_DIR, CLIP_SAMPLES, DATA_DIR, SAMPLE_RATE
from kws.tools.scripts.generate_dataset_v2 import (
    KokoroWrapper,
    VachanaWrapper,
    apply_far_field_mic,
    stitch_code_switched,
)
from kws.tools.scripts.generate_dataset_v3 import (
    V3_RAW,
    synthesize_v3_bank,
)

V35_DIR = DATA_DIR / "v35_synth"
V35_CLIPS = V35_DIR / "clips"


def augment_v35_clip(
    wav: np.ndarray,
    rng: np.random.Generator,
    neg_pool: List[np.ndarray] | None = None,
    is_positive: bool = False,
) -> Tuple[np.ndarray, float]:
    """Tone-safe + hard-acoustic retail augmentation (low-SNR, muffled mic, speech overlap)."""
    w = wav.copy()

    # 1. Gentle tone-safe pitch shift (±1.2 semitones only -> preserves Thai tones!)
    if rng.random() < 0.25 and len(w) >= 3200:
        n_steps = float(rng.uniform(-1.2, 1.2))
        if abs(n_steps) >= 0.3:
            w = librosa.effects.pitch_shift(
                w, sr=SAMPLE_RATE, n_steps=n_steps, bins_per_octave=12, n_fft=512
            ).astype(np.float32)

    # 2. Natural-to-fast retail speaking speed (0.90x - 1.38x)
    rate = float(rng.uniform(0.95, 1.38)) if is_positive else float(rng.uniform(0.88, 1.30))
    w = speed_perturb(w, rate)

    # 3. Far-field mic EQ + occasional heavy muffled ceiling-mic lowpass (critical for FN reduction!)
    if is_positive and rng.random() < 0.25:
        # Muffled distant counter mic (cuts highs above 2.0-3.4 kHz + strong reverb)
        hi = float(rng.uniform(2000.0, 3400.0))
        b, a = spsig.butter(3, [180.0 / (SAMPLE_RATE / 2), hi / (SAMPLE_RATE / 2)], btype="band")
        w = spsig.lfilter(b, a, w).astype(np.float32)
        w = apply_rir(w, rng, sr=SAMPLE_RATE)
        w = rms_normalize(w, target_rms=float(rng.uniform(0.02, 0.12)))
    else:
        w = apply_far_field_mic(w, rng, sr=SAMPLE_RATE)

    # 4. Placement inside 2.0s window (50% centered like short utterances, 50% random offset)
    w = place_in_window(w, window_samples=CLIP_SAMPLES, rng=rng, center=(rng.random() < 0.50))

    # 5. For 25% of positive greetings, overlay distant background chatter (prevents FNs in busy stores!)
    if is_positive and neg_pool and rng.random() < 0.25:
        bg_utt = neg_pool[int(rng.integers(0, len(neg_pool)))]
        bg_utt = place_in_window(bg_utt, window_samples=CLIP_SAMPLES, rng=rng, center=False)
        chatter_snr = float(rng.uniform(3.0, 14.0))
        w = mix_at_snr(w, bg_utt, snr_db=chatter_snr)

    # 6. Realistic store ambient noise (-2.5 to 22 dB SNR)
    if rng.random() < 0.94:
        snr_db = float(rng.uniform(-2.5, 20.0)) if is_positive else float(rng.uniform(0.0, 22.0))
        noise = synthesize_store_noise(CLIP_SAMPLES, rng, sr=SAMPLE_RATE)
        w = mix_at_snr(w, noise, snr_db=snr_db)
    else:
        snr_db = 35.0

    return w.astype(np.float32), round(snr_db, 2)


def build_v35_split(split: str, bank: Dict[str, List[np.ndarray]], n_total: int, seed: int) -> List[Dict]:
    rng = np.random.default_rng(seed)
    out_dir = V35_CLIPS / split
    out_dir.mkdir(parents=True, exist_ok=True)

    # Rich positive coverage (28% compound, 13% subway-only, 15% sawasdee-only, 44% negatives)
    n_comp = int(n_total * 0.28)
    n_sub = int(n_total * 0.13)
    n_saw = int(n_total * 0.15)
    n_neg = n_total - n_comp - n_sub - n_saw

    neg_pool = bank["neg_th"] + bank["neg_en"]
    manifest = []
    idx = 0

    def emit(wav: np.ndarray, y_sub: int, y_saw: int, y_both: int, subtype: str, snr_db: float):
        nonlocal idx
        rel = f"v35_synth/clips/{split}/{idx:05d}_{y_sub}{y_saw}{y_both}.wav"
        save_audio(DATA_DIR / rel, wav, SAMPLE_RATE)
        manifest.append(
            {
                "id": f"v35_{split}_{idx:05d}",
                "audio_path": rel,
                "y_subway": y_sub,
                "y_sawasdee": y_saw,
                "y_subway_sawasdee": y_both,
                "subtype": subtype,
                "snr_db": snr_db,
            }
        )
        idx += 1

    # 1. Compound "Subway สวัสดี" [1, 1, 1]
    for i in tqdm(range(n_comp), desc=f"v3.5 Clips [{split}/compound]", ncols=90):
        if i % 100 < 45:
            w_en = bank["subway_en_short"][int(rng.integers(0, len(bank["subway_en_short"])))]
            w_th = bank["sawasdee_th"][int(rng.integers(0, len(bank["sawasdee_th"])))]
            raw = stitch_code_switched(w_en, w_th, rng)
            w, snr = augment_v35_clip(raw, rng, neg_pool=neg_pool, is_positive=True)
            emit(w, 1, 1, 1, "compound_code_switched", snr)
        else:
            raw = bank["compound_th"][int(rng.integers(0, len(bank["compound_th"])))]
            w, snr = augment_v35_clip(raw, rng, neg_pool=neg_pool, is_positive=True)
            emit(w, 1, 1, 1, "compound_th", snr)

    # 2. Subway-only [1, 0, 0]
    for i in tqdm(range(n_sub), desc=f"v3.5 Clips [{split}/subway]", ncols=90):
        pool = bank["subway_en"] if i % 2 == 0 else bank["subway_th"]
        raw = pool[int(rng.integers(0, len(pool)))]
        w, snr = augment_v35_clip(raw, rng, neg_pool=neg_pool, is_positive=True)
        emit(w, 1, 0, 0, "subway_en" if i % 2 == 0 else "subway_th", snr)

    # 3. Sawasdee-only [0, 1, 0]
    for _ in tqdm(range(n_saw), desc=f"v3.5 Clips [{split}/sawasdee]", ncols=90):
        raw = bank["sawasdee_th"][int(rng.integers(0, len(bank["sawasdee_th"])))]
        w, snr = augment_v35_clip(raw, rng, neg_pool=neg_pool, is_positive=True)
        emit(w, 0, 1, 0, "sawasdee_th", snr)

    # 4. Non-keyword negatives [0, 0, 0]
    for _ in tqdm(range(n_neg), desc=f"v3.5 Clips [{split}/neg]", ncols=90):
        r = rng.random()
        if r < 0.54:
            raw = bank["neg_th"][int(rng.integers(0, len(bank["neg_th"])))]
            if rng.random() < 0.20 and len(raw) > 8000:
                s = int(rng.integers(0, len(raw) - 6400))
                raw = raw[s : s + int(rng.integers(4800, len(raw) - s + 1))]
            w, snr = augment_v35_clip(raw, rng, is_positive=False)
            emit(w, 0, 0, 0, "neg_th", snr)
        elif r < 0.72:
            raw = bank["neg_en"][int(rng.integers(0, len(bank["neg_en"])))]
            w, snr = augment_v35_clip(raw, rng, is_positive=False)
            emit(w, 0, 0, 0, "neg_en", snr)
        elif r < 0.86:
            raw1 = bank["neg_th"][int(rng.integers(0, len(bank["neg_th"])))]
            raw2 = bank["neg_th"][int(rng.integers(0, len(bank["neg_th"])))]
            w1, _ = augment_v35_clip(raw1, rng, is_positive=False)
            w2, snr = augment_v35_clip(raw2, rng, is_positive=False)
            w = np.clip(0.65 * w1 + 0.55 * w2, -1.0, 1.0).astype(np.float32)
            emit(w, 0, 0, 0, "neg_overlap_chatter", snr)
        else:
            prof = str(rng.choice(["pink", "hvac", "cafeteria", "impulsive", "white_lowpass"]))
            w = synthesize_store_noise(CLIP_SAMPLES, rng, sr=SAMPLE_RATE, profile=prof)
            w = rms_normalize(w, target_rms=float(rng.uniform(0.004, 0.09)))
            emit(w, 0, 0, 0, f"pure_noise_{prof}", 0.0)

    out_path = V35_DIR / f"manifest_{split}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate v3.5 tone-safe, low-FN synthetic dataset.")
    parser.add_argument("--train-size", type=int, default=6000)
    parser.add_argument("--val-size", type=int, default=800)
    parser.add_argument("--seed", type=int, default=3535)
    args = parser.parse_args()

    V35_DIR.mkdir(parents=True, exist_ok=True)
    # Reuse already-cached v3 clean TTS bank (instant load!)
    th_tts = VachanaWrapper(CACHE_DIR)
    en_tts = KokoroWrapper()
    tr_bank = synthesize_v3_bank("train", th_tts, en_tts)
    va_bank = synthesize_v3_bank("val", th_tts, en_tts)

    m_tr = build_v35_split("train", tr_bank, n_total=args.train_size, seed=args.seed)
    m_va = build_v35_split("val", va_bank, n_total=args.val_size, seed=args.seed + 55)
    print(f"v3.5 synthetic dataset ready: train={len(m_tr)}, val={len(m_va)} (Real GT 100% untouched!)")


if __name__ == "__main__":
    main()
