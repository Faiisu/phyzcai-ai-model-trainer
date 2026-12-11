#!/usr/bin/env python3
"""Generate v3 synthetic dataset tailored for fast real-world 'Subway สวัสดี' KWS.

100% Open-Source Commercial-Safe (VachanaTTS MIT + Kokoro Apache-2.0).
STRICTLY ZERO access to kws/dataset/ground_truth/ (100% frozen).

Key v3 upgrades over v2:
  1. 3-label targets: [y_subway, y_sawasdee, y_subway_sawasdee]
     - Teaches a dedicated sequential compound head for "Subway สวัสดี" while keeping
       independent single-word heads accurate!
  2. Ultra-fast & short retail deliveries (0.65s - 1.35s, speed up to 1.55x) to fix v2's
     missed fast greetings (like 0.70s "Subway สวัสดี").
  3. Pitch/formant diversity (-3.5 to +3.5 semitones via librosa) expanding 4 Thai TTS voices
     into wide speaker timbre coverage without leaking real data.
  4. Hard compound negatives: brand-only ("ซับเวย์หนึ่งสี่หก", "ซับเวย์ครับ") have
     [1, 0, 0], greeting-only ("สวัสดีค่ะ") have [0, 1, 0], preventing false compound triggers.
  5. Diverse noise levels (-2 to 22 dB SNR), far-field mic EQ, strong RIR, and window centering
     matching both short isolated utterances and sliding-window crops.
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
    trim_silence,
)
from kws.tools.core.paths import CACHE_DIR, CLIP_SAMPLES, DATA_DIR, SAMPLE_RATE
from kws.tools.scripts.generate_dataset_v2 import (
    EN_VOICES,
    KokoroWrapper,
    TH_VOICES,
    VachanaWrapper,
    apply_far_field_mic,
    stitch_code_switched,
)

V3_DIR = DATA_DIR / "v3_synth"
V3_RAW = V3_DIR / "raw_tts"
V3_CLIPS = V3_DIR / "clips"

# Compound greetings -> [1, 1, 1]
COMPOUND_TH_TRAIN = [
    "ซับเวย์สวัสดี",
    "ซับเวย์สวัสดีค่ะ",
    "ซับเวย์สวัสดีครับ",
    "ซับเวย์ สวัสดี",
    "ซับเวย์ สวัสดีค่ะ",
    "ซับเวย์ สวัสดีครับ",
    "ซับเวย์หวัดดีค่ะ",
    "ซับเวย์หวัดดีครับ",
    "ซับเวย์สวัสดีค่ะยินดีต้อนรับ",
    "ซับเวย์สวัสดีครับเชิญครับ",
    "ซับเวย์สวัสดีค่ะรับอะไรดีคะ",
    "สวัสดีค่ะซับเวย์",
    "สวัสดีครับซับเวย์",
]
COMPOUND_TH_VAL = [
    "ซับเวย์สวัสดี",
    "ซับเวย์สวัสดีค่ะ",
    "ซับเวย์สวัสดีครับ",
    "ซับเวย์ สวัสดีค่ะ",
]

# Subway-only (brand without sawasdee) -> [1, 0, 0] (hard negatives for compound head!)
SUBWAY_TH_TRAIN = [
    "ซับเวย์",
    "ซับเวย์ค่ะ",
    "ซับเวย์ครับ",
    "ร้านซับเวย์",
    "ซับเวย์ยินดีต้อนรับค่ะ",
    "สั่งซับเวย์",
    "ซับเวย์หนึ่งร้อยบาท",
    "ซับเวย์สาขานี้",
    "ซับเวย์เปิดแล้ว",
    "ซับเวย์สองชิ้นค่ะ",
    "คิวซับเวย์",
]
SUBWAY_TH_VAL = ["ซับเวย์", "ซับเวย์ค่ะ", "ซับเวย์สาขาใหม่", "ขนมปังซับเวย์"]

SUBWAY_EN_TRAIN = [
    "subway",
    "Subway!",
    "Subway.",
    "welcome to subway",
    "subway fresh",
    "hi subway",
    "at subway",
    "subway order",
    "subway sandwich",
]
SUBWAY_EN_VAL = ["subway", "Subway.", "welcome to subway today"]

# Sawasdee-only (greeting without subway) -> [0, 1, 0] (hard negatives for compound head!)
SAWASDEE_TH_TRAIN = [
    "สวัสดี",
    "สวัสดีค่ะ",
    "สวัสดีครับ",
    "หวัดดีค่ะ",
    "หวัดดีครับ",
    "สวัสดีจ้า",
    "สวัสดีค่ะยินดีต้อนรับ",
    "สวัสดีครับรับอะไรดี",
    "สวัสดีค่ะเชิญด้านใน",
    "ขอบคุณค่ะสวัสดีค่ะ",
    "สวัสดีตอนเช้าค่ะ",
    "สวัสดีตอนบ่ายครับ",
]
SAWASDEE_TH_VAL = ["สวัสดี", "สวัสดีค่ะ", "สวัสดีครับ", "สวัสดีค่ะเชิญสั่งได้เลย"]

# Rich non-keyword store & casual Thai/EN negatives -> [0, 0, 0]
NEG_TH_TRAIN = [
    # Phonetic hard negatives
    "สบายดี", "สบายดีไหมคะ", "สวรรค์", "สวัสดิการ", "สะพาน", "วันดี", "สวัส",
    "ซับซ้อน", "ซับเหงื่อ", "ทรัพย์สิน", "ซับมัน", "ซับใน", "รับเวร", "ขับรถ", "ทับทิม",
    "สัปดาห์หน้า", "สวัสดิภาพ", "วันนี้อากาศดี", "รับเงินทอน", "สวัสดีภาพ",
    "สับหมู", "สับไก่", "ขับไป", "รับไว้", "จับไว้", "ลับไป", "กลับไป", "ดับไฟ",
    # Everyday Thai store & casual speech (short, medium, loud/fast)
    "ขอบคุณค่ะ", "ขอบคุณครับ", "ขอบคุณมากค่ะ", "โอกาสหน้าเชิญใหม่ค่ะ",
    "รับขนมปังอะไรดีคะ", "เอาขนมปังแบบไหนครับ", "อบร้อนไหมคะ", "อบเลยค่ะ",
    "ใส่ผักอะไรบ้างคะ", "ใส่ทุกอย่างเลยครับ", "ไม่ใส่หอมใหญ่ค่ะ", "ไม่ใส่พริกค่ะ",
    "เอาซอสอะไรดีคะ", "ซอสมะเขือเทศกับมายองเนส", "เพิ่มชีสไหมคะ", "เพิ่มเบคอนไหมครับ",
    "ทานนี่หรือกลับบ้านคะ", "กลับบ้านค่ะ", "ใส่ถุงด้วยนะคะ", "รับน้ำเพิ่มไหมคะ",
    "ทั้งหมดหนึ่งร้อยเก้าสิบบาทค่ะ", "สแกนจ่ายได้เลยค่ะ", "รอสักครู่นะคะ", "เชิญรับอาหารค่ะ",
    "เปิดแล้วเหรอ", "ยังไม่เปิดเลย", "อยู่ตรงไหนนะ", "เอาอันนี้แหละ", "ใช่เลยค่ะ",
    "เดี๋ยวแป๊บหนึ่งนะ", "ไม่เป็นไรค่ะ", "ขอโทษนะคะ", "ได้ครับพี่", "มาแล้วค่ะ",
    "เอาหกนิ้วหรือฟุตลองดีคะ", "ทูน่าเมลต์หนึ่งชิ้นค่ะ", "ไก่เทอริยากิครับ",
    "ร้อนมากเลยวันนี้", "ฝนจะตกแล้ว", "ไปไหนมาคะ", "กินข้าวหรือยัง", "โอเคค่ะ",
    "หนึ่งสองสามสี่ห้า", "ร้อยห้าสิบบาทครับ", "เงินทอนค่ะ", "ใบเสร็จด้วยไหมคะ",
    "ทำไมเหรอ", "อันไหนดี", "เดี๋ยวไปดูให้", "วางไว้ตรงนี้", "ช่วยหยิบให้หน่อย",
    "ต้องมีช้อน", "ต้องมีถุง", "ขับไปส่ง", "ปิดตู้ก่อน", "เปิดไฟหน่อย",
    "รับออเดอร์ครับ", "ออเดอร์พร้อมแล้วค่ะ", "คิวต่อไปเชิญค่ะ", "น้ำแข็งน้อยนะคะ",
    "ไม่เอาผักดอง", "ใส่มะกอกดำด้วย", "เอาชามะนาวแก้วนึง", "จ่ายบัตรเครดิตได้ไหม",
]
NEG_TH_VAL = [
    "สบายดีค่ะ", "สะพานลอย", "ซับน้ำ", "ขอบคุณที่ใช้บริการค่ะ",
    "ขอใบเสร็จด้วยค่ะ", "ไม่เอาซอสพริกค่ะ", "รอตรงนี้แป๊บหนึ่งนะคะ",
    "เอาคุกกี้ช็อกโกแลตสองชิ้น", "จ่ายผ่านคิวอาร์โค้ดได้ไหม", "ทานที่นี่ครับ",
    "กลับไปแล้วเหรอ", "รับไว้ก่อนนะ", "ปิดประตูด้วยค่ะ",
]

NEG_EN_TRAIN = [
    "someway", "some day", "highway", "runway", "railway", "sunday", "subject",
    "substitute", "sub zero", "sideway", "hallway", "doorway", "pathway", "submarine",
    "thank you very much", "would you like cheese", "toasted or fresh",
    "medium drink please", "no onions thank you", "take away or dine in",
    "anything else for you", "here is your receipt", "have a nice day",
    "bye bye", "see you later", "excuse me", "one moment please", "okay sure",
    "italian bmt", "chicken teriyaki", "tuna melt", "veggie delight", "six inch",
]
NEG_EN_VAL = [
    "driveway", "freeway", "submit", "walkway",
    "extra sauce on the side", "chicken teriyaki six inch", "see you next time",
]


def synthesize_v3_bank(split: str, th_tts: VachanaWrapper, en_tts: KokoroWrapper) -> Dict[str, List[np.ndarray]]:
    split_dir = V3_RAW / split
    split_dir.mkdir(parents=True, exist_ok=True)
    meta_path = split_dir / "bank.json"

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {cat: [load_audio(p) for p in paths] for cat, paths in meta.items()}

    if split == "train":
        th_v, en_v = TH_VOICES, EN_VOICES[:7]
        comp_th, sub_th, sub_en, saw_th = COMPOUND_TH_TRAIN, SUBWAY_TH_TRAIN, SUBWAY_EN_TRAIN, SAWASDEE_TH_TRAIN
        neg_th, neg_en = NEG_TH_TRAIN, NEG_EN_TRAIN
        speeds = [1.0, 1.22]
    else:
        th_v, en_v = TH_VOICES, EN_VOICES[7:]
        comp_th, sub_th, sub_en, saw_th = COMPOUND_TH_VAL, SUBWAY_TH_VAL, SUBWAY_EN_VAL, SAWASDEE_TH_VAL
        neg_th, neg_en = NEG_TH_VAL, NEG_EN_VAL
        speeds = [1.1]

    jobs: List[Tuple[str, str, str, str, float]] = []
    for v in th_v:
        for t in comp_th:
            for sp in speeds:
                jobs.append(("compound_th", "th", v, t, sp))
        for t in sub_th:
            for sp in speeds:
                jobs.append(("subway_th", "th", v, t, sp))
        for t in saw_th:
            for sp in speeds:
                jobs.append(("sawasdee_th", "th", v, t, sp))
        for t in neg_th:
            jobs.append(("neg_th", "th", v, t, 1.0))

    for v in en_v:
        for t in sub_en:
            for sp in speeds:
                jobs.append(("subway_en", "en", v, t, sp))
        for t in ["subway", "Subway"]:
            jobs.append(("subway_en_short", "en", v, t, 1.15))
        for t in neg_en:
            jobs.append(("neg_en", "en", v, t, 1.0))

    meta: Dict[str, List[str]] = {}
    bank: Dict[str, List[np.ndarray]] = {}
    for idx, (cat, eng, voice, text, sp) in enumerate(tqdm(jobs, desc=f"v3 TTS [{split}]", ncols=90)):
        fpath = split_dir / f"{idx:04d}_{cat}_{voice}.wav"
        if not fpath.exists():
            wav = en_tts.synthesize(text, voice, speed=sp) if eng == "en" else th_tts.synthesize(text, voice, speed=sp)
            save_audio(fpath, wav, SAMPLE_RATE)
        else:
            wav = load_audio(fpath)
        meta.setdefault(cat, []).append(str(fpath))
        bank.setdefault(cat, []).append(wav)

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return bank


def augment_v3_clip(
    wav: np.ndarray,
    rng: np.random.Generator,
    fast_retail: bool = False,
) -> Tuple[np.ndarray, float]:
    """Heavy speaker + far-field + fast retail cadence augmentation."""
    # 1. Pitch shift (virtual new speaker timbre) on 45% of clips
    w = wav.copy()
    if rng.random() < 0.45 and len(w) >= 3200:
        n_steps = float(rng.uniform(-3.5, 3.5))
        if abs(n_steps) >= 0.4:
            w = librosa.effects.pitch_shift(
                w, sr=SAMPLE_RATE, n_steps=n_steps, bins_per_octave=12, n_fft=512
            ).astype(np.float32)

    # 2. Wide speed/tempo variation (covers ultra-fast 0.65s-1.0s real greetings!)
    if fast_retail:
        rate = float(rng.uniform(0.95, 1.52))
    else:
        rate = float(rng.uniform(0.85, 1.38))
    w = speed_perturb(w, rate)

    # 3. Far-field store mic EQ + RIR + soft AGC
    w = apply_far_field_mic(w, rng, sr=SAMPLE_RATE)

    # 4. Placement: 45% centered (like short utterances) / 55% random offset (like sliding window)
    w = place_in_window(w, window_samples=CLIP_SAMPLES, rng=rng, center=(rng.random() < 0.45))

    # 5. Realistic store ambient noise (-1 to 22 dB SNR)
    if rng.random() < 0.93:
        snr_db = float(rng.uniform(-1.0, 22.0))
        noise = synthesize_store_noise(CLIP_SAMPLES, rng, sr=SAMPLE_RATE)
        w = mix_at_snr(w, noise, snr_db=snr_db)
    else:
        snr_db = 35.0

    return w.astype(np.float32), round(snr_db, 2)


def build_v3_split(split: str, bank: Dict[str, List[np.ndarray]], n_total: int, seed: int) -> List[Dict]:
    rng = np.random.default_rng(seed)
    out_dir = V3_CLIPS / split
    out_dir.mkdir(parents=True, exist_ok=True)

    # Composition:
    # 22% compound [1, 1, 1] (45% code-switched EN+TH fast, 55% Thai TTS fast)
    # 13% subway-only [1, 0, 0] (hard negative for compound head!)
    # 15% sawasdee-only [0, 1, 0] (hard negative for compound head!)
    # 50% pure non-keyword [0, 0, 0] (Thai speech, EN speech, overlapping chatter, short bursts, pure noise)
    n_comp = int(n_total * 0.22)
    n_sub = int(n_total * 0.13)
    n_saw = int(n_total * 0.15)
    n_neg = n_total - n_comp - n_sub - n_saw

    manifest = []
    idx = 0

    def emit(wav: np.ndarray, y_sub: int, y_saw: int, y_both: int, subtype: str, snr_db: float):
        nonlocal idx
        rel = f"v3_synth/clips/{split}/{idx:05d}_{y_sub}{y_saw}{y_both}.wav"
        save_audio(DATA_DIR / rel, wav, SAMPLE_RATE)
        manifest.append(
            {
                "id": f"v3_{split}_{idx:05d}",
                "audio_path": rel,
                "y_subway": y_sub,
                "y_sawasdee": y_saw,
                "y_subway_sawasdee": y_both,
                "subtype": subtype,
                "snr_db": snr_db,
            }
        )
        idx += 1

    # 1. Compound [1, 1, 1]
    for i in tqdm(range(n_comp), desc=f"v3 Clips [{split}/compound]", ncols=90):
        if i % 100 < 45:
            w_en = bank["subway_en_short"][int(rng.integers(0, len(bank["subway_en_short"])))]
            w_th = bank["sawasdee_th"][int(rng.integers(0, len(bank["sawasdee_th"])))]
            raw = stitch_code_switched(w_en, w_th, rng)
            w, snr = augment_v3_clip(raw, rng, fast_retail=True)
            emit(w, 1, 1, 1, "compound_code_switched", snr)
        else:
            raw = bank["compound_th"][int(rng.integers(0, len(bank["compound_th"])))]
            w, snr = augment_v3_clip(raw, rng, fast_retail=True)
            emit(w, 1, 1, 1, "compound_th", snr)

    # 2. Subway-only [1, 0, 0]
    for i in tqdm(range(n_sub), desc=f"v3 Clips [{split}/subway]", ncols=90):
        pool = bank["subway_en"] if i % 2 == 0 else bank["subway_th"]
        raw = pool[int(rng.integers(0, len(pool)))]
        w, snr = augment_v3_clip(raw, rng, fast_retail=False)
        emit(w, 1, 0, 0, "subway_en" if i % 2 == 0 else "subway_th", snr)

    # 3. Sawasdee-only [0, 1, 0]
    for _ in tqdm(range(n_saw), desc=f"v3 Clips [{split}/sawasdee]", ncols=90):
        raw = bank["sawasdee_th"][int(rng.integers(0, len(bank["sawasdee_th"])))]
        w, snr = augment_v3_clip(raw, rng, fast_retail=True)
        emit(w, 0, 1, 0, "sawasdee_th", snr)

    # 4. Non-keyword negatives [0, 0, 0]
    for _ in tqdm(range(n_neg), desc=f"v3 Clips [{split}/neg]", ncols=90):
        r = rng.random()
        if r < 0.54:
            raw = bank["neg_th"][int(rng.integers(0, len(bank["neg_th"])))]
            # Occasionally randomly crop a sub-segment (simulating noisy VAD fragments)
            if rng.random() < 0.20 and len(raw) > 8000:
                s = int(rng.integers(0, len(raw) - 6400))
                raw = raw[s : s + int(rng.integers(4800, len(raw) - s + 1))]
            w, snr = augment_v3_clip(raw, rng, fast_retail=False)
            emit(w, 0, 0, 0, "neg_th", snr)
        elif r < 0.72:
            raw = bank["neg_en"][int(rng.integers(0, len(bank["neg_en"])))]
            w, snr = augment_v3_clip(raw, rng, fast_retail=False)
            emit(w, 0, 0, 0, "neg_en", snr)
        elif r < 0.86:
            raw1 = bank["neg_th"][int(rng.integers(0, len(bank["neg_th"])))]
            raw2 = bank["neg_th"][int(rng.integers(0, len(bank["neg_th"])))]
            w1, _ = augment_v3_clip(raw1, rng, fast_retail=False)
            w2, snr = augment_v3_clip(raw2, rng, fast_retail=False)
            w = np.clip(0.65 * w1 + 0.55 * w2, -1.0, 1.0).astype(np.float32)
            emit(w, 0, 0, 0, "neg_overlap_chatter", snr)
        else:
            prof = str(rng.choice(["pink", "hvac", "cafeteria", "impulsive", "white_lowpass"]))
            w = synthesize_store_noise(CLIP_SAMPLES, rng, sr=SAMPLE_RATE, profile=prof)
            w = rms_normalize(w, target_rms=float(rng.uniform(0.004, 0.09)))
            emit(w, 0, 0, 0, f"pure_noise_{prof}", 0.0)

    out_path = V3_DIR / f"manifest_{split}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate v3 synthetic KWS dataset.")
    parser.add_argument("--train-size", type=int, default=6000)
    parser.add_argument("--val-size", type=int, default=800)
    parser.add_argument("--seed", type=int, default=3030)
    args = parser.parse_args()

    V3_DIR.mkdir(parents=True, exist_ok=True)
    th_tts = VachanaWrapper(CACHE_DIR)
    en_tts = KokoroWrapper()

    tr_bank = synthesize_v3_bank("train", th_tts, en_tts)
    va_bank = synthesize_v3_bank("val", th_tts, en_tts)

    m_tr = build_v3_split("train", tr_bank, n_total=args.train_size, seed=args.seed)
    m_va = build_v3_split("val", va_bank, n_total=args.val_size, seed=args.seed + 99)
    print(f"v3 synthetic dataset ready: train={len(m_tr)}, val={len(m_va)} (Real GT 100% untouched!)")


if __name__ == "__main__":
    main()
