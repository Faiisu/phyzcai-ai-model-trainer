#!/usr/bin/env python3
"""Generate v2 multi-label synthetic dataset designed for Synthetic-to-Real transfer.

Key v2 upgrades (100% open-source commercial-safe: VachanaTTS MIT + Kokoro Apache-2.0):
  1. Multi-label targets [has_subway, has_sawasdee] so compound greetings ("Subway สวัสดีค่ะ")
     have target [1, 1] instead of forcing softmax competition!
  2. Cross-engine code-switched stitching: English Kokoro "Subway" + Thai VachanaTTS "สวัสดีค่ะ"
     stitched seamlessly at realistic retail speeds (0.9s - 1.5s total duration!).
  3. All 4 Thai voices + 10 English voices + random pitch/formant & speed perturbation (0.85x-1.38x)
     to prevent overfitting to TTS timbre.
  4. Far-field store mic simulation: random bandpass (CCTV/mic response), stronger RIR (up to 0.75s),
     AGC/soft-clipping, diverse Thai/EN conversational negatives + hard negatives + pure ambient noise.
  5. STRICTLY ZERO access to kws/dataset/ground_truth/ (100% frozen).
"""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import requests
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

V2_DIR = DATA_DIR / "v2_synth"
V2_RAW = V2_DIR / "raw_tts"
V2_CLIPS = V2_DIR / "clips"

TH_VOICES = ["th_f_1", "th_f_2", "th_m_1", "th_m_2"]
EN_VOICES = [
    "af_heart",
    "af_bella",
    "af_nicole",
    "af_sarah",
    "af_alloy",
    "af_nova",
    "af_jessica",
    "am_adam",
    "am_echo",
    "am_liam",
]

# --- Compound greetings (both subway=1 AND sawasdee=1) ---
COMPOUND_TH_TRAIN = [
    "ซับเวย์สวัสดีค่ะ",
    "ซับเวย์สวัสดีครับ",
    "ซับเวย์ สวัสดีค่ะ",
    "ซับเวย์ สวัสดีครับ",
    "ซับเวย์หวัดดีค่ะ",
    "ซับเวย์หวัดดีครับ",
    "สวัสดีค่ะซับเวย์",
    "สวัสดีครับซับเวย์",
    "ซับเวย์สวัสดีค่ะยินดีต้อนรับ",
    "ซับเวย์สวัสดีครับรับอะไรดีครับ",
    "สวัสดีค่ะซับเวย์ยินดีต้อนรับค่ะ",
]
COMPOUND_TH_VAL = [
    "ซับเวย์สวัสดีค่ะ",
    "ซับเวย์สวัสดีครับ",
    "สวัสดีค่ะร้านซับเวย์",
]

# --- Subway-only (subway=1, sawasdee=0) ---
SUBWAY_EN_TRAIN = ["subway", "Subway!", "Subway.", "welcome to subway", "subway fresh", "hi subway", "at subway"]
SUBWAY_EN_VAL = ["subway", "Subway.", "welcome to subway today"]
SUBWAY_TH_TRAIN = ["ซับเวย์", "ซับเวย์ค่ะ", "ซับเวย์ครับ", "ร้านซับเวย์", "ซับเวย์ยินดีต้อนรับค่ะ", "สั่งซับเวย์"]
SUBWAY_TH_VAL = ["ซับเวย์", "ซับเวย์ค่ะ", "ขนมปังซับเวย์"]

# --- Sawasdee-only (subway=0, sawasdee=1) ---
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
    "สวัสดีตอนเช้าค่ะ",
]
SAWASDEE_TH_VAL = ["สวัสดีค่ะ", "สวัสดีครับ", "สวัสดีค่ะเชิญสั่งได้เลย"]

# --- Broad negatives (subway=0, sawasdee=0): Thai casual speech, short words, hard negatives, EN ---
NEG_TH_TRAIN = [
    # Hard negatives
    "สบายดี", "สบายดีไหมคะ", "สวรรค์", "สวัสดิการ", "สะพาน", "วันดี", "สวัส",
    "ซับซ้อน", "ซับเหงื่อ", "ทรัพย์สิน", "ซับมัน", "ซับใน", "รับเวร", "ขับรถ", "ทับทิม",
    "สัปดาห์หน้า", "สวัสดิภาพ", "วันนี้อากาศดี", "รับเงินทอน",
    # Store & everyday Thai conversation (short & medium)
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
]
NEG_TH_VAL = [
    "สบายดีค่ะ", "สะพานลอย", "ซับน้ำ", "ขอบคุณที่ใช้บริการค่ะ",
    "ขอใบเสร็จด้วยค่ะ", "ไม่เอาซอสพริกค่ะ", "รอตรงนี้แป๊บหนึ่งนะคะ",
    "เอาคุกกี้ช็อกโกแลตสองชิ้น", "จ่ายผ่านคิวอาร์โค้ดได้ไหม", "ทานที่นี่ครับ",
]

NEG_EN_TRAIN = [
    "someway", "some day", "highway", "runway", "railway", "sunday", "subject",
    "substitute", "sub zero", "sideway", "hallway", "doorway", "pathway", "submarine",
    "thank you very much", "would you like cheese", "toasted or fresh",
    "medium drink please", "no onions thank you", "take away or dine in",
    "anything else for you", "here is your receipt", "have a nice day",
    "bye bye", "see you later", "excuse me", "one moment please", "okay sure",
]
NEG_EN_VAL = [
    "driveway", "freeway", "submit", "walkway",
    "extra sauce on the side", "chicken teriyaki six inch", "see you next time",
]


class VachanaWrapper:
    def __init__(self, cache_dir: Path):
        self.voice_dir = cache_dir / "vachanatts"
        self.voice_dir.mkdir(parents=True, exist_ok=True)
        self._voices = {}

    def _download(self, filename: str) -> Path:
        dst = self.voice_dir / filename
        if not dst.exists():
            sub = "speaker_config.json" if filename == "speaker_config.json" else f"voices/{filename}"
            url = f"https://huggingface.co/VIZINTZOR/VachanaTTS/resolve/main/{sub}"
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            dst.write_bytes(r.content)
        return dst

    def synthesize(self, text: str, voice_name: str, speed: float = 1.0) -> np.ndarray:
        from vachanatts.config import SpeechConfig
        from vachanatts.voice import Voice

        if voice_name not in self._voices:
            cfg_path = self._download("speaker_config.json")
            mdl_path = self._download(f"{voice_name}.onnx")
            self._voices[voice_name] = Voice.load(str(mdl_path), str(cfg_path))
        syn_cfg = SpeechConfig(volume=1.0, length_scale=1.0 / speed, noise_scale=0.667, noise_w_scale=0.8)
        tmp_wav = self.voice_dir / "_tmp_v2.wav"
        with wave.open(str(tmp_wav), "wb") as wf:
            self._voices[voice_name].synthesize_wav(text, wf, syn_cfg)
        return trim_silence(rms_normalize(load_audio(tmp_wav, target_sr=SAMPLE_RATE)))


class KokoroWrapper:
    def __init__(self):
        from kokoro import KPipeline

        self.pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")

    def synthesize(self, text: str, voice_name: str, speed: float = 1.0) -> np.ndarray:
        chunks = []
        for _, _, audio in self.pipe(text, voice=voice_name, speed=speed):
            if audio is not None and len(audio) > 0:
                chunks.append(np.asarray(audio, dtype=np.float32))
        if not chunks:
            return np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)
        wav_24k = np.concatenate(chunks, axis=0)
        wav_16k = spsig.resample_poly(wav_24k, SAMPLE_RATE, 24000).astype(np.float32)
        return trim_silence(rms_normalize(wav_16k))


def apply_far_field_mic(wav: np.ndarray, rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Simulate real retail ceiling/counter mic frequency response + AGC + reverb."""
    w = wav.copy()
    # 1. Random bandpass / mic EQ (retail mics cut low rumble & muffled highs)
    if rng.random() < 0.75:
        low = float(rng.uniform(120.0, 380.0))
        high = float(rng.uniform(2800.0, 6800.0))
        b, a = spsig.butter(3, [low / (sr / 2), high / (sr / 2)], btype="band")
        w = spsig.lfilter(b, a, w).astype(np.float32)

    # 2. Stronger reverberation (hard-floor store acoustics)
    if rng.random() < 0.80:
        w = apply_rir(w, rng, sr=sr)

    # 3. Occasional soft compression / mic AGC saturation
    if rng.random() < 0.40:
        drive = float(rng.uniform(1.5, 4.0))
        w = np.tanh(w * drive).astype(np.float32)

    return rms_normalize(w, target_rms=float(rng.uniform(0.025, 0.14)))


def stitch_code_switched(
    wav_en_subway: np.ndarray,
    wav_th_sawasdee: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Seamlessly stitch English 'Subway' + Thai 'สวัสดีค่ะ' (code-switched retail greeting)."""
    # Fast retail delivery: slightly speed up both halves
    w1 = speed_perturb(wav_en_subway, float(rng.uniform(1.02, 1.32)))
    w2 = speed_perturb(wav_th_sawasdee, float(rng.uniform(1.05, 1.35)))
    w1 = rms_normalize(w1, target_rms=0.08)
    w2 = rms_normalize(w2, target_rms=0.08)
    gap = int(rng.uniform(-0.04, 0.12) * SAMPLE_RATE)
    if gap >= 0:
        out = np.concatenate([w1, np.zeros(gap, dtype=np.float32), w2])
    else:
        ov = min(abs(gap), len(w1) // 3, len(w2) // 3)
        fade_out = np.linspace(1.0, 0.0, ov, dtype=np.float32)
        fade_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)
        mid = w1[-ov:] * fade_out + w2[:ov] * fade_in
        out = np.concatenate([w1[:-ov], mid, w2[ov:]])
    return out.astype(np.float32)


def synthesize_bank(split: str, th_tts: VachanaWrapper, en_tts: KokoroWrapper) -> Dict[str, List[np.ndarray]]:
    """Synthesize and cache raw v2 TTS utterances per category."""
    split_dir = V2_RAW / split
    split_dir.mkdir(parents=True, exist_ok=True)
    meta_path = split_dir / "bank.json"

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bank: Dict[str, List[np.ndarray]] = {}
        for cat, paths in meta.items():
            bank[cat] = [load_audio(p) for p in paths]
        return bank

    if split == "train":
        th_v, en_v = TH_VOICES, EN_VOICES[:7]
        comp_th, sub_en, sub_th, saw_th = COMPOUND_TH_TRAIN, SUBWAY_EN_TRAIN, SUBWAY_TH_TRAIN, SAWASDEE_TH_TRAIN
        neg_th, neg_en = NEG_TH_TRAIN, NEG_EN_TRAIN
        speeds = [0.95, 1.12]
    else:
        th_v, en_v = TH_VOICES, EN_VOICES[7:]
        comp_th, sub_en, sub_th, saw_th = COMPOUND_TH_VAL, SUBWAY_EN_VAL, SUBWAY_TH_VAL, SAWASDEE_TH_VAL
        neg_th, neg_en = NEG_TH_VAL, NEG_EN_VAL
        speeds = [1.05]

    jobs: List[Tuple[str, str, str, str, float]] = []
    # (cat, eng, voice, text, speed)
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
            jobs.append(("subway_en_short", "en", v, t, 1.1))
        for t in neg_en:
            jobs.append(("neg_en", "en", v, t, 1.0))

    meta: Dict[str, List[str]] = {}
    bank: Dict[str, List[np.ndarray]] = {}
    for idx, (cat, eng, voice, text, sp) in enumerate(tqdm(jobs, desc=f"v2 TTS [{split}]", ncols=90)):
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


def augment_v2_clip(wav: np.ndarray, rng: np.random.Generator, fast_bias: bool = False) -> Tuple[np.ndarray, float]:
    # Wide speed/pitch shift to create diverse virtual speakers
    rate = float(rng.uniform(1.02, 1.38)) if fast_bias else float(rng.uniform(0.86, 1.30))
    w = speed_perturb(wav, rate)
    w = apply_far_field_mic(w, rng, sr=SAMPLE_RATE)
    w = place_in_window(w, window_samples=CLIP_SAMPLES, rng=rng, center=False)

    # Mix realistic store noise (sometimes very noisy 0-18dB like real retail mic)
    if rng.random() < 0.92:
        snr_db = float(rng.uniform(0.0, 20.0))
        noise = synthesize_store_noise(CLIP_SAMPLES, rng, sr=SAMPLE_RATE)
        w = mix_at_snr(w, noise, snr_db=snr_db)
    else:
        snr_db = 35.0
    return w.astype(np.float32), round(snr_db, 2)


def build_split(split: str, bank: Dict[str, List[np.ndarray]], n_total: int, seed: int) -> List[Dict]:
    rng = np.random.default_rng(seed)
    out_dir = V2_CLIPS / split
    out_dir.mkdir(parents=True, exist_ok=True)

    # Composition optimized for retail greeting detection (heavy negatives -> low FP!):
    # 18% compound [1,1] (half stitched EN+TH, half Thai TTS)
    # 14% subway-only [1,0] (half EN, half TH)
    # 16% sawasdee-only [0,1]
    # 52% negative [0,0] (Thai speech, EN speech, overlapping chatter, pure ambient)
    n_comp = int(n_total * 0.18)
    n_sub = int(n_total * 0.14)
    n_saw = int(n_total * 0.16)
    n_neg = n_total - n_comp - n_sub - n_saw

    manifest = []
    idx = 0

    def emit(wav: np.ndarray, y_sub: int, y_saw: int, subtype: str, snr_db: float):
        nonlocal idx
        rel = f"v2_synth/clips/{split}/{idx:05d}_{y_sub}{y_saw}.wav"
        save_audio(DATA_DIR / rel, wav, SAMPLE_RATE)
        manifest.append(
            {
                "id": f"v2_{split}_{idx:05d}",
                "audio_path": rel,
                "y_subway": y_sub,
                "y_sawasdee": y_saw,
                "subtype": subtype,
                "snr_db": snr_db,
            }
        )
        idx += 1

    # 1. Compound [1, 1]
    for i in tqdm(range(n_comp), desc=f"v2 Clips [{split}/compound]", ncols=90):
        if i % 2 == 0:
            w_en = bank["subway_en_short"][int(rng.integers(0, len(bank["subway_en_short"])))]
            w_th = bank["sawasdee_th"][int(rng.integers(0, len(bank["sawasdee_th"])))]
            raw = stitch_code_switched(w_en, w_th, rng)
            w, snr = augment_v2_clip(raw, rng, fast_bias=False)
            emit(w, 1, 1, "compound_code_switched", snr)
        else:
            raw = bank["compound_th"][int(rng.integers(0, len(bank["compound_th"])))]
            w, snr = augment_v2_clip(raw, rng, fast_bias=True)
            emit(w, 1, 1, "compound_th", snr)

    # 2. Subway-only [1, 0]
    for i in tqdm(range(n_sub), desc=f"v2 Clips [{split}/subway]", ncols=90):
        pool = bank["subway_en"] if i % 2 == 0 else bank["subway_th"]
        raw = pool[int(rng.integers(0, len(pool)))]
        w, snr = augment_v2_clip(raw, rng, fast_bias=False)
        emit(w, 1, 0, "subway_en" if i % 2 == 0 else "subway_th", snr)

    # 3. Sawasdee-only [0, 1]
    for _ in tqdm(range(n_saw), desc=f"v2 Clips [{split}/sawasdee]", ncols=90):
        raw = bank["sawasdee_th"][int(rng.integers(0, len(bank["sawasdee_th"])))]
        w, snr = augment_v2_clip(raw, rng, fast_bias=True)
        emit(w, 0, 1, "sawasdee_th", snr)

    # 4. Negatives [0, 0] (55% Thai speech, 20% EN speech, 10% two-speaker overlap, 15% pure ambient)
    for i in tqdm(range(n_neg), desc=f"v2 Clips [{split}/neg]", ncols=90):
        r = rng.random()
        if r < 0.55:
            raw = bank["neg_th"][int(rng.integers(0, len(bank["neg_th"])))]
            w, snr = augment_v2_clip(raw, rng)
            emit(w, 0, 0, "neg_th", snr)
        elif r < 0.75:
            raw = bank["neg_en"][int(rng.integers(0, len(bank["neg_en"])))]
            w, snr = augment_v2_clip(raw, rng)
            emit(w, 0, 0, "neg_en", snr)
        elif r < 0.85:
            # Multi-speaker overlapping store chatter (hard realistic negative!)
            raw1 = bank["neg_th"][int(rng.integers(0, len(bank["neg_th"])))]
            raw2 = bank["neg_th"][int(rng.integers(0, len(bank["neg_th"])))]
            w1, _ = augment_v2_clip(raw1, rng)
            w2, snr = augment_v2_clip(raw2, rng)
            w = np.clip(0.65 * w1 + 0.55 * w2, -1.0, 1.0).astype(np.float32)
            emit(w, 0, 0, "neg_overlap_chatter", snr)
        else:
            prof = str(rng.choice(["pink", "hvac", "cafeteria", "impulsive", "white_lowpass"]))
            w = synthesize_store_noise(CLIP_SAMPLES, rng, sr=SAMPLE_RATE, profile=prof)
            w = rms_normalize(w, target_rms=float(rng.uniform(0.004, 0.09)))
            emit(w, 0, 0, f"pure_noise_{prof}", 0.0)

    out_path = V2_DIR / f"manifest_{split}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate v2 multi-label synthetic dataset.")
    parser.add_argument("--train-size", type=int, default=4000)
    parser.add_argument("--val-size", type=int, default=600)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    V2_DIR.mkdir(parents=True, exist_ok=True)
    th_tts = VachanaWrapper(CACHE_DIR)
    en_tts = KokoroWrapper()

    tr_bank = synthesize_bank("train", th_tts, en_tts)
    va_bank = synthesize_bank("val", th_tts, en_tts)

    m_tr = build_split("train", tr_bank, n_total=args.train_size, seed=args.seed)
    m_va = build_split("val", va_bank, n_total=args.val_size, seed=args.seed + 77)

    print(f"v2 synthetic dataset ready: train={len(m_tr)}, val={len(m_va)} (GT untouched!)")


if __name__ == "__main__":
    main()
