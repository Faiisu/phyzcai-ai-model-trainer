#!/usr/bin/env python3
"""Generate a commercial-safe (MIT + Apache-2.0) synthetic Thai/EN KWS dataset.

Creates:
  1. Speaker-disjoint clip dataset (train / val / frozen golden test) for:
       - "subway"   (English "subway" + Thai-accented "ซับเวย์" + greeting phrases)
       - "sawasdee" (Thai "สวัสดี" + polite variants + greeting phrases)
       - "other"    (hard negatives, general Thai/EN speech, pure store ambient noise)
  2. Continuous long-stream audio (10 min val + 30 min frozen golden test)
     for sliding-window Recall @ FA/hr evaluation.

TTS engines (both commercially permissive):
  - VachanaTTS (MIT): Thai voices th_f_1, th_m_1, th_f_2, th_m_2
  - Kokoro-82M (Apache-2.0): English US voices (16 voices split speaker-disjoint)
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
from kws.tools.core.paths import (
    CACHE_DIR,
    CLIP_SAMPLES,
    CLIPS_DIR,
    DATA_DIR,
    LABEL_TO_ID,
    RAW_TTS_DIR,
    SAMPLE_RATE,
    STREAMS_DIR,
)

# ---------------------------------------------------------------------------
# Voice splits (strictly speaker-disjoint between train vs val/test)
# ---------------------------------------------------------------------------
TH_TRAIN_VOICES = ["th_f_1", "th_m_1"]
TH_EVAL_VOICES = ["th_f_2", "th_m_2"]  # Unseen in train; split by disjoint text+noise for val vs test

EN_TRAIN_VOICES = [
    "af_heart",
    "af_bella",
    "af_nicole",
    "af_sarah",
    "am_adam",
    "am_echo",
]
EN_VAL_VOICES = ["af_alloy", "af_nova", "am_liam"]
EN_TEST_VOICES = ["af_jessica", "af_sky", "am_eric", "am_fenrir"]

# ---------------------------------------------------------------------------
# Utterance lists (train vs val vs test include held-out phrasing)
# ---------------------------------------------------------------------------
SUBWAY_EN_TRAIN = [
    ("subway", "positive_isolated"),
    ("Subway.", "positive_isolated"),
    ("Subway!", "positive_isolated"),
    ("welcome to subway", "positive_phrase"),
    ("hello subway", "positive_phrase"),
    ("subway sandwich", "positive_phrase"),
    ("subway fresh", "positive_phrase"),
    ("at subway", "positive_phrase"),
    ("subway store", "positive_phrase"),
]
SUBWAY_EN_VAL = [
    ("subway", "positive_isolated"),
    ("Subway.", "positive_isolated"),
    ("welcome to subway", "positive_phrase"),
    ("subway menu", "positive_phrase"),
    ("order at subway", "positive_phrase"),
]
SUBWAY_EN_TEST = [
    ("subway", "positive_isolated"),
    ("Subway!", "positive_isolated"),
    ("welcome to subway today", "positive_phrase"),
    ("subway is ready", "positive_phrase"),
    ("hi subway", "positive_phrase"),
]

SUBWAY_TH_TRAIN = [
    ("ซับเวย์", "positive_isolated"),
    ("ซับเวย์ครับ", "positive_isolated"),
    ("ซับเวย์ค่ะ", "positive_isolated"),
    ("ร้านซับเวย์", "positive_phrase"),
    ("ซับเวย์ยินดีต้อนรับ", "positive_phrase"),
    ("ซับเวย์ยินดีต้อนรับครับ", "positive_phrase"),
    ("ซับเวย์ยินดีต้อนรับค่ะ", "positive_phrase"),
    ("สั่งซับเวย์", "positive_phrase"),
]
SUBWAY_TH_VAL = [
    ("ซับเวย์", "positive_isolated"),
    ("ซับเวย์ค่ะ", "positive_isolated"),
    ("ยินดีต้อนรับสู่ซับเวย์", "positive_phrase"),
    ("ขนมปังซับเวย์", "positive_phrase"),
]
SUBWAY_TH_TEST = [
    ("ซับเวย์", "positive_isolated"),
    ("ซับเวย์ครับ", "positive_isolated"),
    ("ซับเวย์เปิดแล้วค่ะ", "positive_phrase"),
    ("มาทานซับเวย์กัน", "positive_phrase"),
]

SAWASDEE_TH_TRAIN = [
    ("สวัสดี", "positive_isolated"),
    ("สวัสดีครับ", "positive_isolated"),
    ("สวัสดีค่ะ", "positive_isolated"),
    ("สวัสดีจ้า", "positive_isolated"),
    ("สวัสดีครับผม", "positive_isolated"),
    ("สวัสดีค่ะรับอะไรดี", "positive_phrase"),
    ("สวัสดีครับยินดีต้อนรับ", "positive_phrase"),
    ("สวัสดีค่ะเชิญด้านใน", "positive_phrase"),
    ("สวัสดีตอนเช้าครับ", "positive_phrase"),
    ("สวัสดีตอนบ่ายค่ะ", "positive_phrase"),
]
SAWASDEE_TH_VAL = [
    ("สวัสดี", "positive_isolated"),
    ("สวัสดีค่ะ", "positive_isolated"),
    ("สวัสดีครับเชิญสั่งได้เลย", "positive_phrase"),
    ("สวัสดีตอนเย็นค่ะ", "positive_phrase"),
]
SAWASDEE_TH_TEST = [
    ("สวัสดี", "positive_isolated"),
    ("สวัสดีครับ", "positive_isolated"),
    ("สวัสดีค่ะยินดีต้อนรับ", "positive_phrase"),
    ("สวัสดีครับรับเครื่องดื่มไหม", "positive_phrase"),
]

# Hard negatives: phonetically close to "subway" / "ซับเวย์" / "สวัสดี"
HARD_NEG_EN_TRAIN = [
    "someway",
    "some day",
    "highway",
    "runway",
    "railway",
    "sunday",
    "subject",
    "substitute",
    "sub zero",
    "sideway",
    "hallway",
    "doorway",
    "airway",
    "pathway",
    "submarine",
    "subtract",
]
HARD_NEG_EN_VAL = [
    "someway",
    "driveway",
    "freeway",
    "submit",
    "suburb",
    "walkway",
]
HARD_NEG_EN_TEST = [
    "some day",
    "gateway",
    "causeway",
    "submerge",
    "substance",
    "pathway",
    "halfway",
    "subwayed",  # deliberately skipped? No, use close non-target: "subside"
]
HARD_NEG_EN_TEST[-1] = "subside"

HARD_NEG_TH_TRAIN = [
    "สบายดี",
    "สบายดีไหมครับ",
    "สวรรค์",
    "สวัสดิการ",
    "สะพาน",
    "วันดี",
    "สวัส",
    "ซับซ้อน",
    "ซับเหงื่อ",
    "ทรัพย์สิน",
    "ซับมัน",
    "รับเวร",
    "ขับรถ",
    "ทับทิม",
    "สวัสดีภาพ",
    "สตรีทฟู้ด",
]
HARD_NEG_TH_VAL = [
    "สบายดีค่ะ",
    "สะพานลอย",
    "ซับน้ำ",
    "สวัสดิภาพ",
    "วันที่ดี",
    "นับเวลา",
]
HARD_NEG_TH_TEST = [
    "สบายดีไหม",
    "สวรรค์ชั้นเจ็ด",
    "ซับใน",
    "ทรัพย์สมบัติ",
    "สวัสติ",
    "สัปดาห์หน้า",
    "วันนี้อากาศดี",
    "รับเงินทอน",
]

# General non-keyword store speech (Thai & English)
GENERAL_EN_TRAIN = [
    "thank you very much",
    "would you like cheese",
    "toasted or fresh",
    "medium drink please",
    "can I have lettuce",
    "no onions thank you",
    "one cookie and water",
    "take away or dine in",
    "anything else for you",
    "here is your receipt",
    "have a nice day",
    "please wait a moment",
]
GENERAL_EN_VAL = [
    "extra sauce on the side",
    "chicken teriyaki six inch",
    "that will be five dollars",
    "fresh bread from the oven",
]
GENERAL_EN_TEST = [
    "italian herbs and cheese",
    "may I take your order",
    "would you like a bag",
    "tuna melt with tomatoes",
    "see you next time",
]

GENERAL_TH_TRAIN = [
    "ขอบคุณมากครับ",
    "ขอบคุณค่ะโอกาสหน้าเชิญใหม่",
    "รับขนมปังแบบไหนดีคะ",
    "อบร้อนไหมครับ",
    "ใส่ผักอะไรบ้างคะ",
    "ไม่ใส่หอมใหญ่ครับ",
    "เอาซอสเทาซันไอส์แลนด์",
    "ทานที่นี่หรือกลับบ้านคะ",
    "รับเครื่องดื่มเพิ่มไหมครับ",
    "ทั้งหมดร้อยห้าสิบบาทค่ะ",
    "รอสักครู่นะคะ",
    "เชิญรับอาหารได้เลยครับ",
    "เพิ่มชีสไหมคะ",
    "ใส่พริกดองนิดหน่อยครับ",
]
GENERAL_TH_VAL = [
    "ขอถุงพลาสติกด้วยค่ะ",
    "ขนมปังโฮลวีตหกนิ้วครับ",
    "จ่ายผ่านคิวอาร์โค้ดได้ไหม",
    "เอาคุกกี้ช็อกโกแลตสองชิ้น",
]
GENERAL_TH_TEST = [
    "ขอใบเสร็จด้วยนะครับ",
    "ไม่เอาซอสมะเขือเทศค่ะ",
    "เนื้ออบกับชีสเพิ่มค่ะ",
    "เอาเซ็ตคอมโบน้ำอัดลมครับ",
    "ขอบคุณที่ใช้บริการค่ะ",
]


# ---------------------------------------------------------------------------
# Commercial-safe TTS wrappers (caches voices inside kws/cache/)
# ---------------------------------------------------------------------------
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

        voice = self._voices[voice_name]
        syn_cfg = SpeechConfig(volume=1.0, length_scale=1.0 / speed, noise_scale=0.667, noise_w_scale=0.8)
        tmp_wav = self.voice_dir / "_tmp.wav"
        with wave.open(str(tmp_wav), "wb") as wf:
            voice.synthesize_wav(text, wf, syn_cfg)
        wav = load_audio(tmp_wav, target_sr=SAMPLE_RATE)
        return trim_silence(rms_normalize(wav))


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
            return np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
        wav_24k = np.concatenate(chunks, axis=0)
        wav_16k = spsig.resample_poly(wav_24k, SAMPLE_RATE, 24000).astype(np.float32)
        return trim_silence(rms_normalize(wav_16k))


def synthesize_bank(
    split: str,
    th_tts: VachanaWrapper,
    en_tts: KokoroWrapper,
    th_voices: List[str],
    en_voices: List[str],
) -> List[Dict]:
    """Synthesize clean base TTS clips for a split (cached on disk)."""
    split_raw = RAW_TTS_DIR / split
    split_raw.mkdir(parents=True, exist_ok=True)
    bank_meta_path = split_raw / "bank.json"
    if bank_meta_path.exists():
        return json.loads(bank_meta_path.read_text(encoding="utf-8"))

    if split == "train":
        en_sub, th_sub, th_saw = SUBWAY_EN_TRAIN, SUBWAY_TH_TRAIN, SAWASDEE_TH_TRAIN
        en_hn, th_hn = HARD_NEG_EN_TRAIN, HARD_NEG_TH_TRAIN
        en_gen, th_gen = GENERAL_EN_TRAIN, GENERAL_TH_TRAIN
        speeds = [0.92, 1.0, 1.08]
    elif split == "val":
        en_sub, th_sub, th_saw = SUBWAY_EN_VAL, SUBWAY_TH_VAL, SAWASDEE_TH_VAL
        en_hn, th_hn = HARD_NEG_EN_VAL, HARD_NEG_TH_VAL
        en_gen, th_gen = GENERAL_EN_VAL, GENERAL_TH_VAL
        speeds = [0.95, 1.05]
    else:
        en_sub, th_sub, th_saw = SUBWAY_EN_TEST, SUBWAY_TH_TEST, SAWASDEE_TH_TEST
        en_hn, th_hn = HARD_NEG_EN_TEST, HARD_NEG_TH_TEST
        en_gen, th_gen = GENERAL_EN_TEST, GENERAL_TH_TEST
        speeds = [0.95, 1.05]

    jobs: List[Tuple[str, str, str, str, str, float]] = []
    # (engine, voice, label, subtype, text, speed)
    for v in en_voices:
        for text, subtype in en_sub:
            for sp in speeds:
                jobs.append(("en", v, "subway", subtype, text, sp))
        for text in en_hn:
            jobs.append(("en", v, "other", "hard_negative", text, 1.0))
        for text in en_gen:
            jobs.append(("en", v, "other", "general_speech", text, 1.0))

    for v in th_voices:
        for text, subtype in th_sub:
            for sp in speeds:
                jobs.append(("th", v, "subway", subtype, text, sp))
        for text, subtype in th_saw:
            for sp in speeds:
                jobs.append(("th", v, "sawasdee", subtype, text, sp))
        for text in th_hn:
            for sp in speeds[:2]:
                jobs.append(("th", v, "other", "hard_negative", text, sp))
        for text in th_gen:
            jobs.append(("th", v, "other", "general_speech", text, 1.0))

    records = []
    for idx, (eng, voice, label, subtype, text, sp) in enumerate(
        tqdm(jobs, desc=f"TTS [{split}]", ncols=90)
    ):
        fname = f"{idx:04d}_{eng}_{voice}_{label}.wav"
        fpath = split_raw / fname
        if not fpath.exists():
            wav = (
                en_tts.synthesize(text, voice, speed=sp)
                if eng == "en"
                else th_tts.synthesize(text, voice, speed=sp)
            )
            save_audio(fpath, wav, SAMPLE_RATE)
        records.append(
            {
                "raw_path": str(fpath),
                "lang": eng,
                "speaker": voice,
                "label": label,
                "label_id": LABEL_TO_ID[label],
                "subtype": subtype,
                "text": text,
                "speed": sp,
            }
        )

    bank_meta_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return records


def augment_clip(
    wav: np.ndarray,
    rng: np.random.Generator,
    split: str,
) -> Tuple[np.ndarray, float]:
    """Apply realistic retail-store acoustic augmentations to a base utterance."""
    # Speed perturbation
    rate = float(rng.uniform(0.90, 1.12)) if split == "train" else float(rng.uniform(0.93, 1.08))
    w = speed_perturb(wav, rate)

    # Room reverberation
    if rng.random() < 0.65:
        w = apply_rir(w, rng, sr=SAMPLE_RATE)

    # Place randomly inside 2.0s window
    w = place_in_window(w, window_samples=CLIP_SAMPLES, rng=rng, center=False)

    # Gain variation
    w = rms_normalize(w, target_rms=float(rng.uniform(0.03, 0.14)))

    # Add realistic store noise
    if rng.random() < 0.88:
        snr_db = float(rng.uniform(2.0, 22.0)) if split == "train" else float(rng.uniform(3.0, 20.0))
        noise = synthesize_store_noise(CLIP_SAMPLES, rng, sr=SAMPLE_RATE)
        w = mix_at_snr(w, noise, snr_db=snr_db)
    else:
        snr_db = 40.0

    return w.astype(np.float32), round(snr_db, 2)


def build_clip_split(
    split: str,
    bank: List[Dict],
    counts: Dict[str, int],
    seed: int,
) -> List[Dict]:
    """Sample balanced augmented 2.0s clips from the clean TTS bank + pure store noise."""
    rng = np.random.default_rng(seed)
    out_dir = CLIPS_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cache loaded raw audio in memory (small, ~50MB total)
    audio_cache = {r["raw_path"]: load_audio(r["raw_path"]) for r in bank}

    by_label = {
        "subway_en": [r for r in bank if r["label"] == "subway" and r["lang"] == "en"],
        "subway_th": [r for r in bank if r["label"] == "subway" and r["lang"] == "th"],
        "sawasdee": [r for r in bank if r["label"] == "sawasdee"],
        "hard_neg": [r for r in bank if r["subtype"] == "hard_negative"],
        "general": [r for r in bank if r["subtype"] == "general_speech"],
    }

    manifest = []
    idx = 0

    def emit(wav: np.ndarray, label: str, subtype: str, lang: str, speaker: str, text: str, snr_db: float):
        nonlocal idx
        rel = f"clips/{split}/{idx:05d}_{label}.wav"
        save_audio(DATA_DIR / rel, wav, SAMPLE_RATE)
        manifest.append(
            {
                "id": f"{split}_{idx:05d}",
                "audio_path": rel,
                "label": label,
                "label_id": LABEL_TO_ID[label],
                "subtype": subtype,
                "lang": lang,
                "speaker": speaker,
                "text": text,
                "snr_db": snr_db,
                "split": split,
            }
        )
        idx += 1

    # 1. Subway (50% English Kokoro + 50% Thai-accented VachanaTTS)
    n_sub = counts["subway"]
    for i in tqdm(range(n_sub), desc=f"Clips [{split}/subway]", ncols=90):
        pool = by_label["subway_en"] if i % 2 == 0 else by_label["subway_th"]
        rec = pool[int(rng.integers(0, len(pool)))]
        w, snr = augment_clip(audio_cache[rec["raw_path"]], rng, split)
        emit(w, "subway", rec["subtype"], rec["lang"], rec["speaker"], rec["text"], snr)

    # 2. Sawasdee (Thai)
    for _ in tqdm(range(counts["sawasdee"]), desc=f"Clips [{split}/sawasdee]", ncols=90):
        rec = by_label["sawasdee"][int(rng.integers(0, len(by_label["sawasdee"])))]
        w, snr = augment_clip(audio_cache[rec["raw_path"]], rng, split)
        emit(w, "sawasdee", rec["subtype"], rec["lang"], rec["speaker"], rec["text"], snr)

    # 3. Other = 50% hard negatives + 32% general speech + 18% pure store noise
    n_other = counts["other"]
    n_hn = int(round(n_other * 0.50))
    n_gen = int(round(n_other * 0.32))
    n_noise = n_other - n_hn - n_gen

    for _ in tqdm(range(n_hn), desc=f"Clips [{split}/hard_neg]", ncols=90):
        rec = by_label["hard_neg"][int(rng.integers(0, len(by_label["hard_neg"])))]
        w, snr = augment_clip(audio_cache[rec["raw_path"]], rng, split)
        emit(w, "other", "hard_negative", rec["lang"], rec["speaker"], rec["text"], snr)

    for _ in tqdm(range(n_gen), desc=f"Clips [{split}/general]", ncols=90):
        rec = by_label["general"][int(rng.integers(0, len(by_label["general"])))]
        w, snr = augment_clip(audio_cache[rec["raw_path"]], rng, split)
        emit(w, "other", "general_speech", rec["lang"], rec["speaker"], rec["text"], snr)

    for _ in range(n_noise):
        prof = str(rng.choice(["pink", "hvac", "cafeteria", "impulsive", "white_lowpass"]))
        w = synthesize_store_noise(CLIP_SAMPLES, rng, sr=SAMPLE_RATE, profile=prof)
        w = rms_normalize(w, target_rms=float(rng.uniform(0.005, 0.08)))
        emit(w, "other", f"pure_noise_{prof}", "none", "ambient", "", 0.0)

    manifest_path = DATA_DIR / f"manifest_{split}.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest


def build_long_streams(
    split: str,
    bank: List[Dict],
    n_streams: int,
    stream_sec: float,
    events_per_stream_per_kw: int,
    seed: int,
) -> List[Dict]:
    """Build continuous long audio streams with ground-truth keyword timestamps + hard-neg chatter."""
    rng = np.random.default_rng(seed)
    out_dir = STREAMS_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_cache = {r["raw_path"]: load_audio(r["raw_path"]) for r in bank}
    pools = {
        "subway_en": [r for r in bank if r["label"] == "subway" and r["lang"] == "en"],
        "subway_th": [r for r in bank if r["label"] == "subway" and r["lang"] == "th"],
        "sawasdee": [r for r in bank if r["label"] == "sawasdee"],
        "distractor": [r for r in bank if r["label"] == "other"],
    }

    stream_samples = int(stream_sec * SAMPLE_RATE)
    streams_meta = []

    for s_idx in tqdm(range(n_streams), desc=f"Streams [{split}]", ncols=90):
        # Continuous store background bed (blend two ambient profiles)
        bed1 = synthesize_store_noise(stream_samples, rng, sr=SAMPLE_RATE, profile="hvac")
        bed2 = synthesize_store_noise(
            stream_samples,
            rng,
            sr=SAMPLE_RATE,
            profile=str(rng.choice(["cafeteria", "pink", "impulsive"])),
        )
        stream = rms_normalize(0.55 * bed1 + 0.45 * bed2, target_rms=0.022)

        # Schedule non-overlapping slots across the stream (every ~4.5s)
        slot_centers = np.arange(3.0, stream_sec - 3.0, 4.5)
        rng.shuffle(slot_centers)

        # Pick slots for positive keywords and distractor speech
        n_sub = events_per_stream_per_kw
        n_saw = events_per_stream_per_kw
        pos_slots = list(slot_centers[: n_sub + n_saw])
        dist_slots = list(slot_centers[n_sub + n_saw : n_sub + n_saw + max(10, int(stream_sec / 8))])

        events = []

        # Insert positive keyword events
        for k_i, t_sec in enumerate(pos_slots):
            if k_i < n_sub:
                pool = pools["subway_en"] if k_i % 2 == 0 else pools["subway_th"]
                label = "subway"
            else:
                pool = pools["sawasdee"]
                label = "sawasdee"
            rec = pool[int(rng.integers(0, len(pool)))]
            w = speed_perturb(audio_cache[rec["raw_path"]], float(rng.uniform(0.94, 1.06)))
            if rng.random() < 0.65:
                w = apply_rir(w, rng, sr=SAMPLE_RATE)
            snr_db = float(rng.uniform(5.0, 18.0))
            start_idx = max(0, int((t_sec + rng.uniform(-0.6, 0.6)) * SAMPLE_RATE))
            end_idx = min(stream_samples, start_idx + len(w))
            seg_len = end_idx - start_idx
            if seg_len < 1600:
                continue
            bg_rms = float(np.sqrt(np.mean(stream[start_idx:end_idx] ** 2) + 1e-12))
            sig_rms = float(np.sqrt(np.mean(w[:seg_len] ** 2) + 1e-12))
            target_sig_rms = bg_rms * (10.0 ** (snr_db / 20.0))
            stream[start_idx:end_idx] += w[:seg_len] * (target_sig_rms / max(sig_rms, 1e-6))

            events.append(
                {
                    "label": label,
                    "label_id": LABEL_TO_ID[label],
                    "start_sec": round(start_idx / SAMPLE_RATE, 3),
                    "end_sec": round(end_idx / SAMPLE_RATE, 3),
                    "lang": rec["lang"],
                    "speaker": rec["speaker"],
                    "text": rec["text"],
                    "snr_db": round(snr_db, 2),
                }
            )

        # Insert background distractors (hard negatives + general store chatter)
        for t_sec in dist_slots:
            rec = pools["distractor"][int(rng.integers(0, len(pools["distractor"])))]
            w = speed_perturb(audio_cache[rec["raw_path"]], float(rng.uniform(0.94, 1.06)))
            if rng.random() < 0.65:
                w = apply_rir(w, rng, sr=SAMPLE_RATE)
            snr_db = float(rng.uniform(4.0, 16.0))
            start_idx = max(0, int((t_sec + rng.uniform(-0.6, 0.6)) * SAMPLE_RATE))
            end_idx = min(stream_samples, start_idx + len(w))
            seg_len = end_idx - start_idx
            if seg_len < 1600:
                continue
            bg_rms = float(np.sqrt(np.mean(stream[start_idx:end_idx] ** 2) + 1e-12))
            sig_rms = float(np.sqrt(np.mean(w[:seg_len] ** 2) + 1e-12))
            target_sig_rms = bg_rms * (10.0 ** (snr_db / 20.0))
            stream[start_idx:end_idx] += w[:seg_len] * (target_sig_rms / max(sig_rms, 1e-6))

        peak = float(np.max(np.abs(stream)))
        if peak > 0.98:
            stream = stream * (0.98 / peak)

        events.sort(key=lambda e: e["start_sec"])
        rel = f"streams/{split}/stream_{s_idx:03d}.wav"
        save_audio(DATA_DIR / rel, stream, SAMPLE_RATE)
        streams_meta.append(
            {
                "stream_id": f"{split}_stream_{s_idx:03d}",
                "audio_path": rel,
                "duration_sec": stream_sec,
                "events": events,
            }
        )

    out_jsonl = DATA_DIR / f"streams_{split}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in streams_meta:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return streams_meta


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic Thai/EN KWS dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-class", type=int, default=800)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--test-per-class", type=int, default=200)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    th_tts = VachanaWrapper(CACHE_DIR)
    en_tts = KokoroWrapper()

    print("1/3 Synthesizing clean speaker-disjoint TTS banks (VachanaTTS MIT + Kokoro Apache-2.0)...")
    train_bank = synthesize_bank("train", th_tts, en_tts, TH_TRAIN_VOICES, EN_TRAIN_VOICES)
    val_bank = synthesize_bank("val", th_tts, en_tts, TH_EVAL_VOICES, EN_VAL_VOICES)
    test_bank = synthesize_bank("test", th_tts, en_tts, TH_EVAL_VOICES, EN_TEST_VOICES)

    print("2/3 Building augmented 2.0s clip splits...")
    m_train = build_clip_split(
        "train",
        train_bank,
        {"subway": args.train_per_class, "sawasdee": args.train_per_class, "other": args.train_per_class},
        seed=args.seed,
    )
    m_val = build_clip_split(
        "val",
        val_bank,
        {"subway": args.val_per_class, "sawasdee": args.val_per_class, "other": args.val_per_class},
        seed=args.seed + 100,
    )
    m_test = build_clip_split(
        "test",
        test_bank,
        {"subway": args.test_per_class, "sawasdee": args.test_per_class, "other": args.test_per_class},
        seed=args.seed + 200,
    )

    print("3/3 Building continuous long-stream evaluation sets (10m val + 30m golden test)...")
    s_val = build_long_streams("val", val_bank, n_streams=5, stream_sec=120.0, events_per_stream_per_kw=3, seed=args.seed + 300)
    s_test = build_long_streams("test", test_bank, n_streams=10, stream_sec=180.0, events_per_stream_per_kw=3, seed=args.seed + 400)

    summary = {
        "tts_licenses": {
            "thai": "VIZINTZOR/VachanaTTS (MIT)",
            "english": "hexgrad/Kokoro-82M (Apache-2.0)",
        },
        "speakers": {
            "train": {"th": TH_TRAIN_VOICES, "en": EN_TRAIN_VOICES},
            "val": {"th": TH_EVAL_VOICES, "en": EN_VAL_VOICES},
            "test": {"th": TH_EVAL_VOICES, "en": EN_TEST_VOICES},
        },
        "clips": {"train": len(m_train), "val": len(m_val), "test": len(m_test)},
        "streams": {
            "val_minutes": sum(s["duration_sec"] for s in s_val) / 60.0,
            "val_events": sum(len(s["events"]) for s in s_val),
            "test_minutes": sum(s["duration_sec"] for s in s_test) / 60.0,
            "test_events": sum(len(s["events"]) for s in s_test),
        },
    }
    (DATA_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nDataset ready:\n" + json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
