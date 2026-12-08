"""Whisper-tiny Full ASR + Thai/EN Fuzzy Keyword Matcher Baseline (MIT License).

Provides a direct apples-to-apples baseline comparing full autoregressive ASR + text
matching against dedicated lightweight KWS architectures on the same clips & streams.
"""
from __future__ import annotations

import re
from typing import List, Tuple

import numpy as np
import torch
from rapidfuzz import fuzz
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

SUBWAY_PATTERNS = [
    "subway",
    "sub way",
    "ซับเวย์",
    "ซับเว",
    "ซับเวย",
    "ทรัพย์เวย์",
    "สับเวย์",
]

SAWASDEE_PATTERNS = [
    "สวัสดี",
    "หวัดดี",
    "สวัดดี",
    "sawasdee",
    "sawadee",
    "sawatdee",
]


def score_transcript(text: str) -> Tuple[float, float]:
    """Return continuous confidence scores in [0, 1] for (subway, sawasdee) from ASR text."""
    norm = re.sub(r"[^\w\u0E00-\u0E7F\s]", "", text.lower()).strip()
    if not norm:
        return 0.0, 0.0

    def match_score(patterns: List[str]) -> float:
        best = 0.0
        for p in patterns:
            if p in norm:
                return 1.0
            # Fuzzy partial ratio (penalize very short noisy outputs)
            if len(norm) >= max(3, len(p) - 2):
                s = fuzz.partial_ratio(p, norm) / 100.0
                # Apply sharper curve so partial noise like "someway" doesn't score near 1.0
                if s > best:
                    best = s
        # Remap fuzzy score: <=0.65 -> low confidence, >=0.85 -> high confidence
        return float(np.clip((best - 0.55) / 0.45, 0.0, 0.99))

    return match_score(SUBWAY_PATTERNS), match_score(SAWASDEE_PATTERNS)


class WhisperASRKeywordBaseline:
    """Full Whisper-tiny encoder-decoder ASR + fuzzy keyword matcher (MIT License)."""

    def __init__(self, model_id: str = "openai/whisper-tiny", device: str = "cuda"):
        self.model_id = model_id
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, torch_dtype=self.dtype
        ).to(self.device)
        self.model.eval()

    @property
    def total_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def predict_probs(self, wavs: np.ndarray, batch_size: int = 16) -> Tuple[np.ndarray, List[str]]:
        """wavs: [N, T] float32 16kHz -> probs: [N, 3] for [other, subway, sawasdee], transcripts."""
        n = len(wavs)
        probs = np.zeros((n, 3), dtype=np.float32)
        transcripts: List[str] = []

        for i in range(0, n, batch_size):
            batch = [wavs[j] for j in range(i, min(i + batch_size, n))]
            inputs = self.processor(
                batch,
                sampling_rate=16000,
                return_tensors="pt",
            ).to(self.device, dtype=self.dtype)

            with torch.no_grad():
                gen_ids = self.model.generate(
                    inputs["input_features"],
                    max_new_tokens=24,
                    do_sample=False,
                    task="transcribe",
                )
            texts = self.processor.batch_decode(gen_ids, skip_special_tokens=True)
            for k, txt in enumerate(texts):
                transcripts.append(txt.strip())
                p_sub, p_saw = score_transcript(txt)
                p_other = float(np.clip(1.0 - max(p_sub, p_saw), 0.0, 1.0))
                s = p_other + p_sub + p_saw + 1e-8
                probs[i + k] = [p_other / s, p_sub / s, p_saw / s]

        return probs, transcripts
