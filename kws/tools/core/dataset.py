"""PyTorch Dataset and manifest loaders for KWS clips and continuous audio streams."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from kws.tools.core.audio import load_audio, mix_at_snr, synthesize_store_noise
from kws.tools.core.paths import CLIP_SAMPLES, DATA_DIR, SAMPLE_RATE


def load_manifest(split: str) -> List[Dict]:
    path = DATA_DIR / f"manifest_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}. Run kws/tools/scripts/generate_dataset.py first.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_streams(split: str) -> List[Dict]:
    path = DATA_DIR / f"streams_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Streams manifest not found: {path}.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def preload_clips(records: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Load all clips in a manifest into a contiguous float32 array [N, CLIP_SAMPLES] and int64 labels."""
    n = len(records)
    wavs = np.zeros((n, CLIP_SAMPLES), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)
    for i, r in enumerate(records):
        w = load_audio(DATA_DIR / r["audio_path"], target_sr=SAMPLE_RATE)
        if len(w) >= CLIP_SAMPLES:
            wavs[i] = w[:CLIP_SAMPLES]
        else:
            wavs[i, : len(w)] = w
        labels[i] = int(r["label_id"])
    return wavs, labels


class InMemoryKWSClipDataset(Dataset):
    """Fast in-memory waveform dataset with optional light online time-shift/gain/noise augmentation."""

    def __init__(self, wavs: np.ndarray, labels: np.ndarray, augment: bool = False, seed: int = 42):
        self.wavs = wavs
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        w = self.wavs[idx].copy()
        y = int(self.labels[idx])
        if self.augment:
            # Random cyclic/zero-padded time shift up to +/- 180ms
            shift = int(self.rng.integers(-2880, 2881))
            if shift > 0:
                w = np.concatenate([np.zeros(shift, dtype=np.float32), w[:-shift]])
            elif shift < 0:
                w = np.concatenate([w[-shift:], np.zeros(-shift, dtype=np.float32)])
            # Random amplitude scaling
            gain = float(self.rng.uniform(0.7, 1.3))
            w = np.clip(w * gain, -1.0, 1.0)
            # Occasional light additive noise
            if self.rng.random() < 0.35:
                noise = self.rng.normal(0.0, float(self.rng.uniform(0.002, 0.015)), size=len(w)).astype(
                    np.float32
                )
                w = np.clip(w + noise, -1.0, 1.0)
        return torch.from_numpy(w), torch.tensor(y, dtype=torch.long)


class EmbeddingDataset(Dataset):
    """Fast tensor dataset for precomputed openWakeWord embeddings [N, T_emb, 96]."""

    def __init__(self, embs: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.embs = torch.from_numpy(embs.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.int64))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        x = self.embs[idx]
        if self.augment:
            # Small feature noise + temporal shift on embeddings
            x = x + 0.03 * torch.randn_like(x)
            if torch.rand(1).item() < 0.4:
                shift = int(torch.randint(-2, 3, (1,)).item())
                if shift != 0:
                    x = torch.roll(x, shifts=shift, dims=0)
        return x, self.labels[idx]


def slice_stream_windows(
    wav: np.ndarray,
    window_sec: float = 2.0,
    stride_sec: float = 0.25,
    sr: int = SAMPLE_RATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice a continuous audio stream into overlapping windows [W, window_samples] + center times."""
    win_n = int(round(window_sec * sr))
    hop_n = int(round(stride_sec * sr))
    if len(wav) < win_n:
        pad = np.zeros(win_n, dtype=np.float32)
        pad[: len(wav)] = wav
        return pad[None, :], np.array([window_sec / 2.0], dtype=np.float32)
    starts = np.arange(0, len(wav) - win_n + 1, hop_n, dtype=np.int64)
    windows = np.stack([wav[s : s + win_n] for s in starts], axis=0).astype(np.float32)
    centers = (starts + win_n / 2.0) / float(sr)
    return windows, centers.astype(np.float32)
