"""openWakeWord-style KWS model: frozen Google speech_embedding + custom PyTorch head.

Commercial-safe usage:
  - Uses ONLY the feature extraction pipeline (`melspectrogram.onnx` + `embedding_model.onnx`,
    Apache-2.0 lineage) and a brand-new classifier head trained from scratch on our dataset.
  - Does NOT load or ship any of openWakeWord's CC-BY-NC-SA pre-trained wake-word models.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from kws.tools.core.paths import CACHE_DIR


class OpenWakeWordFeatureExtractor:
    """Extracts 96-dim Google speech_embedding sequences from 16kHz float32 waveforms."""

    def __init__(self, device: str = "gpu"):
        from openwakeword.utils import AudioFeatures

        oww_dir = CACHE_DIR / "openwakeword"
        self.mel_path = oww_dir / "melspectrogram.onnx"
        self.emb_path = oww_dir / "embedding_model.onnx"
        if not self.mel_path.exists() or not self.emb_path.exists():
            raise FileNotFoundError(
                f"openWakeWord ONNX feature models not found in {oww_dir}. "
                "Download melspectrogram.onnx and embedding_model.onnx first."
            )
        self.device = device
        self.af = AudioFeatures(
            melspec_model_path=str(self.mel_path),
            embedding_model_path=str(self.emb_path),
            sr=16000,
            ncpu=4,
            inference_framework="onnx",
            device=device,
        )

    @property
    def backbone_onnx_mb(self) -> float:
        return round(
            (self.mel_path.stat().st_size + self.emb_path.stat().st_size) / (1024 * 1024), 3
        )

    def embed_batch(self, wavs_float32: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """wavs_float32: [N, 32000] in [-1, 1] -> embeddings: [N, T_emb, 96] float32."""
        pcm16 = np.clip(wavs_float32 * 32767.0, -32768, 32767).astype(np.int16)
        embs = self.af.embed_clips(pcm16, batch_size=batch_size, ncpu=1)
        return np.asarray(embs, dtype=np.float32)


class AttentionPool1d(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, D]."""
        w = torch.softmax(self.attn(x), dim=1)
        return (x * w).sum(dim=1)


class OpenWakeWordHead(nn.Module):
    """Lightweight GRU + Attention-Pooling KWS head on top of [B, T_emb, 96] embeddings."""

    def __init__(
        self,
        input_dim: int = 96,
        hidden_dim: int = 128,
        num_classes: int = 3,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            hidden_dim,
            hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.pool = AttentionPool1d(hidden_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        """emb: [B, T_emb, 96] -> logits: [B, num_classes]."""
        x = self.proj(self.norm(emb))
        x, _ = self.gru(x)
        x = self.pool(x)
        return self.classifier(x)
