"""Whisper-tiny Encoder + Attention-Pooling KWS Head (MIT License).

Uses ONLY the Whisper-tiny audio encoder (~8.2M params, decoder discarded) with
short-window positional embedding slicing (2.0s -> 100 frames instead of 30s -> 1500 frames),
making inference ~15x faster while keeping Whisper's native Thai + English representations.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from transformers import WhisperModel


class WhisperLogMelONNX(nn.Module):
    """ONNX-safe Whisper 80-bin log10-mel extractor (matches WhisperFeatureExtractor)."""

    def __init__(self, sample_rate: int = 16000, n_fft: int = 400, hop_length: int = 160, n_mels: int = 80):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        n_freqs = n_fft // 2 + 1

        win = torch.hann_window(n_fft)
        t = torch.arange(n_fft, dtype=torch.float32)
        k = torch.arange(n_freqs, dtype=torch.float32).unsqueeze(1)
        angles = 2.0 * math.pi * k * t.unsqueeze(0) / float(n_fft)
        cos_k = (torch.cos(angles) * win.unsqueeze(0)).unsqueeze(1)
        sin_k = (torch.sin(angles) * win.unsqueeze(0)).unsqueeze(1)

        fb = torchaudio.functional.melscale_fbanks(
            n_freqs=n_freqs,
            f_min=0.0,
            f_max=8000.0,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm="slaney",
            mel_scale="slaney",
        )
        self.register_buffer("cos_kernel", cos_k)
        self.register_buffer("sin_kernel", sin_k)
        self.register_buffer("mel_fb", fb)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, 32000] -> input_features: [B, 80, 200] matching Whisper normalization."""
        x = wav.unsqueeze(1)
        pad = self.n_fft // 2
        x = F.pad(x, (pad, pad))
        real = F.conv1d(x, self.cos_kernel, stride=self.hop_length)
        imag = F.conv1d(x, self.sin_kernel, stride=self.hop_length)
        power = real * real + imag * imag  # [B, 201, T_frames]
        # Drop last frame like OpenAI Whisper (32000 / 160 = 200 frames)
        power = power[:, :, :-1]
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb).transpose(1, 2)  # [B, 80, 200]
        log_spec = torch.log10(mel.clamp(min=1e-10))
        max_val = log_spec.amax(dim=(1, 2), keepdim=True)
        log_spec = torch.maximum(log_spec, max_val - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec


class WhisperEncoderKWS(nn.Module):
    """Whisper-tiny Encoder (~8.2M params, MIT) + Attention-Pooling KWS Head."""

    def __init__(
        self,
        model_id: str = "openai/whisper-tiny",
        num_classes: int = 3,
        dropout: float = 0.2,
        freeze_encoder: bool = False,
    ):
        super().__init__()
        self.model_id = model_id
        self.mel = WhisperLogMelONNX()
        whisper = WhisperModel.from_pretrained(model_id)
        self.encoder = whisper.encoder
        del whisper

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        hidden = self.encoder.config.d_model  # 384 for whisper-tiny
        self.attn = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )

    def _encode_short(self, input_features: torch.Tensor) -> torch.Tensor:
        """Run Whisper encoder without requiring 30s zero-padding (15x faster for 2s clips)."""
        h = F.gelu(self.encoder.conv1(input_features))
        h = F.gelu(self.encoder.conv2(h))
        h = h.permute(0, 2, 1)  # [B, T', D]
        seq_len = h.shape[1]
        pos_emb = self.encoder.embed_positions.weight[:seq_len].unsqueeze(0)
        h = h + pos_emb.to(dtype=h.dtype, device=h.device)
        h = F.dropout(h, p=self.encoder.dropout, training=self.training)
        for layer in self.encoder.layers:
            layer_out = layer(h, attention_mask=None, layer_head_mask=None)
            h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
        h = self.encoder.layer_norm(h)
        return h

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] float32 -> logits: [B, num_classes]."""
        feats = self.mel(wav)
        if self.training:
            # Light SpecAugment on Whisper mel during training
            b, f, t = feats.shape
            for i in range(b):
                fw = int(torch.randint(0, 9, (1,)).item())
                if fw > 0:
                    f0 = int(torch.randint(0, f - fw + 1, (1,)).item())
                    feats[i, f0 : f0 + fw, :] = 0.0
                tw = int(torch.randint(0, 21, (1,)).item())
                if tw > 0:
                    t0 = int(torch.randint(0, t - tw + 1, (1,)).item())
                    feats[i, :, t0 : t0 + tw] = 0.0
        h = self._encode_short(feats)  # [B, T', 384]
        w = torch.softmax(self.attn(h), dim=1)
        pooled = (h * w).sum(dim=1)
        return self.classifier(pooled)
