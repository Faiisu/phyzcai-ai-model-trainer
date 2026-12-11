"""Whisper Encoder v2 Multi-Label KWS (MIT License) with Frozen Multi-Layer Fusion & LoRA.

Key upgrades over v1:
  1. Multi-label outputs (2 independent logits: [subway, sawasdee]) -> trained with BCEWithLogitsLoss
     so compound greetings like "Subway สวัสดีค่ะ" activate BOTH keywords cleanly.
  2. Soft gain-invariant waveform normalization before Whisper mel extraction (handles far-field
     quiet retail mics without amplifying pure silence).
  3. Learnable weighted fusion across all Whisper encoder layers (preserves phonetic detail from
     mid-layers + semantic cues from top layers).
  4. Mode "frozen" (zero catastrophic forgetting of real human speech) or "lora" (rank-8 LoRA on
     top-2 encoder attention layers only, mergeable for zero-overhead ONNX export).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WhisperModel

from kws.tools.nets.whisper_kws import WhisperLogMelONNX


class LoRALinear(nn.Module):
    """Minimal mergeable LoRA wrapper (no external dependency, clean ONNX export after merge)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.lora_a.t() @ self.lora_b.t()) * self.scale

    def merge_to_linear(self) -> nn.Linear:
        with torch.no_grad():
            delta = (self.lora_b @ self.lora_a) * self.scale
            self.base.weight.add_(delta.to(self.base.weight.dtype))
        return self.base


class WhisperV2MultiLabelKWS(nn.Module):
    """Whisper-tiny or Whisper-base Encoder (MIT) + Multi-Layer Fusion + Multi-Label KWS Head."""

    def __init__(
        self,
        model_id: str = "openai/whisper-tiny",
        mode: str = "frozen",  # "frozen" or "lora"
        lora_rank: int = 8,
        lora_top_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.model_id = model_id
        self.mode = mode
        self.mel = WhisperLogMelONNX()
        whisper = WhisperModel.from_pretrained(model_id, use_kernels=False)
        self.encoder = whisper.encoder
        del whisper

        # Freeze entire pretrained Whisper encoder first to preserve real-speech knowledge
        for p in self.encoder.parameters():
            p.requires_grad = False

        # Optionally inject lightweight LoRA into top-k encoder layers (q_proj, v_proj)
        if mode == "lora":
            n_layers = len(self.encoder.layers)
            for layer in self.encoder.layers[max(0, n_layers - lora_top_layers) :]:
                layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, rank=lora_rank, alpha=lora_rank * 2)
                layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, rank=lora_rank, alpha=lora_rank * 2)

        hidden = self.encoder.config.d_model  # 384 (tiny) or 512 (base)
        n_states = len(self.encoder.layers) + 1
        self.layer_weights = nn.Parameter(torch.zeros(n_states))

        # Per-keyword attentive pooling heads (independent attention focus for "subway" vs "sawasdee"!)
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # 2 independent attention queries: query 0 focuses on "subway", query 1 focuses on "sawasdee"
        self.attn_subway = nn.Sequential(nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1))
        self.attn_sawasdee = nn.Sequential(nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1))

        # Stats pooling (weighted mean + weighted std -> 512 dim) -> independent binary classifier
        self.head_subway = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self.head_sawasdee = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def merge_lora(self) -> None:
        """Merge LoRA adapters into base Linear layers for zero-overhead ONNX export."""
        for layer in self.encoder.layers:
            if isinstance(layer.self_attn.q_proj, LoRALinear):
                layer.self_attn.q_proj = layer.self_attn.q_proj.merge_to_linear()
            if isinstance(layer.self_attn.v_proj, LoRALinear):
                layer.self_attn.v_proj = layer.self_attn.v_proj.merge_to_linear()

    @staticmethod
    def _attentive_stats_pool(h: torch.Tensor, attn_net: nn.Module) -> torch.Tensor:
        w = torch.softmax(attn_net(h), dim=1)  # [B, T, 1]
        mean = (h * w).sum(dim=1)
        var = ((h - mean.unsqueeze(1)) ** 2 * w).sum(dim=1).clamp(min=1e-5)
        std = torch.sqrt(var)
        return torch.cat([mean, std], dim=-1)  # [B, 2*D]

    def _encode_all_layers(self, input_features: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.encoder.conv1(input_features))
        h = F.gelu(self.encoder.conv2(h))
        h = h.permute(0, 2, 1)  # [B, T', D]
        seq_len = h.shape[1]
        pos_emb = self.encoder.embed_positions.weight[:seq_len].unsqueeze(0)
        h = h + pos_emb.to(dtype=h.dtype, device=h.device)
        h = F.dropout(h, p=self.encoder.dropout, training=self.training)

        states = [h]
        for layer in self.encoder.layers:
            layer_out = layer(h, attention_mask=None, layer_head_mask=None)
            h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
            states.append(h)
        states[-1] = self.encoder.layer_norm(states[-1])

        stacked = torch.stack(states, dim=0)  # [L, B, T', D]
        lw = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        return (stacked * lw).sum(dim=0)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] float32 -> logits: [B, 2] for [subway, sawasdee]."""
        # Soft gain normalization: brings quiet far-field speech up without blowing up pure silence
        rms = torch.sqrt(wav.pow(2).mean(dim=-1, keepdim=True) + 1e-4)
        wav_norm = (wav / rms * 0.08).clamp(-1.0, 1.0)

        feats = self.mel(wav_norm)
        if self.training:
            b, f, t = feats.shape
            for i in range(b):
                fw = int(torch.randint(0, 11, (1,)).item())
                if fw > 0:
                    f0 = int(torch.randint(0, f - fw + 1, (1,)).item())
                    feats[i, f0 : f0 + fw, :] = 0.0
                tw = int(torch.randint(0, 24, (1,)).item())
                if tw > 0:
                    t0 = int(torch.randint(0, t - tw + 1, (1,)).item())
                    feats[i, :, t0 : t0 + tw] = 0.0

        h = self._encode_all_layers(feats)
        h = self.proj(h)
        p_sub = self._attentive_stats_pool(h, self.attn_subway)
        p_saw = self._attentive_stats_pool(h, self.attn_sawasdee)
        logit_sub = self.head_subway(p_sub)
        logit_saw = self.head_sawasdee(p_saw)
        return torch.cat([logit_sub, logit_saw], dim=-1)  # [B, 2]
