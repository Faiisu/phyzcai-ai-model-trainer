"""Whisper v3 Sequential 3-Head Multi-Label KWS (MIT License).

Built specifically around frozen Whisper encoders (tiny / base / small) with:
  1. Soft gain-invariant waveform normalization (handles far-field store mics).
  2. Learnable weighted fusion across all frozen Whisper encoder layers.
  3. Sequential temporal context block ("tcn": multi-scale dilated depthwise Conv1d,
     or "bigru": 1-layer BiGRU) to explicitly model word order ("Subway" -> "สวัสดี").
  4. Three independent attentive-stats-pooling binary heads:
       logit[0]: has_subway
       logit[1]: has_sawasdee
       logit[2]: has_subway_sawasdee  (dedicated compound sequential phrase head!)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WhisperModel

from kws.tools.nets.whisper_kws import WhisperLogMelONNX


class DilatedTemporalConvBlock(nn.Module):
    """Lightweight multi-scale temporal Conv1d block for sequence order modeling (ONNX-clean)."""

    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.dw1 = nn.Conv1d(dim, dim, kernel_size=5, padding=2, dilation=1, groups=dim)
        self.dw2 = nn.Conv1d(dim, dim, kernel_size=5, padding=4, dilation=2, groups=dim)
        self.pw = nn.Conv1d(dim * 2, dim, kernel_size=1)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D]."""
        xt = x.transpose(1, 2)  # [B, D, T]
        c1 = F.gelu(self.dw1(xt))
        c2 = F.gelu(self.dw2(xt))
        out = self.pw(torch.cat([c1, c2], dim=1)).transpose(1, 2)
        return self.norm(x + self.drop(out))


class AttentiveStatsHead(nn.Module):
    """Per-target attentive mean+std pooling -> single binary logit."""

    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: [B, T, D] -> [B, 1]."""
        w = torch.softmax(self.attn(h), dim=1)
        mean = (h * w).sum(dim=1)
        var = ((h - mean.unsqueeze(1)) ** 2 * w).sum(dim=1).clamp(min=1e-5)
        stats = torch.cat([mean, torch.sqrt(var)], dim=-1)
        return self.mlp(stats)


class WhisperV3SequentialKWS(nn.Module):
    """Frozen Whisper Encoder (tiny/base/small, MIT) + Temporal Context + 3-Head KWS."""

    def __init__(
        self,
        model_id: str = "openai/whisper-base",
        head_type: str = "tcn",  # "tcn" or "bigru"
        proj_dim: int = 256,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.model_id = model_id
        self.head_type = head_type
        self.mel = WhisperLogMelONNX()

        whisper = WhisperModel.from_pretrained(model_id, use_kernels=False)
        self.encoder = whisper.encoder
        del whisper

        # Keep Whisper encoder 100% frozen so real Thai+EN human speech knowledge stays intact
        for p in self.encoder.parameters():
            p.requires_grad = False

        hidden = self.encoder.config.d_model
        n_states = len(self.encoder.layers) + 1
        self.layer_weights = nn.Parameter(torch.zeros(n_states))

        self.proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if head_type == "tcn":
            self.seq_block = nn.Sequential(
                DilatedTemporalConvBlock(proj_dim, dropout=dropout),
                DilatedTemporalConvBlock(proj_dim, dropout=dropout),
            )
            self.bigru = None
        elif head_type == "bigru":
            self.seq_block = None
            self.bigru = nn.GRU(
                proj_dim,
                proj_dim // 2,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.gru_norm = nn.LayerNorm(proj_dim)
            self.gru_drop = nn.Dropout(dropout)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

        # 3 dedicated heads: [subway, sawasdee, subway_sawasdee]
        self.head_subway = AttentiveStatsHead(proj_dim, dropout=dropout)
        self.head_sawasdee = AttentiveStatsHead(proj_dim, dropout=dropout)
        self.head_compound = AttentiveStatsHead(proj_dim, dropout=dropout)

    def _encode_all_layers(self, input_features: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.encoder.conv1(input_features))
        h = F.gelu(self.encoder.conv2(h))
        h = h.permute(0, 2, 1)  # [B, T', D]
        seq_len = h.shape[1]
        pos_emb = self.encoder.embed_positions.weight[:seq_len].unsqueeze(0)
        h = h + pos_emb.to(dtype=h.dtype, device=h.device)

        states = [h]
        for layer in self.encoder.layers:
            layer_out = layer(h, attention_mask=None, layer_head_mask=None)
            h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
            states.append(h)
        states[-1] = self.encoder.layer_norm(states[-1])

        stacked = torch.stack(states, dim=0)
        lw = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        return (stacked * lw).sum(dim=0)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] float32 -> logits: [B, 3] for [subway, sawasdee, subway_sawasdee]."""
        rms = torch.sqrt(wav.pow(2).mean(dim=-1, keepdim=True) + 1e-4)
        wav_norm = (wav / rms * 0.08).clamp(-1.0, 1.0)

        feats = self.mel(wav_norm)
        if self.training:
            b, f, t = feats.shape
            for i in range(b):
                fw = int(torch.randint(0, 12, (1,)).item())
                if fw > 0:
                    f0 = int(torch.randint(0, f - fw + 1, (1,)).item())
                    feats[i, f0 : f0 + fw, :] = 0.0
                tw = int(torch.randint(0, 26, (1,)).item())
                if tw > 0:
                    t0 = int(torch.randint(0, t - tw + 1, (1,)).item())
                    feats[i, :, t0 : t0 + tw] = 0.0

        stacked = self._encode_states_frozen(feats)  # [L, B, T', D] (encoder frozen, zero grad)
        lw = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        h = (stacked * lw).sum(dim=0)  # layer_weights receives exact gradients!
        return self._head_forward(h)

    def _encode_states_frozen(self, input_features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = F.gelu(self.encoder.conv1(input_features))
            h = F.gelu(self.encoder.conv2(h))
            h = h.permute(0, 2, 1)
            seq_len = h.shape[1]
            pos_emb = self.encoder.embed_positions.weight[:seq_len].unsqueeze(0)
            h = h + pos_emb.to(dtype=h.dtype, device=h.device)
            states = [h]
            for layer in self.encoder.layers:
                layer_out = layer(h, attention_mask=None, layer_head_mask=None)
                h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                states.append(h)
            states[-1] = self.encoder.layer_norm(states[-1])
            stacked = torch.stack(states, dim=0)
        return stacked

    def _head_forward(self, h: torch.Tensor) -> torch.Tensor:
        h = self.proj(h)
        if self.seq_block is not None:
            h = self.seq_block(h)
        else:
            g, _ = self.bigru(h)
            h = self.gru_norm(h + self.gru_drop(g))
        l_sub = self.head_subway(h)
        l_saw = self.head_sawasdee(h)
        l_cmp = self.head_compound(h)
        return torch.cat([l_sub, l_saw, l_cmp], dim=-1)
