"""DistilHuBERT + SUPERB Weighted-Layer Attention-Pooling KWS Head (Apache-2.0 License).

Uses `ntu-spml/distilhubert` (~23.5M params, Apache-2.0): a lightweight distilled
self-supervised speech encoder operating directly on raw 16kHz waveforms.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class DistilHuBERTKWS(nn.Module):
    """DistilHuBERT (Apache-2.0) + learnable layer weights + attention-pooling KWS head."""

    def __init__(
        self,
        model_id: str = "ntu-spml/distilhubert",
        num_classes: int = 3,
        dropout: float = 0.2,
        freeze_feature_extractor: bool = True,
    ):
        super().__init__()
        self.model_id = model_id
        self.backbone = AutoModel.from_pretrained(model_id, use_kernels=False)
        # Ensure standard PyTorch GELU for clean CPU/ONNX export (no CUDA-only kernel ops)
        if hasattr(self.backbone, "feature_extractor"):
            for conv_layer in self.backbone.feature_extractor.conv_layers:
                if hasattr(conv_layer, "activation"):
                    conv_layer.activation = nn.GELU()
        if freeze_feature_extractor and hasattr(self.backbone, "freeze_feature_encoder"):
            self.backbone.freeze_feature_encoder()

        hidden = self.backbone.config.hidden_size  # 768
        num_layers = self.backbone.config.num_hidden_layers + 1  # 3 for DistilHuBERT
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attn = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(256),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] float32 raw waveform -> logits: [B, num_classes]."""
        # Zero-mean unit-variance per clip as expected by HuBERT/Wav2Vec2 models
        mean = wav.mean(dim=-1, keepdim=True)
        std = wav.std(dim=-1, keepdim=True).clamp(min=1e-4)
        wav_norm = (wav - mean) / std

        out = self.backbone(input_values=wav_norm, output_hidden_states=True)
        stacked = torch.stack(out.hidden_states, dim=0)  # [L, B, T', D]
        w_l = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        h = (stacked * w_l).sum(dim=0)  # [B, T', D]

        h = self.proj(h)
        w_t = torch.softmax(self.attn(h), dim=1)
        pooled = (h * w_t).sum(dim=1)
        return self.classifier(pooled)
