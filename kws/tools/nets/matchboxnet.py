"""MatchboxNet-style 1D Depthwise Separable Conv KWS (commercial-safe PyTorch).

Reference: Majumdar & Ginsburg (NVIDIA), "MatchboxNet: 1D Time-Channel Separable
Convolutional Neural Network Architecture for Speech Commands Recognition", Interspeech 2020.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from kws.tools.core.audio import LogMelExtractor, SpecAugment


class TCSConv1d(nn.Module):
    """Time-Channel Separable 1D Convolution (depthwise temporal + pointwise)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
            groups=in_ch,
            bias=False,
        )
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.pw(self.dw(x)))


class MatchboxBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        repeats: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.res = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        layers = []
        for r in range(repeats):
            c_in = in_ch if r == 0 else out_ch
            layers.append(TCSConv1d(c_in, out_ch, kernel_size=kernel_size))
            if r < repeats - 1:
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Dropout(dropout))
        self.body = nn.Sequential(*layers)
        self.act = nn.Sequential(nn.ReLU(inplace=True), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.res(x))


class MatchboxNetKWS(nn.Module):
    """MatchboxNet-3x2x64 taking raw 16kHz waveform [B, T] -> logits [B, num_classes]."""

    def __init__(self, num_classes: int = 3, channels: int = 64, dropout: float = 0.2):
        super().__init__()
        self.mel = LogMelExtractor(n_mels=40)
        self.spec_aug = SpecAugment(freq_mask_param=6, time_mask_param=20)

        self.prolog = nn.Sequential(
            nn.Conv1d(40, 128, kernel_size=11, stride=2, padding=5, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            MatchboxBlock(128, channels, kernel_size=13, repeats=2, dropout=dropout),
            MatchboxBlock(channels, channels, kernel_size=15, repeats=2, dropout=dropout),
            MatchboxBlock(channels, channels, kernel_size=17, repeats=2, dropout=dropout),
        )
        self.epilog = nn.Sequential(
            TCSConv1d(channels, 128, kernel_size=29, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.mel(wav)  # [B, 1, 40, T]
        if self.training:
            x = self.spec_aug(x)
        x = x.squeeze(1)  # [B, 40, T]
        x = self.prolog(x)
        x = self.blocks(x)
        x = self.epilog(x)
        x = x.mean(dim=-1)
        return self.classifier(x)
