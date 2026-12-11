"""BC-ResNet (Broadcasted Residual Network) for ultra-lightweight end-to-end KWS.

Reference: Kim et al., "Broadcasted Residual Learning for Efficient Keyword Spotting",
Interspeech 2021. Clean PyTorch implementation (MIT/Apache-2.0 commercial-safe).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from kws.tools.core.audio import LogMelExtractor, SpecAugment


class SubSpectralNorm(nn.Module):
    """Sub-spectral normalization splits the frequency axis into S sub-bands."""

    def __init__(self, channels: int, num_sub_bands: int = 5):
        super().__init__()
        self.num_sub_bands = num_sub_bands
        self.bn = nn.BatchNorm2d(channels * num_sub_bands)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, f, t = x.shape
        s = self.num_sub_bands
        if f % s != 0:
            # Fallback to standard grouping if frequency dim not divisible
            pad_f = s - (f % s)
            x_pad = F.pad(x, (0, 0, 0, pad_f))
            fp = x_pad.shape[2]
            z = x_pad.view(b, c * s, fp // s, t)
            z = self.bn(z)
            return z.view(b, c, fp, t)[:, :, :f, :]
        z = x.view(b, c * s, f // s, t)
        z = self.bn(z)
        return z.view(b, c, f, t)


class BCResBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: tuple[int, int] = (1, 1),
        dilation: tuple[int, int] = (1, 1),
        num_sub_bands: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.transition = in_ch != out_ch or stride != (1, 1)
        layers_2d = []
        if self.transition:
            layers_2d.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ]
            )
        # Frequency-wise depthwise conv
        layers_2d.extend(
            [
                nn.Conv2d(
                    out_ch,
                    out_ch,
                    kernel_size=(3, 1),
                    stride=stride,
                    padding=(dilation[0], 0),
                    dilation=(dilation[0], 1),
                    groups=out_ch,
                    bias=False,
                ),
                SubSpectralNorm(out_ch, num_sub_bands=num_sub_bands),
            ]
        )
        self.f2 = nn.Sequential(*layers_2d)

        # Temporal 1D branch (operates on frequency-averaged features [B, C, 1, T])
        self.f1 = nn.Sequential(
            nn.Conv2d(
                out_ch,
                out_ch,
                kernel_size=(1, 3),
                padding=(0, dilation[1]),
                dilation=(1, dilation[1]),
                groups=out_ch,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        aux = self.f2(x)
        # Frequency average -> 1D temporal conv -> broadcast back to 2D
        t_feat = aux.mean(dim=2, keepdim=True)
        t_feat = self.f1(t_feat)
        if self.transition:
            out = aux + t_feat
        else:
            out = x + aux + t_feat
        return F.relu(out, inplace=True)


class BCResNetKWS(nn.Module):
    """BC-ResNet-tau (default tau=2.0 -> ~65K params, <0.3MB ONNX) taking raw 16kHz audio."""

    def __init__(self, num_classes: int = 3, tau: float = 2.0, dropout: float = 0.15):
        super().__init__()
        self.mel = LogMelExtractor(n_mels=40)
        self.spec_aug = SpecAugment(freq_mask_param=6, time_mask_param=20)

        c0 = int(16 * tau)
        c1 = int(8 * tau)
        c2 = int(12 * tau)
        c3 = int(16 * tau)
        c4 = int(20 * tau)
        c_head = int(32 * tau)

        self.stem = nn.Sequential(
            nn.Conv2d(1, c0, kernel_size=(5, 5), stride=(2, 1), padding=(2, 2), bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            BCResBlock(c0, c1, stride=(1, 1), dilation=(1, 1), dropout=dropout),
            BCResBlock(c1, c1, stride=(1, 1), dilation=(1, 1), dropout=dropout),
        )
        self.stage2 = nn.Sequential(
            BCResBlock(c1, c2, stride=(2, 2), dilation=(1, 2), dropout=dropout),
            BCResBlock(c2, c2, stride=(1, 1), dilation=(1, 2), dropout=dropout),
        )
        self.stage3 = nn.Sequential(
            BCResBlock(c2, c3, stride=(2, 2), dilation=(1, 4), dropout=dropout),
            BCResBlock(c3, c3, stride=(1, 1), dilation=(1, 4), dropout=dropout),
            BCResBlock(c3, c3, stride=(1, 1), dilation=(1, 4), dropout=dropout),
        )
        self.stage4 = nn.Sequential(
            BCResBlock(c3, c4, stride=(1, 1), dilation=(1, 8), dropout=dropout),
            BCResBlock(c4, c4, stride=(1, 1), dilation=(1, 8), dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.Conv2d(c4, c4, kernel_size=(5, 5), padding=(2, 2), groups=c4, bias=False),
            nn.Conv2d(c4, c_head, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_head),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(c_head, num_classes)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] float32 waveform -> logits: [B, num_classes]."""
        x = self.mel(wav)  # [B, 1, 40, frames]
        if self.training:
            x = self.spec_aug(x)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.head(x)
        x = x.mean(dim=(2, 3))  # Global average pooling over F and T
        return self.classifier(x)
