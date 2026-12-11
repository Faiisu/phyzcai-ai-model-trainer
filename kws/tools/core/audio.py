"""Audio I/O, preprocessing, log-mel features, and realistic store-noise augmentation."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.signal as spsig
import soundfile as sf
import torch
import torchaudio

from kws.tools.core.paths import CLIP_SAMPLES, SAMPLE_RATE


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load mono float32 waveform resampled to target_sr."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = spsig.resample_poly(wav, target_sr, sr).astype(np.float32)
    return np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def save_audio(path: str | Path, wav: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.clip(wav.astype(np.float32), -1.0, 1.0)
    sf.write(str(path), wav, sr, subtype="PCM_16")


def trim_silence(wav: np.ndarray, top_db: float = 30.0) -> np.ndarray:
    """Trim leading/trailing silence using frame RMS energy."""
    if len(wav) < 320:
        return wav
    frame_len = 320
    hop = 160
    n_frames = 1 + max(0, (len(wav) - frame_len) // hop)
    rms = np.array(
        [
            np.sqrt(np.mean(wav[i * hop : i * hop + frame_len] ** 2) + 1e-12)
            for i in range(n_frames)
        ]
    )
    peak = rms.max()
    if peak < 1e-5:
        return wav
    thr = peak * (10.0 ** (-top_db / 20.0))
    active = np.where(rms >= thr)[0]
    if len(active) == 0:
        return wav
    start = max(0, int(active[0] * hop) - 800)
    end = min(len(wav), int(active[-1] * hop + frame_len) + 800)
    return wav[start:end]


def rms_normalize(wav: np.ndarray, target_rms: float = 0.08) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav**2) + 1e-12))
    if rms < 1e-6:
        return wav
    out = wav * (target_rms / rms)
    peak = np.max(np.abs(out))
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out.astype(np.float32)


def speed_perturb(wav: np.ndarray, rate: float) -> np.ndarray:
    """Simple resampling-based speed/tempo perturbation (also slightly shifts pitch like real speakers)."""
    if abs(rate - 1.0) < 1e-3:
        return wav
    new_len = max(160, int(round(len(wav) / rate)))
    x_old = np.linspace(0.0, 1.0, len(wav), dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def synthesize_rir(rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize a lightweight realistic retail-room impulse response (RT60 in 0.15..0.55s)."""
    rt60 = float(rng.uniform(0.15, 0.55))
    rir_len = int(sr * min(rt60, 0.6))
    t = np.arange(rir_len, dtype=np.float32) / sr
    decay = np.exp(-6.9078 * t / rt60)
    ir = rng.normal(0.0, 1.0, size=rir_len).astype(np.float32) * decay
    # Direct path impulse + early reflections
    ir[0] = 1.0
    for _ in range(rng.integers(3, 8)):
        delay = int(rng.integers(int(0.004 * sr), min(rir_len - 1, int(0.05 * sr))))
        ir[delay] += float(rng.uniform(0.15, 0.45)) * (1 if rng.random() > 0.5 else -1)
    ir /= np.sqrt(np.sum(ir**2) + 1e-12)
    return ir.astype(np.float32)


def apply_rir(wav: np.ndarray, rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    ir = synthesize_rir(rng, sr=sr)
    wet = spsig.fftconvolve(wav, ir, mode="full")[: len(wav)]
    mix = float(rng.uniform(0.3, 0.85))
    out = (1.0 - mix) * wav + mix * wet
    peak = np.max(np.abs(out))
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out.astype(np.float32)


def synthesize_store_noise(
    n_samples: int,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
    profile: Optional[str] = None,
) -> np.ndarray:
    """Generate diverse synthetic store/cafe/ambient noise (pink, brown, HVAC hum, clatter)."""
    if profile is None:
        profile = str(rng.choice(["pink", "hvac", "cafeteria", "white_lowpass", "impulsive"]))

    white = rng.normal(0.0, 1.0, size=n_samples).astype(np.float32)

    if profile == "pink":
        # 1/f shaped noise via FFT
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
        spec = np.fft.rfft(white)
        scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
        noise = np.fft.irfft(spec * scale, n=n_samples).astype(np.float32)
    elif profile == "hvac":
        # Low-frequency rumble + 50Hz/100Hz Thailand mains hum + fan airflow
        b, a = spsig.butter(3, [40.0 / (sr / 2), 600.0 / (sr / 2)], btype="band")
        rumble = spsig.lfilter(b, a, white).astype(np.float32)
        t = np.arange(n_samples, dtype=np.float32) / sr
        hum = 0.25 * np.sin(2 * np.pi * 50.0 * t + rng.uniform(0, 2 * np.pi))
        hum += 0.12 * np.sin(2 * np.pi * 100.0 * t + rng.uniform(0, 2 * np.pi))
        noise = rumble + hum.astype(np.float32) + 0.15 * white
    elif profile == "cafeteria":
        # Band-limited speech-like envelope modulation (simulates distant crowd babble)
        b, a = spsig.butter(4, [250.0 / (sr / 2), 3400.0 / (sr / 2)], btype="band")
        band = spsig.lfilter(b, a, white).astype(np.float32)
        t = np.arange(n_samples, dtype=np.float32) / sr
        mod = (
            0.5
            + 0.25 * np.sin(2 * np.pi * rng.uniform(1.5, 4.5) * t + rng.uniform(0, 6.28))
            + 0.25 * np.sin(2 * np.pi * rng.uniform(4.5, 8.0) * t + rng.uniform(0, 6.28))
        )
        noise = (band * mod).astype(np.float32)
    elif profile == "impulsive":
        # Ambient pink + random kitchen/tray clinks & beeps
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
        noise = np.fft.irfft(
            np.fft.rfft(white) / np.maximum(freqs, 30.0) ** 0.5, n=n_samples
        ).astype(np.float32)
        noise = rms_normalize(noise, target_rms=0.05)
        n_clicks = int(rng.integers(1, max(2, int(n_samples / sr * 2) + 1)))
        for _ in range(n_clicks):
            pos = int(rng.integers(0, max(1, n_samples - 800)))
            dur = int(rng.integers(120, 700))
            tt = np.arange(dur, dtype=np.float32) / sr
            f0 = float(rng.uniform(800.0, 4200.0))
            burst = np.sin(2 * np.pi * f0 * tt) * np.exp(-tt * rng.uniform(25.0, 80.0))
            end = min(n_samples, pos + dur)
            noise[pos:end] += (burst[: end - pos] * float(rng.uniform(0.15, 0.6))).astype(np.float32)
    else:  # white_lowpass
        b, a = spsig.butter(3, rng.uniform(1800.0, 5500.0) / (sr / 2), btype="low")
        noise = spsig.lfilter(b, a, white).astype(np.float32)

    return rms_normalize(noise, target_rms=0.06)


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    sig_rms = float(np.sqrt(np.mean(signal**2) + 1e-12))
    noise_rms = float(np.sqrt(np.mean(noise**2) + 1e-12))
    if sig_rms < 1e-6 or noise_rms < 1e-6:
        return signal
    desired_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    mixed = signal + noise * (desired_noise_rms / noise_rms)
    peak = np.max(np.abs(mixed))
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32)


def place_in_window(
    wav: np.ndarray,
    window_samples: int = CLIP_SAMPLES,
    rng: Optional[np.random.Generator] = None,
    center: bool = False,
) -> np.ndarray:
    """Place waveform into fixed-length window with random or centered offset."""
    out = np.zeros(window_samples, dtype=np.float32)
    n = len(wav)
    if n >= window_samples:
        if center or rng is None:
            start = (n - window_samples) // 2
        else:
            start = int(rng.integers(0, n - window_samples + 1))
        return wav[start : start + window_samples].astype(np.float32)
    slack = window_samples - n
    if center or rng is None:
        offset = slack // 2
    else:
        offset = int(rng.integers(0, slack + 1))
    out[offset : offset + n] = wav
    return out


def pad_or_crop_tensor(wav: torch.Tensor, target_len: int = CLIP_SAMPLES) -> torch.Tensor:
    """Pad (right-zero) or center-crop a 1D or 2D [B, T] waveform tensor."""
    if wav.ndim == 1:
        t = wav.shape[0]
        if t < target_len:
            return torch.nn.functional.pad(wav, (0, target_len - t))
        if t > target_len:
            s = (t - target_len) // 2
            return wav[s : s + target_len]
        return wav
    t = wav.shape[-1]
    if t < target_len:
        return torch.nn.functional.pad(wav, (0, target_len - t))
    if t > target_len:
        s = (t - target_len) // 2
        return wav[..., s : s + target_len]
    return wav


class LogMelExtractor(torch.nn.Module):
    """ONNX-exportable real-valued log-mel extractor (16kHz, 40 mels, 25ms win, 10ms hop).

    Implemented with real Conv1d DFT kernels (no complex ops) so it exports cleanly to
    standard ONNX opset 17 and runs fused on both CPU and GPU.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 40,
        f_min: float = 20.0,
        f_max: float = 7600.0,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        n_freqs = n_fft // 2 + 1

        # Build windowed real & imaginary DFT kernels centered in n_fft
        win = torch.hann_window(win_length)
        pad_left = (n_fft - win_length) // 2
        win_padded = torch.zeros(n_fft)
        win_padded[pad_left : pad_left + win_length] = win

        t = torch.arange(n_fft, dtype=torch.float32)
        k = torch.arange(n_freqs, dtype=torch.float32).unsqueeze(1)
        angles = 2.0 * math.pi * k * t.unsqueeze(0) / float(n_fft)
        cos_k = (torch.cos(angles) * win_padded.unsqueeze(0)).unsqueeze(1)  # [F, 1, n_fft]
        sin_k = (torch.sin(angles) * win_padded.unsqueeze(0)).unsqueeze(1)  # [F, 1, n_fft]

        fb = torchaudio.functional.melscale_fbanks(
            n_freqs=n_freqs,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm="slaney",
            mel_scale="htk",
        )  # [F, M]

        self.register_buffer("cos_kernel", cos_k)
        self.register_buffer("sin_kernel", sin_k)
        self.register_buffer("mel_fb", fb)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] -> log_mel: [B, 1, n_mels, frames]."""
        x = wav.unsqueeze(1)  # [B, 1, T]
        pad = self.n_fft // 2
        x = torch.nn.functional.pad(x, (pad, pad))
        real = torch.nn.functional.conv1d(x, self.cos_kernel, stride=self.hop_length)
        imag = torch.nn.functional.conv1d(x, self.sin_kernel, stride=self.hop_length)
        power = real * real + imag * imag  # [B, F, frames]
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb).transpose(1, 2)  # [B, M, frames]
        log_mel = torch.log(mel.clamp(min=1e-6))
        mean = log_mel.mean(dim=-1, keepdim=True)
        std = log_mel.std(dim=-1, keepdim=True).clamp(min=1e-4)
        log_mel = (log_mel - mean) / std
        return log_mel.unsqueeze(1)


class SpecAugment(torch.nn.Module):
    """Lightweight time & frequency masking during training."""

    def __init__(
        self,
        freq_mask_param: int = 6,
        time_mask_param: int = 20,
        n_freq_masks: int = 2,
        n_time_masks: int = 2,
    ):
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 1, F, T]."""
        if not self.training:
            return x
        x = x.clone()
        b, _, f, t = x.shape
        for i in range(b):
            for _ in range(self.n_freq_masks):
                fw = int(torch.randint(0, min(self.freq_mask_param, f) + 1, (1,)).item())
                if fw > 0:
                    f0 = int(torch.randint(0, f - fw + 1, (1,)).item())
                    x[i, :, f0 : f0 + fw, :] = 0.0
            for _ in range(self.n_time_masks):
                tw = int(torch.randint(0, min(self.time_mask_param, t) + 1, (1,)).item())
                if tw > 0:
                    t0 = int(torch.randint(0, t - tw + 1, (1,)).item())
                    x[i, :, :, t0 : t0 + tw] = 0.0
        return x
