---
license: mit
library_name: onnx
pipeline_tag: audio-classification
language:
  - th
  - en
tags:
  - keyword-spotting
  - kws
  - whisper
  - bigru
  - onnx
  - fp16
  - thai
  - audio
  - common-voice
---

# subway-greeting-kws

Commercial-safe (**MIT License**) Audio Keyword Spotting (KWS) ONNX models that detect the code-switched Thai/English greeting **`"Subway สวัสดี"`** and the standalone word **`"สวัสดี"`** (plus an independent `"subway"` probability) in noisy retail store audio. **Private.**

Up to v4, no real store recordings were used for training. **v5 is the first version fine-tuned on real store audio**; it is tested on a store recording date that was held out from training.

## Recommended: `v5/soup3` (tag `v5`)

Same architecture and I/O as v4 (Whisper-base encoder frozen + BiGRU + 3 sigmoid heads, **43.3 MB FP16 ONNX**, 3.41 ms GPU / 23.2 ms CPU with 4 threads). It is a drop-in replacement for v4.

- **Training:** warm-started from `v4/soup3`, fine-tuned 6 epochs at lr 1e-4 on the v4 data plus real in-store audio. Weights are the uniform average of 3 seeds.
- **Real store audio added (train only):**
  - store recordings from 2026-11-01, 11-02, 11-20 and 11-22: 296 utterances (26 greetings), including the 20 clips used to fine-tune the MOSS ASR model;
  - 39 deployment clips from 2026-12-11 that v4 fired on, labelled by listening: 19 real greetings and 20 false alarms (12 background noise, 8 other speech).
- **Held-out test set:** all 758 store utterances recorded on **2026-11-23** (33 `"Subway สวัสดี"`, 41 containing `"สวัสดี"`). They were not used for training, checkpoint selection or thresholds.
- **Thresholds:** chosen on the validation split (synthetic data plus held-out Common Voice speakers), as for v4.

### Recommended decision rule

Trigger the greeting when **two consecutive windows** (stride 0.25 s) both have `probs[2] >= 0.95`, then apply a 2 s cooldown.

Why this rule:

- v4 with a single-window threshold of 0.93 fired on background noise and quiet chatter in the store: on the 39 labelled deployment clips, 20 of 39 alerts were false.
- To test v5 fairly on those clips, a separate v5 was trained **without** them. With this rule it kept 18 of 19 greetings and raised 1 false alarm out of 20 (precision 0.49 → 0.95).
- Single-window alternative: `probs[2] >= 0.927` (validation balanced-F1 threshold).

### v5 vs v4 on the held-out store date 2026-11-23

| | v4/soup3 | **v5/soup3** |
| :--- | :--- | :--- |
| `subway_sawasdee` PR-AUC / ROC-AUC | 0.927 / 0.9925 | **0.992 / 0.9995** |
| `subway_sawasdee` at the validation threshold (TP / FP / FN, F1) | 29 / 2 / 4, 0.906 | **31 / 1 / 2, 0.954** |
| `sawasdee` PR-AUC | 0.835 | **0.967** |
| `sawasdee` at the validation threshold (TP / FP / FN, F1) | 32 / 13 / 9, 0.744 | **39 / 13 / 2, 0.839** |
| Streaming, single window 0.93 (TP / FP / FN) | 29 / 3 / 4 | **32 / 2 / 1** |
| Streaming, 2 consecutive windows ≥ 0.95 (TP / FP / FN) | 27 / 1 / 6 (avg of 3 at 0.95) | **31 / 0 / 2** |

On the 39 labelled deployment clips:

| model, rule | greetings kept (of 19) | false alarms (of 20) |
| :--- | ---: | ---: |
| v4, single window 0.93 | 19 | 20 |
| v5 trained without these clips, single window 0.93 | 19 | 14 |
| v5 trained without these clips, 2 consecutive windows ≥ 0.95 | 18 | 1 |

### v5 known limits

- The 39 deployment clips are all places where **v4** fired. They show that v5 avoids v4's false alarms, but not whether v5 makes new false alarms elsewhere. Measure the false-alarm rate on new deployment data.
- All real audio comes from one store and one microphone setup. Other stores or microphones may behave differently.
- The test date has 33 greetings, so a difference of one or two clips is within noise.

## Previous version: `v4/soup3` (tag `v4`)

Thresholds and results below are v4's own, measured on all 1,054 store recordings (59 `"Subway สวัสดี"`, 67 containing `"สวัสดี"`), none of which v4 was trained on.

Whisper-base encoder (frozen) + BiGRU + 3 sigmoid heads, **43.3 MB FP16 ONNX**, 3.46 ms GPU / 22.6 ms CPU (4 threads).

- **Training data:** v3.5 synthetic TTS plus **real human Thai speech from Common Voice 17.0 (CC0)**: 138 real `"สวัสดี"` utterances and about 5,000 non-greeting utterances from more than 1,500 speakers.
- **Training:** warm-started from `v3.5/base_bigru` and fine-tuned at a low learning rate (2e-4, 8 epochs).
- **Model soup:** the published weights are the uniform average of 3 training seeds, which gives more stable real-world results than any single seed.
- **Thresholds:** chosen on the v4 validation split (synthetic data plus held-out Common Voice speakers), **not** on the store recordings.

| Head | Operating point (threshold) | F1 | F2 | TP | FP | FN | Precision | Recall | ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `subway_sawasdee` (59 pos) | Balanced (`0.930`) | **0.922** | 0.908 | 53 | **3** | 6 | 0.946 | 0.898 | 0.9919 |
| `subway_sawasdee` (59 pos) | Low-FN (`0.795`) | 0.894 | **0.917** | 55 | 9 | **4** | 0.859 | 0.932 | 0.9919 |
| `sawasdee` (67 pos) | Balanced (`0.850`) | **0.717** | 0.751 | 52 | 26 | 15 | 0.667 | 0.776 | 0.9722 |
| `sawasdee` (67 pos) | Low-FN (`0.600`) | 0.563 | 0.741 | 63 | 94 | 4 | 0.401 | 0.940 | 0.9722 |

### v4 vs v3.5 on the same recordings (thresholds from the v4 validation split, balanced F1)

| Model | `"สวัสดี"` AUC | `"สวัสดี"` F1 (TP / FP) | `"Subway สวัสดี"` AUC | `"Subway สวัสดี"` F1 (TP / FP) | `"สวัสดี"` said alone: scores (8 clips) |
| :--- | ---: | :--- | ---: | :--- | :--- |
| `v3.5/base_bigru` | 0.954 | 0.535 (58 / 92) | 0.993 | 0.828 (53 / 16) | 0.09 to 0.95 |
| **`v4/soup3`** | **0.972** | **0.717** (52 / 26) | 0.992 | **0.922** (53 / **3**) | **0.64 to 0.97** |

### Known limits

- Only 8 real clips contain `"สวัสดี"` said alone, so that result rests on little data.
- The `"สวัสดี"` head still fires on some short single-word utterances (for example "ใช่" or "โอเค"). For the greeting, prefer the `subway_sawasdee` head.
- Most remaining `subway_sawasdee` misses are very quiet clips (below -40 dBFS) that every model version has missed.
- Results vary between training seeds (`"สวัสดี"` F1 from 0.57 to 0.75 for a single seed), which is why v4 ships the averaged model.

## Previous version: `v3.5` (tag `v3.5`, synthetic-only training)

| variant | backbone / size (FP16 ONNX) | All 59 Real GT (Best F2) | Clean 55 GT (Best F2) | ORT GPU | ORT CPU (4T) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `v3.5/base_bigru` | Frozen Whisper-base + BiGRU (43.3 MB) | F2 0.8833 (TP 53/59, FN 6, FP 11, AUC 0.9929) | F2 0.9298 (TP 53/55, FN 2, FP 12) | 3.40 ms | 22.85 ms |
| `v3.5/tiny_distilled_bigru` | Frozen Whisper-tiny + BiGRU, distilled (18.8 MB) | F2 0.8911 (TP 54/59, FN 5, FP 13, AUC 0.9947) | F2 0.9266 (TP 53/55, FN 2, FP 13) | 3.14 ms | 11.46 ms |

v3.5 thresholds (`subway_sawasdee`): base `0.9245` (Low-FN) / `0.9400` (Balanced); tiny `0.8875` / `0.9400`. For edge or CPU-only devices, `v3.5/tiny_distilled_bigru` is still the small model; a v4 tiny model is not released yet.

Benchmark hardware: RTX 4000 Ada (CUDA EP) and 4-thread CPU EP, batch 1, 2.0 s window (32,000 samples at 16 kHz mono), sliding stride 0.25 s.

## Input / Output Spec (all versions)

- **Input:** `audio`, `float32[batch, 32000]` (mono 16 kHz waveform in `[-1.0, 1.0]`; Whisper 80-mel STFT and soft gain normalization are fused inside the ONNX graph).
- **Output:** `logits`, `float32[batch, 3]`. Apply element-wise **`sigmoid`** (independent multi-label, **not** softmax):
  - `probs[0]`: `subway`
  - `probs[1]`: `sawasdee`
  - `probs[2]`: `subway_sawasdee` (recommended trigger for the greeting)
- Each variant's `deploy.json` lists its thresholds and metrics.
- For audio longer than 2 s, slide the window with a 0.25 s stride and take the max probability per head.

## Download & Inference

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

onnx_path = hf_hub_download(
    repo_id="faiisu/subway-greeting-kws",
    filename="v5/soup3/model_fp16.onnx",
    revision="v5",
)
sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

# wav_2s: float32 numpy array of shape (1, 32000) at 16 kHz mono
logits = sess.run(None, {"audio": wav_2s})[0][0]
p_subway, p_sawasdee, p_both = 1.0 / (1.0 + np.exp(-logits))
if p_both >= 0.927:   # single window; for a live stream use the 2-window rule below
    print(f"Detected 'Subway สวัสดี' (score={p_both:.3f})")
elif p_sawasdee >= 0.810:
    print(f"Detected 'สวัสดี' (score={p_sawasdee:.3f})")
```

## Deployment on a live microphone stream

How to feed the model from a microphone so the input matches what it was trained and evaluated on.
Items marked ⚠️ cause false alarms (FP) when they are wrong.

### Steps

1. **Capture.** Use 48 kHz if the microphone supports it (the same rate as the real store recordings; it divides exactly to 16 kHz). Mix to mono float32 in `[-1, 1]`. If you can, turn off OS or device AGC, noise suppression and echo cancellation.
2. **Gain.** Keep `input_gain = 1.0`. The model is nearly insensitive to loudness (scores barely change between 0.25x and 4x gain). Raising the gain only risks clipping, which distorts the audio.
3. **Resample to 16 kHz.**
   - ⚠️ Use an anti-aliased resampler, equivalent to `scipy.signal.resample_poly(x, 1, 3)` (the one used in training). Never take every 3rd sample.
   - ⚠️ When you resample in small chunks (for example 20 ms), the filter must keep its state across chunks: use `soxr.ResampleStream` or `scipy.signal.resample_poly` on an overlapping buffer. A stateless per-chunk resample adds a click at every chunk boundary.
4. **Ring buffer.** Keep at least 2 s of 16 kHz audio. Do not score until the buffer is full.
5. **Window and stride.** Every **0.25 s**, take the **latest 2.0 s** (32,000 samples) as `float32[1, 32000]`. Use float32 input even with the FP16 model. Do not normalize, pre-emphasize or compute mel features yourself: they are inside the ONNX graph.
6. **Score.**
   - ⚠️ The output is **logits**: apply `sigmoid` before comparing with a threshold. Comparing a raw logit with `0.93` is the same as a probability threshold of 0.72.
   - ⚠️ For the greeting, use **only `probs[2]` (`subway_sawasdee`)**. Do not use the max over heads or the `subway` head; both give many false alarms.
7. **Decide.** v5: trigger when **two consecutive windows** both have `probs[2] >= 0.95`. Then apply a **cooldown of about 2 s** (one window length) so one greeting is reported once. (v4: single window `probs[2] >= 0.93`.)
8. **Optional VAD.** The model was not trained behind a VAD. A Silero VAD gate is only a coarse extra filter; at `0.1` it passes almost everything. Something between 0.3 and 0.5 is more typical, but that range has not been measured with this model.

```python
import numpy as np, onnxruntime as ort, soxr

SR_IN, SR, WIN, HOP = 48000, 16000, 32000, 4000           # 2.0 s window, 0.25 s stride
sess = ort.InferenceSession("v5/soup3/model_fp16.onnx", providers=["CPUExecutionProvider"])  # or OpenVINO EP
THR, N_CONSEC = 0.95, 2                                    # v5 rule: 2 consecutive windows >= 0.95
rs = soxr.ResampleStream(SR_IN, SR, 1, dtype="float32")   # stateful, anti-aliased
buf, since, cooldown_until, t, run = np.zeros(0, np.float32), 0, 0.0, 0.0, 0

def on_audio_chunk(chunk_48k_mono: np.ndarray):           # float32 in [-1, 1], any chunk length
    global buf, since, cooldown_until, t, run
    x = rs.resample_chunk(chunk_48k_mono)
    buf = np.concatenate([buf, x])[-8 * SR:]; since += len(x); t += len(x) / SR
    while since >= HOP:                                    # one decision per 0.25 s of new audio
        since -= HOP
        end = len(buf) - since                             # window ends at this hop
        if end < WIN:
            continue                                       # buffer not yet 2 s long
        p = 1 / (1 + np.exp(-sess.run(None, {"audio": buf[end - WIN:end][None]})[0][0]))
        t_end = t - since / SR
        run = run + 1 if p[2] >= THR else 0                # consecutive windows above threshold
        if run >= N_CONSEC and t_end >= cooldown_until:
            cooldown_until, run = t_end + 2.0, 0
            print(f"greeting detected at {t_end:.2f}s score={p[2]:.3f}")
```

### Expected behaviour (sliding windows, stride 0.25 s, 1,054 real store clips with 1 s of silence padding, 59 greetings)

| model + rule | TP | FP | FN |
| :--- | ---: | ---: | ---: |
| `v3.5/base_bigru`, single window, `0.9245` | 56 | 23 | 3 |
| **`v4/soup3`, single window, `0.93`** | **55** | **5** | **4** |
| `v4/soup3`, average of last 3 windows, `0.95` | 51 | 2 | 8 |

v5 is measured on the held-out store date 2026-11-23 only (758 clips, 33 greetings), because the other dates were used to train it:

| model + rule | TP | FP | FN |
| :--- | ---: | ---: | ---: |
| `v4/soup3`, single window, `0.93` | 29 | 3 | 4 |
| `v5/soup3`, single window, `0.93` | 32 | 2 | 1 |
| **`v5/soup3`, 2 consecutive windows, `0.95`** | **31** | **0** | **2** |

- The score of one window depends on where the window starts: on quiet background audio, a window shifted by only 10 ms can jump by up to 0.37.
- A single-window rule can therefore fire on an isolated spike. Averaging the last 3 windows (threshold `0.95`, chosen on the validation split) removes such spikes, but misses a few more greetings and adds about 0.5 s of latency.
- These numbers come from padded clips, not a continuous store stream. Measure the false-alarm rate per hour on the target device.

### Checking a deployment

1. On the device, record the exact 16 kHz audio that is fed to the model, together with the score of every window, for 1 to 2 minutes.
2. Run the same ONNX file on that audio with ONNX Runtime on another machine.
3. Compare the scores:
   - If they match within about 0.01, the runtime (for example OpenVINO) and the preprocessing are correct, and any remaining false alarms come from the model or the threshold.
   - If they do not match, check steps 3 and 6 first.

## License & Data

- **MIT License** (commercial use permitted). Built on the `openai/whisper-base` and `openai/whisper-tiny` encoders (MIT) with custom BiGRU 3-head classifiers.
- Synthetic training audio: `VIZINTZOR/VachanaTTS` (MIT) and `hexgrad/Kokoro-82M` (Apache-2.0).
- v4 adds real speech from **Mozilla Common Voice 17.0 Thai (CC0-1.0, public domain)**, obtained via the Hugging Face copy `fsicoli/common_voice_17_0`.
- v4 and earlier: no real store audio was used in training.
- v5 is fine-tuned on in-store recordings and deployment clips owned by the operator; no audio is included in this repository.
