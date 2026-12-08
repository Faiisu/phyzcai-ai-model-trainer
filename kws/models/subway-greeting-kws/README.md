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
---

# subway-greeting-kws

Commercial-safe (**MIT License**) Audio Keyword Spotting (KWS) ONNX models for detecting the code-switched Thai/English greeting **`"Subway สวัสดี"`** (plus independent `"subway"` and `"สวัสดี"` probabilities) in noisy retail store audio. **Private.**

Trained **100% on synthetic TTS audio** (`VIZINTZOR/VachanaTTS` MIT + `hexgrad/Kokoro-82M` Apache-2.0) with **zero real store recordings** used in training, validation, or distillation, and evaluated zero-shot on **1,054 frozen real store recordings**.

## Versions (`v3.5`)

| tag | variant | backbone / size (FP16 ONNX) | All 59 Real GT (Best F2) | Clean 55 GT (Best F2) | RMS ≥ -40 dB (52 pos, Best F2) | ORT GPU | ORT CPU (4T) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v3.5** | `v3.5/base_bigru` *(Best Overall + Low-FN)* | Frozen Whisper-base + BiGRU (**43.3 MB**) | F2 **0.8833** (TP 53/59, FN 6, FP 11, AUC 0.9929) | F2 **0.9298** (TP **53/55**, **FN 2**, FP 12, R **96.4%**) | F2 **0.9245** (TP **49/52**, **FN 3**, FP 8, R **94.2%**) | 3.40 ms | 22.85 ms |
| **v3.5** | `v3.5/tiny_distilled_bigru` *(Best Edge / CPU)* | Frozen Whisper-tiny + BiGRU, distilled (**18.8 MB**) | F2 **0.8911** (TP **54/59**, **FN 5**, FP 13, AUC **0.9947**) | F2 **0.9266** (TP **53/55**, **FN 2**, FP 13, R **96.4%**, AUC **0.9974**) | F2 0.9108 (TP 49/52, FN 3, FP 12, R 94.2%) | **3.14 ms** | **11.46 ms** |

Benchmark hardware: RTX 4000 Ada (CUDA EP) & 4-thread CPU EP, batch 1, `onnxruntime-gpu 1.32.0`, 2.0s window (`32,000` samples @ 16 kHz mono), sliding stride `0.25s`.

## Input / Output Spec

- **Input:** `audio` — `float32[batch, 32000]` (mono 16 kHz waveform in `[-1.0, 1.0]`; Whisper 80-mel STFT and soft gain normalization are fused inside the ONNX graph).
- **Output:** `logits` — `float32[batch, 3]`. Apply element-wise **`sigmoid`** (independent multi-label, **not** softmax):
  - `probs[0]`: `subway`
  - `probs[1]`: `sawasdee`
  - **`probs[2]`: `subway_sawasdee` (recommended primary trigger)**
- **Recommended thresholds (`probs[2]`):**
  - `base_bigru`: `0.9245` (Low-FN F2) / `0.8050` (Ultra-Low-FN ~95% Recall) / `0.9400` (Balanced F1)
  - `tiny_distilled_bigru`: `0.8875` (Low-FN F2) / `0.7250` (Ultra-Low-FN ~95% Recall) / `0.9400` (Balanced F1)

## Download & Inference

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

onnx_path = hf_hub_download(
    repo_id="faiisu/subway-greeting-kws",
    filename="v3.5/base_bigru/model_fp16.onnx",
    revision="v3.5",
)
sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

# wav_2s: float32 numpy array of shape (1, 32000) at 16 kHz mono
logits = sess.run(None, {"audio": wav_2s})[0][0]
p_subway, p_sawasdee, p_both = 1.0 / (1.0 + np.exp(-logits))
if p_both >= 0.9245:
    print(f"Detected 'Subway สวัสดี' (score={p_both:.3f})")
```

## License

- **MIT License** (commercial use permitted). Built on `openai/whisper-base` & `openai/whisper-tiny` encoders (MIT) with custom BiGRU 3-head classifiers trained on synthetic audio from `VIZINTZOR/VachanaTTS` (MIT) and `hexgrad/Kokoro-82M` (Apache-2.0).
- Real store audio recordings are **not** included.
