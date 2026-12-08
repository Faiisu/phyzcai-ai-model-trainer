# Audio KWS Technical Architecture & Concepts Reference

This reference explains **what each technical component is**, **how it works**, and **when to apply it** in commercial-safe Audio Keyword Spotting (KWS).

---

## 1. Whisper Encoder Extraction (Stripping Decoder & Softmax)

### What Whisper Normally Does (ASR)
Standard Whisper is an Encoder-Decoder Seq2Seq model:
- **Audio Encoder:** Converts an 80-bin log-mel spectrogram into contextual speech embeddings at 50 Hz (one vector every 20 ms).
- **Text Decoder + 51,865-token Softmax:** Autoregressively predicts text tokens one by one.

### What We Remove and Why
1. **Remove the Decoder + 51,865-token Vocabulary Softmax:** Autoregressive decoding is ~30–40x slower and hallucinates gibberish on fast, noisy, or code-switched phrases (e.g., transcribing Thai-accented `"Subway สวัสดีค่ะ"` into unrelated languages). Replacing the decoder with a tiny KWS head yields a single fast forward pass and continuous `0.0–1.0` detection probabilities.
2. **Short-Window Positional Embedding Slicing:** Whisper expects 30s (`3,000` mel frames → `1,500` encoder frames). For a `2.0s` KWS window (`200` mel frames → `100` encoder frames), slicing `encoder.embed_positions.weight[:100]` avoids padding 28s of silence, reducing compute and VRAM by **~15x** with exact mathematical equivalence for the first 2 seconds.

---

## 2. Frozen Backbone vs LoRA vs Full Fine-Tuning

| Strategy | What It Does | When to Use | Risk |
|---|---|---|---|
| **100% Frozen Encoder** *(Recommended for Synthetic Training)* | Locks all Whisper encoder weights (and keeps encoder in `.eval()` mode). Only trains layer-fusion weights + sequence head (~300K–700K params). | Training purely on synthetic TTS or small speaker sets. Preserves Whisper's 680,000-hour real human multilingual speech representations. | Slight ceiling if you later acquire thousands of real domain-specific speakers. |
| **Top-Layer LoRA (`r=8`)** | Freezes base weights and injects low-rank trainable matrices into top-2 encoder attention layers (`q_proj`, `v_proj`), mergeable before ONNX export. | When you have **diverse real human training audio** across many speakers and mics. | On synthetic-only TTS (especially low-voice Thai TTS), LoRA adapts attention toward TTS timbre and degrades real-world accuracy. |
| **Full Fine-Tuning** | Unfreezes all encoder parameters. | Large-scale real labeled speech corpora (thousands of hours/speakers). | Severe catastrophic forgetting on small or synthetic datasets. |

---

## 3. Learnable Weighted Multi-Layer Fusion (SUPERB Style)

- **What it is:** Instead of using only the final Transformer layer of the frozen encoder, extract hidden states from **every layer** (`L = 0 .. N`, shape `[L, B, T, D]`) and combine them with a learnable softmax weight vector `w = softmax(layer_weights)`.
- **Why it works:** Lower/middle layers retain fine-grained acoustic, phonetic, and tonal cues (vital for Thai tones and noisy speech), while upper layers encode semantic/lexical identity. Allowing the KWS head to weight all layers improves accuracy with virtually zero extra latency.

---

## 4. Sequence Modeling: BiGRU vs TCN vs Pooling Only

| Head Type | What It Is | Strengths | Weaknesses / When to Avoid |
|---|---|---|---|
| **BiGRU** *(Recommended for Multi-Word Phrases)* | Bidirectional Gated Recurrent Unit scanning the 100 time frames forward (`0→2s`) and backward (`2→0s`). | Connects start and end words regardless of speaking speed (`0.7s` vs `1.9s`); models word order (`"Subway"` before `"สวัสดี"`) cleanly; generalizes strongly from synthetic to real speech. | Slightly slower per step on GPU than pure Conv1d (~3 ms vs ~1.5 ms, still negligible for 250 ms streaming). |
| **TCN (Dilated Conv1d)** | Stacked 1D depthwise temporal convolutions with dilations (`1, 2`). | Fully parallel on GPU (very fast, ~1.5 ms) and simple ONNX graph. | Fixed receptive-field patterns can overfit to synthetic TTS cadence and lose accuracy on variable-speed real human speech. |
| **Attentive Stats Pooling Only** | Computes attention-weighted mean + standard deviation over frames without a sequence layer. | Very lightweight (~300K trainable params), strong on single keywords and co-occurrence. | Bag-of-frames representation cannot explicitly verify word order. |

---

## 5. Multi-Class Softmax vs Independent Multi-Label Sigmoid

- **Multi-Class Softmax (`CrossEntropyLoss`):** Enforces `sum(probs) = 1.0`. **Fails when two keywords appear in the same window** (e.g., `"Subway สวัสดี"` forces `subway` and `sawasdee` to suppress each other).
- **Independent Multi-Label Sigmoid (`BCEWithLogitsLoss`):** Each output logit passes through an independent `sigmoid(z) ∈ (0, 1)`.
  - Use **3 independent heads**: `[subway, sawasdee, subway_sawasdee]`.
  - A dedicated `subway_sawasdee` head trained with `[1, 0, 0]` (brand-only) and `[0, 1, 0]` (greeting-only) hard negatives directly learns the compound greeting sequence and eliminates false triggers when only one word appears in a long utterance.

---

## 6. Asymmetric Low-FN Focal BCE Loss & Knowledge Distillation

### Asymmetric Low-FN Focal BCE
Standard BCE treats False Positives and False Negatives equally. When **FN is costly** (e.g., missing a real employee greeting):
- Multiply positive loss by `pos_weight > 1` (`[2.4, 2.4, 3.2]`) to heavily penalize missed positives.
- Apply focal modulation `(1 - p_t)^gamma_neg` (`gamma_neg = 1.5`, `gamma_pos = 0.0`) on negatives so easy silence/background frames stop dominating gradients while hard phonetic negatives still receive full penalty.

### Logit-Level Knowledge Distillation (`base/small → tiny`)
- Run trained larger teachers (`Whisper-base` / `Whisper-small`) on the synthetic training set to obtain soft logits `z_t`.
- Train a smaller student (`Whisper-tiny + BiGRU`) using:
  `L = (1 - α) * L_hard(z_s, y) + α * T² * BCE(z_s / T, σ(z_t / T))` (`α = 0.45`, `T = 2.0`).
- **Why it works so well:** Teacher soft probabilities transfer rich inter-class uncertainty and acoustic similarity cues to the smaller encoder, often allowing the 18.8 MB student to match or beat the 43 MB teacher on ROC-AUC while running 2x faster on CPU.

---

## 7. Fused ONNX Export & Quantization Rules

1. **ONNX-Safe Real-Valued Conv1d STFT:** `torch.stft` uses complex tensors that complicate ONNX opset exports. Precomputing windowed cosine and sine DFT kernels as fixed `Conv1d` weight buffers produces mathematically identical power spectrograms using only real `Conv1d` + `MatMul` ops, fused directly inside one `.onnx` file taking raw `[B, 32000]` float32 audio.
2. **Soft Gain Normalization:**
   `wav_norm = clamp(wav / sqrt(mean(wav²) + floor) * 0.08, -1, 1)`
   - Stabilizes Whisper's relative log-mel dynamic range across quiet vs loud microphones.
   - **Caveat:** `floor = 1e-4` corresponds to `-40 dBFS`. Recordings quieter than `-40 dBFS` will not be boosted to target level unless upstream AGC is applied.
3. **FP16 vs Dynamic INT8:**
   - **FP16 ONNX (Recommended):** Keeps STFT `Conv` and normalization ops in FP32 while storing Transformer/head weights in FP16. Cuts disk/RAM size by **~50%** with **zero accuracy loss**.
   - **Dynamic INT8 (`quantize_dynamic`):** Quantizes `MatMul/Gemm` weights to 8-bit without activation calibration. **Breaks Whisper Transformer attention accuracy** — avoid unless using calibrated static QAT/PTQ verified on real GT.

---

## 8. Evaluation Metrics & Operating-Point Selection

| Metric | Formula / Meaning | When to Prioritize |
|---|---|---|
| **Precision** | `TP / (TP + FP)` — How often alerts are real. | Customer-facing wake words or alert systems where false alarms annoy users. |
| **Recall** | `TP / (TP + FN)` — Fraction of true events caught. | Compliance / greeting audits where missing a real greeting (FN) unfairly penalizes staff. |
| **F1 Score** | `2PR / (P + R)` — Equal balance of Precision & Recall. | Balanced general benchmark comparison. |
| **F2 Score** | `5PR / (4P + R)` — Weights Recall **2x** more than Precision. | **Low-FN / High-TP production tuning.** |
| **ROC-AUC / PR-AUC** | Threshold-independent ranking quality (`PR-AUC` is much stricter under class imbalance, e.g., 59 pos vs 995 neg). | Comparing model backbones fairly before choosing a deployment threshold. |
| **Recall @ Fixed FA/hr** | Continuous sliding-window recall at a fixed False Alarms per Hour budget. | Always-on microphone / CCTV stream deployment. |
