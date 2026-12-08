---
name: audio-kws
description: >-
  Build, fine-tune, quantize, and evaluate commercial-safe open-source Audio
  Keyword Spotting (KWS) models for single keywords and multi-word/code-switched
  phrases (e.g., Thai + English) using synthetic TTS data and frozen real-world
  ground truth. Use this skill when the user wants to detect spoken keywords or
  phrases from audio/streams, compare KWS architectures, minimize False
  Negatives (FN) or False Alarms, or export low-resource ONNX audio detectors.
---

# Audio Keyword Spotting (KWS) Playbook

Build production-ready, **100% commercial-safe (MIT / Apache-2.0)** audio keyword detectors that transfer cleanly from **synthetic TTS training data** to **real noisy microphone recordings**, without leaking or training on real ground truth.

---

## 1. Architecture Selection Matrix (What Each Model Is & When to Use It)

| Model Pattern | What It Is | Commercial License | Best Fit / When to Use | Avoid When |
|---|---|---|---|---|
| **Frozen Whisper-base Encoder + BiGRU + Multi-Label Head (FP16 ONNX)** | Pretrained multilingual Whisper-base encoder (decoder removed) with learnable multi-layer fusion, BiGRU sequence layer, and independent sigmoid heads (~43 MB FP16, ~3.4 ms GPU / ~23 ms CPU). | **MIT** | **Default choice for real-world accuracy + low FN**, especially with synthetic-only or scarce real data, multilingual/code-switched speech, and tonal languages (e.g., Thai + English). | Strict <5 MB microcontroller/MCU targets. |
| **Distilled Frozen Whisper-tiny + BiGRU (FP16 ONNX)** | Frozen Whisper-tiny encoder trained via logit knowledge distillation from `Whisper-base`/`small` teachers (~18.8 MB FP16, ~3.1 ms GPU / ~11.5 ms CPU). | **MIT** | **Best Edge / CPU / low-resource trade-off**: near-identical AUC & recall to `Whisper-base` at less than half the size and 2x faster CPU latency. | Need maximum standalone accuracy on very subtle single tonal words without a larger teacher. |
| **Frozen Whisper + LoRA (Top Layers)** | Adds low-rank adapters (`r=8`) into upper attention layers while keeping lower layers frozen. | **MIT** | When you have **diverse real human training recordings** (hundreds of real speakers) to adapt acoustic features. | Training ONLY on small-voice synthetic TTS (LoRA overfits to TTS timbre and hurts real-speech generalization). |
| **End-to-End Lightweight CNNs (`MatchboxNet`, `BC-ResNet`)** | Tiny 1D/2D depthwise-separable CNNs trained from scratch on log-mel spectrograms (~1.2–1.6 MB ONNX, ~1.3 ms CPU). | **MIT / Apache-2.0** | Ultra-constrained CPU/MCU deployment **when you have large real human audio datasets** (thousands of real speakers). | Synthetic-only or low-speaker training (severe sim-to-real collapse on real mics). |
| **openWakeWord (Frozen Speech Embedding + Custom Head)** | Google `speech_embedding` ONNX backbone (English-trained) + custom PyTorch classifier head (~3 MB total ONNX). **Never ship pre-trained CC-BY-NC wake words.** | **Apache-2.0** *(custom head only)* | Fast English-only isolated wake-word baselines. | Tonal/non-English phrases (e.g., Thai) or fast continuous retail speech. |
| **Full Autoregressive Whisper ASR + Fuzzy Match** | Full encoder-decoder speech-to-text transcription + string/fuzzy matching (~72 MB, ~43 ms+ GPU). | **MIT** | Long-form multi-topic transcription where exact transcript text is required. | Low-latency KWS or fast/noisy code-switched phrases (40x slower, high miss rate from garbled transcripts). |

For deep technical explanations of every component, read [references/architecture-and-concepts.md](./references/architecture-and-concepts.md).

---

## 2. End-to-End Technical Workflow

### Step 1: Generate Commercial-Safe Synthetic Data (Synthetic-to-Real Design)
*Goal: Prevent the model from memorizing TTS voice timbre and simulate real far-field retail/room acoustics.*

1. **Choose commercially permissive TTS engines:**
   - Thai: `VIZINTZOR/VachanaTTS` (**MIT**, 4 voices: `th_f_1`, `th_f_2`, `th_m_1`, `th_m_2`).
   - English: `hexgrad/Kokoro-82M` (**Apache-2.0**, 10+ US/UK voices).
2. **Cover code-switching & natural phrasing:**
   - Include native Thai compounds (`"ซับเวย์สวัสดี"`, `"ซับเวย์สวัสดีค่ะ"`) **plus** cross-engine stitched utterances (English Kokoro `"Subway"` crossfaded directly into Thai VachanaTTS `"สวัสดีค่ะ"`).
   - Verify G2P/phonemizer output before bulk generation (e.g., `vachanatts.th_phonemizer.phonemizer`).
3. **Apply domain randomization with tonal-language safeguards:**
   - **Pitch shift (tone-safe):** Keep pitch shift gentle (**`±1.2 semitones` max**, ~25% probability) for tonal languages like Thai. Heavy shifts (`±3.5 semitones`) distort lexical tones and inflate false positives on standalone words.
   - **Speed perturbation:** `0.90x – 1.38x` to match fast real-world deliveries (`0.7s – 1.8s` clips).
   - **Far-field mic & room simulation:** Random bandpass EQ (`120–380 Hz` to `2.0–6.8 kHz`), synthetic Room Impulse Response (RIR, RT60 `0.15–0.55s`), soft AGC clipping (`tanh`), store ambient noise (`hvac`, `cafeteria`, `impulsive`, `pink`) down to **`-2.5 dB` SNR**, and **overlapping background speech** mixed directly onto 25% of positive greetings.
4. **Construct Multi-Label targets + Hard Compound Negatives:**
   - Assign independent binary labels `[y_word1, y_word2, y_compound]`:
     - Full phrase (`"Subway สวัสดี"`) → `[1, 1, 1]`
     - Word 1 only (`"ซับเวย์หนึ่งร้อยบาท"`) → `[1, 0, 0]` *(prevents compound false triggers)*
     - Word 2 only (`"สวัสดีค่ะ"`) → `[0, 1, 0]` *(prevents compound false triggers)*
     - Phonetic hard negatives (`"สบายดี"`, `"someway"`, `"highway"`), overlapping chatter, truncated VAD fragments, and pure noise → `[0, 0, 0]`.

Reference implementation: [generate_dataset_v35.py](../../../kws/scripts/generate_dataset_v35.py).

### Step 2: Strip Whisper Decoder & Build a Frozen Multi-Layer KWS Model
*Goal: Keep Whisper's 680,000-hour real-speech representations intact while running 15–40x faster.*

1. **Discard the Decoder and 51,865-token Softmax completely.** Load only `WhisperModel.from_pretrained(..., use_kernels=False).encoder`.
2. **Slice positional embeddings to the short window:** For a `2.0s` clip (`32,000` samples at 16 kHz → `200` mel frames → `100` encoder frames), slice `embed_positions.weight[:seq_len]` instead of zero-padding to 30s (`1,500` frames). This cuts compute & VRAM by **~15x**.
3. **Freeze 100% of encoder weights** (keep `model.encoder.eval()` during training so dropout does not drift) when training on synthetic data.
4. **Add Learnable Weighted Multi-Layer Fusion (SUPERB style):** Compute a learnable softmax-weighted sum over all encoder layer outputs (`layer 0 .. N`). Lower/mid layers preserve fine phonetic/tonal cues; top layers preserve word-level semantics.
5. **Add a Sequential Temporal Layer + Independent Sigmoid Heads:**
   - Use **BiGRU** over encoder frames (preferred over fixed-kernel TCN because BiGRU handles arbitrary speaking speeds from `0.7s` to `2.0s` while preserving word order).
   - Attach **independent Attentive Stats Pooling (weighted mean + weighted std) → MLP → 1 logit per target**.
   - **Never use multi-class Softmax** when multiple target words can co-occur in the same window — use independent **Sigmoid** outputs.

Reference implementation: [whisper_v3.py](../../../kws/models/whisper_v3.py).

### Step 3: Optimize Loss for Business Priority (Low-FN vs Balanced) & Distill
*Goal: Align training loss and checkpoint selection with real-world error costs.*

- **Balanced KWS:** Standard `BCEWithLogitsLoss` with mild positive weighting (`1.5–2.2`) and light label smoothing (`0.03`).
- **Low-FN / High-TP Priority (when missing a real greeting hurts more than extra FPs):**
  - Use **Asymmetric Low-FN Focal BCE** (`pos_weight = [2.4, 2.4, 3.2]`, `gamma_neg = 1.5`, `gamma_pos = 0.0`) so missed positives incur heavy gradients while easy background negatives are down-weighted.
  - Select the best checkpoint using **synthetic validation F2 score** (2x Recall weight) — never touch real GT for checkpoint selection.
- **Knowledge Distillation for Edge/CPU (`base → tiny`):**
  - Cache teacher soft logits from `Whisper-base` (or `base + small`) on the synthetic training set.
  - Train `Whisper-tiny + BiGRU` with `loss = (1 - α) * L_hard + α * T² * BCE(z_s/T, σ(z_t/T))` (`α = 0.45–0.50`, `T = 2.0`).

Reference implementation: [run_v35_benchmark.py](../../../kws/scripts/run_v35_benchmark.py).

### Step 4: Export Fused ONNX & Quantize Safely to FP16
*Goal: Produce a single self-contained `.onnx` taking raw 16 kHz float32 waveforms with minimal size and zero accuracy drop.*

1. **Fuse preprocessing into the ONNX graph:** Implement Whisper 80-mel STFT using **real-valued `Conv1d` cosine/sine DFT kernels** (avoiding complex ops in `torch.stft`) + **Soft Gain Normalization** (`wav / sqrt(mean(wav²) + floor) * 0.08`).
   - *Important audio-floor caveat:* A floor of `1e-4` (`-40 dBFS`) protects pure silence from blowing up, but will NOT amplify ultra-quiet distant mics (`< -40 dBFS`). Apply upstream AGC or lower the floor if target mics record below `-40 dBFS`.
2. **Disable custom CUDA kernels before export:** Load HF models with `use_kernels=False` (and replace custom CUDA GELU ops with `nn.GELU()`) so CPU/ONNX tracing succeeds cleanly.
3. **Quantize to FP16 (NOT Dynamic INT8):**
   - Convert with `onnxruntime.transformers.float16.convert_float_to_float16(..., keep_io_types=True)` while keeping `Conv`, `LayerNormalization`, `ReduceMean`, `Pow`, `Sqrt`, `Log`, `Div`, `Softmax`, `Clip` in FP32.
   - This cuts model size **~50%** (`82 MB → 43 MB` for `base`, `35 MB → 18.8 MB` for `tiny`) with **0.000 F1 degradation**.
   - **Avoid naive Dynamic INT8 (`quantize_dynamic`) on Whisper Transformers:** uncalibrated INT8 destroys attention outlier channels and severely degrades accuracy.

### Step 5: Evaluate Strictly on Frozen Real Ground Truth
*Goal: Measure honest real-world performance without leakage.*

1. **Frozen GT Rule:** Real ground truth (`kws/data/ground_truth/`) is **read-only**. Never train on it, never distill on it, never pick checkpoints on it.
2. **Sliding-Window Inference:** Resample audio to 16 kHz mono; center clips `≤ 2.0s` and slide `2.0s` windows with **`stride = 0.25s`** on longer clips/streams (dense stride prevents fast phrases from being cut across window edges). Aggregate max probability per utterance or debounced triggers (`cooldown = 1.5s`) on continuous streams.
3. **Report Full Confusion Matrix & Multiple Operating Points:**
   - Always report **`F1, F2, TP, FP, FN, TN, Precision, Recall, ROC-AUC, PR-AUC`**.
   - Provide explicit operating points (`Best F1`, `Best F2`, `Recall ≥ 90%`, `Recall ≥ 95%`, and `Recall @ Fixed FA/hr` for streams) so the product owner chooses the exact FN/FP trade-off.
   - Verify metrics **directly from the exported FP16 `.onnx` file**, not only PyTorch checkpoints.

### Step 6: Run Data-Centric Error & Audio Quality Audit
*Goal: Distinguish model limitations from corrupted/ultra-quiet mic recordings.*

1. Measure **Cross-Model FN Overlap** across multiple model sizes/versions on the real GT positives.
2. Compare acoustic telemetry (**duration, RMS dBFS, peak amplitude**) of consistently missed clips vs consistently detected clips.
3. If the exact same clips fail across all architectures and show abnormal RMS (`< -40 dBFS`) or garbled audio, flag them for **upstream mic/AGC fixes or GT label review** instead of endlessly tuning the model.

See verified numbers and pitfalls in [references/empirical-lessons.md](./references/empirical-lessons.md).

---

## 3. Validation Checklist (Verify Before Declaring Done)

- [ ] **Commercial License Audit:** Every TTS engine, pretrained encoder, and dataset is verified permissive (MIT / Apache-2.0 / BSD) — zero `CC-BY-NC` weights shipped.
- [ ] **Zero GT Leakage:** Confirm `kws/data/ground_truth/` appears in zero training/validation manifests.
- [ ] **ONNX Parity Verified:** Re-run real GT evaluation directly through `onnxruntime` on `model_fp16.onnx` and confirm F1/F2 matches PyTorch within `±0.005`.
- [ ] **Latency & Size Profiled:** Measure single-window (`[1, 32000]`) ONNXRuntime GPU and CPU (4-thread) latency and total `.onnx` MB.
- [ ] **Artifacts & MLflow Logged:** Save deploy package (`model_fp16.onnx` + `deploy.json`) under `kws/runs/best_deploy/`, markdown report under `kws/reports/`, and metrics under MLflow experiment `kws-benchmark`.
