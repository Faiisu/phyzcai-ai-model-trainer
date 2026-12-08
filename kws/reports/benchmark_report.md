# KWS Model Architecture Benchmark Report (`"subway"` & `"สวัสดี"`)

All evaluated models and synthetic TTS generators are **100% open-source and commercially usable (MIT / Apache-2.0)**.

## 1. Dataset & Evaluation Protocol
- **TTS Generators:** Thai `VIZINTZOR/VachanaTTS (MIT)` | English `hexgrad/Kokoro-82M (Apache-2.0)`
- **Speaker-Disjoint Split:** Train voices never appear in Val or Frozen Golden Test.
  - Train speakers: TH `['th_f_1', 'th_m_1']`, EN `['af_heart', 'af_bella', 'af_nicole', 'af_sarah', 'am_adam', 'am_echo']`
  - Val speakers: TH `['th_f_2', 'th_m_2']`, EN `['af_alloy', 'af_nova', 'am_liam']`
  - Frozen Golden Test speakers: TH `['th_f_2', 'th_m_2']`, EN `['af_jessica', 'af_sky', 'am_eric', 'am_fenrir']`
- **Clip Set (2.0s @ 16kHz):** Train `2400` | Val `450` | Golden Test `600` (includes hard negatives like *someway, highway, สบายดี, สวรรค์* + store ambient noise + RIR)
- **Continuous Stream Set:** Val `10 min` (30 events, threshold calibration only) | Frozen Golden Test `30 min` (60 events, sliding window stride 0.25s)

## 2. Overall Leaderboard (Ranked by Primary Score)

| Rank | Model | Primary Score | Clip Macro F1 | Hard-Neg FPR | Stream R@0 FA/hr | Stream R@2 FA/hr | Stream Mean R(0-6FA) | Size (MB) | GPU Lat (ms) | CPU ORT (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `matchboxnet` (MatchboxNet-3x2x64 (1D SepConv CNN)) | **0.7696** | 0.8975 | 0.270 | 0.4167 | 0.5833 | 0.6417 | 1.57 | 2.06 | 1.30 |
| 2 | `bc_resnet` (BC-ResNet-2 (End-to-End 2D/1D CNN)) | **0.7213** | 0.8385 | 0.330 | 0.4334 | 0.6000 | 0.6042 | 1.20 | 3.65 | 2.07 |
| 3 | `whisper_tiny_kws` (Whisper-tiny Encoder + KWS Head) | **0.6401** | 0.9304 | 0.160 | 0.2167 | 0.2167 | 0.3499 | 32.62 | 3.57 | 7.43 |
| 4 | `openwakeword_head` (openWakeWord (Frozen Embed + GRU Head)) | **0.6142** | 0.8576 | 0.150 | 0.2334 | 0.2334 | 0.3709 | 2.99 | 1.52 | 25.34 |
| 5 | `distilhubert_kws` (DistilHuBERT + KWS Head) | **0.5156** | 0.9062 | 0.150 | 0.0000 | 0.1667 | 0.1250 | 90.56 | 2.95 | 54.72 |
| 6 | `whisper_tiny_asr` (Whisper-tiny Full ASR + Fuzzy Match) | **0.3400** | 0.5467 | 0.010 | 0.1333 | 0.1333 | 0.1333 | 72.02 | 43.29 | N/A |

## 3. Per-Keyword Breakdown (Clip + Continuous Stream)

| Model | `subway` Clip F1 | `subway` EN Rec | `subway` TH (ซับเวย์) Rec | `สวัสดี` Clip F1 | `subway` Stream R@2FA | `สวัสดี` Stream R@2FA | Val-Cal Stream Rec / FA/hr |
|---|---:|---:|---:|---:|---:|---:|---:|
| `matchboxnet` | 0.9042 | 0.9900 | 0.8500 | 0.9409 | 0.7333 | 0.4333 | 0.567 @ 2.0 FA/hr |
| `bc_resnet` | 0.8724 | 0.9900 | 0.7200 | 0.8763 | 0.8000 | 0.4000 | 0.450 @ 1.0 FA/hr |
| `whisper_tiny_kws` | 0.9545 | 1.0000 | 0.8900 | 0.9391 | 0.0333 | 0.4000 | 0.200 @ 0.0 FA/hr |
| `openwakeword_head` | 0.8640 | 0.9200 | 0.7000 | 0.8711 | 0.3667 | 0.1000 | 0.233 @ 0.0 FA/hr |
| `distilhubert_kws` | 0.9485 | 0.9900 | 0.8500 | 0.9044 | 0.1333 | 0.2000 | 0.067 @ 1.0 FA/hr |
| `whisper_tiny_asr` | 0.6090 | 0.7900 | 0.0900 | 0.4252 | 0.0000 | 0.2667 | 0.350 @ 6.0 FA/hr |

## 4. Resource Efficiency & Commercial License Audit

| Model | Total Params | Trainable Params | ONNX / Weight Size | PyTorch GPU (ms) | ORT GPU (ms) | ORT CPU 4T (ms) | Peak Train VRAM (GB) | Train Time (s) | Commercial License |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `matchboxnet` | 136,707 | 136,707 | 1.57 MB | 2.06 | 0.41 | 1.30 | 0.08 | 28.7 | Apache-2.0 / MIT (clean PyTorch) |
| `bc_resnet` | 20,459 | 20,459 | 1.20 MB | 3.65 | 1.20 | 2.07 | 0.17 | 39.6 | MIT / Apache-2.0 (clean PyTorch) |
| `whisper_tiny_kws` | 8,357,764 | 8,357,764 | 32.62 MB | 3.57 | 1.07 | 7.43 | 0.39 | 30.7 | MIT (openai/whisper-tiny) |
| `openwakeword_head` | 513,628 | 178,628 | 2.99 MB | 1.52 | 1.88 | 25.34 | 0.05 | 10.9 | Apache-2.0 (code & Google speech_embedding; custom head) |
| `distilhubert_kws` | 23,724,679 | 23,724,679 | 90.56 MB | 2.95 | 1.99 | 54.72 | 1.70 | 132.0 | Apache-2.0 (ntu-spml/distilhubert) |
| `whisper_tiny_asr` | 37,760,640 | 0 | 72.02 MB | 43.29 | N/A | N/A | 0.40 | 0.0 | MIT (openai/whisper-tiny) |

## 5. Key Takeaways

- **Highest Overall Accuracy:** `matchboxnet` — Primary Score **0.7696**, Clip Macro F1 **0.8975**, Stream Recall @ 2 FA/hr **0.5833**.
- **Smallest Footprint:** `bc_resnet` — **1.20 MB** ONNX (20,459 params), Primary Score **0.7213**.
- **Fastest on CPU (ONNXRuntime):** `matchboxnet` — **1.30 ms** per 2.0s window (RTF = 0.0052 at 0.25s stride).

![Model Comparison Pareto Chart](model_comparison.png)
