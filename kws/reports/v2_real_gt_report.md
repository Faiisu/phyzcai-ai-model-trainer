# v2 Improvement Round — Real Subway Store Ground Truth Comparison

> **Strict Frozen GT Rule:** 0 real store clips were used in training, validation, or checkpoint selection. All improvements come purely from Multi-Label Sigmoid formulation, code-switched compound TTS synthesis (`Subway + สวัสดีค่ะ`), far-field mic augmentation, and preserving pretrained speech weights (Frozen Multi-Layer Fusion / LoRA).

## 1. v2 Leaderboard on Frozen Real Store GT (1,054 clips: 67 greetings / 58 exact `Subway สวัสดีค่ะ` / 987 non-greetings)

| Rank | Model (v2) | Any-KW ROC-AUC | Any-KW PR-AUC | Best F1 (TP/67, FP/987) | R@5%FPR (FP≤49) | R@1%FPR (FP≤10) | `subway` AUC | `สวัสดี` AUC | Both `Subway+สวัสดี` PR-AUC | ONNX MB | ORT GPU (ms) | ORT CPU (ms) |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `v2_whisper_base_frozen` | **0.9907** | **0.9276** | **0.8640** (54/67, FP=4) | 0.940 (63/67) | 0.836 (56/67) | 0.9664 | 0.9835 | 0.9229 | 80.58 | 1.34 | 18.18 |
| 2 | `v2_whisper_base_lora` | **0.9680** | **0.7986** | **0.8000** (50/67, FP=8) | 0.791 (53/67) | 0.746 (50/67) | 0.9782 | 0.8722 | 0.6540 | 80.58 | 1.39 | 18.20 |
| 3 | `v2_whisper_tiny_frozen` | **0.9575** | **0.7736** | **0.6964** (39/67, FP=6) | 0.821 (55/67) | 0.597 (40/67) | 0.9654 | 0.9451 | 0.8142 | 33.20 | 1.04 | 8.43 |
| 4 | `v2_whisper_tiny_lora` | **0.9174** | **0.6882** | **0.6387** (38/67, FP=14) | 0.642 (43/67) | 0.522 (35/67) | 0.9595 | 0.8052 | 0.5110 | 33.20 | 1.08 | 8.67 |
| 5 | `v2_matchboxnet_ml` | **0.5925** | **0.3008** | **0.3516** (16/67, FP=8) | 0.298 (20/67) | 0.239 (16/67) | 0.6266 | 0.5499 | 0.3398 | 1.57 | 0.42 | 1.29 |
| 6 | `v2_openwakeword_ml` | **0.6495** | **0.1816** | **0.2740** (20/67, FP=59) | 0.254 (17/67) | 0.075 (5/67) | 0.6237 | 0.6488 | 0.1646 | 2.99 | 2.30 | 24.20 |

## 2. Direct v1 vs v2 Comparison (Best Models on Same Frozen Real GT)

| Version & Model | Any-KW ROC-AUC | Any-KW PR-AUC | Best F1 | R@5%FPR | `subway` AUC | `สวัสดี` AUC |
|---|---:|---:|---:|---:|---:|---:|
| **v1 Best:** `whisper_tiny_kws` | 0.7179 | 0.3087 | 0.3279 | 0.313 | 0.7542 | 0.4377 |
| **v2 Best:** `v2_whisper_base_frozen` | **0.9907** | **0.9276** | **0.8640** | **0.940** | **0.9664** | **0.9835** |
