# v3.5 Low-FN / High-TP Report — Whisper-base BiGRU + FP16 ONNX

> **Strict Frozen GT Rule:** 0 real store clips used in training, validation, or distillation. Verified directly from exported **FP16 ONNX** models (`stride=0.25s`) on all 1,054 real Subway store clips.

## 1. Target `"Subway สวัสดี"` (59 Positive / 995 Negative) — Low-FN Operating Points (FP16 ONNX)

| Model (FP16 ONNX) | Operating Point | F1 | F2 | TP | FP | FN | TN | Precision | Recall | Threshold | ONNX MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v35_whisper_tiny_distilled_bigru` | Best F1 (balanced) | 0.8750 | **0.8478** | **49** | 4 | **10** | 991 | 0.9245 | **0.8305** | 0.9400 | 18.8 |
| `v35_whisper_tiny_distilled_bigru` | Best F2 (Low-FN priority) | 0.8571 | **0.8911** | **54** | 13 | **5** | 982 | 0.8060 | **0.9153** | 0.8875 | 18.8 |
| `v35_whisper_tiny_distilled_bigru` | Recall ≥ 90% (FN ≤ 5) | 0.8571 | **0.8911** | **54** | 13 | **5** | 982 | 0.8060 | **0.9153** | 0.8875 | 18.8 |
| `v35_whisper_tiny_distilled_bigru` | Recall ≥ 95% (FN ≤ 3) | 0.7832 | **0.8750** | **56** | 28 | **3** | 967 | 0.6667 | **0.9492** | 0.7250 | 18.8 |
| `v35_whisper_base_bigru` | Best F1 (balanced) | 0.8667 | **0.8754** | **52** | 9 | **7** | 986 | 0.8525 | **0.8814** | 0.9400 | 43.3 |
| `v35_whisper_base_bigru` | Best F2 (Low-FN priority) | 0.8618 | **0.8833** | **53** | 11 | **6** | 984 | 0.8281 | **0.8983** | 0.9245 | 43.3 |
| `v35_whisper_base_bigru` | Recall ≥ 90% (FN ≤ 5) | 0.8618 | **0.8833** | **53** | 11 | **6** | 984 | 0.8281 | **0.8983** | 0.9245 | 43.3 |
| `v35_whisper_base_bigru` | Recall ≥ 95% (FN ≤ 3) | 0.7417 | **0.8537** | **56** | 36 | **3** | 959 | 0.6087 | **0.9492** | 0.8050 | 43.3 |
| `v35_whisper_base_deep_bigru` | Best F1 (balanced) | 0.8644 | **0.8644** | **51** | 8 | **8** | 987 | 0.8644 | **0.8644** | 0.9650 | 46.1 |
| `v35_whisper_base_deep_bigru` | Best F2 (Low-FN priority) | 0.8308 | **0.8795** | **54** | 17 | **5** | 978 | 0.7606 | **0.9153** | 0.9275 | 46.1 |
| `v35_whisper_base_deep_bigru` | Recall ≥ 90% (FN ≤ 5) | 0.8346 | **0.8717** | **53** | 15 | **6** | 980 | 0.7794 | **0.8983** | 0.9400 | 46.1 |
| `v35_whisper_base_deep_bigru` | Recall ≥ 95% (FN ≤ 3) | 0.6188 | **0.7821** | **56** | 66 | **3** | 929 | 0.4590 | **0.9492** | 0.5375 | 46.1 |

## 2. Per-Word Detection (Best F1 / Best F2 on FP16 ONNX)

| Model (FP16) | Target | F1 | F2 | TP | FP | FN | TN | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v35_whisper_base_bigru` | `Subway สวัสดี` (head, 59 pos) | **0.8667** | 0.8754 | 52 | 9 | 7 | 986 | 0.8525 | 0.8814 | 0.9929 | 0.9257 |
| `v35_whisper_base_bigru` | `Subway สวัสดี` (fused, 59 pos) | **0.8130** | 0.8333 | 50 | 14 | 9 | 981 | 0.7812 | 0.8475 | 0.9872 | 0.8388 |
| `v35_whisper_base_bigru` | `subway` (59 pos) | **0.7840** | 0.8113 | 49 | 17 | 10 | 978 | 0.7424 | 0.8305 | 0.9695 | 0.6961 |
| `v35_whisper_base_bigru` | `สวัสดี` (67 pos) | **0.6400** | 0.7447 | 56 | 52 | 11 | 935 | 0.5185 | 0.8358 | 0.9539 | 0.6001 |
| `v35_whisper_base_bigru` | Any Keyword (67 pos) | **0.7634** | 0.7530 | 50 | 14 | 17 | 973 | 0.7812 | 0.7463 | 0.9529 | 0.7257 |
| `v35_whisper_base_deep_bigru` | `Subway สวัสดี` (head, 59 pos) | **0.8644** | 0.8644 | 51 | 8 | 8 | 987 | 0.8644 | 0.8644 | 0.9892 | 0.8762 |
| `v35_whisper_base_deep_bigru` | `Subway สวัสดี` (fused, 59 pos) | **0.8595** | 0.8725 | 52 | 10 | 7 | 985 | 0.8387 | 0.8814 | 0.9872 | 0.8919 |
| `v35_whisper_base_deep_bigru` | `subway` (59 pos) | **0.7500** | 0.7869 | 48 | 21 | 11 | 974 | 0.6957 | 0.8136 | 0.9577 | 0.5516 |
| `v35_whisper_base_deep_bigru` | `สวัสดี` (67 pos) | **0.7832** | 0.8140 | 56 | 20 | 11 | 967 | 0.7368 | 0.8358 | 0.9776 | 0.8560 |
| `v35_whisper_base_deep_bigru` | Any Keyword (67 pos) | **0.7941** | 0.8012 | 54 | 15 | 13 | 972 | 0.7826 | 0.8060 | 0.9659 | 0.8260 |
| `v35_whisper_tiny_distilled_bigru` | `Subway สวัสดี` (head, 59 pos) | **0.8750** | 0.8478 | 49 | 4 | 10 | 991 | 0.9245 | 0.8305 | 0.9947 | 0.9412 |
| `v35_whisper_tiny_distilled_bigru` | `Subway สวัสดี` (fused, 59 pos) | **0.7692** | 0.8594 | 55 | 29 | 4 | 966 | 0.6548 | 0.9322 | 0.9873 | 0.8416 |
| `v35_whisper_tiny_distilled_bigru` | `subway` (59 pos) | **0.8281** | 0.8689 | 53 | 16 | 6 | 979 | 0.7681 | 0.8983 | 0.9851 | 0.7284 |
| `v35_whisper_tiny_distilled_bigru` | `สวัสดี` (67 pos) | **0.5500** | 0.5140 | 33 | 20 | 34 | 967 | 0.6226 | 0.4925 | 0.9366 | 0.5349 |
| `v35_whisper_tiny_distilled_bigru` | Any Keyword (67 pos) | **0.7571** | 0.7771 | 53 | 20 | 14 | 967 | 0.7260 | 0.7910 | 0.9496 | 0.7667 |

## 3. Remaining False Negatives of `v35_whisper_tiny_distilled_bigru` at Best F2 (`thr=0.8875`)

| Audio | Duration | Transcript | `p_compound` | `p_subway` | `p_sawasdee` |
|---|---:|---|---:|---:|---:|
| `run-20261102T025949Z-b3cdc132__segment-000251__utterance-0001.wav` | 2.009s | Subway สวัสดีค่ะ | 0.574 | 0.961 | 0.103 |
| `run-20261122T133146Z-6d26204e__segment-000014__utterance-0001.wav` | 1.92s | Subway สวัสดีค่ะ | 0.743 | 0.964 | 0.489 |
| `run-20261122T133146Z-6d26204e__segment-000015__utterance-0001.wav` | 1.454s | Subway สวัสดีค่ะ | 0.727 | 0.821 | 0.613 |
| `run-20261123T071505Z-4140a735__segment-000006__utterance-0001.wav` | 1.56s | Subway สวัสดีค่ะ | 0.351 | 0.403 | 0.610 |
| `run-20261123T122859Z-8cdfcd0a__segment-000057__utterance-0001.wav` | 1.78s | Subway สวัสดีค่ะ | 0.312 | 0.688 | 0.155 |
