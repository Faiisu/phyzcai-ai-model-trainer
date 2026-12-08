# KWS Final Summary (`"Subway สวัสดี"`) — 2026-12-08

> **Strict Frozen GT Rule:** 0 real Subway store recordings were ever used for training, validation, or distillation. All models were trained purely on open-source commercial-safe synthetic TTS (`VachanaTTS` MIT + `Kokoro-82M` Apache-2.0) and evaluated zero-shot on the frozen real store dataset (`voices.subway.data/dataset.jsonl`: 1,054 clips, 59 `"Subway สวัสดี"` / 67 any greeting / 987 non-greeting).

## 1. Deploy-Ready Winners (`kws/runs/best_deploy/`)

| Priority | Model (FP16 ONNX, MIT License) | Size | ORT GPU | ORT CPU (4T) | All 59 GT (Best F2) | Clean 55 GT (Best F2) | RMS ≥ -40 dB (52 pos, Best F2) |
|---|---|---:|---:|---:|---|---|---|
| **#1 Overall + Low-FN** | `v35_whisper_base_bigru_fp16.onnx` | 43.3 MB | 3.40 ms | 22.85 ms | F2 **0.8833** (TP 53, FN 6, FP 11) | F2 **0.9298** (TP **53/55**, **FN 2**, FP 12, R **96.4%**) | F2 **0.9245** (TP **49/52**, **FN 3**, FP 8, R **94.2%**) |
| **#1 Lightweight / Edge** | `v35_whisper_tiny_distilled_bigru_fp16.onnx` | **18.8 MB** | **3.14 ms** | **11.46 ms** | F2 **0.8911** (TP **54**, **FN 5**, FP 13) | F2 **0.9266** (TP **53/55**, **FN 2**, FP 13, R **96.4%**, AUC **0.9974**) | F2 0.9108 (TP 49/52, FN 3, FP 12, R 94.2%) |

## 2. Version Progression (`v1 → v2 → v3 → v3.5`) on Full Frozen Real GT

- **v1** (`benchmark_report.md` / `real_gt_eval_report.md`): 3-class Softmax — best real GT F1 `0.3279` (`whisper_tiny_kws`); from-scratch CNNs (`matchboxnet`, `bc_resnet`) collapsed to ~0.44 AUC on real audio.
- **v2** (`v2_real_gt_report.md`): Multi-label Sigmoid + Frozen Whisper Multi-Layer Fusion + code-switched synthesis — `v2_whisper_base_frozen` jumped to `"Subway สวัสดี"` F1 `0.8624` (TP 47/59, FN 12, FP 3, AUC `0.9907`).
- **v3** (`v3_real_gt_report.md`): Sequential BiGRU + dedicated 3rd compound head + FP16 ONNX — `v3_whisper_base_bigru_fp16` hit F1 `0.8909` (TP 49/59, FN 10, FP 2, Precision `96.1%`). Verified FP16 = 0.0000 F1 drop (while dynamic INT8 degraded Whisper attention).
- **v3.5** (`v35_real_gt_report.md`): Tone-safe pitch shift + noisy/overlapping positive greetings + Asymmetric Low-FN Focal BCE + stride 0.25s — cut FN in half (`10 → 5` at Best F2, down to `3` at 94.9% Recall) and hit **AUC `0.9947`**.

## 3. Consensus Bad / Ultra-Quiet GT Clips (`fn_overlap_analysis.json`)

4 of the 59 `"Subway สวัสดี"` clips were missed by 4–6 out of 6 models across all versions:
1. `run-20261123T122859Z-8cdfcd0a__segment-000057__utterance-0001.wav` (`-50.6 dBFS`, peak `0.02`, missed 6/6)
2. `run-20261122T133146Z-6d26204e__segment-000014__utterance-0001.wav` (`-41.0 dBFS`, peak `0.05`, missed 6/6)
3. `run-20261123T071505Z-4140a735__segment-000006__utterance-0001.wav` (`-28.2 dBFS`, peak `0.23`, missed 5/6)
4. `run-20261123T061704Z-863abc06__segment-000014__utterance-0004.wav` (`-38.0 dBFS`, peak `0.07`, missed 4/6)

## 4. Saved Artifact Directory Map

- **Deploy package:** `kws/runs/best_deploy/` (`v35_whisper_base_bigru_fp16.onnx`, `v35_whisper_tiny_distilled_bigru_fp16.onnx`, `deploy.json`)
- **All trained checkpoints & ONNX exports:** `kws/runs/<model_name>/{best.pt, model.onnx, model_fp16.onnx, real_gt_summary.json}`
- **All reports & JSONs:** `kws/reports/`
- **MLflow tracking:** `sqlite:////mnt/nvme0/auto-finetune/mlruns/mlflow.db` (experiment `kws-benchmark`)
