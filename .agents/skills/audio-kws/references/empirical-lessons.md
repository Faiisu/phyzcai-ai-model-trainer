# Empirical Lessons & Verified Benchmarks (Subway Thai/EN KWS)

All experiments below followed the **Strict Frozen Real GT Rule**: **0 real store recordings** were used in training, validation, distillation, or quantization. Evaluation ran zero-shot on **1,054 real 48 kHz store utterances** (`59` `"Subway สวัสดี"` / `67` any greeting / `987` non-greetings).

---

## 1. Key Empirical Findings (Do Not Repeat Past Dead Ends)

1. **Synthetic Benchmarks Lie About From-Scratch CNNs:**
   - On synthetic TTS test clips, `MatchboxNet` (1.57 MB) and `BC-ResNet` (1.20 MB) ranked #1–#2 (`F1 0.84–0.90`).
   - On real Subway store audio, both collapsed to random chance (`ROC-AUC 0.44–0.45`) because training from scratch on 2–4 TTS voices memorized TTS acoustics rather than human phonetics.
   - **Rule:** Always validate synthetic-trained KWS models on a frozen real-audio GT set; default to pretrained multilingual speech backbones (`Whisper`) when real training audio is scarce.

2. **Removing Softmax + Freezing Whisper Produced the Single Biggest Jump (`v1 → v2`):**
   - `v1` (3-class Softmax + full fine-tuning on `whisper-tiny`): Real GT `Any-KW F1 = 0.3279`, `สวัสดี AUC = 0.4377`.
   - `v2` (Independent Multi-Label Sigmoid + Frozen `whisper-base` Multi-Layer Fusion + code-switched synthetic greetings): Real GT `Any-KW F1 = 0.8640`, `สวัสดี AUC = 0.9835`, `"Subway สวัสดี" F1 = 0.8624` (`TP 47/59, FP 3`).

3. **Frozen Beat LoRA on Synthetic-Only Training (`v2`):**
   - `v2_whisper_base_frozen` (`AUC 0.9907`, `สวัสดี F1 0.8154`) beat `v2_whisper_base_lora` (`AUC 0.9680`, `สวัสดี F1 0.3725`) decisively on Thai because even rank-8 LoRA overfit to 4-voice Thai TTS.

4. **BiGRU Beat Dilated TCN on Variable-Speed Real Phrases (`v3`):**
   - `v3_whisper_base_bigru_fp16` hit `"Subway สวัสดี"` **`F1 = 0.8909` (`TP 49/59, FP 2, Precision 96.1%`)**, while `v3_whisper_base_tcn` dropped to `F1 = 0.6400`.

5. **FP16 ONNX = Free 2x Compression; Naive Dynamic INT8 Broke Whisper (`v3`):**
   - `FP16 ONNX`: `82.1 MB → 43.3 MB` (`base`) and `34.6 MB → 19.3 MB` (`tiny`) with **0.0000 F1 drop**.
   - `Dynamic INT8`: collapsed `F1` from `0.8909 → 0.4000` (`base`) and `0.8596 → 0.2447` (`tiny`).

6. **Heavy Pitch Shift Hurts Tonal Languages (`v3 → v3.5`):**
   - `±3.5 semitones` + `1.52x` speed in `v3` damaged standalone Thai `"สวัสดี"` (`F1 0.51`).
   - Reducing pitch shift to **`±1.2 semitones`** + adding muffled/overlapping greeting augmentation + **Asymmetric Low-FN Focal BCE** + `stride=0.25s` in `v3.5` cut FN in half (`10 → 5`, down to `3` at `94.9%` recall) and restored standalone `"สวัสดี"` (`F1 0.7832` on `deep_bigru`).

7. **Cross-Model FN Overlap Exposed Hardware/Mic Volume Issues:**
   - Across 6 distinct models (`v2`, `v3`, `v3.5`, `tiny/base/small`), **42/59** clips were caught by all 6 models, and the **same 4 clips** failed across 4–6 models.
   - Easy clips averaged **`-27.6 dBFS`** (`peak 0.30`); the 4 persistent FN clips averaged **`-39.5 dBFS`** (`peak 0.09`), with the two 6/6 misses at **`-50.6 dBFS`** and **`-41.0 dBFS`** — below the `-40 dBFS` floor of Soft Gain Normalization.
   - After excluding either those 4 clips (`55 pos`) or filtering objectively by `RMS ≥ -40 dBFS` (`52 pos`), `v35_whisper_base_bigru_fp16` achieved **`Recall 96.4% (TP 53/55, FN 2, AUC 0.9969)`** and **`Recall 94.2% (TP 49/52, FN 3, FP 8)`**, with `v35_whisper_tiny_distilled_bigru_fp16` (18.8 MB) matching **`53/55 (96.4%, AUC 0.9974)`**.

---

## 2. Project File Map & Reproduction Commands

- **Environment:** `bash kws/setup_env.sh` (`.venv-kws` symlinked to `/mnt/nvme0/auto-finetune/venv-kws`)
- **Dataset generation (v3.5):** `.venv-kws/bin/python kws/scripts/generate_dataset_v35.py`
- **Training + FP16 ONNX export + Real GT eval:** `.venv-kws/bin/python kws/scripts/run_v35_benchmark.py`
- **Deploy package:** `kws/runs/best_deploy/` (`v35_whisper_base_bigru_fp16.onnx`, `v35_whisper_tiny_distilled_bigru_fp16.onnx`, `deploy.json`)
- **Full reports:** `kws/reports/final_summary_2026-12-08.md` and `kws/reports/v35_real_gt_report.md`
- **MLflow UI:** `./scripts/start_mlflow_ui.sh` → experiment `kws-benchmark`
