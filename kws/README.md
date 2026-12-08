# KWS Track: Thai/English Keyword Spotting (`"subway"` & `"สวัสดี"`)

A commercial-safe, open-source audio Keyword Spotting (KWS) benchmark and auto-finetune track inside `auto-finetune`, following the same separation pattern as [`vision/`](../vision/README.md).

- **Target keywords:** `subway` (English `"subway"` + Thai-accented `"ซับเวย์"`), `sawasdee` (`"สวัสดี"`), plus `other` (hard negatives, general store speech, store ambient noise).
- **License policy:** Every model architecture, pretrained checkpoint, and synthetic TTS generator is **100% open-source and commercially permissible (MIT / Apache-2.0)** — zero non-commercial (`NC`) weights.
- **Storage hygiene:** Heavy directories (`kws/data`, `kws/runs`, `kws/cache`, `.venv-kws`) are stored on `/mnt/nvme0/auto-finetune/` via symlinks.
- **MLflow:** Logs directly to the shared MLflow SQLite store (`sqlite:////mnt/nvme0/auto-finetune/mlruns/mlflow.db`) under experiment `kws-benchmark`. View via `./scripts/start_mlflow_ui.sh`.

## Environment Setup

```bash
bash kws/setup_env.sh
```

## Quick Commands

```bash
# 1. Generate speaker-disjoint synthetic Thai/EN dataset (clips + 40 min continuous streams)
.venv-kws/bin/python kws/scripts/generate_dataset.py

# 2. Run a single model
.venv-kws/bin/python kws/scripts/run_model.py --model bc_resnet

# 3. Benchmark all 6 commercial-safe model types & generate report + Pareto chart
.venv-kws/bin/python kws/scripts/benchmark_all.py
```

## Commercial-Safe Model Suite

| Model Key | Architecture | License |
|---|---|---|
| `openwakeword_head` | Frozen Google `speech_embedding` + custom BiGRU/Attn KWS head (NO CC-BY-NC pre-trained wake words) | Apache-2.0 |
| `bc_resnet` | BC-ResNet-2 (Broadcasted Residual 2D/1D CNN, end-to-end) | MIT / Apache-2.0 |
| `matchboxnet` | MatchboxNet-3x2x64 (1D Time-Channel Separable CNN, end-to-end) | Apache-2.0 / MIT |
| `whisper_tiny_kws` | `openai/whisper-tiny` Encoder (decoder removed) + Attention-Pooling KWS head | MIT |
| `distilhubert_kws` | `ntu-spml/distilhubert` + SUPERB weighted-layer Attention-Pooling KWS head | Apache-2.0 |
| `whisper_tiny_asr` | `openai/whisper-tiny` Full ASR + Thai/EN fuzzy keyword matching (baseline) | MIT |

## Real Store Ground Truth (FROZEN — NEVER TRAIN ON THIS)

Real labeled audio for unbiased model evaluation lives in:
- `kws/data/ground_truth/` (symlinked to `/mnt/nvme0/auto-finetune/kws/data/ground_truth/`)
  - `clips/{subway,sawasdee,other}/` for short clip ground truth
  - `streams/` for continuous audio recordings + label files

**Strict Rule:** `kws/data/ground_truth/` is **FROZEN** (same policy as `vision/data/collar_ground_truth`). Evaluate on it only — NEVER train on it, NEVER tune thresholds or select checkpoints on it, and NEVER edit raw GT files.

## Switching to Real Store Audio Later

Replace or append rows in `kws/data/manifest_{train,val,test}.jsonl` (16 kHz mono WAV, 2.0s clips) and `kws/data/streams_{val,test}.jsonl` using the exact same JSONL schema:

```json
{"id": "real_0001", "audio_path": "clips/test/real_0001.wav", "label": "sawasdee", "label_id": 2, "subtype": "real_store", "lang": "th", "speaker": "staff_01", "text": "สวัสดีค่ะ", "snr_db": 10.0, "split": "test"}
```

Keep `manifest_test.jsonl` and `streams_test.jsonl` **frozen** for unbiased model comparison.
