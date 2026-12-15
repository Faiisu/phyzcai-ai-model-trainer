# Dining Table Analysis — Baseline Report (`PHYZRA-15`)

Design and contracts: [`table_analyze_design.md`](table_analyze_design.md).
Code: [`vision/tools/table_analyze/`](../tools/table_analyze/).

## Setup

- **Model:** [`vision/model/subway-cctv-person-detector/onnx/rfdetr-small.onnx`](../model/subway-cctv-person-detector/onnx/rfdetr-small.onnx) (COCO-pretrained RF-DETR Small, Apache-2.0, `1x3x512x512`).
- **Runtime:** ONNX Runtime `1.18.0` (`CUDAExecutionProvider`) on NVIDIA RTX 4000 Ada Generation.
- **Thresholds:** `person_thr = 0.42`, `tableware_thr = 0.30`, `dirty_check_interval_s = 0.5`.
- **ROI config:** [`vision/tools/table_analyze/configs/dinning_demo_tables.json`](../tools/table_analyze/configs/dinning_demo_tables.json) (7 foreground tables `T1`–`T7`).
- **Ground truth:** [`vision/tools/table_analyze/configs/dinning_demo_gt.json`](../tools/table_analyze/configs/dinning_demo_gt.json) — 14 visually verified 1 Hz keyframes (`0..308`, `98` table-frame observations) on `tmp/dinning_footage.mp4` (`3840x2160`, `23.978 fps`, `309 frames`, `12.91 s`).

## Baseline Accuracy Metrics

### 1. Real Footage Evaluation (`tmp/dinning_footage.mp4`, 98 table-frame observations)

| Feature | Metric | Baseline Result | Notes |
| :--- | :--- | :---: | :--- |
| **1. Free vs Occupied** | Accuracy / Precision / Recall / F1 | **1.000 / 1.000 / 1.000 / 1.000** | `TP=84, TN=14, FP=0, FN=0`. Passing server beside `T5` produces `0` false occupancies. |
| **2. Dirty Table (unoccupied)** | Recall (`T5`, 14 keyframes) | **1.000** (`14 / 14`) | `TP=14, FN=0`. `TN=0` on this clip because no unoccupied clean table is present (see negative control below). |
| **3. Table Turnover Tracking** | Exact-match accuracy (7 tables) | **1.000** (`7 / 7`, MAE `0.00`) | Expected `0` turnovers during the `12.91 s` clip; `0` false turnovers from walk-bys or occlusion. Full cycle verification is below. |
| **4. People Count per Table** | MAE / Exact match / Within ±1 | **0.133 / 87.76% / 98.98%** | `86 / 98` exact, `97 / 98` within ±1 person. |

#### Per-Table People Count MAE (`dinning_footage.mp4`)

| Table | True State | True Diners | Predicted Avg (Occupied) | People Count MAE |
| :--- | :--- | :---: | :---: | :---: |
| `T1` | Occupied | 2 | 2.00 | 0.000 |
| `T2` | Occupied | 2 | 1.95 | 0.071 |
| `T3` | Occupied | 1 | 0.94 | 0.143 |
| `T4` | Occupied | 1 | 0.84 | 0.143 |
| `T5` | Free & Dirty | 0 | 0.00 | 0.000 |
| `T6` | Occupied | 2 | 1.79 | 0.214 |
| `T7` | Occupied | 4 | 3.60 | 0.357 |

Main error source on `T7` (`MAE 0.357`): a standing server temporarily occludes the 4th seated diner during `t = 0..10 s`; once the server steps away, all `4` diners are counted.

### 2. Synthetic Turnover & Clean-Surface Control Verification

Because `dinning_footage.mp4` is `12.91 s` long (shorter than a real dining turnover) and has no unoccupied clean table, the remaining paths are checked separately:

| Check | Suite | Result |
| :--- | :--- | :--- |
| **Multi-turnover FSM (`FREE_CLEAN → OCCUPIED → FREE_DIRTY → FREE_CLEAN`)** | `vision/tools/table_analyze/tests/test_table_analyze.py` | **3 / 3 turnovers exact** (`100%`), `0` false transitions on 1-frame glitches/dropouts |
| **Walk-by rejection (moving server crossing empty table ROI)** | `vision/tools/table_analyze/tests/test_table_analyze.py` | **0 false seated flags** across `13` frames (`0.15 norm/s`) |
| **Clean-tabletop negative control (`10` clean tabletop textures)** | `RFDETROnnxDetector.detect_tableware` (`thr=0.30`) | **10 / 10 `FREE_CLEAN`** (`FP = 0`) |

## Runtime Performance (RTX 4000 Ada, ONNX Runtime CUDA EP)

- **Wall time:** `17.80 s` for `309` 4K frames (**`17.36 FPS`** end-to-end, including video decoding and periodic tabletop crop checks).
- **ONNX inference latency (`491` calls: `309` active-zone + `182` tabletop crops):** median **`20.42 ms`**, mean **`20.73 ms`**, p95 **`25.10 ms`**.

## Demo Artifacts (gitignored under `vision/runs/table_analyze/dinning_demo/`)

- `results.json` — Contract 2 frame-by-frame analysis and summary output.
- `eval_metrics.json` — Raw output of `eval_table.py`.
- `demo_overlay.mp4` — 1080p annotated demo video rendered strictly from `results.json`.

## Reproducing

```bash
# 1. Run unit & synthetic turnover tests
.venv-vision/bin/python -m unittest discover -s vision/tools/table_analyze/tests -v

# 2. Run backend analysis pipeline (GPU)
.venv-vision/bin/python vision/tools/table_analyze/pipeline.py \
  --video vision/runs/table_analyze/dinning_demo/dinning_h264.mp4 \
  --config vision/tools/table_analyze/configs/dinning_demo_tables.json \
  --out vision/runs/table_analyze/dinning_demo/results.json \
  --device cuda

# 3. Evaluate baseline metrics
.venv-vision/bin/python vision/tools/table_analyze/eval_table.py \
  --results vision/runs/table_analyze/dinning_demo/results.json \
  --gt vision/tools/table_analyze/configs/dinning_demo_gt.json

# 4. Render annotated demo MP4
vision/.venv-rf/bin/python vision/tools/table_analyze/render_demo.py \
  --video tmp/dinning_footage.mp4 \
  --config vision/tools/table_analyze/configs/dinning_demo_tables.json \
  --results vision/runs/table_analyze/dinning_demo/results.json \
  --out vision/runs/table_analyze/dinning_demo/demo_overlay.mp4
```

## Known Limitations & Next Phase Needs

1. **Real multi-hour restaurant footage:** Required to measure real-world `FREE_CLEAN` false-positive rate (clean empty tables with glare/menus/tablecloths) and real end-to-end turnover timing.
2. **COCO tableware coverage:** COCO covers `cup`, `wine glass`, `bowl`, `bottle`, `fork`, `knife`, `spoon`, and food items, but has no dedicated `plate` or `napkin` class. Once real clean/dirty table crops are collected, a dedicated commercial-safe binary dirty-table ONNX classifier can plug into `DirtyTableDetector`.
3. **Occlusion recovery for people counting:** When a server stands directly in front of a seated diner (`T7`), instantaneous count drops by 1; a short sliding-window max/mode filter on `people_count` can reduce transient occlusion dips in a follow-up pass.
