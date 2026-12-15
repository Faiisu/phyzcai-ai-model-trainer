# Dining Table Analysis Vision Pipeline — Design (`PHYZRA-15`)

## Scope and Goals

This design defines the Phase 1 demo and baseline system for dining table analysis on edge CCTV footage (`PHYZRA-15`), covering four features:

1. **Free table detection** (`occupied` vs `free`)
2. **Dirty table detection** (`FREE_CLEAN` vs `FREE_DIRTY` when unoccupied)
3. **Table turnover tracking** (completed seatings, occupancy duration, uncleared duration, event log)
4. **People count per table** (seated patrons per table, filtering out passing staff)

Constraints:
- **Commercial-safe stack only:** MIT / Apache-2.0 / BSD code and weights.
- **Edge runtime:** ONNX Runtime (`CUDAExecutionProvider` with `CPUExecutionProvider` fallback).
- **Camera setup:** Fixed per-camera table ROI polygons (calibrated once per camera in normalized `[0, 1]` coordinates).

## Selected Architecture (Option A: Single-Model RF-DETR Small ONNX + FSM)

We reuse the Apache-2.0 COCO-pretrained **RF-DETR Small** ONNX model already packaged in [`vision/model/subway-cctv-person-detector/onnx/rfdetr-small.onnx`](../model/subway-cctv-person-detector/onnx/rfdetr-small.onnx) (input `1x3x512x512`, outputs `dets [1,300,4]` and `labels [1,300,91]`).

### Processing Pipeline (Backend)

1. **Active-Zone Person Detection (`person`, COCO class `1`):**
   - Crop the frame to the configured `active_zone` enclosing all calibrated table seating polygons (preserving resolution on 4K CCTV frames), run `rfdetr-small.onnx`, and project boxes back to normalized `[0, 1]` full-frame coordinates.
2. **Lightweight Multi-Object Tracker (IoU + Centroid Assignment):**
   - Assigns persistent `track_id` values across frames via Hungarian matching on IoU.
   - Computes per-track dwell time inside a table's `seating_polygon` and torso-anchor displacement (`speed`) so transient walk-bys (e.g., servers walking down an aisle) do not falsely mark an empty table as occupied.
3. **Exclusive Person-to-Table Assignment:**
   - Each tracked person's anchor point `(cx, y1 + 0.45 * h)` is tested against every table's `seating_polygon`.
   - Each person is assigned to at most **one** table (the polygon containing the anchor with minimum distance to polygon centroid, preventing double-counting across adjacent banquette tables).
4. **Per-Table Tabletop Crop Tableware Detection (Dirty vs Clean):**
   - For each unoccupied table (or at a configurable cadence `dirty_check_interval_s`), crop the high-resolution `tabletop_polygon` bounding box from the frame and run `rfdetr-small.onnx` at `512x512`.
   - Count COCO tableware/food detections whose box centers fall inside the `tabletop_polygon` (`bottle`, `wine glass`, `cup`, `fork`, `knife`, `spoon`, `bowl`, plus food classes `52..61`).
   - A pluggable `DirtyClassifier` interface wraps this detector so a fine-tuned clean/dirty ONNX classifier can replace or augment COCO tableware detection once commercial store data is collected.
5. **Per-Table Temporal Finite State Machine (`FREE_CLEAN` / `OCCUPIED` / `FREE_DIRTY`):**
   - Hysteresis timers prevent flicker:
     - `occupy_confirm_s`: consecutive seconds with `>= 1` seated person (track dwelling in seating zone) before transitioning to `OCCUPIED`.
     - `vacate_confirm_s`: consecutive seconds with `0` seated persons before leaving `OCCUPIED` (transitions to `FREE_DIRTY` if tableware is detected on the tabletop, else `FREE_CLEAN`).
     - `clean_confirm_s`: consecutive seconds with `0` tableware items on an unoccupied table before transitioning `FREE_DIRTY -> FREE_CLEAN`.
   - **Turnover counting:** A completed turnover is logged when a table transitions `OCCUPIED -> FREE_DIRTY -> FREE_CLEAN` (or `OCCUPIED -> FREE_CLEAN`), recording seating start/end timestamps, peak/median people count, occupancy duration, and clearing wait time.

## Layer Separation and Contracts

| Layer | Location | Responsibility |
| :--- | :--- | :--- |
| **Backend engine** | `vision/tools/table_analyze/` | Owns ROI config schema, ONNX inference, tracking, FSM, metrics evaluation, and CLI entry points. |
| **Demo renderer** | `vision/tools/table_analyze/render_demo.py` | Pure consumer of the backend `results.json` contract + source video; draws polygons, badges, and HUD onto an output MP4 with zero detection or state logic. |

### Contract 1: Camera ROI Config (`tables.json`)

```json
{
  "camera_id": "dinning_demo",
  "active_zone": [0.29, 0.55, 0.73, 1.0],
  "tables": [
    {
      "table_id": "T1",
      "tabletop_polygon": [[0.38, 0.88], [0.50, 0.88], [0.50, 0.99], [0.38, 0.99]],
      "seating_polygon": [[0.30, 0.82], [0.57, 0.82], [0.57, 1.0], [0.30, 1.0]]
    }
  ]
}
```

All coordinates are normalized to `[0, 1]` relative to frame width and height so configs remain valid across resolutions.

### Contract 2: Analysis Output (`results.json`)

```json
{
  "schema_version": "1.0",
  "video": { "path": "...", "width": 3840, "height": 2160, "fps": 23.978, "frames": 309 },
  "camera_id": "dinning_demo",
  "config": { "...": "..." },
  "summary": {
    "total_turnovers": 0,
    "tables": {
      "T1": {
        "final_state": "OCCUPIED",
        "turnovers": 0,
        "peak_people_count": 2,
        "avg_people_count_when_occupied": 2.0,
        "occupied_seconds": 12.9,
        "free_dirty_seconds": 0.0,
        "free_clean_seconds": 0.0
      }
    }
  },
  "events": [
    { "t_s": 1.0, "frame_idx": 24, "table_id": "T1", "event": "STATE_CHANGE", "from": "FREE_CLEAN", "to": "OCCUPIED" }
  ],
  "frames": [
    {
      "frame_idx": 0,
      "t_s": 0.0,
      "persons": [{ "track_id": 1, "bbox": [0.3, 0.8, 0.4, 0.99], "score": 0.72, "table_id": "T1", "seated": true }],
      "tables": {
        "T1": {
          "state": "OCCUPIED",
          "occupied": true,
          "dirty": true,
          "people_count": 2,
          "tableware_count": 10,
          "turnovers": 0
        }
      }
    }
  ]
}
```

## Evaluation Plan

1. **Demo footage ground truth (`tmp/dinning_footage.mp4`):**
   - 7 calibrated foreground tables (`T1`–`T7`) annotated across sampled keyframes (1 Hz, 13 keyframes = 91 table-frame observations) for `occupied`, `people_count`, and `dirty` (unoccupied tables `T4`, `T5`).
   - Reports precision/recall/F1/accuracy for free-vs-occupied, MAE and exact-match accuracy for people count per table, and dirty-table detection accuracy on unoccupied tables, plus GPU latency and VRAM.
2. **Turnover FSM & clean-table control tests (`vision/tools/table_analyze/tests/`):**
   - Because `dinning_footage.mp4` is 12.9 s (shorter than a full meal turnover and contains no clean empty table), turnover event accuracy, walk-by rejection, and `FREE_CLEAN` transitions are verified with deterministic synthetic sequences and clean-surface negative controls, reported in their own section separate from the real-footage numbers.
