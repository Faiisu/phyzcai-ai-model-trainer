# subway-supervisor-collar v0.1 (prototype)

Collar detector for 1920x1080 store camera frames (class 0 `Manager_Collar`), Ultralytics YOLO11 exported to ONNX
with preprocessing fused into the graph. Two variants of the same pipeline:

| variant | source run | model / input | val P / R @0.4 | val TP / FP (82 boxes) | GT P / R (report only) | e2e ms | VRAM MB (steady / peak) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `fast` | exp_07_998e4ea1 | yolo11n, 384x640 | 0.932 / 0.829 | 68 / 5 | 0.918 / 0.865 | 3.11 | 254 / 254 |
| `accurate` | exp_10_22593a23 | yolo11s, 480x800 | 0.959 / 0.854 | 70 / 3 | 0.920 / 0.955 | 5.00 | 320 / 346 |

Benchmark: RTX 4000 Ada, batch 1, ORT 1.18.0 CUDA EP, alternating rounds on an idle GPU, 2026-12-02 (`vision/experiments.md`,
"Accuracy tiers"). Both pass the floor (val P and R >= 0.80 @ score 0.4, IoU 0.5). Recall margin: fast 2 boxes, accurate 4.

Files per variant: `model.onnx` (FP32, opset 12, static batch 1, input `images_u8` uint8 [1,H,W,3] BGR letterboxed),
`deploy.json` (full pipeline spec), `export.json` (export provenance), `best.pt` (Ultralytics weights, for fine-tuning or
re-export). Checksums: `MANIFEST.json`. The binaries are not in git (`.gitignore`); this folder's text files are.

```python
import sys; sys.path.insert(0, "vision")
from collar import infer
be = infer.load_deploy("vision/models/subway-supervisor-collar/v0.1/accurate", device=0)   # or .../fast
boxes, scores, labels = be.predict(frame_bgr)      # boxes in original-frame px
keep = scores >= 0.4
```
Outside this repo: letterbox exactly as `deploy.json` -> `preprocess`, run with the CUDA provider options in
`deploy.json` -> `ort`, decode `output0` [1,6,N] (cx,cy,w,h + 2 class scores), class-aware NMS IoU 0.7, undo letterbox,
keep scores >= 0.4.

Known limits (prototype): trained on 681 images from 2 camera views (collar_01..05); val is only 82 boxes, so +-1-2 boxes
is noise; small collars (< 32 px wide) are the main miss (fast 4/8, accurate 5/8 on val); class 1 has no training labels.
