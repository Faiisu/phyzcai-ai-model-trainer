# Collar auto-train summary (2026-12-02)

Objective (set by the user): use fewer resources (inference latency and VRAM) while keeping accuracy
above 80 %, interpreted as **val P >= 0.80 and R >= 0.80 @ score 0.4, IoU 0.5**. Decisions used VAL only
(120 images, 82 collar boxes); the GT set is report only. Full logs: `vision/experiments.md`, MLflow
experiment `collar-autotrain` (deployment runs tagged `phase=deploy`).

Status: the training loop finished (8 runs after the baseline, stop rule reached), and the deployment phase finished.
No training was running when this summary was written.

## Result

| | baseline exp_01 | loop best exp_07 | **final best_deploy** |
| :--- | :---: | :---: | :---: |
| model / input | yolo11s @1280 | yolo11n @640 | yolo11n (exp_07 weights) @384x640 |
| val P / R @0.4 | 0.945 / 0.841 | 0.932 / 0.829 | **0.932 / 0.829** (floor passed) |
| val TP / FP (82 boxes) | 69 / 4 | 68 / 5 | 68 / 5 |
| e2e ms / image (GPU 0, same session) | 28.36 | 6.88 | **2.63** |
| steady VRAM MB | 716 | 392 (264-488 between sessions) | **254** (stable) |
| peak VRAM MB (model load) | 13414 | 2506 | **254** |
| GT P / R (report only) | 0.870 / 0.904 | 0.919 / 0.872 | 0.918 / 0.865 |

The final build runs 10.8x faster than the baseline, with 65 % less steady VRAM and 98 % less peak VRAM. Val has
-1 TP / +1 FP, which comes from the training loop (exp_07), not from the deployment changes.

## Training loop (vision/AGENT_INSTRUCTIONS.md)

| run | change | decision |
| :--- | :--- | :--- |
| exp_01 | baseline yolo11s @1280 | BASELINE |
| exp_02 | FP16 export | REVERT (e2e tie, F1 lower) |
| exp_03 | imgsz 960 | KEEP (e2e -54 %) |
| exp_04 | imgsz 800 | KEEP (e2e -30 %) |
| exp_05 | imgsz 640 | KEEP (e2e -27 %, VRAM -36 %) |
| exp_06 | yolo11n | KEEP (e2e -13.5 %, VRAM -14 %) |
| exp_07 | 120 epochs | KEEP (cost tie, F1 higher, recall margin 2 boxes) |
| exp_08 | FP16 export | REVERT (e2e +19 %) |
| exp_09 | mosaic 1.0 | REVERT (tie, F1 lower) |

## Deployment phase (no retraining)

KEEP: cuDNN `cudnn_conv_use_max_workspace=0` (stable VRAM, removes the multi-GB load peak), static 384x640 input
for 16:9 frames (-19 %), preprocessing fused into the ONNX graph with IOBinding (-31 % / -7 %), and ORT CUDA graph
(-26 %). Val detections >= 0.4 are unchanged at every step.
REVERT: FP16 (no gain, boxes move up to 4.5 px), heuristic/default cuDNN algo search (+17-19 %), pre-NMS
conf filter (no measurable gain), full-frame GPU resize.

Deployment files: `vision/runs/best_deploy/` (model.onnx and deploy.json; gitignored). The tracked copy is
`vision/reports/best_deploy/`. Load with `collar.infer.load_deploy(...)`. Keep scores >= 0.4.

## Recommendations

- Recall is only 2 boxes above the floor (68/82, floor 66). Smaller input (e.g. 512) or further pruning needs
  retraining and would risk dropping below it. Grow the val set first so a 1-box change is less than about 1.2 points.
- TensorRT was not tried because the machine has no libnvinfer. At 2.6 ms the expected gain is small.
- The deploying system must use the same letterbox as `deploy.json` and threshold 0.4.
- Change the sudo password: it was shared in the chat for the llama-8000 restart.
