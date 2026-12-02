# best_deploy: collar detector, deployment build

exp_07_998e4ea1 weights (yolo11n trained @640, no retraining), re-exported and run with the settings the
deployment phase kept (`vision/experiments.md`, "Deployment phase", rows D1e, D3, D4a/c/e, final F1/F2).

Files: `model.onnx` (FP32, opset 12, static), `export.json` (export provenance + weights md5),
`deploy.json` (everything needed to reproduce the pipeline).

Pipeline (batch 1, 1920x1080 BGR frame):
1. CPU, uint8: Ultralytics centered letterbox to 384x640 (HxW): resize to 640x360 (cv2 INTER_LINEAR),
   pad 12 px top and bottom with 114.
2. Copy the uint8 [1,384,640,3] image into a fixed device OrtValue (IOBinding). Inside the graph:
   cast to float, NCHW, BGR->RGB, /255, then YOLO11n.
3. ORT CUDA EP options: `cudnn_conv_use_max_workspace=0`, `enable_cuda_graph=1` (EXHAUSTIVE algo search kept).
   Warm up a few runs before serving (CUDA graph capture). One session per thread.
4. CPU post: best class per anchor, conf >= 0.001 (any value <= 0.4 gives identical output), class-aware NMS
   IoU 0.7, max 300, undo letterbox; **keep scores >= 0.4**.

```python
import sys; sys.path.insert(0, "vision")
from collar import infer
be = infer.load_deploy("vision/runs/best_deploy", device=0)
boxes, scores, labels = be.predict(frame_bgr)      # original-frame px; filter scores >= 0.4
```
Eval / benchmark with the same settings:
`eval.py --model vision/runs/best_deploy/model.onnx --kind yolo --set val --name x --cuda-opt cudnn_conv_use_max_workspace=0 --cuda-opt enable_cuda_graph=1 --gpu-pre ort`
(same flags for `benchmark.py`).

Numbers (GPU 0, RTX 4000 Ada, ORT 1.18.0, alternating benchmarks, median of 3 process medians):

| | val P / R @0.4 | val TP/FP | e2e ms | session.run ms | steady VRAM MB | peak VRAM MB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| best_deploy | 0.932 / 0.829 | 68 / 5 | 2.63 | 1.83 | 254 | 254 |
| exp_07 as in the training loop (640x640, CPU pre, ORT defaults), same session | 0.932 / 0.829 | 68 / 5 | 6.88 | 3.60 | 392 | 2506 |
| exp_01 baseline (yolo11s @1280), same session | 0.945 / 0.841 | 69 / 4 | 28.36 | 13.68 | 716 | 13414 |

GT set (report only, never used for decisions): best_deploy P/R 0.918/0.865 (TP 135, FP 12); exp_07 default 0.919/0.872 (136/12).

Limitations: input size is fixed at 384x640, fine for 16:9 cameras; other aspect ratios are letterboxed
(smaller effective resolution for narrower frames). No TensorRT (libs not installed). FP16 was tested and not kept
(no latency gain at this size, boxes move by up to 4.5 px).
