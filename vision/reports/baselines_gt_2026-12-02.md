# Collar detector baselines on the frozen GT set

GT: `vision/data/collar_ground_truth`, 200 images, 156 Manager_Collar boxes, 0 sleeve boxes. Matching: greedy one-to-one by score, IoU>=0.5, class 0 only. mAP = pycocotools on all class-0 predictions. Deploy threshold 0.4. ms/img = preprocess+ONNX+postprocess, batch 1, image decode excluded, onnxruntime providers: subway_letterbox=CPUExecutionProvider; subway_stretch=CPUExecutionProvider; trilling_letterbox=CPUExecutionProvider; trilling_stretch=CPUExecutionProvider; yolo11s_1280=CPUExecutionProvider; yolo11s_960=CPUExecutionProvider. (CPUExecutionProvider means ms/img is CPU time: onnxruntime-gpu 1.18.1 in .venv-vision is the CUDA 11 build and libcublasLt.so.11 is not installed.)

Regenerate: `.venv-vision/bin/python vision/scripts/eval.py --summarize`

| run | model | input | preprocess | mAP50 | mAP50-95 | P/R/F1 @0.3 | P/R/F1 @0.4 | P/R/F1 @0.5 | FP/img @0.4 | R@0.4 w<32 | R@0.4 w32-64 | R@0.4 w64-128 | R@0.4 w>=128 | ms/img |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| subway_letterbox | `Subway_collar/end2end.onnx` | 640x640 | letterbox | 0.803 | 0.390 | 0.781 / 0.846 / 0.812 | 0.870 / 0.769 / 0.816 | 0.907 / 0.622 / 0.738 | 0.090 | 0.38 (6/16) | 0.80 (63/79) | 0.84 (51/61) | - (0/0) | 146.7 |
| subway_stretch | `Subway_collar/end2end.onnx` | 640x640 | stretch | 0.833 | 0.422 | 0.802 / 0.859 / 0.830 | 0.900 / 0.808 / 0.851 | 0.921 / 0.673 / 0.778 | 0.070 | 0.44 (7/16) | 0.84 (66/79) | 0.87 (53/61) | - (0/0) | 155.6 |
| trilling_letterbox | `261111_trilling_collar/end2end.onnx` | 640x640 | letterbox | 0.397 | 0.151 | 0.607 / 0.346 / 0.441 | 0.714 / 0.256 / 0.377 | 0.885 / 0.147 / 0.253 | 0.080 | 0.06 (1/16) | 0.18 (14/79) | 0.41 (25/61) | - (0/0) | 139.0 |
| trilling_stretch | `261111_trilling_collar/end2end.onnx` | 640x640 | stretch | 0.677 | 0.243 | 0.727 / 0.647 / 0.685 | 0.860 / 0.590 / 0.700 | 0.882 / 0.429 / 0.578 | 0.075 | 0.06 (1/16) | 0.51 (40/79) | 0.84 (51/61) | - (0/0) | 138.6 |
| yolo11s_1280 | `collar_trained_1280/best.onnx` | 1280x1280 | letterbox | 0.950 | 0.559 | 0.888 / 0.917 / 0.902 | 0.934 / 0.910 / 0.922 | 0.944 / 0.865 / 0.903 | 0.050 | 0.69 (11/16) | 0.94 (74/79) | 0.93 (57/61) | - (0/0) | 575.4 |
| yolo11s_960 | `collar_trained/best.onnx` | 960x960 | letterbox | 0.933 | 0.539 | 0.863 / 0.929 / 0.895 | 0.881 / 0.897 / 0.889 | 0.901 / 0.872 / 0.886 | 0.095 | 0.69 (11/16) | 0.91 (72/79) | 0.93 (57/61) | - (0/0) | 295.0 |

TP/FP/FN at 0.4:

- subway_letterbox: TP 120 / FP 18 / FN 36, sleeve FP/img 0.000; R@0.4 by COCO area: small 0.25 (1/4), medium 0.78 (119/152), large - (0/0)
- subway_stretch: TP 126 / FP 14 / FN 30, sleeve FP/img 0.000; R@0.4 by COCO area: small 0.50 (2/4), medium 0.82 (124/152), large - (0/0)
- trilling_letterbox: TP 40 / FP 16 / FN 116, sleeve FP/img 0.000; R@0.4 by COCO area: small 0.00 (0/4), medium 0.26 (40/152), large - (0/0)
- trilling_stretch: TP 92 / FP 15 / FN 64, sleeve FP/img 0.000; R@0.4 by COCO area: small 0.25 (1/4), medium 0.60 (91/152), large - (0/0)
- yolo11s_1280: TP 142 / FP 10 / FN 14, sleeve FP/img 0.000; R@0.4 by COCO area: small 0.75 (3/4), medium 0.91 (139/152), large - (0/0)
- yolo11s_960: TP 140 / FP 19 / FN 16, sleeve FP/img 0.000; R@0.4 by COCO area: small 0.75 (3/4), medium 0.90 (137/152), large - (0/0)

## Per-source recall @0.4 (TP/GT) and AP50

| run | collar_01 (imgs/GT) | collar_02 (imgs/GT) | collar_03 (imgs/GT) | collar_04 (imgs/GT) | collar_05 (imgs/GT) | collar_labelled (imgs/GT) |
|---|---|---|---|---|---|---|
| *counts* | 6/5 | 39/27 | 37/24 | 39/28 | 41/32 | 38/40 |
| subway_letterbox | R 0.80 (4/5), P 0.80, FP/img 0.17, AP50 0.81 | R 0.96 (26/27), P 0.93, FP/img 0.05, AP50 0.94 | R 0.88 (21/24), P 0.88, FP/img 0.08, AP50 0.92 | R 0.93 (26/28), P 0.93, FP/img 0.05, AP50 0.98 | R 0.59 (19/32), P 0.76, FP/img 0.15, AP50 0.71 | R 0.60 (24/40), P 0.86, FP/img 0.11, AP50 0.67 |
| subway_stretch | R 1.00 (5/5), P 1.00, FP/img 0.00, AP50 1.00 | R 0.96 (26/27), P 0.90, FP/img 0.08, AP50 0.95 | R 0.92 (22/24), P 0.85, FP/img 0.11, AP50 0.87 | R 0.93 (26/28), P 1.00, FP/img 0.00, AP50 1.00 | R 0.75 (24/32), P 0.83, FP/img 0.12, AP50 0.71 | R 0.57 (23/40), P 0.92, FP/img 0.05, AP50 0.75 |
| trilling_letterbox | R 0.20 (1/5), P 0.50, FP/img 0.17, AP50 0.28 | R 0.11 (3/27), P 0.38, FP/img 0.13, AP50 0.30 | R 0.12 (3/24), P 0.60, FP/img 0.05, AP50 0.28 | R 0.46 (13/28), P 1.00, FP/img 0.00, AP50 0.82 | R 0.31 (10/32), P 0.67, FP/img 0.12, AP50 0.42 | R 0.25 (10/40), P 0.77, FP/img 0.08, AP50 0.32 |
| trilling_stretch | R 0.60 (3/5), P 0.75, FP/img 0.17, AP50 0.86 | R 0.63 (17/27), P 0.89, FP/img 0.05, AP50 0.81 | R 0.46 (11/24), P 0.92, FP/img 0.03, AP50 0.60 | R 0.82 (23/28), P 1.00, FP/img 0.00, AP50 0.90 | R 0.62 (20/32), P 0.74, FP/img 0.17, AP50 0.71 | R 0.45 (18/40), P 0.82, FP/img 0.11, AP50 0.49 |
| yolo11s_1280 | R 1.00 (5/5), P 1.00, FP/img 0.00, AP50 1.00 | R 0.96 (26/27), P 0.93, FP/img 0.05, AP50 0.98 | R 0.88 (21/24), P 0.88, FP/img 0.08, AP50 0.92 | R 0.96 (27/28), P 0.96, FP/img 0.03, AP50 0.98 | R 0.94 (30/32), P 0.97, FP/img 0.02, AP50 0.95 | R 0.82 (33/40), P 0.92, FP/img 0.08, AP50 0.90 |
| yolo11s_960 | R 1.00 (5/5), P 1.00, FP/img 0.00, AP50 1.00 | R 0.85 (23/27), P 0.82, FP/img 0.13, AP50 0.93 | R 0.88 (21/24), P 0.84, FP/img 0.11, AP50 0.92 | R 0.93 (26/28), P 0.96, FP/img 0.03, AP50 0.99 | R 0.97 (31/32), P 0.91, FP/img 0.07, AP50 0.95 | R 0.85 (34/40), P 0.85, FP/img 0.16, AP50 0.87 |
