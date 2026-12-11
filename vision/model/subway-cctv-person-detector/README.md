---
license: apache-2.0
library_name: onnx
pipeline_tag: object-detection
base_model: roboflow/rf-detr
tags:
  - rf-detr
  - object-detection
  - person-detection
  - cctv
  - onnx
  - openvino
---

# subway-cctv-person-detector (RF-DETR Small)

People detector for store CCTV frames (fisheye, overhead, half-body and full-body views). **Private.**

This is the **unmodified COCO-pretrained RF-DETR Small** from Roboflow (Apache-2.0). It was **not fine-tuned** on our data.
It was chosen after benchmarking 30+ permissively licensed detectors on a reviewed in-house CCTV set.
The "person" class (COCO category id 1) is the only output we use.
Customer vs Employee is **not** distinguished: both are "person" here.

## Files

| file | what |
| :--- | :--- |
| `rf-detr-small-weights.pth` | PyTorch weights, 129 MB (official checkpoint with optimizer state removed; scores verified identical) |
| `onnx/rfdetr-small.onnx` | ONNX export, 123 MB, input 1x3x512x512, outputs `dets` (1,300,4 cxcywh normalised) and `labels` (1,300,91 logits) |
| `infer_onnx.py` | Standalone ONNX Runtime inference (numpy + pillow), returns `[x1,y1,x2,y2,score]` in original pixels |
| `results/` | All benchmark numbers (json) |
| `experiment_scripts/` | Scripts used for the benchmark |
| `LICENSE` | Apache-2.0 |

```python
from huggingface_hub import snapshot_download
import sys; p = snapshot_download("faiisu/subway-cctv-person-detector"); sys.path.insert(0, p)
import infer_onnx as I; from PIL import Image
sess = I.load(p + "/onnx/rfdetr-small.onnx")          # CUDA EP if available, else CPU (or pass providers=["OpenVINOExecutionProvider"])
boxes = I.detect(sess, Image.open("frame.jpg"), thr=0.49)
```

PyTorch: `pip install rfdetr` then `RFDETRSmall(pretrain_weights="rf-detr-small-weights.pth").predict(img, threshold=0.49)`, keep `class_id == 1`.

## Result on the reviewed CCTV set

296 frames (768x576), 1,206 person boxes (Customer 349, Employee 857), Customer and Employee merged to one class.
COCO-style evaluation, no training on this data.

| | AP | AP50 | AP75 | best F1 | P | R | threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch | 0.723 | 0.976 | 0.818 | 0.948 | 0.946 | 0.950 | 0.49 |
| ONNX (ORT, CPU) | 0.721 | 0.974 | 0.818 | 0.945 | 0.940 | 0.950 | 0.46 |

Counts at IoU >= 0.5 (PyTorch), 1,206 labelled people:

| score threshold | TP | FP | FN | precision | recall |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.30 | 1179 | 247 | 27 | 0.827 | 0.978 |
| **0.49 (best F1)** | **1146** | **69** | **60** | **0.943** | **0.950** |
| 0.70 | 1083 | 26 | 123 | 0.977 | 0.898 |

TN is not defined for detection (there is no fixed set of "empty" candidates), so it is not reported.
Pick the threshold by how you weigh a missed person (FN) against a wrong box (FP).

Speed: about 12.8 ms per image on an RTX 4000 Ada (PyTorch, `optimize_for_inference`, includes preprocessing), batch 1.
ONNX Runtime on a 32-thread workstation CPU: about 198 ms per image. **Not measured on Intel Core Ultra 5 125H / OpenVINO**; CPU
latency scales with compute, so model-to-model speed ratios there will differ from the GPU ones below.

## Why RF-DETR Small (experiment)

Goal: highest person-detection accuracy on this CCTV data with commercially usable (Apache-2.0 / MIT) code and weights; then a smaller and faster model with a similar score.
Zero-shot (COCO-pretrained, no fine-tuning) on the 296 frames; AP = COCO AP@[.5:.95]; latency = per image, RTX 4000 Ada, batch 1, fp16 (HF models: forward only; RF-DETR: through `predict()` including preprocessing; mmdet rows are not comparable and omitted).

| model | params | latency | AP | AP50 | best F1 | P / R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| D-FINE-X obj2coco (baseline) | 62.6 M | 39 ms | 0.726 | 0.977 | 0.958 | 0.956 / 0.960 |
| RT-DETR R101 coco_o365 (baseline) | 76.6 M | 27 ms | 0.724 | 0.973 | 0.957 | 0.965 / 0.950 |
| RF-DETR Large | 33.9 M | 15.8 ms | 0.735 | 0.975 | 0.955 | 0.960 / 0.950 |
| RF-DETR Medium | 33.7 M | 13.8 ms | 0.729 | 0.975 | 0.948 | 0.937 / 0.960 |
| **RF-DETR Small (this model)** | 32.1 M | 12.8 ms | 0.723 | 0.976 | 0.948 | 0.946 / 0.950 |
| RT-DETR R50 coco_o365 | 42.9 M | 21 ms | 0.722 | 0.972 | 0.949 | 0.958 / 0.940 |
| D-FINE-M obj2coco | 19.6 M | 26 ms | 0.720 | 0.968 | 0.948 | 0.957 / 0.940 |
| RF-DETR Nano | 30.5 M | 12.9 ms | 0.702 | 0.959 | 0.918 | 0.936 / 0.900 |
| RTMDet-L | 52.3 M | n/a | 0.705 | 0.960 | 0.925 | 0.962 / 0.890 |
| YOLOX-L | 54.2 M | n/a | 0.689 | 0.951 | 0.924 | 0.950 / 0.900 |

Also tested and lower: RT-DETR / RT-DETRv2 R18/R34/R101, D-FINE nano/small/large/xlarge (coco), RTMDet tiny/s/m/x, YOLOX-X, DETR-R101, Deformable-DETR, DINO-R50. See `results/*.json`.
Small gives up about 0.01 F1 versus the two baselines, with half the parameters and about 2 to 3x lower latency. Large has the best AP (0.735) at 15.8 ms.

Excluded for licence: Ultralytics YOLO (AGPL), YOLOv7/v9 (GPL), YOLO-NAS (non-commercial weights), DEIMv2 (licence unverified), RF-DETR XL/2XL and Atto/Femto/Pico sizes (Roboflow Platform Model License).

## Caveats

- The reference boxes are mostly detector output (with tracker fields) that a person reviewed; only about 23 of 1,206 boxes look hand-drawn. Agreement with a modern detector is therefore probably **optimistic**, and some "false positives" may be real people the labels missed. Treat differences of about 0.01 between models as noise.
- 296 frames from a few camera streams with near-duplicate neighbours; no small people (< 32 px, APs undefined), so small or distant people were not tested.
- Customer vs Employee classification was not evaluated.
- Fisheye / overhead / half-body views were not scored separately.
- Not trained, quantised or tuned for the target hardware. INT8 accuracy on transformer detectors must be checked separately.
- The dataset images are not included.

## License

Code and weights: Apache-2.0 (RF-DETR, Roboflow, https://github.com/roboflow/rf-detr; backbone DINOv2, Apache-2.0). Only the Nano to Large detection sizes are Apache-2.0;
check the licence of any other RF-DETR size before using it commercially. Commercial use OK for this model.
