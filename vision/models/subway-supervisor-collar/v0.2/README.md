# subway-supervisor-collar v0.2 (Apache-2.0 baseline)

Collar detector for 1920x1080 store camera frames (class 0 `Manager_Collar`). **RTMDet-s (MMDetection), Apache-2.0
code and weights**: usable commercially without releasing source. Replaces the AGPL v0.1 prototype as the line to build on.

| variant | source run | model / input | val P / R @0.4 | val TP / FP (82 boxes) | GT P / R (report only) | e2e ms | VRAM MB (steady / peak) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `rtm01` | rtm_01_a8e46fbd | RTMDet-s, 800x800 | 0.913 / 0.890 | 73 / 7 | 0.874 / 0.974 | 13.0 | 460 / 4824 |

Passes the floor (val P and R >= 0.80 @ score 0.4, IoU 0.5) with a 7-box recall margin. Not deploy-tuned yet
(no rect input, fused preprocessing or CUDA graph); latency/VRAM will drop with the v0.1 deploy recipe and smaller
loop runs.

Files: `model.onnx` (FP32, opset 12, input `images` float [1,3,800,800] RGB 0..1 letterboxed; RTMDet normalisation and
box decoding are inside the graph; output `output0` [1,6,13125] = cx,cy,w,h + 2 sigmoid class scores, same contract as
the YOLO exports), `deploy.json` (pipeline spec), `export.json` (provenance), `best.pth` (MMDetection checkpoint, EMA
weights, for fine-tuning / re-export), `mmdet_config.py` (full training config), `train_config.yaml`, `epochs.csv`
(per-epoch loss / val mAP). Checksums: `MANIFEST.json`.

```python
import sys; sys.path.insert(0, "vision")
from collar import infer
be = infer.load_deploy("vision/models/subway-supervisor-collar/v0.2/rtm01", device=0)
boxes, scores, labels = be.predict(frame_bgr)      # original-frame px
keep = scores >= 0.4
```
Outside this repo: letterbox as `deploy.json` -> `preprocess`, run `model.onnx`, drop scores < 0.25, class-aware NMS
IoU 0.7, undo letterbox, keep scores >= 0.4.

Known limits: 681 training images from 2 camera views; val is 82 boxes (+-1-2 boxes is noise); small collars
(< 32 px wide) are the main miss (6/8 on val); GT precision 0.874 (22 FP on 200 images); class 1 has no labels.
