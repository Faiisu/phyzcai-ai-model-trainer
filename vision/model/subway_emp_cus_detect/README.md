---
license: apache-2.0
library_name: onnx
pipeline_tag: object-detection
tags:
  - rtmdet
  - mmdet
  - object-detection
  - person-detection
  - cctv
  - onnx
---

# subway_emp_cus_detect (Subway_4_small, RTMDet, ONNX)

Store-CCTV detector (RTMDet small, mmdet 3.3, exported to ONNX, `epoch_60`). **Private.**
Classes: `0 Employee, 1 Headband, 2 Cap, 3 customer`.
For **people detection** keep only `Employee` and `customer` and ignore `Headband` / `Cap` (the reviewed GT has no such classes).

## Files

| file | what |
| :--- | :--- |
| `end2end.onnx` | FP32 ONNX, input `input` 1x3x640x640, outputs `dets` (1,N,5: x1,y1,x2,y2,score in the 640 padded frame) and `labels` (1,N) |
| `infer_onnx.py` | Standalone ONNX Runtime inference (numpy + opencv); returns boxes in original pixels |
| `label_map.txt`, `deploy.json`, `pipeline.json`, `detail.json`, `namcfg.json` | Export configs from the training platform, kept as-is |
| `results/gt_all_metrics.json` | Metrics below |

Preprocess (from `pipeline.json`): keep-ratio resize to fit 640x640, pad bottom/right with 114, BGR, mean `[103.53,116.28,123.675]`, std `[57.375,57.12,58.395]`.

```python
from huggingface_hub import snapshot_download
import sys, cv2; p = snapshot_download("faiisu/subway_emp_cus_detect"); sys.path.insert(0, p)
import infer_onnx as I
sess = I.load(p + "/end2end.onnx", providers=["CPUExecutionProvider"])
boxes = I.detect(sess, cv2.imread("frame.jpg"), thr=0.59)   # [(x1,y1,x2,y2,score,label)]
```

## Result on the reviewed CCTV set

Same 296 frames (768x576) and 1,206 person boxes (Customer 349, Employee 857) as the RF-DETR Small benchmark in the RF-DETR card (faiisu/subway-cctv-person-detector).
Employee and customer detections are both treated as `person`. COCO-style evaluation.

| classes counted as person | AP | AP50 | AP75 | best F1 | P | R | threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Employee + customer** | **0.898** | 0.970 | 0.918 | **0.943** | 0.957 | 0.930 | 0.59 |
| Employee only | 0.744 | 0.798 | 0.760 | 0.804 | 0.963 | 0.690 | 0.49 |
| all 4 classes | 0.777 | 0.837 | 0.795 | 0.797 | 0.703 | 0.920 | 0.62 |

Compared with RF-DETR Small (zero-shot, RF-DETR card (faiisu/subway-cctv-person-detector)): AP 0.723, AP50 0.976, best F1 0.948. This model has similar AP50 and F1 and a clearly higher AP / AP75 (tighter boxes).

## Caveats

- **Possible train/test overlap.** This model was trained on the platform side, probably on frames from the same cameras. Whether the 296 evaluation frames overlap its training data is **not verified**, so the higher AP may be optimistic. RF-DETR Small is zero-shot.
- The threshold is the best-F1 point on this same set, not held out.
- Not benchmarked for latency here. Input is fixed at 640x640, so a small or distant person may be missed (the sampled frames showed a far, dark person at the left edge being missed).
- License: RTMDet / mmdetection are Apache-2.0. The provenance of the training data was not recorded here.
