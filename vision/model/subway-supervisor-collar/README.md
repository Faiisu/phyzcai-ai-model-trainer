---
license: other
license_name: per-version-apache-2.0-v0.2-agpl-3.0-v0.1
library_name: onnx
pipeline_tag: object-detection
tags:
  - rtmdet
  - mmdetection
  - yolo11
  - onnx
  - object-detection
  - collar
---

# subway-supervisor-collar

Detects the supervisor collar (class 0 `Manager_Collar`) in 1920x1080 store camera frames, exported to ONNX (FP32, opset 12). **Private.** Use **v0.2** (RTMDet, Apache-2.0); v0.1 (YOLO11, AGPL-3.0) is a
prototype kept for reference only.

## Versions

| tag | variant | model / input | val P / R @0.4 | GT P / R (report only) | e2e ms | VRAM MB |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **v0.2** | `v0.2/rtm01` (chosen) | RTMDet-s, 800x800 (Apache-2.0) | 0.913 / 0.890 | 0.874 / 0.974 | 13.0 | 460 |
| **v0.2.1** | `v0.2/rtm02` (faster) | RTMDet-s, 640x640 (Apache-2.0) | 0.921 / 0.854 | 0.930 / 0.942 | 9.5 | 456 |
| v0.1 | `v0.1/fast` | yolo11n, 384x640 (AGPL) | 0.932 / 0.829 | 0.918 / 0.865 | 3.11 | 254 |
| v0.1 | `v0.1/accurate` | yolo11s, 480x800 (AGPL) | 0.959 / 0.854 | 0.920 / 0.955 | 5.00 | 320 |

Benchmark: RTX 4000 Ada, batch 1, onnxruntime-gpu 1.18.0 CUDA EP. Val = 120 images / 82 boxes, GT = 200 images / 156 boxes.
v0.2 is not deploy-tuned yet (v0.1 numbers include rect input, fused preprocessing and CUDA graph).
Details: `<version>/README.md`, `<version>/MANIFEST.json`, `<version>/<variant>/deploy.json`.

## Download

```python
from huggingface_hub import snapshot_download
path = snapshot_download("faiisu/subway-supervisor-collar", revision="v0.2.1")
# path/v0.2/rtm01/model.onnx, path/v0.2/rtm02/model.onnx (+ deploy.json, best.pth)
# tag v0.2 = rtm01 only
# v0.1: revision="v0.1" -> path/v0.1/{fast,accurate}/model.onnx
```

## License

- v0.2: Apache-2.0 (MMDetection / mmcv / mmengine code and OpenMMLab RTMDet COCO weights are Apache-2.0). Commercial use OK.
- v0.1: YOLO11 (Ultralytics) is AGPL-3.0; do not ship, fine-tune or distil from it.
Training images are not included.
