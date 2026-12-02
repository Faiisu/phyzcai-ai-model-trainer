---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags:
  - yolo11
  - onnx
  - object-detection
  - collar
---

# subway-supervisor-collar

Detects the supervisor collar (class 0 `Manager_Collar`) in 1920x1080 store camera frames. Ultralytics YOLO11,
exported to ONNX (FP32, opset 12) with the preprocessing fused into the graph. **Private prototype.**

## Versions

| tag | variant | model / input | val P / R @0.4 | GT P / R (report only) | e2e ms | VRAM MB |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| v0.1 | `v0.1/fast` | yolo11n, 384x640 | 0.932 / 0.829 | 0.918 / 0.865 | 3.11 | 254 |
| v0.1 | `v0.1/accurate` | yolo11s, 480x800 | 0.959 / 0.854 | 0.920 / 0.955 | 5.00 | 320 |

Benchmark: RTX 4000 Ada, batch 1, onnxruntime-gpu 1.18.0 CUDA EP. Val = 120 images / 82 boxes, GT = 200 images / 156 boxes.
Details, files and the full pipeline spec: `v0.1/README.md` and `v0.1/<variant>/deploy.json`.

## Download

```python
from huggingface_hub import snapshot_download
path = snapshot_download("faiisu/subway-supervisor-collar", revision="v0.1")
# path/v0.1/fast/model.onnx, path/v0.1/accurate/model.onnx (+ deploy.json, best.pt)
```

## License

YOLO11 (Ultralytics) is AGPL-3.0; commercial use without releasing source needs an Ultralytics Enterprise License.
Training images are not included.
