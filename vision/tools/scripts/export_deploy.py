"""Re-export trained YOLO weights to ONNX for deployment (no retraining): rectangular input / FP16.

  .venv-vision/bin/python vision/tools/scripts/export_deploy.py --weights vision/runs/best/train/weights/best.pt \
      --imgsz 384 640 [--half] [--gpu 1] --out vision/runs/deploy_models/n640x384_fp32

--imgsz H W (or one value S for SxS), static batch 1, opset 12, no simplify, no NMS: the same
settings as run_experiment.py's export except the input shape / precision. 1920x1080 frames
letterbox to 640x360 + 12 px pad top/bottom at 384x640 (collar.infer.YoloOnnx handles H != W).
--fuse-pre prepends the tensor preprocessing to the graph: input ``images_u8`` uint8 [1,H,W,3]
(BGR, already letterboxed on the CPU in uint8) -> Cast(float) -> Transpose NCHW -> Gather BGR->RGB
-> Div 255 -> the original ``images`` input. Same arithmetic as collar.infer's CPU path, and only
the uint8 image (1/4 of the float bytes) is copied to the GPU.
Writes <out>/model.onnx and <out>/export.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


def fuse_pre(m, hw, half: bool):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    g = m.graph
    old = g.input[0]
    if old.name != "images":
        raise SystemExit(f"unexpected input {old.name}")
    ft = TensorProto.FLOAT16 if half else TensorProto.FLOAT
    npdt = np.float16 if half else np.float32
    new_in = helper.make_tensor_value_info("images_u8", TensorProto.UINT8, [1, hw[0], hw[1], 3])
    inits = [numpy_helper.from_array(np.array([2, 1, 0], np.int64), "pre_bgr2rgb_idx"),
             numpy_helper.from_array(np.array(255, npdt), "pre_255")]
    nodes = [helper.make_node("Cast", ["images_u8"], ["pre_f"], to=ft, name="pre_cast"),
             helper.make_node("Transpose", ["pre_f"], ["pre_nchw"], perm=[0, 3, 1, 2], name="pre_nchw"),
             helper.make_node("Gather", ["pre_nchw", "pre_bgr2rgb_idx"], ["pre_rgb"], axis=1, name="pre_rgb"),
             helper.make_node("Div", ["pre_rgb", "pre_255"], ["images"], name="pre_div255")]
    del g.input[0]
    g.input.insert(0, new_in)
    g.initializer.extend(inits)
    for i, n in enumerate(nodes):
        g.node.insert(i, n)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, nargs="+", required=True, help="H W, or S for SxS")
    ap.add_argument("--half", action="store_true", help="FP16 export (Ultralytics half=True, needs a GPU)")
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--fuse-pre", action="store_true", help="uint8 NHWC BGR input, preprocessing in graph")
    ap.add_argument("--gpu", type=int, default=1, help="physical GPU used for the export")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if len(a.imgsz) not in (1, 2):
        ap.error("--imgsz takes 1 or 2 values")
    hw = [a.imgsz[0], a.imgsz[0]] if len(a.imgsz) == 1 else list(a.imgsz)
    if any(v % 32 for v in hw):
        ap.error(f"--imgsz {hw} must be multiples of 32 (YOLO stride)")
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.gpu),
                      YOLO_AUTOINSTALL="False", YOLO_OFFLINE="1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # vision/
    from collar import paths  # noqa: F401  (loads vision/.env: YOLO_CONFIG_DIR etc.)
    import onnx
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS
    for k in ("clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb", "sync"):
        dict.__setitem__(SETTINGS, k, False)

    weights = Path(a.weights).resolve()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:   # Ultralytics writes next to the .pt
        tmp_pt = Path(td) / "best.pt"
        shutil.copy2(weights, tmp_pt)
        onnx_tmp = YOLO(str(tmp_pt)).export(format="onnx", imgsz=hw, half=a.half, dynamic=False, simplify=False,
                                           opset=a.opset, batch=1, nms=False, device=0)
        dst = out / "model.onnx"
        shutil.move(str(onnx_tmp), dst)
    m = onnx.load(str(dst))
    onnx.checker.check_model(m)
    inp = m.graph.input[0]
    shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    elem = onnx.TensorProto.DataType.Name(inp.type.tensor_type.elem_type)
    if shape != [1, 3, *hw]:
        raise SystemExit(f"exported input shape {shape} != {[1, 3, *hw]}")
    if (elem == "FLOAT16") != a.half:
        raise SystemExit(f"exported dtype {elem} does not match --half={a.half}")
    if a.fuse_pre:
        m = fuse_pre(m, hw, a.half)
        onnx.checker.check_model(m)
        onnx.save(m, str(dst))
        inp = m.graph.input[0]
    outs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]
    info = {"onnx": str(dst), "weights": str(weights),
            "weights_md5": hashlib.md5(weights.read_bytes()).hexdigest(),
            "input": inp.name, "shape": shape, "dtype": elem, "outputs": outs,
            "opset": [o.version for o in m.opset_import if o.domain in ("", "ai.onnx")][0],
            "size_mb": round(dst.stat().st_size / 2**20, 2), "simplified": False, "nms_in_graph": False,
            "fused_pre": a.fuse_pre,
            **({"fused_input": {"name": inp.name, "dtype": "UINT8", "layout": "NHWC BGR, letterboxed",
                                "shape": [d.dim_value for d in inp.type.tensor_type.shape.dim]}}
               if a.fuse_pre else {})}
    (out / "export.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
