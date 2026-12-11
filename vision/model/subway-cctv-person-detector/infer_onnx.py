"""RF-DETR Small (COCO) people detector, ONNX Runtime. Usage: python infer_onnx.py image.jpg [--thr 0.49]
Deps: onnxruntime (or onnxruntime-gpu / openvino EP), numpy, pillow. Output: list of [x1, y1, x2, y2, score] in original pixels."""
import sys, numpy as np
from PIL import Image
import onnxruntime as ort

RES = 512                      # model input (square resize, no letterbox)
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
PERSON = 1                     # COCO category id of "person" in the 91-way head

def load(path="onnx/rfdetr-small.onnx", providers=None):
    return ort.InferenceSession(path, providers=providers or ["CUDAExecutionProvider", "CPUExecutionProvider"])

def detect(sess, img, thr=0.49):
    W, H = img.size
    x = np.asarray(img.convert("RGB").resize((RES, RES), Image.BILINEAR), np.float32) / 255.0
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
    boxes, logits = sess.run(None, {sess.get_inputs()[0].name: x})       # (1,300,4) cxcywh normalised, (1,300,91)
    p = 1 / (1 + np.exp(-logits[0]))                                       # sigmoid
    flat = p.reshape(-1); idx = np.argsort(-flat)[:300]                    # DETR top-k over query x class
    q, c = idx // p.shape[1], idx % p.shape[1]
    keep = (c == PERSON) & (flat[idx] >= thr)
    out = []
    for qi, s in zip(q[keep], flat[idx][keep]):
        cx, cy, w, h = boxes[0, qi]
        out.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H, float(s)])
    return out

if __name__ == "__main__":
    thr = float(sys.argv[sys.argv.index("--thr") + 1]) if "--thr" in sys.argv else 0.49
    s = load()
    for b in detect(s, Image.open(sys.argv[1]), thr): print([round(v, 1) for v in b])
