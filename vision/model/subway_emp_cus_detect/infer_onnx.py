"""Standalone people detector for subway4-rtmdet (RTMDet ONNX). Needs numpy, opencv, onnxruntime.
Classes: 0 Employee, 1 Headband, 2 Cap, 3 customer. People = {0, 3}; Headband/Cap are ignored.
detect() returns [(x1, y1, x2, y2, score, label)] in original-image pixels."""
import cv2, numpy as np, onnxruntime as ort
NAMES = ["Employee", "Headband", "Cap", "customer"]
PEOPLE = {0, 3}
MEAN = np.array([103.53, 116.28, 123.675], "f")  # BGR
STD = np.array([57.375, 57.12, 58.395], "f")

def load(path, providers=None):
    return ort.InferenceSession(path, providers=providers or ort.get_available_providers())

def detect(sess, bgr, thr=0.59, people_only=True):
    h, w = bgr.shape[:2]; r = min(640 / h, 640 / w)
    nh, nw = int(h * r + .5), int(w * r + .5)
    x = np.full((640, 640, 3), 114, np.uint8); x[:nh, :nw] = cv2.resize(bgr, (nw, nh))
    x = ((x.astype("f") - MEAN) / STD).transpose(2, 0, 1)[None]
    d, l = sess.run(None, {"input": x}); d, l = d[0], l[0]
    out = []
    for b, c in zip(d, l):
        c = int(c)
        if b[4] >= thr and (not people_only or c in PEOPLE):
            out.append((*(b[:4] / r).tolist(), float(b[4]), c))
    return out

if __name__ == "__main__":
    import sys
    s = load(sys.argv[1]); img = cv2.imread(sys.argv[2])
    for *b, sc, c in detect(s, img): print(NAMES[c], round(sc, 3), [round(v) for v in b])
