#!/usr/bin/env python3
"""Re-score clips recorded by a KWS deployment against human labels (labels.json from the listening UI).

Every clip here was a detection on the device, so only precision (TP vs FP) can be measured; misses (FN)
are not in this data. For each clip: device score, offline max over all 10 ms window offsets, and the
best score under multi-window rules (single, avg/min of 2-4 consecutive 0.25 s windows, any phase).
    .venv-kws/bin/python -I kws/tools/scripts/eval_deploy_clips.py kws/dataset/deploy_clips/cc-kws-2026-12-11 [model.onnx] [tag]
"""
import json, sys
from pathlib import Path
import numpy as np, onnxruntime as ort, soundfile as sf

REPO = Path(__file__).resolve().parents[3]
D = Path(sys.argv[1])
MODEL = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "kws/model/subway-greeting-kws/v4/soup3/model_fp16.onnx"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v4"
L = json.loads((D / "labels.json").read_text())["items"]
s = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
sg = lambda x: 1 / (1 + np.exp(-x.astype(np.float64)))
def sm(p, k, n):
    if len(p) < n: return np.array([0.0])
    v = np.lib.stride_tricks.sliding_window_view(p, n); return v.mean(1) if k == "avg" else v.min(1)
RULES = [("single", "min", 1), ("avg2", "avg", 2), ("min2", "min", 2), ("avg3", "avg", 3), ("min3", "min", 3), ("avg4", "avg", 4)]
rows = []
for name, v in sorted(L.items()):
    w, sr = sf.read(D / name, dtype="float32"); assert sr == 16000
    meta = json.loads((D / name.replace(".wav", ".json")).read_text())
    st = np.arange(0, len(w) - 32000 + 1, 160)
    P = sg(np.concatenate([s.run(None, {"audio": np.stack([w[a:a + 32000] for a in st[i:i + 64]])})[0] for i in range(0, len(st), 64)]))
    c = P[:, 2]; ph = [c[k::25] for k in range(25)]
    r = dict(clip=name[:16], label=v["label"], pos=v["label"] == "subway_sawasdee", device=meta["scores"]["subway_sawasdee"],
             rms_db=float(20 * np.log10(np.sqrt((w ** 2).mean()) + 1e-9)), vad=meta.get("vad_peak"))
    for rn, k, n in RULES: r[rn] = float(max(sm(q, k, n).max() for q in ph))
    rows.append(r)
json.dump(rows, open(D / f"rescore_{TAG}.json", "w"), indent=1)
print(f"{'clip':17}{'label':16}{'device':>7}{'single':>7}{'avg2':>6}{'min2':>6}{'avg3':>6}{'min3':>6}{'avg4':>6}{'rmsdB':>7}{'vad':>6}")
for r in sorted(rows, key=lambda r: (not r["pos"], r["label"], r["clip"])):
    print(f"{r['clip']:17}{r['label']:16}{r['device']:7.3f}{r['single']:7.3f}{r['avg2']:6.3f}{r['min2']:6.3f}{r['avg3']:6.3f}{r['min3']:6.3f}{r['avg4']:6.3f}{r['rms_db']:7.1f}{r['vad'] or 0:6.2f}")
print("\nrule / threshold -> kept TP (of %d greetings) / kept FP (of %d non-greetings, 'unsure' excluded)" % (sum(r["pos"] for r in rows), sum(not r["pos"] and r["label"] != "unsure" for r in rows)))
ev = [r for r in rows if r["label"] != "unsure"]
for rn, thr in [("single", .93), ("single", .95), ("single", .97), ("avg2", .95), ("min2", .95), ("avg3", .95), ("min3", .94), ("avg3", .97), ("avg4", .935)]:
    tp = sum(r["pos"] and r[rn] >= thr for r in ev); fp = sum((not r["pos"]) and r[rn] >= thr for r in ev)
    print(f"  {rn:7}{thr:6.3f}  TP {tp:2d}  FP {fp:2d}  precision {tp / max(tp + fp, 1):.2f}")
