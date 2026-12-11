#!/usr/bin/env python3
"""Pick a multi-window decision rule (N consecutive / N-window average) for KWS v4 on the VAL split only.

1) val: shuffle the 2 s val clips into one long stream, slide 2 s windows (stride 0.25 s), sweep rule x threshold.
2) report-only checks with the val-chosen thresholds: the deployment false-alarm clip (all 10 ms phases) and the
   frozen real GT (each utterance zero-padded 1 s each side). GT is NOT used to choose anything.
"""
import json, sys
from pathlib import Path
import numpy as np, onnxruntime as ort, soundfile as sf
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from kws.tools.core.audio import load_audio
D = REPO / "kws/dataset"; SR, WIN, HOP = 16000, 32000, 4000
import os
RUN = REPO / "kws/runs" / os.environ.get("KWS_RUN", "v4_base_soup3")
OUT = RUN / "smoothing_rules.json"
if hasattr(ort, "preload_dlls"): ort.preload_dlls()
try: S = ort.InferenceSession(str(RUN / "model_fp16.onnx"), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
except Exception: S = ort.InferenceSession(str(RUN / "model_fp16.onnx"), providers=["CPUExecutionProvider"])

def probs(w, hop=HOP):
    st = np.arange(0, len(w) - WIN + 1, hop); out = []
    for i in range(0, len(st), 64):
        out.append(S.run(None, {"audio": np.stack([w[s:s + WIN] for s in st[i:i + 64]])})[0])
    return 1 / (1 + np.exp(-np.concatenate(out).astype(np.float64))), st / SR

def smooth(p, kind, n):
    """score at index k uses windows k..k+n-1"""
    if n == 1: return p
    v = np.lib.stride_tricks.sliding_window_view(p, n)
    return v.min(1) if kind == "min" else v.mean(1)

RULES = [("single", "min", 1)] + [(f"{k}{n}", k, n) for n in (2, 3, 4) for k in ("min", "avg")]
THRS = np.round(np.arange(0.30, 0.995, 0.005), 3)

# ---------- 1) VAL stream ----------
rows = [json.loads(l) for l in (D / "v4_synth/manifest_val.jsonl").read_text().splitlines() if l.strip()]
rng = np.random.default_rng(0); rng.shuffle(rows)
clips = []
for r in rows:
    w = load_audio(D / r["audio_path"], target_sr=SR)[:WIN]; clips.append(np.pad(w, (0, WIN - len(w))))
stream = np.concatenate(clips); P, T = probs(stream)
print("val stream", len(stream) / SR, "s", len(T), "windows", flush=True)

def val_eval(head, col, kind, n, thr):
    y = np.array([r[head] for r in rows], bool); pos = np.where(y)[0]
    s = smooth(P[:, col], kind, n); c = T[:len(s)] + 0.125 * (n - 1) + 1.0   # centre time of the group
    trig = s >= thr
    # recall: a positive clip i ([2i, 2i+2]) is found if a trigger group is centred within it (+-0.5 s)
    found = sum(trig[(c >= 2 * i - 0.5) & (c <= 2 * i + 2.5)].any() for i in pos)
    # false alarms: merged trigger runs whose centre is >= 1.5 s away from every positive clip
    near = np.zeros(len(c), bool)
    for i in pos: near |= (c >= 2 * i - 1.5) & (c <= 2 * i + 3.5)
    f = trig & ~near; fa = int((f[1:] & ~f[:-1]).sum() + f[0]); neg_h = (~near).sum() * 0.25 / 3600
    tp, fn = int(found), len(pos) - int(found); pr = tp / max(tp + fa, 1); rc = tp / len(pos)
    return dict(thr=float(thr), TP=tp, FN=fn, FA=fa, FA_per_hour=round(fa / neg_h, 2), P=round(pr, 3), R=round(rc, 3), F1=round(2 * pr * rc / max(pr + rc, 1e-9), 3))

res = {"val": {}, "note": "thresholds chosen on val stream only (max F1; ties -> higher threshold)"}
HEADS = {"subway_sawasdee": ("y_subway_sawasdee", 2, float(os.environ.get("KWS_CMP_THR", "0.93"))), "sawasdee": ("y_sawasdee", 1, 0.85)}
for hn, (key, col, base) in HEADS.items():
    res["val"][hn] = {}
    for name, kind, n in RULES:
        sw = [val_eval(key, col, kind, n, t) for t in THRS]
        best = max(sw, key=lambda d: (d["F1"], d["thr"]))
        res["val"][hn][name] = {"best": best, "at_deploy_thr": val_eval(key, col, kind, n, base)}
        print(hn, name, "best", best, "| at", base, {k: res["val"][hn][name]["at_deploy_thr"][k] for k in ("TP", "FN", "FA", "F1")}, flush=True)

# ---------- 2a) deployment false-alarm clip: every 10 ms phase of the 0.25 s grid ----------
FA_CLIP = Path("/home/air-520/.claude/uploads/ddcdf137-d122-483d-bb44-88ded33a120e/1250f9db-20261211T063441Z_01M9HWZAX3YND55TZHRVPA4RXW.wav")
if FA_CLIP.is_file():
    Pf, _ = probs(load_audio(FA_CLIP, target_sr=SR), hop=160); res["deploy_fa_clip"] = {}
    for name, kind, n in RULES:
        thr = res["val"]["subway_sawasdee"][name]["best"]["thr"]
        hit = [bool((smooth(Pf[ph::25, 2], kind, n) >= t).any()) if len(Pf[ph::25]) >= n else False for ph in range(25) for t in (thr,)]
        hit93 = [bool((smooth(Pf[ph::25, 2], kind, n) >= 0.93).any()) for ph in range(25)]
        res["deploy_fa_clip"][name] = {"thr": thr, "phases_triggered_of_25": int(sum(hit)), "at_0.93": int(sum(hit93))}
    print("deploy clip", res["deploy_fa_clip"], flush=True)

# ---------- 2b) frozen real GT, report only ----------
import re
G = D / "ground_truth/streams/voices.subway.data"; TAG = re.compile(r"\[\d+\.\d+\]|\[S\d+\]")
SUB = re.compile(r"(subway|ซับเวย์|ซับเว|สับเวย์|ซัพเวย์|ซัพเว)", re.I); SAW = re.compile(r"(สวัสดี|หวัดดี|สวัดดี|sawasdee|sawadee)", re.I)
gp, gy = [], []
for l in (G / "dataset.jsonl").read_text().splitlines():
    if not l.strip(): continue
    r = json.loads(l); c = r["conversation"]; t = TAG.sub("", next(m["content"] for m in c if m["role"] == "assistant"))
    w = load_audio(G / next(m["content"] for m in c if m["message_type"] == "audio"), target_sr=SR)
    gp.append(probs(np.concatenate([np.zeros(SR, np.float32), w, np.zeros(SR, np.float32)]))[0])
    gy.append((bool(SUB.search(t) and SAW.search(t)), bool(SAW.search(t))))
gy = np.array(gy); res["real_gt_report_only"] = {}
for hn, (key, col, base) in HEADS.items():
    y = gy[:, 0 if hn == "subway_sawasdee" else 1]; res["real_gt_report_only"][hn] = {}
    for name, kind, n in RULES:
        o = {}
        for tag, thr in (("val_thr", res["val"][hn][name]["best"]["thr"]), ("deploy_thr", base)):
            d = np.array([len(p) >= n and bool((smooth(p[:, col], kind, n) >= thr).any()) for p in gp])
            tp, fp, fn = int((d & y).sum()), int((d & ~y).sum()), int((~d & y).sum()); pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            o[tag] = dict(thr=thr, TP=tp, FP=fp, FN=fn, P=round(pr, 3), R=round(rc, 3), F1=round(2 * pr * rc / max(pr + rc, 1e-9), 3))
        res["real_gt_report_only"][hn][name] = o; print("GT", hn, name, o, flush=True)
OUT.write_text(json.dumps(res, indent=1)); print("saved", OUT)
