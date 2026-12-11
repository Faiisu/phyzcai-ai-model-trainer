#!/usr/bin/env python3
"""Compare MOSS ASR (transcript match) with KWS v4 soup3 on the frozen real GT. EVAL ONLY. Run with any python with numpy+sklearn."""
import json, re, sys
import numpy as np
from sklearn.metrics import roc_auc_score
SUB = re.compile(r"(subway|ซับเวย์|ซับเว|สับเวย์|ซัพเวย์|ซัพเว)", re.I)
SAW = re.compile(r"(สวัสดี|หวัดดี|สวัดดี|sawasdee|sawadee)", re.I)
TAG = re.compile(r"\[\d+\.\d+\]|\[S\d+\]")
R = json.load(open("asr/runs/moss_asr_eval/gt_transcripts.json"))
K = np.load("kws/runs/v4_base_soup3/v4_eval_gt_utt.npy")  # [sub, saw, any, cmp_head, cmp_fused]
assert len(R) == len(K), (len(R), len(K))
train = {(l := json.loads(x))["source"]["utterance"] and (l["source"]["run"], l["source"]["segment"], l["source"]["utterance"]) for x in open("/home/air-520/workspaces/MOSS-fine-tune/labelled_dataset/dataset.jsonl")}
gt_c = np.array([bool(SUB.search(TAG.sub("", r["gt"])) and SAW.search(TAG.sub("", r["gt"]))) for r in R])
gt_s = np.array([bool(SAW.search(TAG.sub("", r["gt"]))) for r in R])
gt_sub = np.array([bool(SUB.search(TAG.sub("", r["gt"]))) for r in R])
pt = [TAG.sub("", r["pred"]) for r in R]
a_c = np.array([bool(SUB.search(t) and SAW.search(t)) for t in pt]); a_s = np.array([bool(SAW.search(t)) for t in pt]); a_sub = np.array([bool(SUB.search(t)) for t in pt])
seen = np.array([(r["source"]["run"], r["source"]["segment"], r["source"]["utterance"]) in train for r in R])
def m(p, g, mask):
    p, g = p[mask], g[mask]; tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
    P = tp / max(tp + fp, 1); Rr = tp / max(tp + fn, 1); return dict(TP=tp, FP=fp, FN=fn, P=round(P, 3), R=round(Rr, 3), F1=round(2 * P * Rr / max(P + Rr, 1e-9), 3))
out = {"n": len(R), "n_asr_train_clips_in_GT": int(seen.sum())}
for name, mask in [("all_1054", np.ones(len(R), bool)), ("heldout_for_asr", ~seen)]:
    d = {}
    d["compound"] = {"MOSS_ASR": m(a_c, gt_c, mask),
                     "KWS_v4_thr0.93": m(K[:, 3] >= .93, gt_c, mask), "KWS_v4_thr0.795": m(K[:, 3] >= .795, gt_c, mask)}
    d["sawasdee"] = {"MOSS_ASR": m(a_s, gt_s, mask), "KWS_v4_thr0.85": m(K[:, 1] >= .85, gt_s, mask), "KWS_v4_thr0.60": m(K[:, 1] >= .60, gt_s, mask)}
    d["subway"] = {"MOSS_ASR": m(a_sub, gt_sub, mask), "KWS_v4_thr0.48": m(K[:, 0] >= .48, gt_sub, mask)}
    d["positives"] = {"compound": int(gt_c[mask].sum()), "sawasdee": int(gt_s[mask].sum()), "subway": int(gt_sub[mask].sum())}
    out[name] = d
json.dump(out, open("asr/runs/moss_asr_eval/comparison.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
# error samples
for tag, idx in [("ASR missed compound", np.where(gt_c & ~a_c & ~seen)[0][:8]), ("ASR false compound", np.where(~gt_c & a_c)[0][:8])]:
    print(tag); [print("  ", repr(pt[i]), "|", TAG.sub("", R[i]["gt"]), "| kws", round(float(K[i, 3]), 2)) for i in idx]
