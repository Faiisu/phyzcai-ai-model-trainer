"""Detection metrics for the collar detector.

Inputs are plain structures so any backend can be scored:
- gts:   list (per image) of float arrays [M,5] = x1,y1,x2,y2,cls (original px)
- preds: list (per image) of dicts {boxes [N,4], scores [N], labels [N]}

Collar (class 0) predictions are scored against collar GT. Sleeve (class 1) predictions
are scored against sleeve GT separately (unmatched ones -> sleeve_fp_per_image).
"""
from __future__ import annotations

import contextlib
import io
from collections import defaultdict

import numpy as np

COLLAR, SLEEVE = 0, 1
THRESHOLDS = (0.25, 0.3, 0.4, 0.5)
DEPLOY_THR = 0.4
IOU_MATCH = 0.5
WIDTH_BUCKETS = (("<32", 0, 32), ("32-64", 32, 64), ("64-128", 64, 128), (">=128", 128, float("inf")))
AREA_BUCKETS = (("small", 0, 32 ** 2), ("medium", 32 ** 2, 96 ** 2), ("large", 96 ** 2, float("inf")))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float64)
    a, b = a.astype(np.float64), b.astype(np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (ix2 - ix1).clip(0) * (iy2 - iy1).clip(0)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-12)


def greedy_match(gt: np.ndarray, boxes: np.ndarray, scores: np.ndarray, iou_thr: float = IOU_MATCH):
    """One-to-one matching, predictions in descending score order, each takes the unmatched
    GT with the highest IoU >= iou_thr. Returns (pred_gt [N] gt index or -1, pred_iou [N],
    gt_pred [M] pred index or -1)."""
    n, m = len(boxes), len(gt)
    pred_gt, pred_iou, gt_pred = np.full(n, -1), np.zeros(n), np.full(m, -1)
    if not n or not m:
        return pred_gt, pred_iou, gt_pred
    ious = iou_matrix(boxes, gt)
    for i in np.argsort(-scores, kind="stable"):
        cand = np.where(gt_pred < 0, ious[i], -1.0)
        j = int(cand.argmax())
        if cand[j] >= iou_thr:
            pred_gt[i], pred_iou[i], gt_pred[j] = j, ious[i, j], i
    return pred_gt, pred_iou, gt_pred


def _cls(gt: np.ndarray, pred: dict, c: int, thr: float):
    g = gt[gt[:, 4] == c, :4] if len(gt) else np.zeros((0, 4))
    k = (pred["labels"] == c) & (pred["scores"] >= thr)
    return g, pred["boxes"][k], pred["scores"][k]


def prf(tp: int, fp: int, fn: int, n_img: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
            "fp_per_image": fp / n_img if n_img else 0.0}


def at_threshold(gts, preds, thr: float, idx=None) -> dict:
    idx = range(len(gts)) if idx is None else idx
    tp = fp = fn = sfp = 0
    n = 0
    for i in idx:
        n += 1
        g, b, s = _cls(gts[i], preds[i], COLLAR, thr)
        pg, _, gp = greedy_match(g, b, s)
        tp += int((pg >= 0).sum()); fp += int((pg < 0).sum()); fn += int((gp < 0).sum())
        g1, b1, s1 = _cls(gts[i], preds[i], SLEEVE, thr)
        pg1, _, _ = greedy_match(g1, b1, s1)
        sfp += int((pg1 < 0).sum())
    out = prf(tp, fp, fn, n)
    out["sleeve_fp"] = sfp
    out["sleeve_fp_per_image"] = sfp / n if n else 0.0
    return out


def recall_by_bucket(gts, preds, thr: float = DEPLOY_THR) -> dict:
    hit = defaultdict(lambda: [0, 0])
    for g_all, p in zip(gts, preds):
        g, b, s = _cls(g_all, p, COLLAR, thr)
        _, _, gp = greedy_match(g, b, s)
        for box, j in zip(g, gp):
            w, h = box[2] - box[0], box[3] - box[1]
            for name, lo, hi in WIDTH_BUCKETS:
                if lo <= w < hi:
                    hit["width " + name][0] += int(j >= 0); hit["width " + name][1] += 1
            for name, lo, hi in AREA_BUCKETS:
                if lo <= w * h < hi:
                    hit["area " + name][0] += int(j >= 0); hit["area " + name][1] += 1
    out = {}
    for key in [f"width {n}" for n, *_ in WIDTH_BUCKETS] + [f"area {n}" for n, *_ in AREA_BUCKETS]:
        tp, cnt = hit[key] if key in hit else (0, 0)
        out[key] = {"recall": tp / cnt if cnt else None, "tp": tp, "count": cnt}
    return out


def coco_map(gts, preds, idx=None) -> dict:
    """COCOeval bbox on class 0 with all predictions (no score threshold)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    idx = list(range(len(gts))) if idx is None else list(idx)
    images, anns, dets = [], [], []
    for i in idx:
        images.append({"id": i + 1})
        for b in gts[i]:
            if int(b[4]) != COLLAR:
                continue
            w, h = float(b[2] - b[0]), float(b[3] - b[1])
            anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": 1, "iscrowd": 0,
                         "bbox": [float(b[0]), float(b[1]), w, h], "area": w * h})
        p = preds[i]
        for box, s, l in zip(p["boxes"], p["scores"], p["labels"]):
            if int(l) != COLLAR:
                continue
            dets.append({"image_id": i + 1, "category_id": 1, "score": float(s),
                         "bbox": [float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])]})
    names = ["mAP50_95", "mAP50", "mAP75", "AP_small", "AP_medium", "AP_large",
             "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
    if not anns:
        return {k: None for k in names} | {"n_gt": 0, "n_dets": len(dets)}
    if not dets:
        return {k: 0.0 for k in names} | {"n_gt": len(anns), "n_dets": 0}
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "Manager_Collar"}]}
        cg.createIndex()
        cd = cg.loadRes(dets)
        ev = COCOeval(cg, cd, "bbox")
        ev.params.imgIds = [im["id"] for im in images]
        ev.evaluate(); ev.accumulate(); ev.summarize()
    out = {k: (float(v) if v >= 0 else None) for k, v in zip(names, ev.stats)}
    out.update(n_gt=len(anns), n_dets=len(dets))
    return out


def evaluate(gts, preds, sources) -> dict:
    """All metrics. `sources` is a per-image source name list for the per-source breakdown."""
    res = {"n_images": len(gts),
           "n_gt_collar": int(sum((g[:, 4] == COLLAR).sum() for g in gts if len(g))),
           "n_gt_sleeve": int(sum((g[:, 4] == SLEEVE).sum() for g in gts if len(g))),
           "coco": coco_map(gts, preds),
           "thresholds": {str(t): at_threshold(gts, preds, t) for t in THRESHOLDS},
           "deploy_threshold": DEPLOY_THR,
           "recall_by_size@0.4": recall_by_bucket(gts, preds, DEPLOY_THR)}
    by_src = defaultdict(list)
    for i, s in enumerate(sources):
        by_src[s].append(i)
    res["per_source"] = {}
    for s in sorted(by_src):
        idx = by_src[s]
        r = at_threshold(gts, preds, DEPLOY_THR, idx)
        r["n_images"] = len(idx)
        r["n_gt_collar"] = int(sum((gts[i][:, 4] == COLLAR).sum() for i in idx if len(gts[i])))
        r["AP50"] = coco_map(gts, preds, idx)["mAP50"]
        res["per_source"][s] = r
    return res
