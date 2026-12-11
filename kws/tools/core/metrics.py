"""Unified KWS evaluation metrics for both clip-level and continuous long-stream audio."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from kws.tools.core.paths import ID_TO_LABEL, KEYWORD_LABELS, LABEL_TO_ID, LABELS


def evaluate_clips(
    probs: np.ndarray,
    records: List[Dict],
) -> Dict:
    """Compute comprehensive clip-level KWS metrics from softmax probabilities [N, 3]."""
    y_true = np.array([int(r["label_id"]) for r in records], dtype=np.int64)
    y_pred = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )

    per_class = {}
    roc_aucs = {}
    for cls_id, name in enumerate(LABELS):
        per_class[name] = {
            "precision": round(float(prec[cls_id]), 4),
            "recall": round(float(rec[cls_id]), 4),
            "f1": round(float(f1[cls_id]), 4),
        }
        binary_true = (y_true == cls_id).astype(np.int64)
        if binary_true.min() != binary_true.max():
            roc_aucs[name] = round(float(roc_auc_score(binary_true, probs[:, cls_id])), 4)
        else:
            roc_aucs[name] = 0.0
        per_class[name]["roc_auc"] = roc_aucs[name]

    # Targeted error breakdown (hard negatives, pure noise, subway EN vs TH)
    hn_idx = [i for i, r in enumerate(records) if r.get("subtype") == "hard_negative"]
    noise_idx = [i for i, r in enumerate(records) if str(r.get("subtype", "")).startswith("pure_noise")]
    sub_en_idx = [i for i, r in enumerate(records) if r["label"] == "subway" and r.get("lang") == "en"]
    sub_th_idx = [i for i, r in enumerate(records) if r["label"] == "subway" and r.get("lang") == "th"]

    hard_neg_fpr = float(np.mean(y_pred[hn_idx] != 0)) if hn_idx else 0.0
    pure_noise_fpr = float(np.mean(y_pred[noise_idx] != 0)) if noise_idx else 0.0
    sub_en_rec = float(np.mean(y_pred[sub_en_idx] == LABEL_TO_ID["subway"])) if sub_en_idx else 0.0
    sub_th_rec = float(np.mean(y_pred[sub_th_idx] == LABEL_TO_ID["subway"])) if sub_th_idx else 0.0

    # Collect worst errors (high-confidence mistakes)
    errors = []
    for i, r in enumerate(records):
        if y_pred[i] != y_true[i]:
            errors.append(
                {
                    "id": r.get("id", str(i)),
                    "expected": ID_TO_LABEL[int(y_true[i])],
                    "predicted": ID_TO_LABEL[int(y_pred[i])],
                    "pred_prob": round(float(probs[i, y_pred[i]]), 4),
                    "true_prob": round(float(probs[i, y_true[i]]), 4),
                    "subtype": r.get("subtype", ""),
                    "lang": r.get("lang", ""),
                    "speaker": r.get("speaker", ""),
                    "text": r.get("text", ""),
                    "snr_db": r.get("snr_db", None),
                }
            )
    errors.sort(key=lambda e: -e["pred_prob"])

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    return {
        "clip_accuracy": round(acc, 4),
        "clip_macro_f1": round(macro_f1, 4),
        "clip_keyword_f1": round(
            0.5 * (per_class["subway"]["f1"] + per_class["sawasdee"]["f1"]), 4
        ),
        "clip_keyword_roc_auc": round(
            0.5 * (roc_aucs["subway"] + roc_aucs["sawasdee"]), 4
        ),
        "hard_neg_fpr": round(hard_neg_fpr, 4),
        "pure_noise_fpr": round(pure_noise_fpr, 4),
        "subway_en_recall": round(sub_en_rec, 4),
        "subway_th_recall": round(sub_th_rec, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "worst_errors": errors[:8],
    }


def _extract_triggers(
    centers: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    cooldown_sec: float = 1.5,
) -> List[float]:
    """Convert sliding-window probabilities into debounced trigger timestamps."""
    triggers: List[float] = []
    last_trig = -1e9
    i = 0
    n = len(scores)
    while i < n:
        if scores[i] >= threshold and (centers[i] - last_trig) >= cooldown_sec:
            # Find local peak within a short burst window (up to 1.0s)
            j = i
            best_idx = i
            while j < n and (centers[j] - centers[i]) <= 1.0 and scores[j] >= threshold:
                if scores[j] > scores[best_idx]:
                    best_idx = j
                j += 1
            triggers.append(float(centers[best_idx]))
            last_trig = float(centers[best_idx])
            i = j
        else:
            i += 1
    return triggers


def score_stream_at_threshold(
    stream_predictions: List[Dict],
    keyword: str,
    threshold: float,
    cooldown_sec: float = 1.5,
    tol_before_sec: float = 0.75,
    tol_after_sec: float = 1.25,
) -> Dict:
    """Evaluate one keyword across all continuous streams at a single threshold."""
    cls_id = LABEL_TO_ID[keyword]
    total_events = 0
    matched_events = 0
    false_alarms = 0
    total_sec = 0.0

    for sp in stream_predictions:
        total_sec += float(sp["duration_sec"])
        centers = sp["centers"]
        scores = sp["probs"][:, cls_id]
        gt_events = [e for e in sp["events"] if e["label"] == keyword]
        total_events += len(gt_events)

        triggers = _extract_triggers(centers, scores, threshold=threshold, cooldown_sec=cooldown_sec)
        matched_gt = set()
        for t in triggers:
            hit_idx = None
            for gi, ev in enumerate(gt_events):
                if gi in matched_gt:
                    continue
                if (ev["start_sec"] - tol_before_sec) <= t <= (ev["end_sec"] + tol_after_sec):
                    hit_idx = gi
                    break
            if hit_idx is not None:
                matched_gt.add(hit_idx)
                matched_events += 1
            else:
                false_alarms += 1

    total_hours = max(total_sec / 3600.0, 1e-6)
    recall = matched_events / max(total_events, 1)
    fa_per_hour = false_alarms / total_hours
    return {
        "threshold": round(float(threshold), 4),
        "recall": round(float(recall), 4),
        "matched": int(matched_events),
        "total_events": int(total_events),
        "false_alarms": int(false_alarms),
        "fa_per_hour": round(float(fa_per_hour), 3),
        "total_hours": round(float(total_hours), 4),
    }


def evaluate_streams(
    val_stream_preds: List[Dict],
    test_stream_preds: List[Dict],
    target_fa_budgets: Tuple[float, ...] = (0.0, 2.0, 4.0, 6.0),
) -> Dict:
    """Compute sliding-window Recall @ FA/hr DET curves + val-calibrated operating point."""
    thresholds = np.concatenate(
        [
            np.linspace(0.05, 0.90, 35),
            np.linspace(0.91, 0.995, 18),
        ]
    )

    per_kw = {}
    for kw in KEYWORD_LABELS:
        # 1. Calibrate operating threshold strictly on validation streams (target <= 2.0 FA/hr)
        val_points = [score_stream_at_threshold(val_stream_preds, kw, float(t)) for t in thresholds]
        feasible = [p for p in val_points if p["fa_per_hour"] <= 2.0]
        if feasible:
            # Highest recall; break ties with lowest FA/hr, then higher threshold
            best_val = max(feasible, key=lambda p: (p["recall"], -p["fa_per_hour"], p["threshold"]))
        else:
            best_val = min(val_points, key=lambda p: (p["fa_per_hour"], -p["recall"]))
        cal_thr = best_val["threshold"]

        # 2. Evaluate frozen test streams at the val-calibrated threshold
        test_at_cal = score_stream_at_threshold(test_stream_preds, kw, cal_thr)

        # 3. Compute full test DET curve for Recall @ fixed FA/hr budgets
        test_points = [score_stream_at_threshold(test_stream_preds, kw, float(t)) for t in thresholds]
        recall_at_fa = {}
        for budget in target_fa_budgets:
            ok = [p["recall"] for p in test_points if p["fa_per_hour"] <= budget + 1e-9]
            recall_at_fa[f"recall_at_{int(budget)}fa_hr"] = round(max(ok), 4) if ok else 0.0

        # Area-like summary: average best recall across FA/hr budgets [0, 2, 4, 6]
        mean_det_recall = float(np.mean(list(recall_at_fa.values())))

        per_kw[kw] = {
            "val_calibrated_threshold": cal_thr,
            "val_calibrated_test_recall": test_at_cal["recall"],
            "val_calibrated_test_fa_hr": test_at_cal["fa_per_hour"],
            "val_calibrated_test_false_alarms": test_at_cal["false_alarms"],
            **recall_at_fa,
            "mean_recall_0_to_6_fa_hr": round(mean_det_recall, 4),
        }

    summary = {
        "stream_recall_at_0fa_hr": round(
            0.5 * (per_kw["subway"]["recall_at_0fa_hr"] + per_kw["sawasdee"]["recall_at_0fa_hr"]), 4
        ),
        "stream_recall_at_2fa_hr": round(
            0.5 * (per_kw["subway"]["recall_at_2fa_hr"] + per_kw["sawasdee"]["recall_at_2fa_hr"]), 4
        ),
        "stream_recall_at_4fa_hr": round(
            0.5 * (per_kw["subway"]["recall_at_4fa_hr"] + per_kw["sawasdee"]["recall_at_4fa_hr"]), 4
        ),
        "stream_mean_recall_0_6fa": round(
            0.5
            * (
                per_kw["subway"]["mean_recall_0_to_6_fa_hr"]
                + per_kw["sawasdee"]["mean_recall_0_to_6_fa_hr"]
            ),
            4,
        ),
        "stream_val_cal_recall": round(
            0.5
            * (
                per_kw["subway"]["val_calibrated_test_recall"]
                + per_kw["sawasdee"]["val_calibrated_test_recall"]
            ),
            4,
        ),
        "stream_val_cal_fa_hr": round(
            0.5
            * (
                per_kw["subway"]["val_calibrated_test_fa_hr"]
                + per_kw["sawasdee"]["val_calibrated_test_fa_hr"]
            ),
            3,
        ),
        "per_keyword": per_kw,
    }
    return summary
