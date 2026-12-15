"""Evaluation harness for dining table analysis baseline metrics (PHYZRA-15)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _binary_metrics(y_true: list[bool], y_pred: list[bool]) -> dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def evaluate_results(results: dict[str, Any], gt: dict[str, Any]) -> dict[str, Any]:
    """Compare pipeline results.json against ground-truth keyframe annotations."""
    pred_by_frame = {int(f["frame_idx"]): f for f in results["frames"]}

    occ_true: list[bool] = []
    occ_pred: list[bool] = []

    dirty_true: list[bool] = []
    dirty_pred: list[bool] = []

    count_abs_errors: list[int] = []
    count_exact = 0
    count_within_1 = 0
    per_table_errors: dict[str, list[int]] = {}

    missing_frames: list[int] = []

    for kf in gt["keyframes"]:
        fidx = int(kf["frame_idx"])
        pred_frame = pred_by_frame.get(fidx)
        if pred_frame is None:
            missing_frames.append(fidx)
            continue
        for tid, gt_t in kf["tables"].items():
            pt = pred_frame["tables"][tid]
            gt_occ = bool(gt_t["occupied"])
            pr_occ = bool(pt["occupied"])
            occ_true.append(gt_occ)
            occ_pred.append(pr_occ)

            # Evaluate dirty detection on unoccupied tables (where clearing decision applies)
            if not gt_occ and "dirty" in gt_t and gt_t["dirty"] is not None:
                dirty_true.append(bool(gt_t["dirty"]))
                dirty_pred.append(bool(pt["dirty"]))

            gt_cnt = int(gt_t["people_count"])
            pr_cnt = int(pt["people_count"])
            err = abs(pr_cnt - gt_cnt)
            count_abs_errors.append(err)
            if err == 0:
                count_exact += 1
            if err <= 1:
                count_within_1 += 1
            per_table_errors.setdefault(tid, []).append(err)

    n_cnt = len(count_abs_errors)
    people_metrics = {
        "n": n_cnt,
        "mae": round(sum(count_abs_errors) / n_cnt, 4) if n_cnt else 0.0,
        "exact_match_accuracy": round(count_exact / n_cnt, 4) if n_cnt else 0.0,
        "within_1_accuracy": round(count_within_1 / n_cnt, 4) if n_cnt else 0.0,
        "per_table_mae": {
            tid: round(sum(errs) / len(errs), 4) for tid, errs in sorted(per_table_errors.items())
        },
    }

    # Turnover evaluation (if expected turnovers are provided in GT)
    turnover_metrics: dict[str, Any] = {}
    if "expected_turnovers" in gt:
        exp = gt["expected_turnovers"]
        abs_errs = []
        exact_t = 0
        per_tbl = {}
        for tid, exp_val in exp.items():
            pred_val = int(results["summary"]["tables"][tid]["turnovers"])
            err = abs(pred_val - int(exp_val))
            abs_errs.append(err)
            if err == 0:
                exact_t += 1
            per_tbl[tid] = {"expected": int(exp_val), "predicted": pred_val}
        turnover_metrics = {
            "tables_evaluated": len(exp),
            "exact_match_accuracy": round(exact_t / len(exp), 4) if exp else 0.0,
            "mae": round(sum(abs_errs) / len(abs_errs), 4) if abs_errs else 0.0,
            "per_table": per_tbl,
        }

    return {
        "dataset": gt.get("dataset_name", "unknown"),
        "missing_frames": missing_frames,
        "feature_1_free_vs_occupied": _binary_metrics(occ_true, occ_pred),
        "feature_2_dirty_unoccupied": _binary_metrics(dirty_true, dirty_pred),
        "feature_3_turnover_tracking": turnover_metrics,
        "feature_4_people_count": people_metrics,
        "runtime": results.get("runtime", {}),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate table_analyze results.json against ground truth JSON.")
    ap.add_argument("--results", required=True, help="Path to results.json")
    ap.add_argument("--gt", required=True, help="Path to ground-truth JSON")
    ap.add_argument("--out", default="", help="Optional path to write evaluation metrics JSON")
    args = ap.parse_args(argv)

    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    report = evaluate_results(results, gt)

    text = json.dumps(report, indent=2)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
