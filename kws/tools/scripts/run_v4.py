#!/usr/bin/env python3
"""v4: train one KWS model on v4 data (v3.5 synth + real Common Voice Thai), target heads
"สวัสดี" (standalone word) and "Subway สวัสดี" (compound).

STRICT FROZEN GT RULE: real store GT is used ONLY for the final report. Checkpoint selection and
operating thresholds come from the v4 val split (synthetic + held-out CV speakers).

Usage:
  python kws/tools/scripts/run_v4.py --name v4_base_bigru --backbone base
  python kws/tools/scripts/run_v4.py --name v4_tiny_distilled_bigru --backbone tiny --teacher v4_base_bigru
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from kws.tools.core.audio import load_audio
from kws.tools.core.export_bench import benchmark_onnx_runtime, count_parameters, export_model_onnx
from kws.tools.core.paths import CLIP_SAMPLES, DATA_DIR, MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI, RUNS_DIR, SAMPLE_RATE
from kws.tools.nets.whisper_v3 import WhisperV3SequentialKWS
from kws.tools.scripts.eval_real_gt import build_utterance_windows, load_real_gt
from kws.tools.scripts.run_v35_benchmark import AsymmetricLowFNFocalBCE, WhisperV35DeepBiGRUKWS, export_fp16_onnx, f_beta
from kws.tools.scripts.run_v3_benchmark import (
    V3WavDataset,
    aggregate_v3_utterances,
    predict_logits_batches,
    predict_onnx_batches,
    sigmoid_np,
)

V4_DIR = DATA_DIR / "v4_synth"
HEADS = {"subway": 0, "sawasdee": 1, "subway_sawasdee": 2}


def load_split(split: str, tag: str = "") -> Tuple[np.ndarray, np.ndarray, List[str]]:
    rows = [json.loads(l) for l in (V4_DIR / f"manifest_{split}{tag}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    wavs = np.zeros((len(rows), CLIP_SAMPLES), dtype=np.float32)
    y = np.zeros((len(rows), 3), dtype=np.float32)
    for i, r in enumerate(rows):
        w = load_audio(DATA_DIR / r["audio_path"], target_sr=SAMPLE_RATE)[:CLIP_SAMPLES]
        wavs[i, : len(w)] = w
        y[i] = [r["y_subway"], r["y_sawasdee"], r["y_subway_sawasdee"]]
    return wavs, y, [r["subtype"] for r in rows]


def point(y: np.ndarray, s: np.ndarray, thr: float) -> Dict:
    pred = s >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum()); tn = int(((~pred) & (y == 0)).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"thr": round(float(thr), 4), "f1": round(f_beta(p, r, 1.0), 4), "f2": round(f_beta(p, r, 2.0), 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(p, 4), "recall": round(r, 4)}


def best_thr(y: np.ndarray, s: np.ndarray, beta: float) -> Dict:
    thrs = np.unique(np.concatenate([np.linspace(0.02, 0.99, 195), np.quantile(s, np.linspace(0, 1, 201))]))
    best = None
    for t in thrs:
        pt = point(y, s, t)
        k = pt["f1"] if beta == 1.0 else pt["f2"]
        if best is None or k > best[0]:
            best = (k, pt)
    return best[1]


def head_metrics(y: np.ndarray, s: np.ndarray, val_thr: Dict[str, float]) -> Dict:
    y = y.astype(np.int64)
    return {
        "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
        "roc_auc": round(float(roc_auc_score(y, s)), 4), "pr_auc": round(float(average_precision_score(y, s)), 4),
        "at_val_f1_thr": point(y, s, val_thr["f1"]),
        "at_val_f2_thr": point(y, s, val_thr["f2"]),
        "oracle_best_f1": best_thr(y, s, 1.0),
        "oracle_best_f2": best_thr(y, s, 2.0),
    }


def val_score(probs: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    return {k: float(average_precision_score(y[:, i], probs[:, i])) for k, i in HEADS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", choices=["base", "tiny", "base_2l"], default="base")
    ap.add_argument("--teacher", default="", help="run name whose train-set logits are distilled (tiny)")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--pos-weight", type=str, default="2.4,2.4,3.2")
    ap.add_argument("--gamma-neg", type=float, default=1.5)
    ap.add_argument("--distill-alpha", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=4040)
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--init", default="", help="warm-start from runs/<init>/best.pt")
    ap.add_argument("--exclude-subtypes", default="", help="comma list of train subtypes to drop")
    ap.add_argument("--manifest-tag", default="", help="e.g. _v41 -> manifest_{split}_v41.jsonl")
    ap.add_argument("--eval-only", action="store_true", help="score existing runs/<name>/model_fp16.onnx (baseline)")
    ap.add_argument("--gt-dates", default="", help="comma list of yyyymmdd: report real GT only for these recording dates "
                    "(v5 trains on the other dates; 20261123 is the held-out test date)")
    ap.add_argument("--version", default="v4", help="version tag written to the summary / MLflow")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    run_dir = RUNS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    print("1) loading v4 train/val")
    tr_x, tr_y, tr_sub = load_split("train", args.manifest_tag)
    if args.exclude_subtypes:
        keep = np.array([s not in set(args.exclude_subtypes.split(",")) for s in tr_sub])
        tr_x, tr_y = tr_x[keep], tr_y[keep]
    va_x, va_y, va_sub = load_split("val", args.manifest_tag)
    print(f"   train={len(tr_y)} val={len(va_y)}  pos(train) sub/saw/cmp={tr_y.sum(0).astype(int).tolist()}")

    if args.eval_only:
        fp16_path = run_dir / "model_fp16.onnx"
        tot_p = tr_p = fp32_mb = 0
        fp16_mb = round(fp16_path.stat().st_size / 2**20, 3)
        lat = {"ort_gpu_latency_ms": None, "ort_cpu_latency_ms": None}
        train_time, best_ep, best = 0.0, 0, float("nan")
        dev = torch.device("cuda")
    else:
        if args.backbone == "base":
            model = WhisperV3SequentialKWS("openai/whisper-base", head_type="bigru", proj_dim=256, dropout=0.25)
        elif args.backbone == "base_2l":
            model = WhisperV35DeepBiGRUKWS("openai/whisper-base", proj_dim=384, dropout=0.25)
        else:
            model = WhisperV3SequentialKWS("openai/whisper-tiny", head_type="bigru", proj_dim=256, dropout=0.25)
        tot_p, tr_p = count_parameters(model)
        if args.init:
            model.load_state_dict(torch.load(RUNS_DIR / args.init / "best.pt", map_location="cpu"))
            print(f"   warm-start from {args.init}")

        teacher = None
        if args.teacher:
            teacher = np.load(RUNS_DIR / args.teacher / "train_logits.npy").astype(np.float32)
            assert len(teacher) == len(tr_y), "teacher logits do not match train set"
        ds = V3WavDataset(tr_x, tr_y, teacher_logits=teacher, augment=True, seed=args.seed)

        dev = torch.device("cuda")
        model.to(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
        crit = AsymmetricLowFNFocalBCE(pos_weight=[float(v) for v in args.pos_weight.split(",")], gamma_neg=args.gamma_neg).to(dev)
        alpha = args.distill_alpha if teacher is not None else 0.0

        best, best_state, best_ep = -1.0, None, 0
        t0 = time.perf_counter()
        for ep in range(1, args.epochs + 1):
            model.train(); model.encoder.eval()
            tot, n = 0.0, 0
            for batch in loader:
                if teacher is not None:
                    xb, yb, tb = (b.to(dev, non_blocking=True) for b in batch)
                else:
                    (xb, yb), tb = (b.to(dev, non_blocking=True) for b in batch), None
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(xb)
                    loss = crit(lg, yb)
                    if tb is not None:
                        ld = F.binary_cross_entropy_with_logits(lg / 2.0, torch.sigmoid(tb / 2.0)) * 4.0
                        loss = (1 - alpha) * loss + alpha * ld
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += float(loss.item()); n += 1
            sched.step()
            vp = sigmoid_np(predict_logits_batches(model, va_x, batch_size=args.batch_size, use_bf16=True))
            vs = val_score(vp, va_y)
            sel = 0.5 * (vs["sawasdee"] + vs["subway_sawasdee"])  # target heads only
            mark = ""
            if sel > best:
                best, best_ep, best_state = sel, ep, copy.deepcopy(model.state_dict()); mark = " *"
            print(f"  ep {ep:02d} loss={tot/n:.4f} val PR-AUC sub={vs['subway']:.4f} saw={vs['sawasdee']:.4f} cmp={vs['subway_sawasdee']:.4f}{mark}", flush=True)
        train_time = round(time.perf_counter() - t0, 1)
        model.load_state_dict(best_state)
        torch.save(model.state_dict(), run_dir / "best.pt")
        np.save(run_dir / "train_logits.npy", predict_logits_batches(model, tr_x, batch_size=args.batch_size, use_bf16=True))

        # Export + FP16
        dummy = torch.randn(1, CLIP_SAMPLES)
        fp32_mb = export_model_onnx(model, dummy, run_dir / "model.onnx", input_name="audio")
        fp16_path, fp16_mb = export_fp16_onnx(run_dir / "model.onnx")
        lat = benchmark_onnx_runtime(fp16_path, dummy.numpy(), input_name="audio")

    # Thresholds from VAL (FP16 ONNX), never from GT
    vp16 = sigmoid_np(predict_onnx_batches(fp16_path, va_x, batch_size=32, use_gpu=True))
    val_thr = {}
    val_rep = {}
    for k, i in HEADS.items():
        b1, b2 = best_thr(va_y[:, i], vp16[:, i], 1.0), best_thr(va_y[:, i], vp16[:, i], 2.0)
        val_thr[k] = {"f1": b1["thr"], "f2": b2["thr"]}
        val_rep[k] = {"pr_auc": round(float(average_precision_score(va_y[:, i], vp16[:, i])), 4), "best_f1": b1, "best_f2": b2}
    cv_mask = np.array([s.startswith("cv_") for s in va_sub])
    val_rep["cv_only_sawasdee_pr_auc"] = round(float(average_precision_score(va_y[cv_mask, 1], vp16[cv_mask, 1])), 4)

    # Frozen real GT report
    recs, wavs = load_real_gt()
    gt_tag = ""
    if args.gt_dates:
        dates = set(args.gt_dates.split(","))
        keep = [i for i, r in enumerate(recs) if re.search(r"run-(\d{8})T", r["audio_rel"]).group(1) in dates]
        recs, wavs = [recs[i] for i in keep], [wavs[i] for i in keep]
        gt_tag = "_gt" + "-".join(sorted(dates))
        print(f"   real GT restricted to dates {sorted(dates)}: {len(recs)} utterances")
    win, spans = build_utterance_windows(wavs, stride_sec=0.25)
    gp = sigmoid_np(predict_onnx_batches(fp16_path, win, batch_size=32, use_gpu=True))
    utt = aggregate_v3_utterances(gp, spans)
    y_saw = np.array([int(r["has_sawasdee"]) for r in recs])
    y_sub = np.array([int(r["has_subway"]) for r in recs])
    y_cmp = y_saw * y_sub
    gt = {
        "sawasdee": head_metrics(y_saw, utt[:, 1], val_thr["sawasdee"]),
        "subway_sawasdee": head_metrics(y_cmp, utt[:, 3], val_thr["subway_sawasdee"]),
        "subway": head_metrics(y_sub, utt[:, 0], val_thr["subway"]),
    }
    only = (y_saw == 1) & (y_sub == 0)
    gt["sawasdee_standalone_scores"] = [round(float(v), 3) for v in utt[only, 1]]
    np.save(run_dir / (("v4_eval_gt_utt" if args.eval_only else "gt_utt_scores") + gt_tag + ".npy"), utt)

    rec = {
        "model_name": args.name, "version": args.version, "gt_dates": args.gt_dates or "all", "backbone": args.backbone, "teacher": args.teacher,
        "hypothesis": args.hypothesis,
        "hparams": {k: getattr(args, k) for k in ["manifest_tag", "init", "exclude_subtypes", "epochs", "lr", "batch_size", "pos_weight", "gamma_neg", "distill_alpha", "seed"]},
        "train": {"time_sec": train_time, "best_epoch": best_ep, "val_sel_pr_auc": round(best, 4),
                  "peak_vram_gb": round(torch.cuda.max_memory_allocated(dev) / 1024**3, 3) if not args.eval_only else None},
        "resources": {"total_params": tot_p, "trainable_params": tr_p, "onnx_fp32_mb": fp32_mb, "onnx_fp16_mb": fp16_mb,
                      "ort_gpu_fp16_ms": lat["ort_gpu_latency_ms"], "ort_cpu_fp16_ms": lat["ort_cpu_latency_ms"]},
        "val_fp16": val_rep, "val_thresholds": val_thr, "real_gt_fp16": gt,
    }
    (run_dir / (("v4_eval_summary" if args.eval_only else "real_gt_summary") + gt_tag + ".json")).write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

    for k in ["sawasdee", "subway_sawasdee"]:
        g = gt[k]
        a, o = g["at_val_f1_thr"], g["oracle_best_f1"]
        print(f"[GT {k} n_pos={g['n_pos']}] AUC={g['roc_auc']} PR-AUC={g['pr_auc']} | val-thr F1={a['f1']} TP={a['tp']} FP={a['fp']} FN={a['fn']} "
              f"| oracle F1={o['f1']} TP={o['tp']} FP={o['fp']}")
    print("standalone สวัสดี scores:", gt["sawasdee_standalone_scores"])

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI); mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    if args.eval_only:
        return
    with mlflow.start_run(run_name=f"{args.name}_{time.strftime('%Y%m%d_%H%M%S')}"):
        mlflow.set_tags({"model_name": args.name, "version": args.version, "gt_dates": args.gt_dates or "all", "eval_split": "real_gt_frozen", "hypothesis": args.hypothesis})
        mlflow.log_params(rec["hparams"] | {"backbone": args.backbone, "teacher": args.teacher})
        mlflow.log_metrics({
            "val_sel_pr_auc": best,
            "gt_saw_auc": gt["sawasdee"]["roc_auc"], "gt_saw_prauc": gt["sawasdee"]["pr_auc"],
            "gt_saw_valthr_f1": gt["sawasdee"]["at_val_f1_thr"]["f1"], "gt_saw_oracle_f1": gt["sawasdee"]["oracle_best_f1"]["f1"],
            "gt_cmp_auc": gt["subway_sawasdee"]["roc_auc"], "gt_cmp_prauc": gt["subway_sawasdee"]["pr_auc"],
            "gt_cmp_valthr_f1": gt["subway_sawasdee"]["at_val_f1_thr"]["f1"], "gt_cmp_oracle_f1": gt["subway_sawasdee"]["oracle_best_f1"]["f1"],
            "gt_cmp_oracle_f2": gt["subway_sawasdee"]["oracle_best_f2"]["f2"], "onnx_fp16_mb": fp16_mb,
        })


if __name__ == "__main__":
    main()
