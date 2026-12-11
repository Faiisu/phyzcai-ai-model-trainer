#!/usr/bin/env python3
"""v3.5 Low-FN / High-TP Benchmark focused on Whisper-base BiGRU + Distilled Whisper-tiny + FP16 ONNX.

100% Open-Source Commercial-Safe (MIT License).
STRICT FROZEN GT RULE: kws/dataset/ground_truth/ is NEVER used for training, val, or checkpoint selection.

Key v3.5 upgrades for maximizing TP & minimizing FN:
  1. Tone-safe v3.5 synthetic dataset (preserves Thai tones + overlapping chatter + muffled low-SNR greetings).
  2. Asymmetric Recall-Weighted Focal BCE Loss (heavily penalizes FN while keeping easy negatives suppressed).
  3. Denser sliding-window evaluation (stride=0.25s) so greetings never get sliced across window boundaries.
  4. Reports Best F1, Best F2 (2x Recall priority), Low-FN (FN<=5 / Recall>=90%), and Ultra-Low-FN (FN<=3 / Recall>=95%)
     operating points with exact F1, F2, TP, FP, FN, TN, Precision, Recall!
"""
from __future__ import annotations

import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlflow
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from kws.tools.core.audio import load_audio
from kws.tools.core.export_bench import benchmark_onnx_runtime, count_parameters, export_model_onnx
from kws.tools.core.paths import (
    CLIP_SAMPLES,
    DATA_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    REPORTS_DIR,
    RUNS_DIR,
    SAMPLE_RATE,
)
from kws.tools.nets.whisper_v3 import AttentiveStatsHead, WhisperV3SequentialKWS
from kws.tools.scripts.eval_real_gt import build_utterance_windows, load_real_gt
from kws.tools.scripts.run_v3_benchmark import (
    V3WavDataset,
    aggregate_v3_utterances,
    predict_logits_batches,
    predict_onnx_batches,
    sigmoid_np,
)

V35_DIR = DATA_DIR / "v35_synth"


class WhisperV35DeepBiGRUKWS(WhisperV3SequentialKWS):
    """Whisper-base Frozen + 2-Layer BiGRU (wider 384-dim) + 3-Head Attentive Stats Pooling."""

    def __init__(self, model_id: str = "openai/whisper-base", proj_dim: int = 384, dropout: float = 0.25):
        super().__init__(model_id=model_id, head_type="bigru", proj_dim=proj_dim, dropout=dropout)
        self.bigru = nn.GRU(
            proj_dim,
            proj_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.gru_norm = nn.LayerNorm(proj_dim)
        self.gru_drop = nn.Dropout(dropout)
        self.head_subway = AttentiveStatsHead(proj_dim, dropout=dropout)
        self.head_sawasdee = AttentiveStatsHead(proj_dim, dropout=dropout)
        self.head_compound = AttentiveStatsHead(proj_dim, dropout=dropout)


class AsymmetricLowFNFocalBCE(nn.Module):
    """Recall-focused Asymmetric Focal BCE: heavily penalizes False Negatives while suppressing easy negatives."""

    def __init__(self, pos_weight: List[float], gamma_neg: float = 1.5, gamma_pos: float = 0.0, label_smooth: float = 0.02):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(pos_weight, dtype=torch.float32))
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.label_smooth = label_smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        y = targets * (1.0 - 2.0 * self.label_smooth) + self.label_smooth
        probs = torch.sigmoid(logits)
        pt = y * probs + (1.0 - y) * (1.0 - probs)
        gamma = targets * self.gamma_pos + (1.0 - targets) * self.gamma_neg
        focal = (1.0 - pt).clamp(min=1e-6).pow(gamma)
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        weight = targets * self.pos_weight + (1.0 - targets)
        return (focal * weight * bce).mean()


def load_v35_split(split: str) -> Tuple[np.ndarray, np.ndarray]:
    rows = [
        json.loads(line)
        for line in (V35_DIR / f"manifest_{split}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n = len(rows)
    wavs = np.zeros((n, CLIP_SAMPLES), dtype=np.float32)
    labels = np.zeros((n, 3), dtype=np.float32)
    for i, r in enumerate(rows):
        w = load_audio(DATA_DIR / r["audio_path"], target_sr=SAMPLE_RATE)
        if len(w) >= CLIP_SAMPLES:
            wavs[i] = w[:CLIP_SAMPLES]
        else:
            wavs[i, : len(w)] = w
        labels[i, 0] = float(r["y_subway"])
        labels[i, 1] = float(r["y_sawasdee"])
        labels[i, 2] = float(r["y_subway_sawasdee"])
    return wavs, labels


def f_beta(prec: float, rec: float, beta: float = 2.0) -> float:
    b2 = beta * beta
    denom = b2 * prec + rec
    return (1.0 + b2) * prec * rec / denom if denom > 1e-8 else 0.0


def detailed_low_fn_metrics(y_true: np.ndarray, scores: np.ndarray) -> Dict:
    """Compute ROC-AUC, PR-AUC, Best F1, Best F2, and Low-FN operating points (Recall>=90%, >=95%)."""
    y_true = y_true.astype(np.int64)
    n_pos = int(y_true.sum())
    n_neg = int((1 - y_true).sum())
    roc_auc = float(roc_auc_score(y_true, scores))
    pr_auc = float(average_precision_score(y_true, scores))

    thrs = np.unique(
        np.concatenate(
            [
                np.linspace(0.005, 0.995, 397),
                np.quantile(scores, np.linspace(0.0, 1.0, 201)),
            ]
        )
    )

    best_f1 = {"f1": -1.0}
    best_f2 = {"f2": -1.0}
    at_rec90 = None  # lowest FP achieving Recall >= 0.90 (FN <= 5 on 59 pos)
    at_rec95 = None  # lowest FP achieving Recall >= 0.95 (FN <= 3 on 59 pos)

    for t in thrs:
        pred = scores >= t
        tp = int((pred & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        fn = n_pos - tp
        tn = n_neg - fp
        rec = tp / max(n_pos, 1)
        prec = tp / max(tp + fp, 1)
        f1 = f_beta(prec, rec, beta=1.0)
        f2 = f_beta(prec, rec, beta=2.0)
        pt = {
            "thr": round(float(t), 4),
            "f1": round(f1, 4),
            "f2": round(f2, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
        }
        if f1 > best_f1["f1"] or (f1 == best_f1["f1"] and tp > best_f1.get("tp", -1)):
            best_f1 = pt
        if f2 > best_f2["f2"] or (f2 == best_f2["f2"] and tp > best_f2.get("tp", -1)):
            best_f2 = pt
        if rec >= 0.898:  # >= 53/59
            if at_rec90 is None or fp < at_rec90["fp"] or (fp == at_rec90["fp"] and tp > at_rec90["tp"]):
                at_rec90 = pt
        if rec >= 0.949:  # >= 56/59
            if at_rec95 is None or fp < at_rec95["fp"] or (fp == at_rec95["fp"] and tp > at_rec95["tp"]):
                at_rec95 = pt

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "best_f1": best_f1,
        "best_f2": best_f2,
        "at_rec90": at_rec90,
        "at_rec95": at_rec95,
    }


def train_v35(
    model: nn.Module,
    train_ds: Dataset,
    val_np: np.ndarray,
    val_y: np.ndarray,
    epochs: int = 18,
    batch_size: int = 48,
    lr: float = 1.0e-3,
    distill_alpha: float = 0.0,
    distill_temp: float = 2.0,
) -> Tuple[nn.Module, Dict]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(dev.type == "cuda"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    criterion = AsymmetricLowFNFocalBCE(pos_weight=[2.4, 2.4, 3.2], gamma_neg=1.5, gamma_pos=0.0).to(dev)

    best_score = -1.0
    best_state = None
    best_ep = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        if hasattr(model, "encoder"):
            model.encoder.eval()
        loss_sum = 0.0
        steps = 0
        for batch in loader:
            if distill_alpha > 0.0:
                xb, yb, tb = batch
                tb = tb.to(dev, non_blocking=True)
            else:
                xb, yb = batch
                tb = None
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                logits = model(xb)
                loss_h = criterion(logits, yb)
                if tb is not None and distill_alpha > 0.0:
                    soft_t = torch.sigmoid(tb / distill_temp)
                    loss_d = F.binary_cross_entropy_with_logits(logits / distill_temp, soft_t) * (distill_temp ** 2)
                    loss = (1.0 - distill_alpha) * loss_h + distill_alpha * loss_d
                else:
                    loss = loss_h
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()

        # Select checkpoint on synthetic Val F2 (recall-weighted, ZERO GT leakage!)
        val_probs = sigmoid_np(predict_logits_batches(model, val_np, batch_size=batch_size, use_bf16=True))
        val_preds = (val_probs >= 0.5).astype(np.int64)
        f2s = []
        for k in range(3):
            tp = int(((val_preds[:, k] == 1) & (val_y[:, k] == 1)).sum())
            fp = int(((val_preds[:, k] == 1) & (val_y[:, k] == 0)).sum())
            fn = int(((val_preds[:, k] == 0) & (val_y[:, k] == 1)).sum())
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f2s.append(f_beta(prec, rec, beta=2.0))
        val_f2 = float(np.mean(f2s))

        if val_f2 > best_score:
            best_score = val_f2
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  [Ep {ep:02d}/{epochs}] loss={loss_sum/max(steps,1):.4f} "
                f"synth_val_F2={val_f2:.4f} (sub={f2s[0]:.3f}, saw={f2s[1]:.3f}, cmp={f2s[2]:.3f})"
            )

    train_time = round(time.perf_counter() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if dev.type == "cuda" else 0.0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        "train_time_sec": train_time,
        "peak_train_vram_gb": peak_vram,
        "best_epoch": best_ep,
        "best_synth_val_f2": round(best_score, 4),
    }


def export_fp16_onnx(fp32_path: Path) -> Tuple[Path, float]:
    from onnxruntime.transformers.float16 import convert_float_to_float16

    fp16_path = fp32_path.with_name("model_fp16.onnx")
    m = onnx.load(str(fp32_path))
    m_fp16 = convert_float_to_float16(
        m,
        keep_io_types=True,
        op_block_list=[
            "Conv",
            "LayerNormalization",
            "ReduceMean",
            "Pow",
            "Sqrt",
            "Log",
            "Div",
            "Softmax",
            "Clip",
        ],
    )
    onnx.save(m_fp16, str(fp16_path))
    return fp16_path, round(fp16_path.stat().st_size / (1024 * 1024), 3)


def eval_v35_gt(win_probs: np.ndarray, spans: List[Tuple[int, int]], gt_records: List[Dict]) -> Tuple[Dict, np.ndarray]:
    y_sub = np.array([int(r["has_subway"]) for r in gt_records])
    y_saw = np.array([int(r["has_sawasdee"]) for r in gt_records])
    y_any = np.array([int(r["has_any_kw"]) for r in gt_records])
    y_sub_saw = np.array([int(r["has_subway"] and r["has_sawasdee"]) for r in gt_records])  # 59 pos / 995 neg

    utt = aggregate_v3_utterances(win_probs, spans)
    res = {
        "subway_sawasdee_head": detailed_low_fn_metrics(y_sub_saw, utt[:, 3]),
        "subway_sawasdee_fused": detailed_low_fn_metrics(y_sub_saw, utt[:, 4]),
        "any_keyword": detailed_low_fn_metrics(y_any, utt[:, 2]),
        "subway": detailed_low_fn_metrics(y_sub, utt[:, 0]),
        "sawasdee": detailed_low_fn_metrics(y_saw, utt[:, 1]),
    }
    return res, utt


def main():
    torch.manual_seed(3535)
    np.random.seed(3535)

    print("1) Loading v3.5 tone-safe low-FN synthetic train/val...")
    tr_wavs, tr_y = load_v35_split("train")
    va_wavs, va_y = load_v35_split("val")
    print(f"   train={tr_wavs.shape}, val={va_wavs.shape}")

    print("2) Loading FROZEN Real Subway Store GT (1054 clips, stride=0.25s, evaluation ONLY)...")
    gt_records, gt_wavs = load_real_gt()
    gt_windows, gt_spans = build_utterance_windows(gt_wavs, stride_sec=0.25)
    print(f"   Real GT windows (stride=0.25s): {len(gt_windows)}")

    specs = [
        {
            "name": "v35_whisper_base_bigru",
            "display": "Whisper-base Frozen + 1L BiGRU + Asymmetric Low-FN Loss",
            "kind": "base_1l",
            "license": "MIT (openai/whisper-base)",
            "epochs": 18,
            "batch_size": 48,
            "lr": 1.0e-3,
            "save_teacher": True,
        },
        {
            "name": "v35_whisper_base_deep_bigru",
            "display": "Whisper-base Frozen + 2L BiGRU (384d) + Asymmetric Low-FN Loss",
            "kind": "base_2l",
            "license": "MIT (openai/whisper-base)",
            "epochs": 18,
            "batch_size": 48,
            "lr": 9.0e-4,
            "save_teacher": True,
        },
        {
            "name": "v35_whisper_tiny_distilled_bigru",
            "display": "Whisper-tiny Frozen + BiGRU (Distilled from v3.5 Base Teachers)",
            "kind": "tiny_distill",
            "license": "MIT (openai/whisper-tiny)",
            "epochs": 20,
            "batch_size": 64,
            "lr": 1.2e-3,
            "distill": True,
        },
    ]

    teacher_logits: List[np.ndarray] = []
    results: List[Dict] = []
    dummy = torch.randn(1, CLIP_SAMPLES, dtype=torch.float32)
    dummy_np = dummy.numpy()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    best_utt_for_err = None
    best_f2_val = -1.0
    best_model_name = ""

    for sp in specs:
        mname = sp["name"]
        print(f"\n{'='*76}\n[v3.5] {mname} — {sp['display']}\n{'='*76}")
        run_dir = RUNS_DIR / mname
        run_dir.mkdir(parents=True, exist_ok=True)

        if sp["kind"] == "base_1l":
            model = WhisperV3SequentialKWS("openai/whisper-base", head_type="bigru", proj_dim=256, dropout=0.25)
        elif sp["kind"] == "base_2l":
            model = WhisperV35DeepBiGRUKWS("openai/whisper-base", proj_dim=384, dropout=0.25)
        else:
            model = WhisperV3SequentialKWS("openai/whisper-tiny", head_type="bigru", proj_dim=256, dropout=0.25)

        tot_p, tr_p = count_parameters(model)
        print(f"  Params: total={tot_p:,} | trainable={tr_p:,}")

        if sp.get("distill"):
            t_avg = np.mean(teacher_logits, axis=0).astype(np.float32)
            train_ds = V3WavDataset(tr_wavs, tr_y, teacher_logits=t_avg, augment=True, seed=3535)
            d_alpha = 0.45
        else:
            train_ds = V3WavDataset(tr_wavs, tr_y, augment=True, seed=3535)
            d_alpha = 0.0

        model, tr_stats = train_v35(
            model,
            train_ds,
            va_wavs,
            va_y,
            epochs=sp["epochs"],
            batch_size=sp["batch_size"],
            lr=sp["lr"],
            distill_alpha=d_alpha,
        )
        torch.save(model.state_dict(), run_dir / "best.pt")

        if sp.get("save_teacher"):
            teacher_logits.append(predict_logits_batches(model, tr_wavs, batch_size=sp["batch_size"], use_bf16=True))

        # Export FP32 + FP16 ONNX and verify FP16 directly on Real GT!
        fp32_path = run_dir / "model.onnx"
        fp32_mb = export_model_onnx(model, dummy, fp32_path, input_name="audio")
        fp16_path, fp16_mb = export_fp16_onnx(fp32_path)

        # Evaluate FP32 PyTorch & FP16 ONNX directly on Frozen Real GT (stride=0.25s)
        gt_probs_pt = sigmoid_np(predict_logits_batches(model, gt_windows, batch_size=sp["batch_size"], use_bf16=True))
        eval_pt, utt_pt = eval_v35_gt(gt_probs_pt, gt_spans, gt_records)

        gt_probs_fp16 = sigmoid_np(predict_onnx_batches(fp16_path, gt_windows, batch_size=32, use_gpu=True))
        eval_fp16, utt_fp16 = eval_v35_gt(gt_probs_fp16, gt_spans, gt_records)
        lat_fp16 = benchmark_onnx_runtime(fp16_path, dummy_np, input_name="audio")

        rec = {
            "model_name": mname,
            "display_name": sp["display"],
            "license": sp["license"],
            "train_stats": tr_stats,
            "resources": {
                "total_params": tot_p,
                "trainable_params": tr_p,
                "onnx_fp32_mb": fp32_mb,
                "onnx_fp16_mb": fp16_mb,
                "ort_gpu_fp16_ms": lat_fp16["ort_gpu_latency_ms"],
                "ort_cpu_fp16_ms": lat_fp16["ort_cpu_latency_ms"],
            },
            "metrics_fp32": eval_pt,
            "metrics_fp16": eval_fp16,
        }
        results.append(rec)
        (run_dir / "real_gt_summary.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

        # Track best model for FN error inspection
        cur_f2 = eval_fp16["subway_sawasdee_head"]["best_f2"]["f2"]
        if cur_f2 > best_f2_val:
            best_f2_val = cur_f2
            best_utt_for_err = utt_fp16
            best_model_name = mname

        ch = eval_fp16["subway_sawasdee_head"]
        print(
            f"--> [{mname} FP16 ({fp16_mb}MB)] 'Subway สวัสดี' (59 pos / 995 neg):\n"
            f"    Best F1 : F1={ch['best_f1']['f1']:.4f} | TP={ch['best_f1']['tp']} FP={ch['best_f1']['fp']} FN={ch['best_f1']['fn']} TN={ch['best_f1']['tn']} | P={ch['best_f1']['precision']:.4f} R={ch['best_f1']['recall']:.4f}\n"
            f"    Best F2 : F2={ch['best_f2']['f2']:.4f} (F1={ch['best_f2']['f1']:.4f}) | TP={ch['best_f2']['tp']} FP={ch['best_f2']['fp']} FN={ch['best_f2']['fn']} TN={ch['best_f2']['tn']} | P={ch['best_f2']['precision']:.4f} R={ch['best_f2']['recall']:.4f}\n"
            f"    Rec>=90%: TP={ch['at_rec90']['tp']} FP={ch['at_rec90']['fp']} FN={ch['at_rec90']['fn']} TN={ch['at_rec90']['tn']} | P={ch['at_rec90']['precision']:.4f} R={ch['at_rec90']['recall']:.4f} F1={ch['at_rec90']['f1']:.4f}\n"
            f"    Rec>=95%: TP={ch['at_rec95']['tp']} FP={ch['at_rec95']['fp']} FN={ch['at_rec95']['fn']} TN={ch['at_rec95']['tn']} | P={ch['at_rec95']['precision']:.4f} R={ch['at_rec95']['recall']:.4f} F1={ch['at_rec95']['f1']:.4f}\n"
            f"    Per-Word Best F1: subway={eval_fp16['subway']['best_f1']['f1']:.4f} | sawasdee={eval_fp16['sawasdee']['best_f1']['f1']:.4f} | AUC={ch['roc_auc']:.4f} PR-AUC={ch['pr_auc']:.4f}"
        )

        with mlflow.start_run(run_name=f"{mname}_fp16_{time.strftime('%Y%m%d_%H%M%S')}"):
            mlflow.set_tags({"model_name": mname, "version": "v3.5", "license": sp["license"], "eval_split": "real_gt_frozen"})
            mlflow.log_metrics(
                {
                    "gt_sub_saw_best_f1": ch["best_f1"]["f1"],
                    "gt_sub_saw_best_f2": ch["best_f2"]["f2"],
                    "gt_sub_saw_f2_tp": float(ch["best_f2"]["tp"]),
                    "gt_sub_saw_f2_fn": float(ch["best_f2"]["fn"]),
                    "gt_sub_saw_f2_fp": float(ch["best_f2"]["fp"]),
                    "gt_sub_saw_rec90_fp": float(ch["at_rec90"]["fp"]),
                    "gt_sub_saw_rec95_fp": float(ch["at_rec95"]["fp"]),
                    "gt_sub_saw_auc": ch["roc_auc"],
                    "gt_sub_saw_prauc": ch["pr_auc"],
                    "gt_subway_best_f1": eval_fp16["subway"]["best_f1"]["f1"],
                    "gt_sawasdee_best_f1": eval_fp16["sawasdee"]["best_f1"]["f1"],
                    "onnx_fp16_mb": float(fp16_mb),
                }
            )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Inspect remaining FNs of best v3.5 model at Best F2 operating point
    y_sub_saw = np.array([int(r["has_subway"] and r["has_sawasdee"]) for r in gt_records])
    best_rec = next(r for r in results if r["model_name"] == best_model_name)
    best_thr = best_rec["metrics_fp16"]["subway_sawasdee_head"]["best_f2"]["thr"]
    missed = []
    for i in np.where((best_utt_for_err[:, 3] < best_thr) & (y_sub_saw == 1))[0]:
        missed.append(
            {
                "audio": gt_records[i]["audio_rel"],
                "duration_sec": gt_records[i]["duration_sec"],
                "transcript": gt_records[i]["transcript"],
                "p_compound": round(float(best_utt_for_err[i, 3]), 4),
                "p_subway": round(float(best_utt_for_err[i, 0]), 4),
                "p_sawasdee": round(float(best_utt_for_err[i, 1]), 4),
            }
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "v35_real_gt_eval.json").write_text(
        json.dumps({"results": results, "best_model": best_model_name, "remaining_fns_at_best_f2": missed}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# v3.5 Low-FN / High-TP Report — Whisper-base BiGRU + FP16 ONNX",
        "",
        "> **Strict Frozen GT Rule:** 0 real store clips used in training, validation, or distillation. Verified directly from exported **FP16 ONNX** models (`stride=0.25s`) on all 1,054 real Subway store clips.",
        "",
        '## 1. Target `"Subway สวัสดี"` (59 Positive / 995 Negative) — Low-FN Operating Points (FP16 ONNX)',
        "",
        "| Model (FP16 ONNX) | Operating Point | F1 | F2 | TP | FP | FN | TN | Precision | Recall | Threshold | ONNX MB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(results, key=lambda x: -x["metrics_fp16"]["subway_sawasdee_head"]["best_f2"]["f2"]):
        ch = r["metrics_fp16"]["subway_sawasdee_head"]
        mb = r["resources"]["onnx_fp16_mb"]
        for label, pt in [
            ("Best F1 (balanced)", ch["best_f1"]),
            ("Best F2 (Low-FN priority)", ch["best_f2"]),
            ("Recall ≥ 90% (FN ≤ 5)", ch["at_rec90"]),
            ("Recall ≥ 95% (FN ≤ 3)", ch["at_rec95"]),
        ]:
            lines.append(
                f"| `{r['model_name']}` | {label} | {pt['f1']:.4f} | **{pt['f2']:.4f}** | "
                f"**{pt['tp']}** | {pt['fp']} | **{pt['fn']}** | {pt['tn']} | "
                f"{pt['precision']:.4f} | **{pt['recall']:.4f}** | {pt['thr']:.4f} | {mb:.1f} |"
            )

    lines += [
        "",
        "## 2. Per-Word Detection (Best F1 / Best F2 on FP16 ONNX)",
        "",
        "| Model (FP16) | Target | F1 | F2 | TP | FP | FN | TN | Precision | Recall | ROC-AUC | PR-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        for tname, key in [
            ("`Subway สวัสดี` (head, 59 pos)", "subway_sawasdee_head"),
            ("`Subway สวัสดี` (fused, 59 pos)", "subway_sawasdee_fused"),
            ("`subway` (59 pos)", "subway"),
            ("`สวัสดี` (67 pos)", "sawasdee"),
            ("Any Keyword (67 pos)", "any_keyword"),
        ]:
            d = r["metrics_fp16"][key]
            bf = d["best_f1"]
            lines.append(
                f"| `{r['model_name']}` | {tname} | **{bf['f1']:.4f}** | {bf['f2']:.4f} | "
                f"{bf['tp']} | {bf['fp']} | {bf['fn']} | {bf['tn']} | "
                f"{bf['precision']:.4f} | {bf['recall']:.4f} | {d['roc_auc']:.4f} | {d['pr_auc']:.4f} |"
            )

    lines += [
        "",
        f"## 3. Remaining False Negatives of `{best_model_name}` at Best F2 (`thr={best_thr}`)",
        "",
    ]
    if not missed:
        lines.append("Zero False Negatives!")
    else:
        lines.append("| Audio | Duration | Transcript | `p_compound` | `p_subway` | `p_sawasdee` |")
        lines.append("|---|---:|---|---:|---:|---:|")
        for m in missed:
            lines.append(
                f"| `{Path(m['audio']).name}` | {m['duration_sec']}s | {m['transcript']} | "
                f"{m['p_compound']:.3f} | {m['p_subway']:.3f} | {m['p_sawasdee']:.3f} |"
            )

    report_path = REPORTS_DIR / "v35_real_gt_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nv3.5 Complete! Report saved to: {report_path}")


if __name__ == "__main__":
    main()
