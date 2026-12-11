#!/usr/bin/env python3
"""Evaluate all 6 synthetic-trained KWS models on the FROZEN real Subway store Ground Truth.

STRICTLY READ-ONLY on kws/dataset/ground_truth/ — NEVER trains or tunes on GT.
Handles variable-length utterances (48kHz -> 16kHz):
  - <= 2.0s: centered into a 2.0s window
  - >  2.0s: sliding 2.0s windows (stride 0.5s), aggregating max keyword probability
             (and min p_other) per utterance.
"""
from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import mlflow
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from kws.tools.core.audio import load_audio, place_in_window
from kws.tools.core.dataset import slice_stream_windows
from kws.tools.core.paths import (
    CLIP_SAMPLES,
    DATA_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    REPORTS_DIR,
    RUNS_DIR,
    SAMPLE_RATE,
)
from kws.tools.nets.bc_resnet import BCResNetKWS
from kws.tools.nets.distilhubert_kws import DistilHuBERTKWS
from kws.tools.nets.matchboxnet import MatchboxNetKWS
from kws.tools.nets.openwakeword_model import OpenWakeWordFeatureExtractor, OpenWakeWordHead
from kws.tools.nets.whisper_asr_baseline import WhisperASRKeywordBaseline
from kws.tools.nets.whisper_kws import WhisperEncoderKWS

GT_ROOT = DATA_DIR / "ground_truth" / "streams" / "voices.subway.data"
TAG_RE = re.compile(r"\[\d+\.\d+\]|\[S\d+\]")
SUBWAY_RE = re.compile(r"(subway|ซับเวย์|ซับเว|สับเวย์|ซัพเวย์|ซัพเว)", re.IGNORECASE)
SAWASDEE_RE = re.compile(r"(สวัสดี|หวัดดี|สวัดดี|sawasdee|sawadee)", re.IGNORECASE)

MODELS = [
    "matchboxnet",
    "bc_resnet",
    "whisper_tiny_kws",
    "openwakeword_head",
    "distilhubert_kws",
    "whisper_tiny_asr",
]


def load_real_gt() -> Tuple[List[Dict], List[np.ndarray]]:
    """Load real Subway store GT dataset.jsonl + resampled 16kHz waveforms."""
    rows = [
        json.loads(line)
        for line in (GT_ROOT / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records: List[Dict] = []
    wavs: List[np.ndarray] = []

    for idx, r in enumerate(tqdm(rows, desc="Loading real GT (48k->16k)", ncols=90)):
        conv = r["conversation"]
        audio_rel = next(m["content"] for m in conv if m["message_type"] == "audio")
        asst_raw = next(m["content"] for m in conv if m["role"] == "assistant")
        clean_text = TAG_RE.sub("", asst_raw).strip()

        has_sub = bool(SUBWAY_RE.search(clean_text))
        has_saw = bool(SAWASDEE_RE.search(clean_text))
        exact_phrase = "subway สวัสดีค่ะ" in clean_text.lower()

        w = load_audio(GT_ROOT / audio_rel, target_sr=SAMPLE_RATE)
        wavs.append(w)
        records.append(
            {
                "idx": idx,
                "audio_rel": audio_rel,
                "transcript": clean_text,
                "duration_sec": round(len(w) / SAMPLE_RATE, 3),
                "has_subway": has_sub,
                "has_sawasdee": has_saw,
                "has_any_kw": has_sub or has_saw,
                "exact_subway_sawasdee_ka": exact_phrase,
            }
        )
    return records, wavs


def build_utterance_windows(wavs: List[np.ndarray], stride_sec: float = 0.5) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Flatten all utterances into 2.0s windows and track (start_w, end_w) slice per utterance."""
    all_wins = []
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for w in wavs:
        if len(w) <= CLIP_SAMPLES:
            win = place_in_window(w, window_samples=CLIP_SAMPLES, center=True)[None, :]
        else:
            win, _ = slice_stream_windows(w, window_sec=2.0, stride_sec=stride_sec, sr=SAMPLE_RATE)
        all_wins.append(win)
        spans.append((cursor, cursor + len(win)))
        cursor += len(win)
    return np.concatenate(all_wins, axis=0).astype(np.float32), spans


def aggregate_utterance_probs(win_probs: np.ndarray, spans: List[Tuple[int, int]]) -> np.ndarray:
    """For each utterance, take max probability per keyword class across its windows."""
    n = len(spans)
    utt_scores = np.zeros((n, 4), dtype=np.float32)
    # columns: [p_other_min, p_subway_max, p_sawasdee_max, p_any_kw_max]
    for i, (s, e) in enumerate(spans):
        chunk = win_probs[s:e]
        p_sub = float(chunk[:, 1].max())
        p_saw = float(chunk[:, 2].max())
        p_any = float((1.0 - chunk[:, 0]).max())  # max(p_subway + p_sawasdee)
        p_oth = float(chunk[:, 0].min())
        utt_scores[i] = [p_oth, p_sub, p_saw, p_any]
    return utt_scores


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, default_thr: float = 0.5) -> Dict:
    """Compute ROC-AUC, PR-AUC, default-threshold hits/FP, best-F1, and recall @ fixed FPR."""
    y_true = y_true.astype(np.int64)
    n_pos = int(y_true.sum())
    n_neg = int((1 - y_true).sum())

    roc_auc = float(roc_auc_score(y_true, scores)) if 0 < n_pos < len(y_true) else 0.0
    pr_auc = float(average_precision_score(y_true, scores)) if 0 < n_pos < len(y_true) else 0.0

    # Out-of-the-box default threshold
    pred_def = scores >= default_thr
    tp_def = int((pred_def & (y_true == 1)).sum())
    fp_def = int((pred_def & (y_true == 0)).sum())
    rec_def = tp_def / max(n_pos, 1)
    prec_def = tp_def / max(tp_def + fp_def, 1)
    f1_def = 2 * prec_def * rec_def / max(prec_def + rec_def, 1e-8)

    # Sweep thresholds for best F1 & fixed FPR operating points
    thrs = np.unique(np.concatenate([np.linspace(0.01, 0.99, 199), np.quantile(scores, np.linspace(0, 1, 101))]))
    best_f1 = -1.0
    best_pt = {}
    rec_at_fpr_1pct = 0.0
    hits_at_fpr_1pct = 0
    fp_at_fpr_1pct = 0
    rec_at_fpr_5pct = 0.0
    hits_at_fpr_5pct = 0
    fp_at_fpr_5pct = 0

    for t in thrs:
        pred = scores >= t
        tp = int((pred & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        fpr = fp / max(n_neg, 1)
        rec = tp / max(n_pos, 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            best_pt = {
                "thr": round(float(t), 4),
                "f1": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "tp": tp,
                "fp": fp,
            }
        if fpr <= 0.01 + 1e-9 and rec >= rec_at_fpr_1pct:
            rec_at_fpr_1pct = rec
            hits_at_fpr_1pct = tp
            fp_at_fpr_1pct = fp
        if fpr <= 0.05 + 1e-9 and rec >= rec_at_fpr_5pct:
            rec_at_fpr_5pct = rec
            hits_at_fpr_5pct = tp
            fp_at_fpr_5pct = fp

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "default_thr": default_thr,
        "default_tp": tp_def,
        "default_fp": fp_def,
        "default_recall": round(rec_def, 4),
        "default_precision": round(prec_def, 4),
        "default_f1": round(f1_def, 4),
        "best_f1": best_pt,
        "recall_at_1pct_fpr": round(rec_at_fpr_1pct, 4),
        "hits_at_1pct_fpr": hits_at_fpr_1pct,
        "fp_at_1pct_fpr": fp_at_fpr_1pct,
        "recall_at_5pct_fpr": round(rec_at_fpr_5pct, 4),
        "hits_at_5pct_fpr": hits_at_fpr_5pct,
        "fp_at_5pct_fpr": fp_at_fpr_5pct,
    }


def predict_torch_batches(model: torch.nn.Module, data_np: np.ndarray, batch_size: int = 64, use_bf16: bool = True) -> np.ndarray:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(dev)
    outs = []
    with torch.no_grad():
        for i in range(0, len(data_np), batch_size):
            xb = torch.from_numpy(data_np[i : i + batch_size]).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and dev.type == "cuda"):
                logits = model(xb)
            outs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def run_inference_for_model(model_name: str, windows: np.ndarray) -> Tuple[np.ndarray, List[str] | None]:
    ckpt = RUNS_DIR / model_name / "best.pt"
    asr_txts = None

    if model_name == "whisper_tiny_asr":
        asr = WhisperASRKeywordBaseline("openai/whisper-tiny", device="cuda")
        probs, asr_txts = asr.predict_probs(windows, batch_size=24)
        del asr
    elif model_name == "openwakeword_head":
        fe = OpenWakeWordFeatureExtractor(device="gpu")
        embs = fe.embed_batch(windows, batch_size=64)
        model = OpenWakeWordHead(input_dim=embs.shape[-1], hidden_dim=128, num_classes=3, dropout=0.25)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        probs = predict_torch_batches(model, embs, batch_size=64, use_bf16=False)
        del model, fe
    elif model_name == "bc_resnet":
        model = BCResNetKWS(num_classes=3, tau=2.0, dropout=0.15)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        probs = predict_torch_batches(model, windows, batch_size=64, use_bf16=True)
        del model
    elif model_name == "matchboxnet":
        model = MatchboxNetKWS(num_classes=3, channels=64, dropout=0.2)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        probs = predict_torch_batches(model, windows, batch_size=64, use_bf16=True)
        del model
    elif model_name == "whisper_tiny_kws":
        model = WhisperEncoderKWS("openai/whisper-tiny", num_classes=3, dropout=0.2)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        probs = predict_torch_batches(model, windows, batch_size=32, use_bf16=True)
        del model
    elif model_name == "distilhubert_kws":
        model = DistilHuBERTKWS("ntu-spml/distilhubert", num_classes=3, dropout=0.2)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        probs = predict_torch_batches(model, windows, batch_size=24, use_bf16=True)
        del model
    else:
        raise ValueError(model_name)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probs, asr_txts


def main():
    records, wavs = load_real_gt()
    windows, spans = build_utterance_windows(wavs, stride_sec=0.5)
    print(f"Loaded {len(records)} real utterances -> {len(windows)} evaluation windows (2.0s each)")

    y_any = np.array([int(r["has_any_kw"]) for r in records])
    y_sub = np.array([int(r["has_subway"]) for r in records])
    y_saw = np.array([int(r["has_sawasdee"]) for r in records])
    y_exact = np.array([int(r["exact_subway_sawasdee_ka"]) for r in records])

    gt_stats = {
        "total_utterances": len(records),
        "total_minutes": round(sum(r["duration_sec"] for r in records) / 60.0, 2),
        "exact_subway_sawasdee_ka": int(y_exact.sum()),
        "has_subway": int(y_sub.sum()),
        "has_sawasdee": int(y_saw.sum()),
        "has_any_keyword": int(y_any.sum()),
        "non_keyword_other": int((1 - y_any).sum()),
    }
    print("Real GT Stats:", json.dumps(gt_stats, indent=2))

    all_results = []
    asr_pos_examples = []

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    for m in MODELS:
        print(f"\n--- Evaluating [{m}] on {len(records)} real Subway store utterances (zero-shot) ---")
        t0 = time.perf_counter()
        win_probs, asr_txts = run_inference_for_model(m, windows)
        elapsed = round(time.perf_counter() - t0, 2)
        utt_scores = aggregate_utterance_probs(win_probs, spans)
        # utt_scores[:, 1] = p_subway, [:, 2] = p_sawasdee, [:, 3] = p_any_kw

        m_any = binary_metrics(y_any, utt_scores[:, 3], default_thr=0.5)
        m_sub = binary_metrics(y_sub, utt_scores[:, 1], default_thr=0.5)
        m_saw = binary_metrics(y_saw, utt_scores[:, 2], default_thr=0.5)

        # How many of the 58 exact "Subway สวัสดีค่ะ" are detected at default thr=0.5 & at 5% FPR?
        exact_idx = np.where(y_exact == 1)[0]
        exact_def_any = int((utt_scores[exact_idx, 3] >= 0.5).sum())
        exact_def_sub = int((utt_scores[exact_idx, 1] >= 0.5).sum())
        exact_def_saw = int((utt_scores[exact_idx, 2] >= 0.5).sum())
        exact_best_thr = m_any["best_f1"]["thr"]
        exact_best_any = int((utt_scores[exact_idx, 3] >= exact_best_thr).sum())

        res = {
            "model_name": m,
            "eval_sec": elapsed,
            "any_keyword": m_any,
            "subway": m_sub,
            "sawasdee": m_saw,
            "exact_58_detected": {
                "total": int(len(exact_idx)),
                "default_0.5_any_kw": exact_def_any,
                "default_0.5_subway": exact_def_sub,
                "default_0.5_sawasdee": exact_def_saw,
                "best_f1_thr_any_kw": exact_best_any,
                "best_f1_thr": exact_best_thr,
            },
        }
        all_results.append(res)

        if asr_txts is not None:
            for i in exact_idx[:20]:
                s, e = spans[i]
                joined = " | ".join(t for t in asr_txts[s:e] if t)
                asr_pos_examples.append(
                    {
                        "audio": records[i]["audio_rel"],
                        "gt": records[i]["transcript"],
                        "whisper_tiny_asr": joined,
                        "p_subway": round(float(utt_scores[i, 1]), 3),
                        "p_sawasdee": round(float(utt_scores[i, 2]), 3),
                    }
                )

        print(
            f"  [{m}] ANY-KW: ROC-AUC={m_any['roc_auc']:.4f} PR-AUC={m_any['pr_auc']:.4f} | "
            f"BestF1={m_any['best_f1']['f1']:.4f} (TP={m_any['best_f1']['tp']}/67, FP={m_any['best_f1']['fp']}/987) | "
            f"R@5%FPR={m_any['recall_at_5pct_fpr']:.3f} ({m_any['hits_at_5pct_fpr']}/67) | "
            f"Subway AUC={m_sub['roc_auc']:.4f} | Sawasdee AUC={m_saw['roc_auc']:.4f} | "
            f"Exact58(def0.5)={exact_def_any}/58"
        )

        with mlflow.start_run(run_name=f"real_gt_{m}_{time.strftime('%Y%m%d_%H%M%S')}"):
            mlflow.set_tags({"model_name": m, "eval_split": "real_gt_frozen_voices_subway_data"})
            mlflow.log_metrics(
                {
                    "real_gt_any_roc_auc": m_any["roc_auc"],
                    "real_gt_any_pr_auc": m_any["pr_auc"],
                    "real_gt_any_best_f1": m_any["best_f1"]["f1"],
                    "real_gt_any_recall_at_5pct_fpr": m_any["recall_at_5pct_fpr"],
                    "real_gt_any_recall_at_1pct_fpr": m_any["recall_at_1pct_fpr"],
                    "real_gt_subway_roc_auc": m_sub["roc_auc"],
                    "real_gt_subway_pr_auc": m_sub["pr_auc"],
                    "real_gt_sawasdee_roc_auc": m_saw["roc_auc"],
                    "real_gt_sawasdee_pr_auc": m_saw["pr_auc"],
                    "real_gt_exact58_hits_def05": float(exact_def_any),
                    "real_gt_exact58_hits_bestf1": float(exact_best_any),
                }
            )

    # Sort by Any-Keyword PR-AUC (best metric for imbalanced 67 vs 987 real detection)
    ranked = sorted(all_results, key=lambda r: -r["any_keyword"]["pr_auc"])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = {"gt_stats": gt_stats, "results": ranked, "whisper_asr_samples_on_exact58": asr_pos_examples}
    (REPORTS_DIR / "real_gt_eval.json").write_text(
        json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Real Subway Store Ground Truth Evaluation (Zero-Shot from Synthetic Training)",
        "",
        "> **Strict Frozen GT Rule:** Models were trained ONLY on synthetic TTS (`VachanaTTS` + `Kokoro`). ZERO real store recordings were used for training or checkpoint selection.",
        "",
        "## 1. Real Ground Truth Counts (`voices.subway.data/dataset.jsonl`)",
        f"- **Total real utterances:** `{gt_stats['total_utterances']}` ({gt_stats['total_minutes']} min, 48 kHz mono -> resampled to 16 kHz)",
        f"- **Exact `\"Subway สวัสดีค่ะ\"`:** `{gt_stats['exact_subway_sawasdee_ka']}`",
        f"- **Contains `subway` / `ซับเวย์`:** `{gt_stats['has_subway']}` (58 `Subway สวัสดีค่ะ` + 1 `Subway สวัสดี`)",
        f"- **Contains `สวัสดี`:** `{gt_stats['has_sawasdee']}` (59 with Subway + 8 `สวัสดี` only)",
        f"- **Total ANY target keyword:** `{gt_stats['has_any_keyword']}` | **Non-keyword (`other`):** `{gt_stats['non_keyword_other']}`",
        "",
        "## 2. Greeting / Any-Keyword Detection (67 Positive vs 987 Real Store Negatives)",
        "",
        "| Rank | Model | ROC-AUC | PR-AUC | Best F1 (TP/67, FP/987) | Recall @ 5% FPR (FP<=49) | Recall @ 1% FPR (FP<=10) | Default thr=0.5 (TP/67, FP/987) | Exact 58 Detected (at Best F1 / at 0.5) |",
        "|---:|---|---:|---:|---|---:|---:|---|---|",
    ]
    for rank, r in enumerate(ranked, 1):
        a = r["any_keyword"]
        bf = a["best_f1"]
        ex = r["exact_58_detected"]
        lines.append(
            f"| {rank} | `{r['model_name']}` | **{a['roc_auc']:.4f}** | **{a['pr_auc']:.4f}** | "
            f"**{bf['f1']:.4f}** ({bf['tp']}/67, FP={bf['fp']}) | "
            f"{a['recall_at_5pct_fpr']:.3f} ({a['hits_at_5pct_fpr']}/67) | "
            f"{a['recall_at_1pct_fpr']:.3f} ({a['hits_at_1pct_fpr']}/67) | "
            f"{a['default_f1']:.3f} ({a['default_tp']}/67, FP={a['default_fp']}) | "
            f"{ex['best_f1_thr_any_kw']}/58 (def: {ex['default_0.5_any_kw']}/58) |"
        )

    lines += [
        "",
        "## 3. Per-Keyword Discrimination (`subway` 59 pos & `สวัสดี` 67 pos)",
        "",
        "| Model | `subway` ROC-AUC | `subway` PR-AUC | `subway` R@5%FPR (hits/59) | `สวัสดี` ROC-AUC | `สวัสดี` PR-AUC | `สวัสดี` R@5%FPR (hits/67) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ranked:
        s = r["subway"]
        w = r["sawasdee"]
        lines.append(
            f"| `{r['model_name']}` | {s['roc_auc']:.4f} | {s['pr_auc']:.4f} | "
            f"{s['recall_at_5pct_fpr']:.3f} ({s['hits_at_5pct_fpr']}/59) | "
            f"{w['roc_auc']:.4f} | {w['pr_auc']:.4f} | "
            f"{w['recall_at_5pct_fpr']:.3f} ({w['hits_at_5pct_fpr']}/67) |"
        )

    if asr_pos_examples:
        lines += [
            "",
            "## 4. Sample `whisper_tiny_asr` Transcripts on Real `\"Subway สวัสดีค่ะ\"` Clips",
            "",
            "| GT Transcript | `whisper_tiny_asr` Output | `p_subway` | `p_sawasdee` |",
            "|---|---|---:|---:|",
        ]
        for ex in asr_pos_examples[:12]:
            lines.append(f"| {ex['gt']} | `{ex['whisper_tiny_asr']}` | {ex['p_subway']:.2f} | {ex['p_sawasdee']:.2f} |")

    report_path = REPORTS_DIR / "real_gt_eval_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved Real GT report to: {report_path}")


if __name__ == "__main__":
    main()
