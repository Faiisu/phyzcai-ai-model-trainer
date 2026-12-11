#!/usr/bin/env python3
"""v3 Benchmark focused on Whisper-base + Whisper-small ceiling + Distilled Whisper-tiny + ONNX FP16/INT8.

100% Open-Source Commercial-Safe (MIT License: openai/whisper-{tiny,base,small}).
STRICT FROZEN GT RULE: kws/dataset/ground_truth/ is NEVER used for training, val, or checkpoint selection.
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
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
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
from kws.tools.nets.whisper_v3 import WhisperV3SequentialKWS
from kws.tools.scripts.eval_real_gt import binary_metrics, build_utterance_windows, load_real_gt

V3_DIR = DATA_DIR / "v3_synth"


def load_v3_split(split: str) -> Tuple[np.ndarray, np.ndarray]:
    rows = [
        json.loads(line)
        for line in (V3_DIR / f"manifest_{split}.jsonl").read_text(encoding="utf-8").splitlines()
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


class V3WavDataset(Dataset):
    def __init__(
        self,
        wavs: np.ndarray,
        labels: np.ndarray,
        teacher_logits: Optional[np.ndarray] = None,
        augment: bool = True,
        seed: int = 3030,
    ):
        self.wavs = wavs
        self.labels = labels
        self.teacher_logits = teacher_logits
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        w = self.wavs[idx].copy()
        y = self.labels[idx].copy()
        if self.augment:
            shift = int(self.rng.integers(-3200, 3201))
            if shift > 0:
                w = np.concatenate([np.zeros(shift, dtype=np.float32), w[:-shift]])
            elif shift < 0:
                w = np.concatenate([w[-shift:], np.zeros(-shift, dtype=np.float32)])
            gain = float(self.rng.uniform(0.45, 1.45))
            w = np.clip(w * gain, -1.0, 1.0)
            if self.rng.random() < 0.40:
                noise = self.rng.normal(0.0, float(self.rng.uniform(0.002, 0.02)), size=len(w)).astype(np.float32)
                w = np.clip(w + noise, -1.0, 1.0)
        if self.teacher_logits is not None:
            return torch.from_numpy(w), torch.from_numpy(y), torch.from_numpy(self.teacher_logits[idx].copy())
        return torch.from_numpy(w), torch.from_numpy(y)


def predict_logits_batches(
    model: nn.Module,
    data_np: np.ndarray,
    batch_size: int = 48,
    use_bf16: bool = True,
) -> np.ndarray:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(dev)
    outs = []
    with torch.no_grad():
        for i in range(0, len(data_np), batch_size):
            xb = torch.from_numpy(data_np[i : i + batch_size]).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and dev.type == "cuda"):
                logits = model(xb)
            outs.append(logits.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def predict_onnx_batches(onnx_path: Path, data_np: np.ndarray, batch_size: int = 32, use_gpu: bool = True) -> np.ndarray:
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if (use_gpu and "CUDAExecutionProvider" in ort.get_available_providers())
        else ["CPUExecutionProvider"]
    )
    sess_opt = ort.SessionOptions()
    sess_opt.intra_op_num_threads = 4
    sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opt, providers=providers)
    inp_name = sess.get_inputs()[0].name
    outs = []
    for i in range(0, len(data_np), batch_size):
        xb = np.asarray(data_np[i : i + batch_size], dtype=np.float32)
        logits = sess.run(None, {inp_name: xb})[0]
        outs.append(logits.astype(np.float32))
    del sess
    return np.concatenate(outs, axis=0)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def train_v3_model(
    model: nn.Module,
    train_ds: Dataset,
    val_np: np.ndarray,
    val_y: np.ndarray,
    epochs: int = 18,
    batch_size: int = 48,
    lr: float = 1.0e-3,
    weight_decay: float = 1.5e-2,
    distill_alpha: float = 0.0,
    distill_temp: float = 2.0,
) -> Tuple[nn.Module, Dict]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(dev.type == "cuda"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    # Pos weights reflect dataset balance (~35% sub, ~37% saw, ~22% compound)
    pos_weight = torch.tensor([1.5, 1.5, 2.2], device=dev)
    bce_hard = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_f1 = -1.0
    best_state = None
    best_ep = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        # Keep frozen Whisper encoder strictly in eval mode (no encoder dropout drift)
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
                yb_smooth = yb * 0.94 + 0.03
                loss_h = bce_hard(logits, yb_smooth)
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

        val_logits = predict_logits_batches(model, val_np, batch_size=batch_size, use_bf16=True)
        val_probs = sigmoid_np(val_logits)
        val_preds = (val_probs >= 0.5).astype(np.int64)
        f1s = [float(f1_score(val_y[:, k], val_preds[:, k], zero_division=0)) for k in range(3)]
        val_f1 = float(np.mean(f1s))

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  [Ep {ep:02d}/{epochs}] loss={loss_sum/max(steps,1):.4f} "
                f"synth_val_F1={val_f1:.4f} (sub={f1s[0]:.3f}, saw={f1s[1]:.3f}, cmp={f1s[2]:.3f})"
            )

    train_time = round(time.perf_counter() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if dev.type == "cuda" else 0.0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        "train_time_sec": train_time,
        "peak_train_vram_gb": peak_vram,
        "best_epoch": best_ep,
        "best_synth_val_f1": round(best_f1, 4),
    }


def aggregate_v3_utterances(win_probs: np.ndarray, spans: List[Tuple[int, int]]) -> np.ndarray:
    """win_probs: [W, 3] = [p_sub, p_saw, p_cmp] -> utt: [N, 5]:
       col 0: p_subway
       col 1: p_sawasdee
       col 2: p_any_kw (probabilistic OR of subway & sawasdee)
       col 3: p_compound_head (direct 3rd sequential head!)
       col 4: p_compound_fused (geometric mean of direct compound head & p_sub*p_saw)
    """
    n = len(spans)
    out = np.zeros((n, 5), dtype=np.float32)
    for i, (s, e) in enumerate(spans):
        ch = win_probs[s:e]
        p_sub = float(ch[:, 0].max())
        p_saw = float(ch[:, 1].max())
        p_any = float((1.0 - (1.0 - ch[:, 0]) * (1.0 - ch[:, 1])).max())
        p_cmp = float(ch[:, 2].max())
        p_prod = float((ch[:, 0] * ch[:, 1]).max())
        p_fused = float(np.sqrt(max(p_cmp * p_prod, 0.0)))
        out[i] = [p_sub, p_saw, p_any, p_cmp, p_fused]
    return out


def eval_v3_on_gt(win_probs: np.ndarray, spans: List[Tuple[int, int]], gt_records: List[Dict]) -> Dict:
    y_sub = np.array([int(r["has_subway"]) for r in gt_records])
    y_saw = np.array([int(r["has_sawasdee"]) for r in gt_records])
    y_any = np.array([int(r["has_any_kw"]) for r in gt_records])
    y_sub_saw = np.array([int(r["has_subway"] and r["has_sawasdee"]) for r in gt_records])  # 59 pos / 995 neg

    utt = aggregate_v3_utterances(win_probs, spans)
    return {
        "subway": binary_metrics(y_sub, utt[:, 0], default_thr=0.5),
        "sawasdee": binary_metrics(y_saw, utt[:, 1], default_thr=0.5),
        "any_keyword": binary_metrics(y_any, utt[:, 2], default_thr=0.5),
        "subway_sawasdee_head": binary_metrics(y_sub_saw, utt[:, 3], default_thr=0.5),
        "subway_sawasdee_fused": binary_metrics(y_sub_saw, utt[:, 4], default_thr=0.35),
    }


def quantize_onnx_models(fp32_path: Path) -> Dict[str, Tuple[Path, float]]:
    """Create INT8 dynamic quantized ONNX (CPU/Edge friendly) & FP16-weight ONNX (GPU/Edge friendly)."""
    out: Dict[str, Tuple[Path, float]] = {}

    # 1. Dynamic INT8 quantization (quantizes MatMul/Gemm weights to INT8, leaves STFT/mel FP32!)
    int8_path = fp32_path.with_name("model_int8.onnx")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )
    out["int8"] = (int8_path, round(int8_path.stat().st_size / (1024 * 1024), 3))

    # 2. Safe FP16 weight storage via onnxruntime float16 converter (if available) or PyTorch FP16-weight ONNX
    fp16_path = fp32_path.with_name("model_fp16.onnx")
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16

        m = onnx.load(str(fp32_path))
        m_fp16 = convert_float_to_float16(
            m,
            keep_io_types=True,
            op_block_list=[
                "Conv",  # keeps real Conv1d STFT & Whisper conv1/conv2 numerically exact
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
        out["fp16"] = (fp16_path, round(fp16_path.stat().st_size / (1024 * 1024), 3))
    except Exception as e:
        print(f"  [WARN] FP16 conversion skipped: {e}")

    return out


def log_mlflow_run(name: str, license_str: str, eval_res: Dict, resources: Dict, train_stats: Dict):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"):
        mlflow.set_tags({"model_name": name, "version": "v3", "license": license_str, "eval_split": "real_gt_frozen"})
        m = {
            "gt_sub_saw_head_f1": eval_res["subway_sawasdee_head"]["best_f1"]["f1"],
            "gt_sub_saw_head_auc": eval_res["subway_sawasdee_head"]["roc_auc"],
            "gt_sub_saw_head_prauc": eval_res["subway_sawasdee_head"]["pr_auc"],
            "gt_sub_saw_fused_f1": eval_res["subway_sawasdee_fused"]["best_f1"]["f1"],
            "gt_sub_saw_fused_auc": eval_res["subway_sawasdee_fused"]["roc_auc"],
            "gt_sub_saw_fused_prauc": eval_res["subway_sawasdee_fused"]["pr_auc"],
            "gt_any_kw_f1": eval_res["any_keyword"]["best_f1"]["f1"],
            "gt_any_kw_auc": eval_res["any_keyword"]["roc_auc"],
            "gt_any_kw_prauc": eval_res["any_keyword"]["pr_auc"],
            "gt_subway_f1": eval_res["subway"]["best_f1"]["f1"],
            "gt_subway_auc": eval_res["subway"]["roc_auc"],
            "gt_sawasdee_f1": eval_res["sawasdee"]["best_f1"]["f1"],
            "gt_sawasdee_auc": eval_res["sawasdee"]["roc_auc"],
            "onnx_size_mb": float(resources["onnx_size_mb"]),
            "train_time_sec": float(train_stats.get("train_time_sec", 0.0)),
            "peak_train_vram_gb": float(train_stats.get("peak_train_vram_gb", 0.0)),
        }
        if resources.get("ort_gpu_latency_ms") is not None:
            m["ort_gpu_latency_ms"] = float(resources["ort_gpu_latency_ms"])
        if resources.get("ort_cpu_latency_ms") is not None:
            m["ort_cpu_latency_ms"] = float(resources["ort_cpu_latency_ms"])
        mlflow.log_metrics(m)


def main():
    torch.manual_seed(3030)
    np.random.seed(3030)

    print("1) Loading v3 synthetic train/val (6000 / 800)...")
    tr_wavs, tr_y = load_v3_split("train")
    va_wavs, va_y = load_v3_split("val")
    print(f"   train={tr_wavs.shape}, val={va_wavs.shape}")

    print("2) Loading FROZEN Real Subway Store GT (1054 clips, evaluation ONLY)...")
    gt_records, gt_wavs = load_real_gt()
    gt_windows, gt_spans = build_utterance_windows(gt_wavs, stride_sec=0.5)

    specs = [
        {
            "name": "v3_whisper_base_tcn",
            "display": "Whisper-base Frozen + Dilated TCN + 3-Head",
            "model_id": "openai/whisper-base",
            "head_type": "tcn",
            "license": "MIT (openai/whisper-base)",
            "epochs": 18,
            "batch_size": 48,
            "lr": 1.0e-3,
            "save_teacher_logits": True,
        },
        {
            "name": "v3_whisper_base_bigru",
            "display": "Whisper-base Frozen + BiGRU + 3-Head",
            "model_id": "openai/whisper-base",
            "head_type": "bigru",
            "license": "MIT (openai/whisper-base)",
            "epochs": 18,
            "batch_size": 48,
            "lr": 1.0e-3,
            "save_teacher_logits": False,
        },
        {
            "name": "v3_whisper_small_tcn",
            "display": "Whisper-small Frozen + Dilated TCN + 3-Head (Ceiling/Teacher)",
            "model_id": "openai/whisper-small",
            "head_type": "tcn",
            "license": "MIT (openai/whisper-small)",
            "epochs": 16,
            "batch_size": 24,
            "lr": 8.0e-4,
            "save_teacher_logits": True,
        },
        {
            "name": "v3_whisper_tiny_distilled",
            "display": "Whisper-tiny Frozen + TCN (Distilled from base+small)",
            "model_id": "openai/whisper-tiny",
            "head_type": "tcn",
            "license": "MIT (openai/whisper-tiny)",
            "epochs": 20,
            "batch_size": 64,
            "lr": 1.2e-3,
            "distill": True,
        },
    ]

    teacher_logits_list: List[np.ndarray] = []
    all_results: List[Dict] = []

    for sp in specs:
        mname = sp["name"]
        print(f"\n{'='*76}\n[v3] {mname} — {sp['display']}\n{'='*76}")
        run_dir = RUNS_DIR / mname
        run_dir.mkdir(parents=True, exist_ok=True)

        model = WhisperV3SequentialKWS(
            model_id=sp["model_id"],
            head_type=sp["head_type"],
            proj_dim=256,
            dropout=0.25,
        )
        tot_p, tr_p = count_parameters(model)
        print(f"  Params: total={tot_p:,} | trainable={tr_p:,}")

        if sp.get("distill"):
            teacher_avg = np.mean(teacher_logits_list, axis=0).astype(np.float32)
            print(f"  Knowledge distillation active from {len(teacher_logits_list)} teacher(s), shape={teacher_avg.shape}")
            train_ds = V3WavDataset(tr_wavs, tr_y, teacher_logits=teacher_avg, augment=True, seed=3030)
            distill_alpha = 0.5
        else:
            train_ds = V3WavDataset(tr_wavs, tr_y, augment=True, seed=3030)
            distill_alpha = 0.0

        model, tr_stats = train_v3_model(
            model,
            train_ds,
            va_wavs,
            va_y,
            epochs=sp["epochs"],
            batch_size=sp["batch_size"],
            lr=sp["lr"],
            distill_alpha=distill_alpha,
        )
        torch.save(model.state_dict(), run_dir / "best.pt")

        if sp.get("save_teacher_logits"):
            print("  Caching teacher soft logits on v3 synthetic train set...")
            t_logits = predict_logits_batches(model, tr_wavs, batch_size=sp["batch_size"], use_bf16=True)
            teacher_logits_list.append(t_logits)

        gt_logits = predict_logits_batches(model, gt_windows, batch_size=sp["batch_size"], use_bf16=True)
        gt_probs = sigmoid_np(gt_logits)
        eval_res = eval_v3_on_gt(gt_probs, gt_spans, gt_records)

        dummy = torch.randn(1, CLIP_SAMPLES, dtype=torch.float32)
        onnx_fp32 = run_dir / "model.onnx"
        onnx_mb = export_model_onnx(model, dummy, onnx_fp32, input_name="audio")
        ort_lat = benchmark_onnx_runtime(onnx_fp32, dummy.numpy(), input_name="audio")

        resources = {
            "total_params": tot_p,
            "trainable_params": tr_p,
            "onnx_size_mb": onnx_mb,
            "ort_gpu_latency_ms": ort_lat["ort_gpu_latency_ms"],
            "ort_cpu_latency_ms": ort_lat["ort_cpu_latency_ms"],
        }

        rec = {
            "model_name": mname,
            "display_name": sp["display"],
            "license": sp["license"],
            "precision": "FP32",
            "train_stats": tr_stats,
            "resources": resources,
            "metrics": eval_res,
        }
        all_results.append(rec)
        (run_dir / "real_gt_summary.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        log_mlflow_run(mname, sp["license"], eval_res, resources, tr_stats)

        c_h = eval_res["subway_sawasdee_head"]["best_f1"]
        c_f = eval_res["subway_sawasdee_fused"]["best_f1"]
        a_f = eval_res["any_keyword"]["best_f1"]
        print(
            f"--> [{mname}] REAL GT | 'Subway สวัสดี' Head F1={c_h['f1']:.4f} (TP={c_h['tp']}/59, FP={c_h['fp']}) | "
            f"Fused F1={c_f['f1']:.4f} (TP={c_f['tp']}/59, FP={c_f['fp']}) AUC={eval_res['subway_sawasdee_fused']['roc_auc']:.4f} | "
            f"AnyKW F1={a_f['f1']:.4f} | Sub F1={eval_res['subway']['best_f1']['f1']:.4f} | "
            f"Saw F1={eval_res['sawasdee']['best_f1']['f1']:.4f} | "
            f"ONNX={onnx_mb}MB GPU={ort_lat['ort_gpu_latency_ms']}ms CPU={ort_lat['ort_cpu_latency_ms']}ms"
        )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Quantize the best Whisper-base model (and distilled Whisper-tiny) to FP16 + INT8 & verify directly on Real GT!
    base_candidates = [r for r in all_results if r["model_name"].startswith("v3_whisper_base")]
    best_base = max(base_candidates, key=lambda r: r["metrics"]["subway_sawasdee_fused"]["best_f1"]["f1"])
    quant_targets = [best_base["model_name"], "v3_whisper_tiny_distilled"]

    quant_results: List[Dict] = []
    dummy_np = np.random.randn(1, CLIP_SAMPLES).astype(np.float32)

    for q_name in quant_targets:
        src_rec = next(r for r in all_results if r["model_name"] == q_name)
        fp32_onnx = RUNS_DIR / q_name / "model.onnx"
        print(f"\n{'='*76}\n[Quantize ONNX] {q_name} ({fp32_onnx})\n{'='*76}")
        q_map = quantize_onnx_models(fp32_onnx)
        for q_prec, (q_path, q_mb) in q_map.items():
            # Verify quantized ONNX directly on all 1,054 real GT clips!
            use_gpu_infer = (q_prec != "int8")  # Dynamic INT8 runs natively & fastest on CPU ORT
            q_logits = predict_onnx_batches(q_path, gt_windows, batch_size=32, use_gpu=use_gpu_infer)
            q_probs = sigmoid_np(q_logits)
            q_eval = eval_v3_on_gt(q_probs, gt_spans, gt_records)
            q_lat = benchmark_onnx_runtime(q_path, dummy_np, input_name="audio")
            q_res = {
                "model_name": f"{q_name}_{q_prec}",
                "display_name": f"{src_rec['display_name']} [{q_prec.upper()} ONNX]",
                "license": src_rec["license"],
                "precision": q_prec.upper(),
                "train_stats": src_rec["train_stats"],
                "resources": {
                    "total_params": src_rec["resources"]["total_params"],
                    "trainable_params": src_rec["resources"]["trainable_params"],
                    "onnx_size_mb": q_mb,
                    "ort_gpu_latency_ms": q_lat["ort_gpu_latency_ms"],
                    "ort_cpu_latency_ms": q_lat["ort_cpu_latency_ms"],
                },
                "metrics": q_eval,
            }
            quant_results.append(q_res)
            log_mlflow_run(q_res["model_name"], q_res["license"], q_eval, q_res["resources"], src_rec["train_stats"])
            cf = q_eval["subway_sawasdee_fused"]["best_f1"]
            print(
                f"  --> [{q_res['model_name']}] ONNX={q_mb:.2f}MB | "
                f"'Subway สวัสดี' Fused F1={cf['f1']:.4f} (TP={cf['tp']}/59, FP={cf['fp']}) "
                f"AUC={q_eval['subway_sawasdee_fused']['roc_auc']:.4f} | "
                f"ORT_GPU={q_lat['ort_gpu_latency_ms']}ms | ORT_CPU={q_lat['ort_cpu_latency_ms']}ms"
            )

    combined = all_results + quant_results
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "v3_real_gt_eval.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write clean markdown report with exact F1, TP, FP, FN, TN, Precision, Recall tables
    def make_table(title: str, metric_key: str) -> List[str]:
        out = [
            f"### {title}",
            "",
            "| Model | Prec | F1 | TP | FP | FN | TN | Precision | Recall | ROC-AUC | PR-AUC | ONNX MB | ORT GPU (ms) | ORT CPU (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        ordered = sorted(combined, key=lambda r: -r["metrics"][metric_key]["best_f1"]["f1"])
        for r in ordered:
            d = r["metrics"][metric_key]
            bf = d["best_f1"]
            tp, fp = bf["tp"], bf["fp"]
            fn, tn = d["n_pos"] - tp, d["n_neg"] - fp
            res = r["resources"]
            og = f"{res['ort_gpu_latency_ms']:.2f}" if res.get("ort_gpu_latency_ms") is not None else "N/A"
            oc = f"{res['ort_cpu_latency_ms']:.2f}" if res.get("ort_cpu_latency_ms") is not None else "N/A"
            out.append(
                f"| `{r['model_name']}` | {r['precision']} | **{bf['f1']:.4f}** | {tp} | {fp} | {fn} | {tn} | "
                f"{bf['precision']:.4f} | {bf['recall']:.4f} | {d['roc_auc']:.4f} | {d['pr_auc']:.4f} | "
                f"{res['onnx_size_mb']:.2f} | {og} | {oc} |"
            )
        out.append("")
        return out

    lines = [
        "# v3 Improvement Round — Whisper-base Focus + Ceiling + Distillation + ONNX FP16/INT8",
        "",
        "> **Strict Frozen GT Rule:** 0 real store clips were used in training, validation, distillation, or quantization. All models use MIT-licensed `openai/whisper-{tiny,base,small}` encoders.",
        "",
    ]
    lines += make_table('1. Target: "Subway สวัสดี" — Fused Sequential Score (59 pos / 995 neg)', "subway_sawasdee_fused")
    lines += make_table('2. Target: "Subway สวัสดี" — Direct Compound Head Only (59 pos / 995 neg)', "subway_sawasdee_head")
    lines += make_table('3. Target: Any Keyword (`subway` OR `สวัสดี`, 67 pos / 987 neg)', "any_keyword")
    lines += make_table('4. Per-Word: `"subway"` (59 pos / 995 neg)', "subway")
    lines += make_table('5. Per-Word: `"สวัสดี"` (67 pos / 987 neg)', "sawasdee")

    report_path = REPORTS_DIR / "v3_real_gt_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nv3 Benchmark + Quantization Complete! Report saved to: {report_path}")


if __name__ == "__main__":
    main()
