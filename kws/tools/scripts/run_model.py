#!/usr/bin/env python3
"""Train, export to ONNX, evaluate (clips + continuous streams), and log a KWS model to MLflow."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from kws.tools.core.audio import load_audio
from kws.tools.core.dataset import (
    EmbeddingDataset,
    InMemoryKWSClipDataset,
    load_manifest,
    load_streams,
    preload_clips,
    slice_stream_windows,
)
from kws.tools.core.export_bench import (
    benchmark_onnx_runtime,
    benchmark_pytorch_gpu,
    count_parameters,
    export_model_onnx,
)
from kws.tools.core.metrics import evaluate_clips, evaluate_streams
from kws.tools.core.paths import (
    CLIP_SAMPLES,
    DATA_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    RUNS_DIR,
    SAMPLE_RATE,
)
from kws.tools.nets.bc_resnet import BCResNetKWS
from kws.tools.nets.distilhubert_kws import DistilHuBERTKWS
from kws.tools.nets.matchboxnet import MatchboxNetKWS
from kws.tools.nets.openwakeword_model import OpenWakeWordFeatureExtractor, OpenWakeWordHead
from kws.tools.nets.whisper_asr_baseline import WhisperASRKeywordBaseline
from kws.tools.nets.whisper_kws import WhisperEncoderKWS

MODEL_REGISTRY = {
    "openwakeword_head": {
        "display_name": "openWakeWord (Frozen Embed + GRU Head)",
        "architecture_type": "Frozen Embedding + Custom Head",
        "license": "Apache-2.0 (code & Google speech_embedding; custom head)",
        "commercial_safe": True,
        "epochs": 30,
        "batch_size": 64,
        "lr": 1.5e-3,
        "weight_decay": 1e-3,
        "use_bf16": False,
    },
    "bc_resnet": {
        "display_name": "BC-ResNet-2 (End-to-End 2D/1D CNN)",
        "architecture_type": "Lightweight CNN (From Scratch)",
        "license": "MIT / Apache-2.0 (clean PyTorch)",
        "commercial_safe": True,
        "epochs": 35,
        "batch_size": 64,
        "lr": 3e-3,
        "weight_decay": 1e-3,
        "use_bf16": True,
    },
    "matchboxnet": {
        "display_name": "MatchboxNet-3x2x64 (1D SepConv CNN)",
        "architecture_type": "Lightweight 1D CNN (From Scratch)",
        "license": "Apache-2.0 / MIT (clean PyTorch)",
        "commercial_safe": True,
        "epochs": 35,
        "batch_size": 64,
        "lr": 3e-3,
        "weight_decay": 1e-3,
        "use_bf16": True,
    },
    "whisper_tiny_kws": {
        "display_name": "Whisper-tiny Encoder + KWS Head",
        "architecture_type": "Pretrained Multilingual Audio Encoder",
        "license": "MIT (openai/whisper-tiny)",
        "commercial_safe": True,
        "epochs": 15,
        "batch_size": 32,
        "lr": 1e-4,
        "head_lr": 1e-3,
        "weight_decay": 1e-2,
        "use_bf16": True,
    },
    "distilhubert_kws": {
        "display_name": "DistilHuBERT + KWS Head",
        "architecture_type": "Pretrained SSL Waveform Encoder",
        "license": "Apache-2.0 (ntu-spml/distilhubert)",
        "commercial_safe": True,
        "epochs": 15,
        "batch_size": 24,
        "lr": 8e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-2,
        "use_bf16": True,
    },
    "whisper_tiny_asr": {
        "display_name": "Whisper-tiny Full ASR + Fuzzy Match",
        "architecture_type": "Full Autoregressive ASR Baseline",
        "license": "MIT (openai/whisper-tiny)",
        "commercial_safe": True,
        "epochs": 0,
        "batch_size": 16,
        "lr": 0.0,
        "weight_decay": 0.0,
        "use_bf16": True,
    },
}


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict_torch_batches(
    model: nn.Module,
    data_np: np.ndarray,
    batch_size: int = 64,
    use_bf16: bool = False,
    device: str = "cuda",
) -> np.ndarray:
    model.eval()
    dev = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    model.to(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(data_np), batch_size):
            xb = torch.from_numpy(data_np[i : i + batch_size]).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and dev.type == "cuda"):
                logits = model(xb)
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            out.append(probs)
    return np.concatenate(out, axis=0)


def train_pytorch_model(
    model: nn.Module,
    train_ds,
    val_np: np.ndarray,
    val_labels: np.ndarray,
    cfg: Dict,
    device: str = "cuda",
) -> Tuple[nn.Module, Dict]:
    dev = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    model.to(dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=(dev.type == "cuda"),
        drop_last=False,
    )

    # Discriminative LR if pretrained backbone is present
    if "head_lr" in cfg:
        backbone_params, head_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("encoder.") or name.startswith("backbone."):
                backbone_params.append(p)
            else:
                head_params.append(p)
        param_groups = [
            {"params": backbone_params, "lr": cfg["lr"]},
            {"params": head_params, "lr": cfg["head_lr"]},
        ]
    else:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg["lr"]}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg["weight_decay"])
    epochs = int(cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["use_bf16"] and dev.type == "cuda"):
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)

        # Validation macro F1
        val_probs = predict_torch_batches(
            model, val_np, batch_size=cfg["batch_size"], use_bf16=cfg["use_bf16"], device=device
        )
        y_pred = np.argmax(val_probs, axis=1)
        from sklearn.metrics import f1_score

        val_f1 = float(f1_score(val_labels, y_pred, average="macro", zero_division=0))
        val_acc = float(np.mean(y_pred == val_labels))
        history.append({"epoch": ep, "train_loss": round(avg_loss, 4), "val_f1": round(val_f1, 4), "val_acc": round(val_acc, 4)})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [Epoch {ep:02d}/{epochs}] train_loss={avg_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

    train_time = round(time.perf_counter() - t0, 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if dev.type == "cuda" else 0.0
    )

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, {
        "train_time_sec": train_time,
        "peak_train_vram_gb": peak_vram_gb,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "history": history,
    }


def eval_streams_with_fn(
    streams_meta: List[Dict],
    predict_windows_fn: Callable[[np.ndarray], np.ndarray],
    stride_sec: float = 0.25,
) -> List[Dict]:
    results = []
    for s in streams_meta:
        wav = load_audio(DATA_DIR / s["audio_path"], target_sr=SAMPLE_RATE)
        windows, centers = slice_stream_windows(wav, window_sec=2.0, stride_sec=stride_sec, sr=SAMPLE_RATE)
        probs = predict_windows_fn(windows)
        results.append(
            {
                "stream_id": s["stream_id"],
                "duration_sec": s["duration_sec"],
                "events": s["events"],
                "centers": centers,
                "probs": probs,
            }
        )
    return results


def run_model(model_name: str, seed: int = 42, epochs_override: int | None = None) -> Dict:
    set_seed(seed)
    cfg = copy.deepcopy(MODEL_REGISTRY[model_name])
    if epochs_override is not None and cfg["epochs"] > 0:
        cfg["epochs"] = epochs_override

    run_dir = RUNS_DIR / model_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*72}\nRunning KWS Model: {model_name} ({cfg['display_name']})\nLicense: {cfg['license']}\n{'='*72}")

    train_rec = load_manifest("train")
    val_rec = load_manifest("val")
    test_rec = load_manifest("test")
    val_streams = load_streams("val")
    test_streams = load_streams("test")

    train_wavs, train_y = preload_clips(train_rec)
    val_wavs, val_y = preload_clips(val_rec)
    test_wavs, test_y = preload_clips(test_rec)

    resources: Dict = {}
    train_stats: Dict = {}

    if model_name == "whisper_tiny_asr":
        # Non-trained full ASR + fuzzy baseline
        t0 = time.perf_counter()
        asr = WhisperASRKeywordBaseline("openai/whisper-tiny", device="cuda")
        test_probs, test_txts = asr.predict_probs(test_wavs, batch_size=cfg["batch_size"])
        val_probs, _ = asr.predict_probs(val_wavs, batch_size=cfg["batch_size"])

        # Measure single-window latency (20 clips)
        t_lat0 = time.perf_counter()
        n_lat = 20
        for k in range(n_lat):
            _ = asr.predict_probs(test_wavs[k : k + 1], batch_size=1)
        gpu_lat_ms = round((time.perf_counter() - t_lat0) * 1000.0 / n_lat, 3)

        # Evaluate streams (stride 0.5s for ASR so 40 min of audio finishes quickly & fairly)
        val_stream_preds = eval_streams_with_fn(
            val_streams, lambda w: asr.predict_probs(w, batch_size=24)[0], stride_sec=0.5
        )
        test_stream_preds = eval_streams_with_fn(
            test_streams, lambda w: asr.predict_probs(w, batch_size=24)[0], stride_sec=0.5
        )

        # Estimate FP16 model footprint (~78MB for 39M params)
        total_params = asr.total_params
        resources = {
            "total_params": total_params,
            "trainable_params": 0,
            "onnx_size_mb": round(total_params * 2 / (1024 * 1024), 2),  # bf16/fp16 weights
            "onnx_note": "Full Seq2Seq bf16 weights (autoregressive generate)",
            "pytorch_gpu_latency_ms": gpu_lat_ms,
            "ort_gpu_latency_ms": None,
            "ort_cpu_latency_ms": None,
            "rtf_at_250ms_stride_gpu": round(gpu_lat_ms / 250.0, 4),
        }
        train_stats = {
            "train_time_sec": 0.0,
            "peak_train_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            if torch.cuda.is_available()
            else 0.0,
            "best_epoch": 0,
            "best_val_macro_f1": evaluate_clips(val_probs, val_rec)["clip_macro_f1"],
        }
        # Save a sample of ASR transcripts for error inspection
        sample_txts = [
            {"expected": test_rec[i]["label"], "text_gt": test_rec[i]["text"], "asr_pred": test_txts[i]}
            for i in range(min(30, len(test_txts)))
        ]
        (run_dir / "asr_samples.json").write_text(
            json.dumps(sample_txts, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        del asr

    elif model_name == "openwakeword_head":
        # Extract frozen openWakeWord Google speech embeddings (cached on disk)
        fe = OpenWakeWordFeatureExtractor(device="gpu")
        print("Extracting openWakeWord frozen speech embeddings...")
        t_fe = time.perf_counter()
        tr_emb = fe.embed_batch(train_wavs, batch_size=64)
        va_emb = fe.embed_batch(val_wavs, batch_size=64)
        te_emb = fe.embed_batch(test_wavs, batch_size=64)
        print(f"  Embeddings shape: {tr_emb.shape} in {time.perf_counter() - t_fe:.1f}s")

        model = OpenWakeWordHead(input_dim=tr_emb.shape[-1], hidden_dim=128, num_classes=3, dropout=0.25)
        train_ds = EmbeddingDataset(tr_emb, train_y, augment=True)
        model, train_stats = train_pytorch_model(model, train_ds, va_emb, val_y, cfg, device="cuda")

        torch.save(model.state_dict(), run_dir / "best.pt")
        dummy = torch.randn(1, tr_emb.shape[1], tr_emb.shape[2], dtype=torch.float32)
        head_onnx_path = run_dir / "model.onnx"
        head_onnx_mb = export_model_onnx(model, dummy, head_onnx_path, input_name="embeddings")

        # Benchmark FULL pipeline latency (openWakeWord feature extractor + head!)
        single_wav = test_wavs[:1]
        t_w = time.perf_counter()
        for _ in range(10):
            _ = fe.embed_batch(single_wav, batch_size=1)
        t_fe0 = time.perf_counter()
        for _ in range(50):
            _ = fe.embed_batch(single_wav, batch_size=1)
        fe_gpu_ms = (time.perf_counter() - t_fe0) * 1000.0 / 50.0

        head_pt_gpu_ms = benchmark_pytorch_gpu(model, dummy, use_bf16=False)
        head_ort = benchmark_onnx_runtime(head_onnx_path, dummy.numpy(), input_name="embeddings")

        # Also measure openWakeWord feature extractor on CPU for honest CPU latency
        fe_cpu = OpenWakeWordFeatureExtractor(device="cpu")
        for _ in range(5):
            _ = fe_cpu.embed_batch(single_wav, batch_size=1)
        t_fc0 = time.perf_counter()
        for _ in range(25):
            _ = fe_cpu.embed_batch(single_wav, batch_size=1)
        fe_cpu_ms = (time.perf_counter() - t_fc0) * 1000.0 / 25.0
        del fe_cpu

        test_probs = predict_torch_batches(model, te_emb, batch_size=64, use_bf16=False)
        val_stream_preds = eval_streams_with_fn(
            val_streams,
            lambda w: predict_torch_batches(model, fe.embed_batch(w, batch_size=64), batch_size=64),
            stride_sec=0.25,
        )
        test_stream_preds = eval_streams_with_fn(
            test_streams,
            lambda w: predict_torch_batches(model, fe.embed_batch(w, batch_size=64), batch_size=64),
            stride_sec=0.25,
        )

        head_total, head_train = count_parameters(model)
        # Google speech_embedding has ~335K frozen params; include head + backbone ONNX size
        total_onnx_mb = round(fe.backbone_onnx_mb + head_onnx_mb, 3)
        total_pt_gpu_ms = round(fe_gpu_ms + head_pt_gpu_ms, 3)
        total_ort_gpu_ms = (
            round(fe_gpu_ms + head_ort["ort_gpu_latency_ms"], 3)
            if head_ort["ort_gpu_latency_ms"] is not None
            else None
        )
        total_ort_cpu_ms = (
            round(fe_cpu_ms + head_ort["ort_cpu_latency_ms"], 3)
            if head_ort["ort_cpu_latency_ms"] is not None
            else None
        )
        resources = {
            "total_params": head_total + 335_000,
            "trainable_params": head_train,
            "onnx_size_mb": total_onnx_mb,
            "onnx_note": f"mel+embedding ({fe.backbone_onnx_mb} MB) + head ({head_onnx_mb} MB)",
            "pytorch_gpu_latency_ms": total_pt_gpu_ms,
            "ort_gpu_latency_ms": total_ort_gpu_ms,
            "ort_cpu_latency_ms": total_ort_cpu_ms,
            "rtf_at_250ms_stride_gpu": round(total_pt_gpu_ms / 250.0, 4),
        }
        del model, fe

    else:
        # End-to-end raw-waveform PyTorch models: bc_resnet, matchboxnet, whisper_tiny_kws, distilhubert_kws
        if model_name == "bc_resnet":
            model = BCResNetKWS(num_classes=3, tau=2.0, dropout=0.15)
        elif model_name == "matchboxnet":
            model = MatchboxNetKWS(num_classes=3, channels=64, dropout=0.2)
        elif model_name == "whisper_tiny_kws":
            model = WhisperEncoderKWS("openai/whisper-tiny", num_classes=3, dropout=0.2)
        elif model_name == "distilhubert_kws":
            model = DistilHuBERTKWS("ntu-spml/distilhubert", num_classes=3, dropout=0.2)
        else:
            raise ValueError(f"Unknown model: {model_name}")

        total_params, trainable_params = count_parameters(model)
        print(f"  Parameters: total={total_params:,} trainable={trainable_params:,}")

        train_ds = InMemoryKWSClipDataset(train_wavs, train_y, augment=True, seed=seed)
        model, train_stats = train_pytorch_model(model, train_ds, val_wavs, val_y, cfg, device="cuda")

        torch.save(model.state_dict(), run_dir / "best.pt")

        # Evaluate clips & streams on GPU
        test_probs = predict_torch_batches(
            model, test_wavs, batch_size=cfg["batch_size"], use_bf16=cfg["use_bf16"], device="cuda"
        )
        val_stream_preds = eval_streams_with_fn(
            val_streams,
            lambda w: predict_torch_batches(model, w, batch_size=cfg["batch_size"], use_bf16=cfg["use_bf16"]),
            stride_sec=0.25,
        )
        test_stream_preds = eval_streams_with_fn(
            test_streams,
            lambda w: predict_torch_batches(model, w, batch_size=cfg["batch_size"], use_bf16=cfg["use_bf16"]),
            stride_sec=0.25,
        )

        # Export ONNX & benchmark latency (GPU PyTorch + ORT GPU + ORT CPU)
        dummy = torch.randn(1, CLIP_SAMPLES, dtype=torch.float32)
        pt_gpu_ms = benchmark_pytorch_gpu(model, dummy, use_bf16=cfg["use_bf16"])

        onnx_path = run_dir / "model.onnx"
        onnx_mb = export_model_onnx(model, dummy, onnx_path, input_name="audio")
        ort_lat = benchmark_onnx_runtime(onnx_path, dummy.numpy(), input_name="audio")

        resources = {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "onnx_size_mb": onnx_mb,
            "onnx_note": "Single fused ONNX (raw 16kHz audio -> 3-class logits)",
            "pytorch_gpu_latency_ms": pt_gpu_ms,
            "ort_gpu_latency_ms": ort_lat["ort_gpu_latency_ms"],
            "ort_cpu_latency_ms": ort_lat["ort_cpu_latency_ms"],
            "rtf_at_250ms_stride_gpu": round(pt_gpu_ms / 250.0, 4),
        }
        del model

    # Compute unified clip & continuous-stream metrics
    clip_metrics = evaluate_clips(test_probs, test_rec)
    stream_metrics = evaluate_streams(val_stream_preds, test_stream_preds)

    # Composite benchmark score (50% clip macro F1 + 50% stream mean recall 0..6 FA/hr)
    primary_score = round(
        0.5 * clip_metrics["clip_macro_f1"] + 0.5 * stream_metrics["stream_mean_recall_0_6fa"], 4
    )

    summary = {
        "model_name": model_name,
        "display_name": cfg["display_name"],
        "architecture_type": cfg["architecture_type"],
        "license": cfg["license"],
        "commercial_safe": cfg["commercial_safe"],
        "primary_score": primary_score,
        "clip_metrics": clip_metrics,
        "stream_metrics": stream_metrics,
        "resources": resources,
        "train_stats": train_stats,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Log everything cleanly to shared MLflow SQLite DB
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"{model_name}_{time.strftime('%Y%m%d_%H%M%S')}"):
        mlflow.set_tags(
            {
                "model_name": model_name,
                "display_name": cfg["display_name"],
                "architecture_type": cfg["architecture_type"],
                "license": cfg["license"],
                "commercial_safe": str(cfg["commercial_safe"]),
            }
        )
        mlflow.log_params(
            {
                "epochs": cfg["epochs"],
                "batch_size": cfg["batch_size"],
                "lr": cfg["lr"],
                "seed": seed,
            }
        )
        flat_metrics = {
            "primary_score": primary_score,
            "clip_accuracy": clip_metrics["clip_accuracy"],
            "clip_macro_f1": clip_metrics["clip_macro_f1"],
            "clip_keyword_f1": clip_metrics["clip_keyword_f1"],
            "clip_keyword_roc_auc": clip_metrics["clip_keyword_roc_auc"],
            "subway_f1": clip_metrics["per_class"]["subway"]["f1"],
            "sawasdee_f1": clip_metrics["per_class"]["sawasdee"]["f1"],
            "subway_en_recall": clip_metrics["subway_en_recall"],
            "subway_th_recall": clip_metrics["subway_th_recall"],
            "hard_neg_fpr": clip_metrics["hard_neg_fpr"],
            "pure_noise_fpr": clip_metrics["pure_noise_fpr"],
            "stream_recall_at_0fa_hr": stream_metrics["stream_recall_at_0fa_hr"],
            "stream_recall_at_2fa_hr": stream_metrics["stream_recall_at_2fa_hr"],
            "stream_recall_at_4fa_hr": stream_metrics["stream_recall_at_4fa_hr"],
            "stream_mean_recall_0_6fa": stream_metrics["stream_mean_recall_0_6fa"],
            "stream_val_cal_recall": stream_metrics["stream_val_cal_recall"],
            "stream_val_cal_fa_hr": stream_metrics["stream_val_cal_fa_hr"],
            "total_params": float(resources["total_params"]),
            "trainable_params": float(resources["trainable_params"]),
            "onnx_size_mb": float(resources["onnx_size_mb"]),
            "pytorch_gpu_latency_ms": float(resources["pytorch_gpu_latency_ms"]),
            "train_time_sec": float(train_stats["train_time_sec"]),
            "peak_train_vram_gb": float(train_stats["peak_train_vram_gb"]),
        }
        if resources.get("ort_gpu_latency_ms") is not None:
            flat_metrics["ort_gpu_latency_ms"] = float(resources["ort_gpu_latency_ms"])
        if resources.get("ort_cpu_latency_ms") is not None:
            flat_metrics["ort_cpu_latency_ms"] = float(resources["ort_cpu_latency_ms"])
        mlflow.log_metrics(flat_metrics)
        mlflow.log_artifact(str(run_dir / "summary.json"), artifact_path="eval")

    print(
        f"--> [{model_name}] DONE | primary={primary_score:.4f} | "
        f"clip_F1={clip_metrics['clip_macro_f1']:.4f} (HN_FPR={clip_metrics['hard_neg_fpr']:.3f}) | "
        f"stream_R@2FA={stream_metrics['stream_recall_at_2fa_hr']:.4f} | "
        f"ONNX={resources['onnx_size_mb']}MB | GPU={resources['pytorch_gpu_latency_ms']}ms | "
        f"CPU_ORT={resources['ort_cpu_latency_ms']}ms"
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main():
    parser = argparse.ArgumentParser(description="Train & evaluate one KWS model.")
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    run_model(args.model, seed=args.seed, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
