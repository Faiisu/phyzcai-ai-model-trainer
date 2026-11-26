#!/usr/bin/env python3
"""Evaluate fine-tuned LoRA adapter against data/eval_golden.jsonl and log results to MLflow."""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import mlflow
import torch
import yaml
from dotenv import load_dotenv
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_text(pred).split()
    g_toks = normalize_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return round(2 * prec * rec / (prec + rec), 4)


def try_parse_json(s: str):
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        return json.loads(s)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model on golden eval set.")
    parser.add_argument("--config", default="configs/train.yaml", help="Training YAML config")
    parser.add_argument("--eval-file", default="data/eval_golden.jsonl", help="Golden eval JSONL file")
    parser.add_argument("--adapter-dir", default=None, help="Override adapter directory")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--run-id", default=None, help="Optional MLflow run_id to attach metrics to")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    base_model_name = cfg["model_name_or_path"]
    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else (ROOT / cfg.get("output_dir", "outputs/current_run"))

    eval_path = ROOT / args.eval_file
    samples = [json.loads(line) for line in eval_path.read_text().splitlines() if line.strip()]
    if not samples:
        print(json.dumps({"status": "ERROR", "error": "Empty eval file"}))
        sys.exit(1)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    if (adapter_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    else:
        model = base_model
    model.eval()

    results = []
    exact_matches = 0
    json_expected_count = 0
    json_valid_count = 0
    json_exact_count = 0
    f1_scores = []
    latencies = []

    for idx, item in enumerate(samples):
        prompt = item.get("instruction", "")
        inp = item.get("input", "")
        gold = item.get("output", "")
        user_msg = f"{prompt}\n\n{inp}".strip() if inp else prompt

        messages = [{"role": "user", "content": user_msg}]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = f"User: {user_msg}\nAssistant:"

        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        t0 = time.time()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        lat = round(time.time() - t0, 3)
        latencies.append(lat)

        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        em = int(normalize_text(pred) == normalize_text(gold))
        f1 = token_f1(pred, gold)
        exact_matches += em
        f1_scores.append(f1)

        gold_json = try_parse_json(gold)
        pred_json = try_parse_json(pred)
        if gold_json is not None:
            json_expected_count += 1
            if pred_json is not None:
                json_valid_count += 1
                if pred_json == gold_json:
                    json_exact_count += 1

        results.append(
            {
                "index": idx,
                "input": user_msg,
                "expected": gold,
                "predicted": pred,
                "exact_match": em,
                "token_f1": f1,
                "latency_sec": lat,
            }
        )

    n = len(samples)
    eval_metrics = {
        "eval_samples": n,
        "eval_exact_match": round(exact_matches / n, 4),
        "eval_token_f1": round(sum(f1_scores) / n, 4),
        "eval_avg_latency_sec": round(sum(latencies) / n, 3),
    }
    if json_expected_count > 0:
        eval_metrics["eval_json_valid_rate"] = round(json_valid_count / json_expected_count, 4)
        eval_metrics["eval_json_exact_match"] = round(json_exact_count / json_expected_count, 4)
        primary_score = round(0.5 * eval_metrics["eval_json_exact_match"] + 0.5 * eval_metrics["eval_token_f1"], 4)
    else:
        primary_score = round(0.5 * eval_metrics["eval_exact_match"] + 0.5 * eval_metrics["eval_token_f1"], 4)
    eval_metrics["eval_primary_score"] = primary_score

    worst_cases = sorted(results, key=lambda r: (r["exact_match"], r["token_f1"]))[:5]
    summary = {
        "status": "SUCCESS",
        "metrics": eval_metrics,
        "worst_cases": worst_cases,
    }

    summary_path = ROOT / "outputs/last_eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # Attach to MLflow run
    run_id = args.run_id
    if not run_id:
        last_run_path = ROOT / "outputs/last_run_summary.json"
        if last_run_path.exists():
            run_id = json.loads(last_run_path.read_text()).get("run_id")

    if run_id:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:////{ROOT / mlruns/mlflow.db}")
        mlflow.set_tracking_uri(tracking_uri)
        with mlflow.start_run(run_id=run_id):
            for k, v in eval_metrics.items():
                mlflow.log_metric(k, v)
            mlflow.log_artifact(str(summary_path), artifact_path="eval")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
