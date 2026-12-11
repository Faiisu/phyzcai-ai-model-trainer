#!/usr/bin/env python3
"""Transcribe the frozen real GT with faiisu/moss-asr-th-finetuned-subway (EVAL ONLY, read-only on GT).
Run with ~/workspaces/MOSS-fine-tune/.venv/bin/python (needs moss_transcribe_diarize). Writes JSON of raw transcripts."""
import argparse, json, sys, time, copy
from pathlib import Path
import math
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import AutoModelForCausalLM, AutoProcessor
from moss_transcribe_diarize.inference_utils import build_transcription_messages
from moss_transcribe_diarize import MossTranscribeDiarizeProcessor

GT = Path("/mnt/data/workspaces/auto-finetune/kws/dataset/ground_truth/streams/voices.subway.data")
PROMPT = "Transcribe the audio with timestamps and speaker labels."
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="faiisu/moss-asr-th-finetuned-subway")
ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--raw-rate", action="store_true", help="feed original 48k samples without resampling (diagnostic)")
a = ap.parse_args()
dev = torch.device("cuda")
proc = MossTranscribeDiarizeProcessor.from_pretrained(a.repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(a.repo, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
rows = [json.loads(l) for l in (GT / "dataset.jsonl").read_text().splitlines() if l.strip()]
if a.limit: rows = rows[:a.limit]
res = []; t0 = time.time()
for i, r in enumerate(rows):
    rel = next(m["content"] for m in r["conversation"] if m["message_type"] == "audio")
    w, sr = sf.read(GT / rel, dtype="float32")
    if w.ndim > 1: w = w.mean(1)
    if not a.raw_rate and sr != 16000:
        gg = math.gcd(sr, 16000); w = resample_poly(w, 16000 // gg, sr // gg).astype(np.float32)
    text = proc.apply_chat_template(build_transcription_messages(GT / rel, PROMPT), tokenize=False, add_generation_prompt=True)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        inp = proc(text=text, audio=[w], max_length=131072, audio_kwargs={"device": "cuda"}, return_tensors="pt").to(dev)
        n = int(inp["attention_mask"][0].sum())
        g = copy.deepcopy(model.generation_config); g.max_new_tokens = 128; g.do_sample = False
        out = model.generate(**inp, generation_config=g)
    res.append({"idx": i, "audio_rel": rel, "pred": proc.tokenizer.decode(out[0][n:], skip_special_tokens=True).strip(),
                "gt": next(m["content"] for m in r["conversation"] if m["role"] == "assistant"), "source": r.get("source")})
    if i % 50 == 0: print(i, len(rows), f"{time.time()-t0:.0f}s", res[-1]["pred"], "|", res[-1]["gt"], flush=True)
    del inp, out
json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
