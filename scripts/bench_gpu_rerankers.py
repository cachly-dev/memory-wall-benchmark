#!/usr/bin/env python3
"""
Phase 3 on Trooper.AI Blackwell GPU (Hours 2-3):
Real GPU Cross-Encoder Rerankers (Batch=1, 20 candidates) with live nvidia-smi Watts/Joules/EUR
vs. Ben CPU Reranker (<1 ms / 16.7 ms on $20 watch)!
"""
import json, subprocess, threading, time
import numpy as np
import torch

MODELS = [
    "BAAI/bge-reranker-v2-m3",
    "mixedbread-ai/mxbai-rerank-large-v2",
]

SAMPLE_Q = "How does cryptographic tenant erasure work without rebuilding a vector index?"
SAMPLE_DOCS = [
    f"Candidate passage {i}: tenant isolation, crash recovery, write-ahead logs, and latency benchmarks across multi-tenant memory engines."
    for i in range(20)
]

def measure_model(model_name, reps=40):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype=torch.float16).cuda().eval()
    pairs = [(SAMPLE_Q, d) for d in SAMPLE_DOCS]
    # Warmup
    with torch.no_grad():
        for _ in range(5):
            inp = tok(pairs, padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            _ = mod(**inp).logits.cpu()
    torch.cuda.synchronize()
    watts = []
    stop = threading.Event()
    def poll():
        while not stop.is_set():
            try:
                w = float(subprocess.check_output(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])
                watts.append(w)
            except Exception:
                pass
            time.sleep(0.05)
    th = threading.Thread(target=poll, daemon=True)
    th.start()
    lat = []
    with torch.no_grad():
        for _ in range(reps):
            t0 = time.perf_counter()
            inp = tok(pairs, padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            _ = mod(**inp).logits.cpu()
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000.0)
    stop.set(); th.join(timeout=1)
    p50 = float(np.percentile(lat, 50))
    p99 = float(np.percentile(lat, 99))
    w_mean = float(np.mean(watts)) if watts else 0.0
    wh_1m = (w_mean * (p50 / 1000.0) * 1_000_000.0) / 3600.0
    del mod; torch.cuda.empty_cache()
    return {"model": model_name, "b1_20docs_p50_ms": round(p50, 2), "b1_20docs_p99_ms": round(p99, 2), "watts_mean": round(w_mean, 1), "wh_per_1m_queries": round(wh_1m, 1)}

def main():
    res = {"gpu": torch.cuda.get_device_name(0), "models": []}
    for m in MODELS:
        try:
            r = measure_model(m)
            print(r)
            res["models"].append(r)
        except Exception as e:
            print(f"SKIP {m}: {e}")
            res["models"].append({"model": m, "error": str(e)[:200]})
    json.dump(res, open("blackwell_phase3_rerankers.json", "w"), indent=2)

if __name__ == "__main__":
    main()
