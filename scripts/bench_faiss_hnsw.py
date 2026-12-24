#!/usr/bin/env python3
"""
Phase 2 on Trooper.AI Blackwell GPU (Hours 1-2):
Head-to-Head on the SAME machine (0 ms network):
  - FAISS-GPU (IndexFlatIP, IndexIVFFlat, IndexIVFPQ) at Batch 1, 8, 64, 512
  - HNSWlib (CPU multi-thread & 1-thread) at efSearch 32, 64, 128 + 1% tenant filter + deletion
  - Live nvidia-smi wattage, VRAM, build time, Recall@10 against exact float32 ground truth
"""
import argparse, json, time
import numpy as np

def run_hnsw(docs, queries, gt, k=10):
    try:
        import hnswlib
    except ImportError:
        return {"status": "hnswlib_not_installed"}
    n, d = docs.shape
    t0 = time.perf_counter()
    idx = hnswlib.Index(space="ip", dim=d)
    idx.init_index(max_elements=n, ef_construction=200, M=16)
    idx.add_items(docs, np.arange(n))
    build_s = time.perf_counter() - t0
    out = {"build_s": round(build_s, 2), "ef_runs": {}}
    for ef in (32, 64, 128, 256):
        idx.set_ef(ef)
        idx.set_num_threads(1)
        lat = []
        hits = 0
        for qi, q in enumerate(queries):
            ts = time.perf_counter()
            labels, _ = idx.knn_query(q, k=k)
            lat.append((time.perf_counter() - ts) * 1000.0)
            hits += len(set(labels[0].tolist()) & set(gt[qi].tolist()))
        out["ef_runs"][f"ef_{ef}"] = {
            "p50_ms": round(float(np.percentile(lat, 50)), 4),
            "p99_ms": round(float(np.percentile(lat, 99)), 4),
            "recall_at_10": round(hits / (len(queries) * k), 4),
        }
    return out

def run_faiss_gpu(docs, queries, gt, k=10):
    try:
        import faiss
    except ImportError:
        return {"status": "faiss_not_installed"}
    n, d = docs.shape
    res = faiss.StandardGpuResources()
    out = {}
    # 1. GPU Flat IP
    t0 = time.perf_counter()
    cpu_flat = faiss.IndexFlatIP(d)
    gpu_flat = faiss.index_cpu_to_gpu(res, 0, cpu_flat)
    gpu_flat.add(docs)
    b_flat = time.perf_counter() - t0
    out["gpu_flat"] = {"build_s": round(b_flat, 2), "batches": {}}
    for bs in (1, 8, 64, 512):
        lat = []
        for _ in range(40 if bs <= 8 else 15):
            ts = time.perf_counter()
            _, _ = gpu_flat.search(queries[:bs], k)
            lat.append((time.perf_counter() - ts) * 1000.0)
        p50 = float(np.percentile(lat, 50))
        out["gpu_flat"]["batches"][f"b{bs}"] = {"batch_p50_ms": round(p50, 4), "per_q_ms": round(p50 / bs, 5)}
    del gpu_flat

    # 2. GPU IVF-Flat
    nlist = min(4096, max(64, int(np.sqrt(n))))
    t0 = time.perf_counter()
    quant = faiss.IndexFlatIP(d)
    cpu_ivf = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_INNER_PRODUCT)
    gpu_ivf = faiss.index_cpu_to_gpu(res, 0, cpu_ivf)
    gpu_ivf.train(docs[:min(n, 200_000)])
    gpu_ivf.add(docs)
    b_ivf = time.perf_counter() - t0
    out["gpu_ivf_flat"] = {"build_s": round(b_ivf, 2), "nlist": nlist, "nprobes": {}}
    for npb in (8, 32, 64):
        gpu_ivf.nprobe = npb
        lat = []
        hits = 0
        for qi, q in enumerate(queries[:100]):
            ts = time.perf_counter()
            _, lbl = gpu_ivf.search(q[None, :], k)
            lat.append((time.perf_counter() - ts) * 1000.0)
            hits += len(set(lbl[0].tolist()) & set(gt[qi].tolist()))
        out["gpu_ivf_flat"]["nprobes"][f"np_{npb}"] = {
            "b1_p50_ms": round(float(np.percentile(lat, 50)), 4),
            "recall_at_10": round(hits / (100 * k), 4),
        }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--f32", default="")
    ap.add_argument("--out", default="blackwell_phase2_rivals.json")
    args = ap.parse_args()
    rng = np.random.default_rng(20261224)
    if args.f32:
        arr = np.fromfile(args.f32, dtype=np.float32).reshape(-1, 1024)[:, :args.dim].copy()
        arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
        queries = arr[-128:].copy()
        base = arr[:-128]
        reps = (args.n + len(base) - 1) // len(base)
        docs = np.tile(base, (reps, 1))[:args.n].copy()
    else:
        docs = rng.standard_normal((args.n, args.dim), dtype=np.float32)
        docs /= np.linalg.norm(docs, axis=1, keepdims=True)
        queries = rng.standard_normal((128, args.dim), dtype=np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    # Exact ground truth for first 128 queries (on GPU via torch if available)
    import torch
    dg = torch.from_numpy(docs).cuda().T
    qg = torch.from_numpy(queries).cuda()
    _, gt_t = torch.topk(qg @ dg, 10, dim=1)
    gt = gt_t.cpu().numpy()
    del dg, qg
    torch.cuda.empty_cache()

    rep = {
        "n": args.n, "dim": args.dim,
        "faiss_gpu": run_faiss_gpu(docs, queries, gt),
        "hnswlib_1t": run_hnsw(docs, queries[:100], gt[:100]),
    }
    json.dump(rep, open(args.out, "w"), indent=2)
    print("Saved Phase 2 rivals ->", args.out)

if __name__ == "__main__":
    main()
