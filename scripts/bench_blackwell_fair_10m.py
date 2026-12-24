#!/usr/bin/env python3
"""Fair 10M VRAM boundary test: CPU-pre-transposed so GPU holds ONLY 1 copy of docs!"""
import json, time, subprocess, threading
import numpy as np
import torch

class PowerSampler:
    def __init__(self, interval=0.05):
        self.interval, self.samples, self._stop, self._th = interval, [], threading.Event(), None
    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=2
                ).strip().splitlines()[0]
                self.samples.append(tuple(float(x.strip()) for x in out.split(",")))
            except Exception:
                pass
            time.sleep(self.interval)
    def start(self):
        self.samples, self._stop = [], threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
    def stop(self):
        self._stop.set()
        if self._th: self._th.join(timeout=1)
        if not self.samples: return {"watts_mean": 0.0, "watts_max": 0.0, "temp_max_c": 0.0, "vram_max_mb": 0.0}
        return {
            "watts_mean": round(float(np.mean([s[0] for s in self.samples])), 2),
            "watts_max": round(float(np.max([s[0] for s in self.samples])), 2),
            "temp_max_c": round(float(np.max([s[1] for s in self.samples])), 1),
            "vram_max_mb": round(float(np.max([s[2] for s in self.samples])), 1),
        }

def run_fair_case(n_docs, dim, dt_torch, dt_np, batches=(1, 8, 64)):
    torch.cuda.empty_cache()
    raw_gb = (n_docs * dim * np.dtype(dt_np).itemsize) / (1024**3)
    res = {"n_docs": n_docs, "dim": dim, "dtype": str(dt_torch).replace("torch.", ""), "raw_matrix_gb": round(raw_gb, 2), "batches": {}}
    try:
        # Allocate directly in target dtype on GPU (1 single copy, no .T.contiguous() doubling!)
        docs_t_gpu = torch.empty((dim, n_docs), device="cuda", dtype=dt_torch)
        docs_t_gpu.normal_(0, 1)
        torch.cuda.synchronize()
        vram_mb = torch.cuda.memory_allocated() / 1048576.0
        res["vram_allocated_mb"] = round(vram_mb, 1)
        for bs in batches:
            try:
                q_cpu = torch.randn((bs, dim), dtype=dt_torch)
                q_gpu = q_cpu.to("cuda")
                for _ in range(5):
                    s = q_gpu @ docs_t_gpu
                    _ = torch.topk(s, 10, dim=1)
                torch.cuda.synchronize()
                reps = 40 if bs <= 8 else 20
                ps = PowerSampler(); ps.start()
                e2e = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    qg = q_cpu.to("cuda", non_blocking=False)
                    s = qg @ docs_t_gpu
                    _, idx = torch.topk(s, 10, dim=1)
                    _ = idx.cpu()
                    torch.cuda.synchronize()
                    e2e.append((time.perf_counter() - t0) * 1000.0)
                pwr = ps.stop()
                p50 = float(np.percentile(e2e, 50))
                p99 = float(np.percentile(e2e, 99))
                per_q = p50 / bs
                w = pwr["watts_mean"] or 1.0
                wh_1m = (w * (per_q / 1000.0) * 1e6) / 3600.0
                res["batches"][f"batch_{bs}"] = {
                    "status": "ok",
                    "e2e_batch_p50_ms": round(p50, 3),
                    "e2e_batch_p99_ms": round(p99, 3),
                    "e2e_per_query_ms": round(per_q, 4),
                    "qps_e2e": round(1000.0 / per_q, 1),
                    "watts_mean": pwr["watts_mean"],
                    "wh_per_1m_queries": round(wh_1m, 2),
                }
                print(f"  {n_docs:,}x{dim} {res['dtype']:8} B{bs:<3} | p50={p50:7.3f}ms ({per_q:.4f}ms/q) | {pwr['watts_mean']:5.1f}W | {wh_1m:6.1f} Wh/1M | VRAM={vram_mb:.0f}MB")
            except torch.cuda.OutOfMemoryError:
                res["batches"][f"batch_{bs}"] = {"status": "CUDA_OOM"}
                print(f"  {n_docs:,}x{dim} {res['dtype']:8} B{bs:<3} | CUDA_OOM")
                torch.cuda.empty_cache()
        res["status"] = "ok"
        del docs_t_gpu
        torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        res["status"] = "CUDA_OOM_AT_ALLOC"
        print(f"  {n_docs:,}x{dim} {res['dtype']:8} | PHYSICAL CUDA_OOM AT ALLOC (needs {raw_gb:.2f} GB > 23.4 GB VRAM)")
        torch.cuda.empty_cache()
    return res

if __name__ == "__main__":
    out = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gpu": torch.cuda.get_device_name(0), "cases": []}
    for n, d, dt, npdt in [
        (10_000_000, 384, torch.float16, np.float16),
        (10_000_000, 384, torch.float32, np.float32),
        (10_000_000, 1024, torch.float16, np.float16),
        (10_000_000, 1024, torch.float32, np.float32),
    ]:
        out["cases"].append(run_fair_case(n, d, dt, npdt))
    with open("blackwell_fair_10m.json", "w") as f:
        json.dump(out, f, indent=2)
    print("DONE -> blackwell_fair_10m.json")
