# memory-wall-benchmark

**Your vector index runs out of RAM long before your data runs out of room. This benchmark shows what happens when it does not.**

10,000,000 embeddings in **610.5 MB** on an 80 EUR Raspberry Pi 5 (float32 runs out of memory), 0.031 ms tenant-filtered queries, and honest results where the GPU wins. Every number comes with its raw JSON data. Scripts are in `scripts/` for the runs whose code is public.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25604258.svg)](https://doi.org/10.5281/zenodo.25604258)

## Try it in 10 seconds

No GPU needed to inspect the measurements:

```bash
git clone https://github.com/cachly-dev/memory-wall-benchmark && cd memory-wall-benchmark
python -c "import json;d=json.load(open('data/results_2026_12_24.json'));print(d['measured_date'], list(d['tiers']))"
```

Re-running the benchmark scripts in `scripts/` needs Python with `numpy`, `hnswlib` and PyTorch (the Blackwell scripts need an NVIDIA GPU).

## Links

- **[cachly.dev](https://cachly.dev):** shared memory for your AI coding tools, hosted in the EU
- **[opencachedb.dev](https://opencachedb.dev):** the compact storage engine behind these results, source in [cachly-dev/opencachedb](https://github.com/cachly-dev/opencachedb)
- **[openben.dev](https://openben.dev):** the CPU reranker with live adaptation, source in [cachly-dev/ben](https://github.com/cachly-dev/ben)
- **Preprint (Zenodo DOI):** [10.5281/zenodo.25604258](https://doi.org/10.5281/zenodo.25604258)
- **Video demo:** [YouTube Shorts on @cachly-dev](https://www.youtube.com/shorts/GIL4uzhJvxg)

## What is measured

Reproducible, black-box benchmark suite testing AI memory retrieval, multi-tenant filtering, sub-10 ms erasure, crash safety, and energy per query across four hardware classes:

1. **$20 ESP32-C6 Watch (0.2 W)**
2. **€80 Raspberry Pi 5 (5 W, 8 GB RAM)**
3. **2020 Laptop (AMD Ryzen 5 4600H, 0 GPU)**
4. **Cloud GPU (Blackwell RTX Pro 4000, Batch-1 vs Batch-512)**

## Design Principles
- **Zero network overhead:** Every timing is local in-process or direct USB serial.
- **Unseen Out-of-Distribution corpora:** Qwen3-0.6B (1024d), German OOD corpus (1024d), 1M Wikipedia MiniLM, 1M `bge-small-v1.5`, 164.9k Amazon `e5-small`.
- **Honest failure reporting:** Includes pure random orthogonal vectors, cross-domain queries, and Batch-512 GPU runs where GPUs win.
- **Try to break it:** Includes 1% tenant filtering, `kill -9` mid-write crash checks, and post-delete zero-leak verification.

## Measured Summary

| Hardware | Dataset / Scale | Build Time | Footprint | p50 Latency | Speedup vs f32 | Accuracy / Status |
|---|---|---:|---:|---:|---:|---|
| $20 ESP32-C6 Watch (0.2 W) | 1,024 real Qwen3-0.6B | on-flash | 64 KB (f32: OOM) | 10.3 ms | f32 OOM | 95.6% Top-64 Recall |
| €80 Raspberry Pi 5 (5 W) | 10,382 real German OOD | <0.01 s | 0.63 MB (f32: 40.6 MB) | 458 µs / 123.8 µs | 6.9x / 26.8x | 100.00% Exact / 95.8% R@64 |
| €80 Raspberry Pi 5 (5 W) | 10,000,000 memories (scale) | 1.27 s | 610.5 MB (f32: OOM) | 2.78 ms (1% tenant) / 34.0 ms (all) | f32 OOM | 55.4 °C, 4T 50 QPS |
| 2020 Huawei Laptop (0 GPU) | 1,000,000 memories | 0.10 s | 61.2 MB (f32: 1.46 GB) | 2.07 ms (1T) / 0.30 ms (1% tenant) | 141.5x | 6T 2,377 QPS |
| 2020 Huawei Laptop (0 GPU) | 10,000,000 memories (scale) | 0.91 s | 610.5 MB (f32: OOM) | 2.86 ms (1% tenant) / 16.5 ms (all) | f32 OOM | 6T 206 QPS |
| 1 CPU Thread | 1M real Wikipedia MiniLM | <1 s | 71.5 MB index | 0.56 ms | 161x | 97.0% Recall@10 |
| 1 CPU Thread | 1M real bge-small-v1.5 | <1 s | 71.5 MB index | 0.42 ms | 213x | 96.4% Recall@10 |

## Head-to-Head vs. hnswlib, FAISS HNSW, and FAISS 1.16.1 IVF-RaBitQ FastScan

Measured in the same process on the same AVX-512 machine (1 thread, 95% bootstrap intervals) on 164,900 real Amazon `e5-small` embeddings at **>= 97% Recall@10**:

| Engine (1 Thread, Same Machine) | p50 Latency | p99 Latency | Recall@10 | RAM | Build Time |
|---|---:|---:|---:|---:|---:|
| **Cachly / Ben Fast-Index** | **0.709 ms** | **1.576 ms** | **97.5%** | **183 MB** | **2.6 s** |
| **Cachly / Ben Compact-Store** | **1.347 ms** | 2.453 ms | **97.8%** | **85 MB** | **2.1 s** |
| `hnswlib M32` | 1.384 ms | 2.211 ms | 97.1% | 317 MB | 39.4 s |
| `hnswlib M16` | 1.406 ms | 2.224 ms | 97.1% | 297 MB | 26.4 s |
| `FAISS IVF-RaBitQ FastScan + f32` | 1.619 ms | 2.551 ms | 97.2% | 273 MB | 9.5 s |
| `FAISS HNSW32-SQ8` | 2.011 ms | 3.320 ms | 97.5% | 111 MB | 28.5 s |
| `FAISS IVF-Flat` | 6.818 ms | 8.617 ms | 97.5% | 322 MB | 7.2 s |

**Where production multi-tenant workloads separate the winners:**
- **1% Tenant Filter (97% Recall@10, 0 cross-tenant leaks):** **0.031 ms** (98.8% Recall, 3 MB RAM) vs. `hnswlib M16 + Filter` at **8.773 ms (283x slower)**. `FAISS HNSW32-SQ8 + Filter` (max 91.8%) and `FAISS IVF-Flat + Filter` (max 94.0%) fail to reach 95% Recall at all.
- **50% Deletion Churn:** `FAISS HNSW` crashes (`remove_ids not implemented`). `hnswlib M16` degrades by +87% (`1.351 ms -> 2.533 ms`). Our store stays fast (`1.273 ms -> 1.560 ms`) at 3.5x less RAM.


## Fair 10M VRAM Boundary & GPU Cross-Encoder Rerankers (NVIDIA RTX PRO 4000 Blackwell, 24 GB)

To stay 100% fair to the GPU, the `10M` benchmark allocates the matrix directly in target dtype on GPU (no temporary transpose doubling):

| 10M Workload on RTX PRO 4000 Blackwell (24 GB VRAM) | Raw Matrix Size | Interactive Batch-1 Result | VRAM Used |
|---|---:|---|---:|
| **10M x 384d (`float16`)** | 7.15 GB | **12.84 ms** (`44 W`, `156 Wh/1M`) | 7324 MB VRAM |
| **10M x 384d (`float32`)** | 14.31 GB | **27.55 ms** (`134 W`, `1023 Wh/1M`) | 14657 MB VRAM |
| **10M x 1024d (`float16`)** | 19.07 GB | **34.13 ms** (`139 W`, `1322 Wh/1M`) | 19540 MB VRAM |
| **10M x 1024d (`float32`)** | 38.15 GB | **PHYSICAL CUDA OOM** (`CUDA_OOM_AT_ALLOC`) | Exceeds 23.4 GB VRAM |

*Compare against an EUR 80 Raspberry Pi 5 (8 GB RAM, 5 W):* holds **10,000,000 embeddings in 610.5 MB RAM** (`1.27 s` build, `2.78 ms` 1%-tenant query).

### GPU Cross-Encoder Rerankers (20 Documents, Batch-1, 0 ms Network)

| Reranker (20 Candidates, Batch-1) | Hardware | Latency p50 (p99) | Power / Energy | Online Learning? |
|---|---|---:|---:|---|
| **Ben (CPU-Only Adaptive)** | 1 CPU Core (0 GPU) | **< 1.0 ms** | ~8 - 15 W | **Yes (live from clicks)** |
| **Ben on $20 RISC-V Watch** | ESP32-C6 (0.2 W, offline) | **16.7 ms** | **0.2 W** | Local edge |
| **`BAAI/bge-reranker-v2-m3`** | RTX PRO 4000 Blackwell (24 GB) | **33.53 ms** (59.21 ms) | **81.5 W · 759.1 Wh / 1M** | No (frozen) |
| **`mixedbread-ai/mxbai-rerank-large-v2`** | RTX PRO 4000 Blackwell (24 GB) | **71.83 ms** (116.39 ms) | **98.3 W · 1,962.2 Wh / 1M** | No (frozen) |
| **`deepseek-flash` / `deepseek-v4-pro`** | Cloud LLM API | **1,385 ms / 6,191.5 ms** | 1,814 tokens (v4-pro) | No |

Full raw JSON logs live in [`data/`](./data/). Every measurement script lives in [`scripts/`](./scripts/).


## Official LoCoMo Multi-LLM Evaluation (n=240, 1,440 Live Calls, 0 Errors, 95% Bootstrap CIs)

Evaluated on 240 official LoCoMo QA pairs evenly across all 10 conversations (`5,000x` bootstrap 95% CIs, zero errors):

| EU Model (Trooper.AI) | Full Context F1 [95% CI] | Full Tokens / p50 | Compact Top-6 F1 [95% CI] | Compact Tokens / p50 | Token Reduction |
|---|---:|---:|---:|---:|---:|
| **Gemma 4 2.3B** | 0.1519 [0.122; 0.183] | 6,068 · 474.3 ms | 0.1300 [0.101; 0.162] | **455** · **415.7 ms** | **-92.5%** |
| **Ministral 3 13.5B** | 0.1532 [0.121; 0.187] | 5,871 · 463.6 ms | **0.1611** [0.125; 0.200] | **433** · **450.5 ms** | **-92.6%** (+0.8 F1) |
| **Ornith 1.5 35B MoE** | 0.1967 [0.162; 0.233] | 6,138 · 865.0 ms | 0.1898 [0.153; 0.231] | **623** · **795.8 ms** | **-89.9%** |

Raw results: [`data/locomo_n240_eu_llms.json`](./data/locomo_n240_eu_llms.json)


## Blackwell GPU Cross-Encoder Batch-Scaling Ceiling (`BAAI/bge-reranker-v2-m3`, 20 Docs/Query)

Unlike vector search (where Blackwell wins offline at Batch-512), neural cross-encoder reranking hits **100% GPU TDP (144.4 W)** at just Batch-8 and caps out at **91.1 QPS**:

| Query Batch Size (20 Docs/Q) | Batch Latency p50 | Per-Query Latency | Throughput (QPS) | Live GPU Power | Energy / 1M Queries |
|---:|---:|---:|---:|---:|---:|
| **Batch-1** (20 pairs) | 29.35 ms | 29.35 ms | 34.1 QPS | 64.8 W | 528.0 Wh |
| **Batch-2** (40 pairs) | 29.60 ms | 14.80 ms | 67.6 QPS | 123.8 W | 508.8 Wh |
| **Batch-4** (80 pairs) | 47.93 ms | 11.98 ms | 83.5 QPS | 143.0 W | 475.9 Wh |
| **Batch-8** (160 pairs, peak) | 87.82 ms | **10.98 ms** | **91.1 QPS (peak)** | **144.4 W (100% TDP)** | **440.3 Wh** |
| **Batch-16** (320 pairs) | 186.96 ms | 11.68 ms | 85.6 QPS | 143.7 W | 466.5 Wh |

*Compare:* Even at maximum GPU batch saturation (`144.4 W`), `bge-reranker-v2-m3` on an NVIDIA RTX PRO 4000 Blackwell tops out at `91.1 QPS` (`10.98 ms/q`), whereas Ben on 1 CPU core delivers `>1,000 QPS` (`<1 ms/q`, `<15 W`) and adapts live from user feedback.

Raw JSON: [`data/blackwell_phase5_reranker_curve.json`](./data/blackwell_phase5_reranker_curve.json) & [`data/blackwell_phase4_same_host_rivals.json`](./data/blackwell_phase4_same_host_rivals.json)


## Stage 4: CPU vs. RTX 4080 SUPER at 1 to 1,000 tenants (3 passes, 27 Dec 2026)

Intel Xeon E5-2697 v4 (2016, AVX2, no AVX-512) against one NVIDIA RTX 4080 SUPER, with FAISS GPU and RAPIDS cuVS CAGRA as baselines. 3 full passes, every cell shows the fastest pass. 1,000 tenants, `nq` queries, Recall@10 level 0.99:

| Arm | Recall@10 | 1 query p50 | 512 at once | Energy / query |
|---|---:|---:|---:|---:|
| CPU, 1-bit codes + f32 re-rank | 0.9960 | **31.3 µs** | 236,790 /s | – |
| GPU, 1-bit codes + f32 re-rank | 0.9960 | 41.0 µs | **1,063,061 /s** | **0.165 mJ** |
| GPU, FAISS Flat (best FAISS arm) | 1.0000 | 94.1 µs | 9,006 /s | 5.674 mJ |
| GPU, FAISS IVF-Flat | 1.0000 | 153.8 µs | 6,474 /s | 8.125 mJ |
| GPU, RAPIDS cuVS CAGRA | 0.9997 | 758.0 µs | 1,572 /s | 27.665 mJ |

- **GPU 1-bit vs. CAGRA at 1,000 tenants:** 18.5x lower latency, 676x higher throughput, 168x less energy per query.
- **GPU 1-bit vs. best FAISS arm:** 2.3x lower latency, 118x higher throughput, 34x less energy per query.
- **1 tenant, 512 at once:** the GPU is 11.0x (`nq`) and 11.43x (`ood`) the CPU.
- **Scan-only, 1,000 tenants (Recall@10 0.54, no re-rank):** CPU 8.97 µs, GPU 14.6 µs incl. launch (12.3 µs compute only). 3 of 3 passes agree.
- **Answer check:** 0 deviating answers in 16 of 16 settings.
- **Undecided:** One question at 1,000 tenants and Recall@10 0.99. The CPU's 31.3 µs against the GPU's 41.0 µs (32.8 µs compute only) is not a decided win: only 1 of 3 passes put the CPU ahead.

Method, all tables, and the limits (spread between passes, recall levels, hardware, closed engine): **[STAGE4_CPU_VS_GPU_2026_12_27.md](STAGE4_CPU_VS_GPU_2026_12_27.md)**. Data: [`data/stage4_cpu_vs_gpu_multitenant_2026_12_27.json`](data/stage4_cpu_vs_gpu_multitenant_2026_12_27.json).


## Technical Preprint (LaTeX + PDF)

- **PDF Preprint:** [paper/paper_memory_wall_2026.pdf](paper/paper_memory_wall_2026.pdf)
- **LaTeX Source:** [paper/main.tex](paper/main.tex)
## Formal verification: how the proof counts relate

The Kani proof numbers in this repository are snapshots of a growing suite, so they differ by date:

| Where | Count | What it is |
|---|---:|---|
| `data/results_2026_12_24.json` (`formal_proofs_merged`) | 69 | Value recorded together with that measurement run. It is frozen with the data and not updated. |
| Preprint (PDF, LaTeX, Zenodo) | 166 | Count of merged Rust Kani proofs at the time the preprint was written, with the breakdown given in the paper. The preprint is a fixed document. |
| Source tree on `main` of the private cachly monorepo, 2026-12-26 | 293 | Number of `#[kani::proof]` harnesses in the `cortex-rs` workspace, counted with `grep`. Across all Rust code in that repository, including experiments and tools, the count is 372. |

The counts are numbers of proof harnesses in source, not a claim that all of them were re-verified on the date shown. The Kani source lives in the private monorepo and is not part of this benchmark repository, so these counts cannot be re-checked from here. Nothing in the benchmark timings above depends on them.

## Unified Stack Snapshot (29–31 Dec 2026)

Latest verified milestones across the unified stack (0 EUR GPU, EU CPU):

| Suite / Benchmark | **Cachly / Ben / openCacheDB** | Reference Baseline | Notes |
| :--- | :---: | :---: | :--- |
| **Full-Corpus Retrieval vs. Live Jev 1.14.0** | **52.12 nDCG@10** | 45.98 nDCG@10 (`432.6 ms` DE) | **+6.14 nDCG@10**, 0 EUR API, 0 B US egress |
| **5-Arm Head-to-Head vs. Live Jev 1.14.0** | **3-Hop 100 %** (`1.88 ms`) · **Injection 95.2 %** · **Abstention 68.1 %** · **Chiral 89.0 % (DE 92.0 %)** | 3-Hop 73.3 % (`306 ms`) · Injection 43.0 % · Abstention 27.0 % · Chiral 94.0 % (DE 92.0 %) | 4 clear wins + German tie at 277× lower p50 (`1.56 ms`) |
| **OmniMemEval (upstream PR #48 merged)** | **LoCoMo 91.56 %** · **LongMemEval 90.40 %** · **BEAM 100K 75.70 %** | `MemTensor/OmniMemEval` | Reproducible upstream harness |
| **openCacheDB ClickBench (5M rows, 1 GiB)** | **79 ms** (`0.29 s` CPU, `353 MiB`) | DuckDB 2.0.1: `307 ms` (`1.18 s`, `465 MiB`) | **3.89× faster** (`26.5×` at 64 MiB default cache) |
| **openCacheDB Per-Tenant Relational SQL** | **0.34 ms** (100-row write+read @ 5M rows) | DuckDB `3.3 ms` · DataFusion `18 ms` · SQLite `55 ms` | **9.7× to 162× faster**; simple aggregates 5.5×–5.7× DuckDB |
| **Formal Verification Snapshot (31 Dec 2026)** | **1,105+ Coq theorems (`0 Admitted`)** · **276+ Kani harnesses** | Private monorepo `main` | Snapshot count across Rust + Coq formal verification suites |
