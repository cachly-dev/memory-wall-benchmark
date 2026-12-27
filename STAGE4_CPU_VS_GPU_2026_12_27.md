# Stage 4: CPU vs. GPU at 1, 10, 100 and 1,000 tenants (27 Dec 2026)

Multi-tenant 1-bit vector search on an **Intel Xeon E5-2697 v4 (2016, AVX2, no AVX-512, no VNNI/AMX, 22 threads)** against one **NVIDIA GeForce RTX 4080 SUPER**, with **FAISS GPU** and **RAPIDS cuVS CAGRA** as public baselines. 3 full passes. Curated data: [`data/stage4_cpu_vs_gpu_multitenant_2026_12_27.json`](data/stage4_cpu_vs_gpu_multitenant_2026_12_27.json).

## How to read the numbers

- **3 passes.** Every cell shows the fastest of the 3 passes. A result counts as decided only when each pass reaches it on its own.
- **Spread between passes** (p50, fastest vs. slowest pass): CPU 10 % median, up to 90 %. GPU 4 % median, up to 192 %.
- **Same recall level.** Arms are compared at Recall@10 of about 0.99. The 1-bit arm reaches 0.991 to 0.996 there. FAISS flat, FAISS fp16 and the fp16 brute-force arm reach 1.000. cuVS CAGRA reaches 0.991 to 1.000.
- **Query sets.** `nq` = in-distribution queries. `ood` = out-of-distribution queries (1,500).
- **Two timings for the GPU.** "incl. launch" counts the call from the host. "compute only" counts the kernel time.

## 1,000 tenants, `nq`, Recall@10 level 0.99

| Arm | Recall@10 | 1 query p50 | 1 query p99 | 512 at once | VRAM | Power | Energy / query |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU, 1-bit codes + f32 re-rank | 0.9960 | **31.3 µs** | 48.8 µs | 236,790 /s | – | – | – |
| CPU, f32 exact scan | 1.0000 | 187.2 µs | 230.9 µs | 55,570 /s | – | – | – |
| GPU, 1-bit codes + f32 re-rank | 0.9960 | 41.0 µs | 54.9 µs | **1,063,061 /s** | 1,913 MB | 175 W | **0.165 mJ** |
| GPU, fp16 brute-force matmul | 1.0000 | 43.8 µs | 52.8 µs | 624,597 /s | 2,637 MB | 190 W | 0.303 mJ |
| GPU, FAISS Flat | 1.0000 | 94.1 µs | 122.0 µs | 9,006 /s | 3,290 MB | 51 W | 5.674 mJ |
| GPU, FAISS Flat fp16 | 1.0000 | 103.2 µs | 131.3 µs | 8,783 /s | 2,292 MB | 50 W | 5.659 mJ |
| GPU, FAISS IVF-Flat | 1.0000 | 153.8 µs | 186.8 µs | 6,474 /s | 4,140 MB | 53 W | 8.125 mJ |
| GPU, RAPIDS cuVS CAGRA | 0.9997 | 758.0 µs | 836.0 µs | 1,572 /s | 1,699 MB | 44 W | 27.665 mJ |

GPU 1-bit arm against the baselines at 1,000 tenants:

| Against | Latency (1 query) | Throughput (512 at once) | Energy / query |
|---|---:|---:|---:|
| cuVS CAGRA | 18.5x lower | 676x higher | 168x lower |
| best FAISS arm (Flat) | 2.3x lower | 118x higher | 34x lower |
| GPU fp16 brute force | 1.07x lower | 1.7x higher | 1.8x lower |

## One tenant, `nq`, Recall@10 level 0.99

| Arm | 1 query p50 | 512 at once |
|---|---:|---:|
| CPU, 1-bit codes + f32 re-rank | 7.17 ms | 4,014 /s |
| GPU, 1-bit codes + f32 re-rank | 96.9 µs | 25,954 /s |
| GPU, fp16 brute-force matmul | 1.21 ms | **44,142 /s** (11.00x the CPU) |
| GPU, FAISS IVF-Flat | 969.6 µs | 2,081 /s |
| GPU, cuVS CAGRA | 830.2 µs | 13,783 /s |

`ood` queries: 512 at once, the GPU is 11.43x the CPU (44,224 /s vs. 3,868 /s).

## CPU vs. best GPU arm by tenant count (`nq`, Recall@10 level 0.99)

| Tenants | 1 query: CPU | 1 query: GPU (incl. launch) | 512 at once: CPU | 512 at once: GPU |
|---:|---:|---:|---:|---:|
| 1,000 | 31.3 µs | 41.0 µs | 236,790 /s | 1,063,061 /s |
| 100 | 114.8 µs | 59.8 µs | 150,571 /s | 578,659 /s |
| 10 | 554.8 µs | 65.1 µs | 34,827 /s | 211,088 /s |
| 1 | 7.17 ms | 96.9 µs | 4,014 /s | 44,142 /s |

The full tables (all recall levels, `ood`, all arms) are in the JSON file.

## Scan-only test at 1,000 tenants

1-bit scan without the f32 re-rank (Recall@10 against f32: 0.54). This measures scan speed only. Answers are identical to the exact scan of the same codes.

| | p50 | Passes agree |
|---|---:|---|
| CPU | **8.97 µs** | 3 of 3 |
| GPU, incl. launch | 14.6 µs | 3 of 3 |
| GPU, compute only | 12.3 µs | 3 of 3 |

Per pass, the CPU measured 8.97, 9.38 and 9.80 µs. The GPU measured 14.91, 15.07 and 14.62 µs incl. launch.

## Answer check

**0 deviating answers in 16 of 16 settings** (tenant counts x query sets x recall levels of the run).

## Where the GPU wins (stated plainly)

- One question (`nq`) at 100 tenants and fewer: 1.9x (100 tenants), 8.5x (10 tenants) and 74x (1 tenant) lower latency.
- 512 questions at once, at every tenant count: 3.8x (100 tenants) to 11.4x (1 tenant) higher throughput. At 1,000 tenants: 4.49x (`nq`) and 4.44x (`ood`).
- At 1 tenant and Recall@10 level 0.95, CAGRA reaches 109,155 /s for 512 at once, the highest throughput of any arm in that cell.

## Limits

- **Undecided:** One question at 1,000 tenants and Recall@10 level 0.99 (CPU 31.3 µs, GPU 41.0 µs incl. launch, 32.8 µs compute only). Only 1 of 3 passes put the CPU ahead of the GPU compute time. This is not a CPU win.
- **Scan-only result:** The 8.97 µs vs. 14.6 µs result belongs to the scan-only test with Recall@10 0.54. It does not hold at 0.99.
- **Fastest of 3 passes:** The tables show the best pass per cell. Spread between passes was up to 90 % on the CPU and up to 192 % on the GPU.
- **Recall:** The 1-bit arm reaches 0.991 to 0.996. The exact arms reach 1.000. Compare at the stated level.
- **Hardware:** An old CPU (2016, AVX2). One of two GPUs. A PCIe Gen3 x16 link. Newer CPUs with AVX-512 or AMX can move the CPU numbers.
- **Closed engine:** The 1-bit CPU and GPU paths of cachly are not part of this repository. This page publishes their measured results. The FAISS and cuVS rows use public libraries and can be re-measured by anyone.
- **Not claimed:** That a CPU is faster than a GPU in general. The GPU wins most cells of this benchmark.
