# A Field Guide to the Hardware

Before optimizing anything, know the machine. This page is the vocabulary and the numbers.
Formulas live in [[The-Roofline-Method]]; the chips' *behaviour* quirks live in
[[Same-Algorithm-Two-Chips]].

## The vocabulary map (AMD ↔ NVIDIA)

The same concept has two names depending on the vendor's marketing. Translating fluently is half
of porting a kernel:

| Concept | AMD (CDNA) | NVIDIA | Note |
|---|---|---|---|
| Compute unit | **CU** | **SM** (Streaming Multiprocessor) | The unit that schedules and executes warps |
| Hardware thread group | **Wavefront = 64 threads** | **Warp = 32 threads** | Affects coalescing granularity: 256 B vs 128 B per instruction |
| Software thread block | Workgroup | Thread block / CTA | Same thing |
| Matrix multiply unit | **Matrix Core** | **Tensor Core** | Executes `mfma` / `mma` instructions |
| Scalar FP unit | **Vector ALU** | CUDA Core | The "ordinary" lanes |
| On-chip scratchpad | **LDS** (Local Data Share), 64 KB/CU, 32 banks | **SMEM** (Shared Memory), up to 228 KB/SM | AMD's is fixed-size and smaller |
| Matrix accumulator | VGPRs (register file) | TMEM (Blackwell) / registers (Hopper−) | AMD accumulator pressure directly cuts occupancy |
| Async bulk copy | *none* — manual wide loads | TMA (`cp.async.bulk`) | AMD compensates with `global_load_dwordx4` + LDS |
| Barrier/fence model | `s_waitcnt` counters + `__syncthreads` | mbarrier phases | AMD is a counter-drain model |
| Cross-die/package | 8 GCDs as separate devices (MI300X) | Monolithic die (B200) | Peer access differs |
| Profilers | omniperf / rocprof / omnitrace | ncu / nsys | |
| BLAS | rocBLAS / hipBLASLt | cuBLAS / cuBLASLt | |
| Collectives | RCCL | NCCL | |

Full side-by-side: `.agents/knowledge-base/cross-vendor-reference.md` in the repo.

## The chips this repo measured

### AMD MI300A (gfx942, CDNA3) — the workhorse

An **APU**: one GCD with **228 CUs** (MI300X has 304; same gfx942 family, same HBM3),
coherent access to host memory.

| Parameter | Value |
|---|---|
| Compute units | 304 |
| Peak bf16 (Matrix Core) | ~1307 TFLOP/s |
| Peak fp32 (Vector ALU) | ~81 TFLOP/s |
| HBM3 | 192 GB @ ~5.3 TB/s |
| L2 | 256 MB |
| LDS per CU | 64 KB (static, no opt-in needed up to this cap) |
| Ridge point (bf16) | **~245 FLOP/byte** |
| Watch out | APU clock throttles under sustained load → ±30% node-to-node decode noise |

### AMD MI250X (gfx90a, CDNA2) — the reference cross-check

220 CUs across 2 GCDs, ~383 TFLOP/s bf16, ~3.2 TB/s, ridge ~120. Full-rate fp64 vector ALUs
(unique). The repo's older gfx90a results are directly comparable because the kernels are the
same source; gfx942 runs the same MoE kernel ~2.5× faster per GCD.

### NVIDIA GB10 (sm_121) — the desktop SoC

The Grace-Blackwell *desktop* chip in DGX Spark: 48 SMs, ~252 TFLOP/s bf16 measured in-binary,
but only **~227 GB/s LPDDR** — a 23× bandwidth gap vs MI300A, with a ridge of ~1108 FLOP/byte.
It exists in this story as the control experiment that revealed how much of "kernel performance"
is really "memory system" ([[Same-Algorithm-Two-Chips]]).

### NVIDIA H100/H200 (Hopper) — the serving/comm hardware

132 SMs, ~990 TFLOP/s bf16, 3.35 TB/s (4.8 on H200), ridge ~295. Host to the graph-capture,
peer-copy, and cross-node NCCL measurements ([[Serving-CUDA-Graphs-and-Capture]]).

### Ridge-point table

| Device | Peak bf16 | Bandwidth | Ridge (FLOP/byte) |
|---|---:|---:|---:|
| MI300A/MI300X | ~1307 TF | 5.3 TB/s | ~245 |
| MI250X | ~383 TF | 3.2 TB/s | ~120 |
| H100 SXM | ~990 TF | 3.35 TB/s | ~295 |
| H200 | ~990 TF | 4.8 TB/s | ~206 |
| B200 | ~2000 TF | 8.0 TB/s | ~250 |
| GB10 | ~252 TF | 0.227 TB/s | ~1108 |
| A100 | ~312 TF | 1.55 TB/s | ~200 |

## The memory hierarchy, in latency terms

Approximate round-trip costs (cycles) that every tiling decision is really trading against:

| Level | AMD (CDNA3) | NVIDIA (H100) |
|---|---|---|
| Register | 0 | 0 |
| LDS / SMEM hit | ~20 | ~20–30 |
| L2 hit | ~100–150 | ~200–300 |
| HBM | ~290–350 | ~400–600 |

The whole game in one sentence: **registers and LDS are ~15× closer than HBM**, so a kernel that
reuses a byte on-chip even twice has already paid for the orchestration overhead. Everything in
[[The-Optimization-Ladder]] is a mechanism for arranging that reuse, and
[[Occupancy-Latency-and-the-Grid]] is about what happens when the orchestration itself becomes
the bottleneck.

## Capacity constants you will actually use

- **LDS/SMEM budget per block decides occupancy.** On MI300A, 16 KB LDS + 256 threads → 4
  blocks/CU; 24 KB → 2 blocks/CU. That difference measured ~1.5× end-to-end on the MoE prefill
  kernel (issue #76). Count LDS *first*, not last.
- **VGPR pressure is the silent occupancy killer.** 107 VGPRs/thread caps a 256-thread block at
  2/CU (65536 registers per CU ÷ (256×107)); the register-ring pipeline variant hit 191 VGPRs and
  dropped to 1/CU — slower than the kernel it replaced.
- **Grid size below the CU count is a ceiling.** 512 blocks on 228 CUs ≈ 2.2 blocks of work per
  CU; a kernel that *could* use more parallelism simply has none to give. Several kernels in the
  catalog were fixed not by making blocks faster but by *launching more of them*
  ([[Occupancy-Latency-and-the-Grid]]).
- **A wavefront is 64 lanes on AMD.** A 16×16×16 MFMA consumes the entire wavefront; per-lane you
  hold 4 fp32 accumulators laid out as **4 consecutive rows × 1 column** (not a 4×4 tile — verified
  with one-hot matrices, see [[LDS-and-Data-Layout]]).
