# A Field Guide to the Hardware

Before optimizing anything, know the machine. This page is the vocabulary and the numbers.
Formulas live in [[The-Roofline-Method]]; the chips' *behaviour* quirks live in
[[Same-Algorithm-Two-Chips]]; the assembly-level mechanics live in [[The-ISA-Level]].

## The vocabulary map (AMD ↔ NVIDIA)

The same concept has two names depending on the vendor's marketing. Translating fluently is half
of porting a kernel:

| Concept | AMD (CDNA) | NVIDIA | Note |
|---|---|---|---|
| Compute unit | **CU** | **SM** (Streaming Multiprocessor) | The unit that schedules and executes warps |
| Hardware thread group | **Wavefront = 64 threads** | **Warp = 32 threads** | Coalescing granularity: 256 B vs 128 B per instruction |
| Software thread block | Workgroup | Thread block / CTA | Same thing |
| Matrix multiply unit | **Matrix Core** | **Tensor Core** | `mfma` / `mma` instructions |
| Scalar FP unit | **Vector ALU** | CUDA Core | The "ordinary" lanes |
| On-chip scratchpad | **LDS** (Local Data Share), 64 KB/CU, 32 banks | **SMEM** (Shared Memory), up to 228 KB/SM | AMD's is fixed-size and smaller |
| Matrix accumulator | VGPRs (register file) | TMEM (Blackwell) / registers (Hopper−) | AMD accumulator pressure directly cuts occupancy |
| Async bulk copy | *none* — manual wide loads | TMA (`cp.async.bulk`); `cp.async` since Ampere | AMD compensates with `global_load_dwordx4` + LDS |
| Barrier/fence model | `s_waitcnt` counters + `__syncthreads` | mbarrier phases | AMD is a counter-drain model ([[The-ISA-Level]]) |
| Execution mask | `exec` (applies to every vector instruction) | predicated registers | Divergence mechanics differ |
| Uniform registers | SGPR (104 max, shared by the wavefront) | uniform registers (Ampere+) | AMD's are architecturally separate |
| Cross-die/package | 8 GCDs as separate devices (MI300X) | Monolithic die (B200) | Peer access differs |
| Profilers | omniperf / rocprof / omnitrace | ncu / nsys | Choice matrix in [[Benchmarking-Discipline]] |
| BLAS | rocBLAS / hipBLASLt | cuBLAS / cuBLASLt | |
| Collectives | RCCL | NCCL | |

Full side-by-side: `.agents/knowledge-base/cross-vendor-reference.md` in the repo.

## The chips this repo measured

### AMD MI300A (gfx942, CDNA3) — the workhorse

An **APU**: one GCD with **228 CUs** (MI300X has 304; same gfx942 family, same HBM3) with
coherent access to host memory. It ran every kernel family in the repo, so it is the reference
point everywhere else in this wiki.

| Parameter | Value | Where it bit |
|---|---|---|
| Compute units | 228 | Grids below 228 blocks leave CUs idle ([[Occupancy-Latency-and-the-Grid]]) |
| Peak bf16 (Matrix Core) | ~1307 TFLOP/s | The compute roof in every roofline |
| Peak fp32 (Vector ALU) | ~81 TFLOP/s | The dequant-ALU wall ([[LDS-and-Data-Layout]]) |
| HBM3 | 192 GB @ ~5.3 TB/s peak | **~45% effective** for two-phase GEMM ([[The-Roofline-Method]]) |
| L2 | 256 MB | L2-resident kernels are judged against its **measured** 3219 GB/s copy |
| Measured HBM copy | 2868 GB/s (grid-stride) | The honest copy roof, not the datasheet |
| LDS per CU | 64 KB, 32 banks | LDS fill measured **7090 GB/s** |
| Ridge point (bf16) | **~245 FLOP/byte** | Most serving kernels sit at AI 0.4–32 — far left |
| Watch out | APU clock throttles under sustained load → ±30% node-to-node decode noise; `rocm-smi --setperflevel` denied on the clusters, so clocks were never pinned | [[Benchmarking-Discipline]] |

### AMD MI250X (gfx90a, CDNA2) — the reference cross-check

220 CUs across **2 GCDs** (each an independent device with its own HBM), ~191 TFLOP/s bf16
*per GCD*, ~3.3 TB/s per GCD (package ~6.6), ridge ~120. Full-rate fp64 vector ALUs (unique in
this lineup — MI300A's fp64 is vector-scaled down). The repo's older gfx90a results are directly
comparable to gfx942 because the kernels are the same source: gfx942 runs the same MoE kernel
**~2.5× faster per GCD** (4.07 ms vs 10.33 ms at the same decode shape), roughly tracking the
compute and bandwidth deltas. All gfx90a benches ran device 0 only — one GCD.

### NVIDIA GB10 (sm_121, DGX Spark) — the desktop SoC control experiment

48 SMs, ~252 TFLOP/s bf16 **measured in-binary** (a register-resident wmma micro-kernel — the
tiled GEMM itself cannot probe the compute roof, see [[The-Roofline-Method]]), but only **~227 GB/s
LPDDR** (measured read-only copy): a **23× bandwidth gap** vs MI300A with a ridge of ~1108
FLOP/byte. CUDA 13.0.88, aarch64 host. It exists in this story as the control experiment that
revealed how much of "kernel performance" is really "memory system" — and as the chip whose
*latency* behaviour (not bandwidth) reordered the optimization ladder
([[Same-Algorithm-Two-Chips]]).

### NVIDIA A100 (sm_80) — the porting target

80 GB HBM2e @ 2039 GB/s, ~19.5 TFLOP/s fp32 CUDA-core for the kpool kernels (they use no tensor
units). Reached through the repo's **HIP→CUDA shim** — the kpool cache kernels ported and ran
6.0–15.7 µs per step with ~7 ns/request marginal cost ([[Kernel-Catalog]]). This is the proof that
the kernel layer is genuinely portable when the contracts ([[Numerics-and-Oracle-Contracts]])
travel with it.

### NVIDIA H100 NVL (sm_90) — the serving/comm hardware

4-GPU NVL boxes (NV12 pairs). HBM3 ~3.35 TB/s; the numbers that matter here are the
**interconnect** ones: measured unidirectional NVLink peer bandwidth **265 GB/s** (44% of the
600 GB/s bidirectional datasheet), same-node p2p gather ~240 GB/s, D2D copy roof **1.46 TB/s
payload** (2.73 TB/s touched), fused KV restore 88.5 GB/s
([[Kernel-Catalog]], [[Same-Algorithm-Two-Chips]]).

### GH200 + InfiniBand HDR — the cross-node datapoint

Same-node NVLink ~220–243 GB/s, but a 2-rank cross-node transfer caps at **~24 GB/s = one
HDR-200 port (~96% utilization)** — the fabric, not the GPU, is the roof
([[Same-Algorithm-Two-Chips]]).

### Ridge-point table

| Device | Peak bf16 | Bandwidth | Ridge (FLOP/byte) | Repo role |
|---|---:|---:|---:|---|
| MI300A/MI300X | ~1307 TF | 5.3 TB/s | ~245 | Primary AMD target |
| MI250X (per GCD) | ~191 TF | 3.3 TB/s | ~120 | Cross-arch reference |
| H100 SXM | ~990 TF | 3.35 TB/s | ~295 | Graph/comm target |
| H200 | ~990 TF | 4.8 TB/s | ~206 | — |
| B200 | ~2000 TF | 8.0 TB/s | ~250 | — |
| GB10 | ~252 TF | 0.227 TB/s | ~1108 | Cross-arch control |
| A100 | ~312 TF | 2.04 TB/s | ~153 | Porting target |

**How to read a ridge point:** at AI = 32 (a typical tiled-GEMM no-reuse model), *every* chip in
the table is memory-bound by 4–35×. Only a fully-reused compute (AI in the thousands) can
challenge a compute roof. That single observation drives
[[The-Roofline-Method]]'s classification-first discipline.

## The memory hierarchy, in latency terms

Approximate round-trip costs (cycles) that every tiling decision is really trading against:

| Level | AMD (CDNA3) | NVIDIA (H100) | Measured on this repo |
|---|---|---|---|
| Register | 0 | 0 | — |
| LDS / SMEM hit | ~20 | ~20–30 | LDS fill 7090 GB/s (MI300A) |
| L2 hit | ~100–150 | ~200–300 | L2 copy 3219 GB/s (MI300A) |
| HBM | ~290–350 | ~400–600 | grid-stride copy 2868 GB/s (MI300A) |

The whole game in one sentence: **registers and LDS are ~15× closer than HBM**, so a kernel that
reuses a byte on-chip even twice has already paid for the orchestration overhead. Everything in
[[The-Optimization-Ladder]] is a mechanism for arranging that reuse, and
[[Occupancy-Latency-and-the-Grid]] is about what happens when the orchestration itself becomes
the bottleneck.

## Capacity constants you will actually use

- **LDS/SMEM budget per block decides occupancy.** On MI300A, 16 KB LDS + 256 threads → 4
  blocks/CU; 24 KB → 2 blocks/CU. That difference measured ~1.5× end-to-end on the MoE prefill
  kernel (issue #76). Count LDS *first*, not last. (But see the counter-example: the 24 KB ring
  of the reuse pipeline was fine *on GB10*, where 48 SMs were the constraint —
  [[Same-Algorithm-Two-Chips]].)
- **VGPR pressure is the silent occupancy killer.** 107 VGPRs/thread caps a 256-thread block at
  2/CU (65536 registers per CU ÷ (256×107)); the register-ring pipeline variant hit 191 VGPRs and
  dropped to 1/CU — slower than the kernel it replaced. The VGPR budget is *architected*: 256 on
  CDNA3 ([[The-ISA-Level]]).
- **Grid size below the CU count is a ceiling.** 512 blocks on 228 CUs ≈ 2.2 blocks of work per
  CU; a kernel that *could* use more parallelism simply has none to give. Several kernels in the
  catalog were fixed not by making blocks faster but by *launching more of them*
  ([[Occupancy-Latency-and-the-Grid]]).
- **A wavefront is 64 lanes on AMD.** A 16×16×16 MFMA consumes the entire wavefront; per-lane you
  hold 4 fp32 accumulators laid out as **4 consecutive rows × 1 column** (not a 4×4 tile — verified
  with one-hot matrices, see [[LDS-and-Data-Layout]]).
- **Async-copy support is a platform gate, not an optimization.** `cp.async` misbehaved on
  gfx942 CDNA3 while working on gfx90a — the gate ships per-arch ([[Debugging-Case-Files]] case 5).
- **Launch overhead is a roof for small kernels.** ~3 µs dispatch floor on MI300A (2.8 µs in the
  kpool measurements), ~0.5 µs HIP-event resolution, GB10's rapid-relaunch `elapsed=0` glitch
  ([[Benchmarking-Discipline]]). A 20 µs bookkeeping kernel at 0.4% of HBM is *at* its honest
  roof ([[The-Roofline-Method]]).

## Choosing a device for a job (what the measurements say)

- **Memory-bound decode kernels** (attention, GEMV, MoE experts at M≤48): everything scales with
  bandwidth — MI300A ≫ GB10 by the raw 23× gap, but the *achieved* gap was only 1.2–1.45× at
  serving after both chips ran their own tuned configs ([[Same-Algorithm-Two-Chips]]).
- **Prefill / large-M compute**: MI300A's 1307 TFLOP/s vs GB10's 252 — and the MoE prefill reached
  only 2% of that roof, because inline dequant eats the Matrix Core ([[Kernel-Catalog]]).
- **Latency-critical decode steps**: launch overhead dominates; this is where graph capture and
  the megakernel program pay ([[Serving-CUDA-Graphs-and-Capture]],
  [[The-Compiler-and-Megakernel-Program]]).
- **Cross-node anything**: check the fabric roof *first* — one IB port is 24 GB/s, and no GPU
  kernel fixes that ([[Same-Algorithm-Two-Chips]]).
