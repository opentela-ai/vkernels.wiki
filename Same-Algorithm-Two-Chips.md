# Same Algorithm, Two Chips (and a Fabric)

> Port the *same kernel* to a second architecture and the interesting thing is not which chip is
> faster — it's where the ladder reorders, which levers invert, and which "truths" turn out to be
> properties of one memory system.

The repo runs a deliberate cross-architecture program: identical algorithm, identical CPU oracle,
identical byte model, on AMD MI300A (HBM3, 5.3 TB/s), NVIDIA GB10 (LPDDR, 227 GB/s), MI250X, and
H100 — plus cross-node fabric measurements. This page is what transferred, what didn't, and why.

## The setup: a 23× bandwidth gap

The bf16 GEMM ([[Kernel-Catalog]] → gemm_bf16) is the ideal probe because it is **memory-bound at
every shape on both chips** (tile-limited AI ≈ B/sizeof ≈ 8–32 for the tiles used, far below both
ridge points: 245 on MI300A, 1108 on GB10). So the comparison isolates the memory systems:

| | MI300A | GB10 |
|---|---|---|
| Peak bf16 | ~1307 TF | ~252 TF (measured in-binary) |
| Bandwidth | 5.3 TB/s HBM3 | 0.227 TB/s LPDDR |
| Ridge | ~245 | ~1108 |
| QKV shape, M=64 | 376 µs | 547 µs (1.45× slower) |
| QKV shape, M=8192 | 9.7 ms | 53.6 ms (5.5× slower) |

At serving the gap is only ~1.2–1.45× (the kernel is tiny and latency-dominated); at warmup it
blows out to 5.5× — both chips pinned at their *effective* bandwidth ceilings, so the gap collapses
toward the raw bandwidth ratio.

## Finding: the ladder reorders

The three-rung sequence "B-reuse → double-buffer → per-arch tiles" was proposed by the MI300A
analysis. Measured on GB10, the order inverted:

| Rung | MI300A (gfx942) | GB10 (sm_121) |
|---|---|---|
| cp.async double-buffer | (rejected with reuse; occupancy collapse) | ✅ **1.3–1.8×** everywhere |
| Cross-tile B-reuse (M-grouped) | ❌ **~2× slower** (issue #77) | ✅ **26–52%** on small-K (warmup) |
| Serving tile | `(16,16)` — saturate 228 CUs | `(16,64)` — async copies need a full row |
| Warmup tile | flat `(64,64)` | M-grouped `(16,64,RM4)` |

Why the inversion? The ncu counters told the story (issue #77 / gb10 note):

- **GB10 was never DRAM-bound.** DRAM ran at 48–58% of its tiny roof; no unit exceeded 79%. The
  kernel was **latency/serialisation-bound** → overlap (cp.async) first, L1TEX register-blocking
  (the "reuse" rung) second.
- **The reuse rung paid for a different reason on GB10.** DRAM bytes were unchanged by reuse
  (~11.8 GB first-touch either way) — the win was one `b_frag` register load feeding `RM` MMAs
  instead of one. A *DRAM* lever on paper was an *L1TEX* lever in silicon.
- **MI300A was occupancy-rich and already at its effective HBM roof**, so the 24 KB ring's
  residency cost (4 → 2 blocks/CU) dominated everything.

> **Lesson: counters beat theory, and the same rung can be a different lever on different
> silicon.** "Cross-tile B reuse" is not one optimization; it's a family (DRAM-traffic on HBM
> parts, L1TEX/register on cache-starved parts). Measure which resource it addresses *on your
> chip* before adopting or rejecting it.

The practical resolution: `gemm_bf16_config_for` is **per-arch** — one selector, two tile tables,
both kernels compiled, routing decided by measurement. The rejected kernel stays available one
config-table edit away, because the trade can flip again on future silicon.

## Second axis: gfx90a vs gfx942 (CDNA2 vs CDNA3)

The same MoE kernel family runs on both:

- gfx942 ≈ **2.5× per-GCD throughput** on the identical kernel (dual-issue matrix cores).
- The **occupancy findings replicate exactly**: narrowing prefill BN 128→64 lifted 2→3 blocks/CU
  and won ~1.5× on gfx90a *and* ~1.3–1.8× on gfx942 (issue #76 cross-check, jobs 640188/640189:
  1.92× at M=2048 on MI250X). Mechanism-level lessons port across generations; absolute tuning
  does not.
- gfx942 lacks CDNA4 (gfx950) instructions — `raw_ptr_buffer_load_lds`, hardware fp4 convert,
  working async-copy. The [[Kernel-Catalog]] → MoE primitives are the software substitutes, and
  the async-copy gate (`use_async_copy_default`) returns **false** on gfx942 by measurement.

## Third axis: the fabric between chips

Cross-node numbers ([[Kernel-Catalog]] → comm) complete the picture — this is the scale where
"architecture" stops meaning "chip":

| Hop | Measured | Note |
|---|---:|---|
| Same-node HBM copy (GH200) | ~3300–3600 GB/s | ~98–107% of the 3350 GB/s roof — the ceiling to beat |
| Same-node NVLink peer pair | ~220–265 GB/s | launch-bound below ~1 MiB |
| Cross-node, 2 ranks, HDR InfiniBand | **~24 GB/s** | = **one** HDR-200 port, not the 4-port aggregate |
| Bulk-copy fallback (DRAM-only libfabric) | 1.4 GB/s | the thing you get without GDR |

Two findings worth welding into intuition:

1. **A 2-rank point-to-point relationship caps at one port** — isolated sends, pipelined sends,
   *and NCCL allreduce* all converged to ~24 GB/s. NCCL cannot stripe a single p2p relationship
   across 4 HCAs; you need ≥3 ranks (a ring). If your cross-node KV reuse runs at "1 port," that's
   not a bug — it's the topology.
2. **The cross-node tax is ~75×** vs same-node at large payloads (24 vs 3591 GB/s). Any design
   that moves KV across the fabric per-layer per-token is paying a 75× premium over the same
   bytes on NVLink — which is exactly why the prepared-fused-KV design moves *pointers* when it
   can and *bytes* only when it must.
3. **GH200 wrinkle**: the GPU hangs off C2C, so the libfabric plugin sees DRAM only — VRAM-direct
   fabric export (`CU_MEM_HANDLE_TYPE_FABRIC`) segfaults the driver on that CUDA-13 combo, and
   cross-node VRAM must bounce through pinned host. Capability bits say "supported"; the platform
   says otherwise. *(Related: [[Debugging-Case-Files]] — the environment is part of the
   architecture.)*

## Porting checklist (what actually transferred cleanly)

1. **The CPU oracle transfers perfectly** — same fp32 reference validates both backends
   ([[Numerics-and-Oracle-Contracts]]). This is why the two-implementation model exists.
2. **The byte model transfers** — identical no-reuse formulas made the cross-arch tables directly
   comparable row-by-row.
3. **Mechanism-level lessons transfer within a vendor family** (occupancy wins on gfx90a↔gfx942).
4. **Run-level verdicts do not transfer across vendors or memory systems.** Carry kernels, carry
   oracles, carry measurement harnesses — but re-run the ladder.
5. **Per-arch config tables are cheap**; a single shared "optimal tile" is a bug waiting for the
   second chip (issue #85).
