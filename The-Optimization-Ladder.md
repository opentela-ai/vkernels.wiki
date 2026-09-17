# The Optimization Ladder

> Evolve the kernel **one mechanism at a time**, keeping every earlier version passing as a
> correctness reference. Name the resource each rung addresses. Reject rungs on measurement, not
> aesthetics.

This page is the repo's rung-by-rung ladder, each rung annotated with what it actually did when
someone pulled it. The negative results are load-bearing: they are what make the ladder a
decision procedure instead of a folklore list.

Steps 1–4 raise arithmetic intensity or cut copy cost; steps 5–8 reduce waiting between load,
compute, and store. The same ladder builds FlashAttention (two MMAs with online softmax between
them) — and, as [[Same-Algorithm-Two-Chips]] shows, *reorders itself* on a different chip.

## Rung 1 — Get the algorithm's bytes down: fusion

Fuse the producer of an intermediate with its consumer so the value never touches HBM.

- **Gate + up GEMMs + SwiGLU in one kernel** (fused MoE): both fp32 accumulators live across the
  K-loop and the SwiGLU product rounds to bf16 *once* in the epilogue. Splitting into separate
  kernels introduced a spurious intermediate bf16 rounding — the fusion was required for
  **correctness**, not just speed.
- **Inline dequant** (fp4→bf16 inside the K-loop): the alternative — materializing ~138 GB of
  expert weights — is impossible. The fused kernel wins by never touching that buffer at all.
- **FlashAttention is this rung**: never materialize the `QK^T` score matrix; carry an online
  softmax. Same trick, applied to attention.

## Rung 2 — Reuse: tiling

A loaded byte should serve many MACs. Tile-size AI ≈ `B/sizeof(element)`; going 16×16 → 64×64
quadruples AI. But see [[Occupancy-Latency-and-the-Grid]]: tiling *also* shrinks the grid and
grows LDS/VGPR pressure, and in several measured cases the reuse win was smaller than the
occupancy loss. Measure both directions.

## Rung 3 — Smaller dtypes

fp32 → bf16 → fp8/fp4 with block scales. The MoE weights are MXFP4 E2M1 + ue8m0 scales; the GLM
decode path uses E4M3FN with per-128×128-block fp32 scales. Reality check from the catalog: the
block-scaled gain is always less than the size ratio (scale traffic, decode ALU cost), and on
gfx942 there is **no hardware fp4→bf16 convert** (checked against ROCm 6.3/6.4 builtin tables) —
so the dequant is ~4 hand-written ALU ops per element and becomes the critical resource itself
([[LDS-and-Data-Layout]]).

## Rung 4 — Vectorize the copies (the first big jump)

Replace scalar loads with 128-bit ones: `uint4` loads emit `global_load_dwordx4`; LDS fills at
64 threads × uint4 measured **7090 GB/s** (above the HBM roof — LDS-bound, as it should be).
In the KDA chunked kernel, `float4`-everything was worth another ~1.15–1.3× on top of the LDS
staging win. This rung is cheap, safe, and almost always pays.

## Rung 5 — Overlap: software pipelining / double-buffering

The textbook cure for the 45%-effective-HBM problem ([[The-Roofline-Method]]): while computing
tile *k*, load tile *k+1* into the other LDS buffer.

**Measured verdicts, honestly mixed:**

- ✅ **GB10 GEMM, cp.async double-buffer: 1.3–1.8× on every shape** — the kernel was
  latency/serialization-bound (ncu: no unit saturated, DRAM at 48–58% of an *already tiny* roof),
  so overlap was exactly the right medicine.
- ❌ **MoE decode on gfx90a: reverted.** Doubling LDS (6→12 KB) halved blocks/CU and *slowed
  decode ~50%*. The extra resident warps provided more latency hiding than the overlap did.
- ❌ **MI300A GEMM reuse+ring (issue #77): ~2× slower.** The 24 KB ring cut residency 4→2
  blocks/CU; the pipelining gain could not cover the occupancy collapse.

> **The rule the three results share:** pipelining is a *trade* — LDS depth for occupancy depth.
> It pays when the kernel is latency-bound **and** occupancy-rich. On a memory-bound kernel at
> the effective roof, or when the LDS budget forces an occupancy drop, it loses. (See
> [[Occupancy-Latency-and-the-Grid]].)

## Rung 6 — Cross-tile reuse / persistent kernels

Keep a tile resident across multiple output tiles (persistent blocks, M-grouped schedules).

- ✅ **GB10 warmup GEMM** (`16×64/RM4` M-grouped): 26–52% on small-K shapes, 2–6% on large-K —
  but the mechanism turned out to be **L1TEX/register blocking**, not DRAM traffic (ncu showed the
  DRAM bytes unchanged). A rung can pay for a different reason than the one it was named for.
- ❌ **MI300A, the identical schedule ported back (issue #77): ~2× slower at every shape.**
  Two reasons, worth internalizing: (a) the traffic saving was smaller than it looked — the
  best-case footprint only halved B reads while A reads were untouched, ~25% not the imagined 50×;
  (b) occupancy collapse (as above). Decision: keep both kernels compiled, route per-arch
  ([[Same-Algorithm-Two-Chips]]).

## Rung 7 — Wavefront/warp specialization

Dedicate some warps to producing (loads/dequant) and others to consuming (MMA).

**The cleanest dead end in the repo** (issue #76, MoE prefill): implemented, correct, **slower**
(1815 vs 1140 µs). Why: counting the gfx942 ISA, the dequant costs **~30× the MFMA issue demand**
(249–511 VALU warp-instructions vs 8–16 MFMAs per K-block). Splitting them onto separate
wavefronts parks the MFMA warps while the producer warps issue all the ALU *on the same four
SIMDs*. Specialization only helps when the two workloads bind *different* resources. It stays in
the tree, behind `VK_MOE_PF_VARIANT=3`, as evidence.

## Rung 8 — Inter-chunk / inter-block parallelism

When one block's work is inherently serial, get parallelism by *splitting the problem*, not the
block:

- **KDA chunked WY form** (issues #70, #83): the per-token recurrence is serial and
  barrier-bound, so chunk the sequence (WY representation, three parallel pieces + a serial
  state pass). 1.95–3.91× at prefill shapes (S ≥ 512) — but **2.5–5× slower at decode shapes**
  (S=64): four fixed launches cannot amortize over one chunk. Both kernels ship; the launcher
  picks by regime ([[Kernel-Catalog]] → KDA).
- **Split-K / split-key decode** (DSA, issue #82-adjacent): decode grid was 64 blocks on 228 CUs,
  each walking keys serially; splitting the key range across partial blocks + a log2-domain
  combine gave **4.5–20×**. The optimum is ~8–32 keys per split — the serial chain binds, not CU
  filling.
- **mhc_pre blocked chain** (issue #79): split one length-16384 fp32 accumulation across 64
  in-order slices → 278 → 26.6 µs (10.5×), latency ∝ chain/NSLICE exactly as predicted.

## The meta-ladder: how to choose a rung

1. Classify ([[The-Roofline-Method]]): AI, grid-vs-CU count, effective vs peak roof.
2. Pick the rung that addresses the binding resource — and *predict the size of the win first*.
3. Measure against the same oracle, same events, same byte model.
4. If the rung loses, **write down why**. The rejected variants (#77 reuse, #76 ws, the KDA
   3-barrier race, parallel dots) are as valuable as the shipped ones — they stop the next person
   from re-pulling the same lever.

> Final criterion: every change is justified against the binding roof — fewer bytes for a
> memory-bound kernel, less idle time for a compute-bound one, more concurrency for a
> latency-bound one. You measured rather than assumed, and you did not touch a resource that was
> not the bottleneck.
