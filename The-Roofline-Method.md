# The Roofline Method

> A kernel is only fast *relative to a roof*. Optimization that does not name which roof is
> binding is guesswork.

This is the repo's core discipline, and it is embarrassingly simple to state:

1. Compute the kernel's **arithmetic intensity** (AI): FLOPs performed per byte moved.
2. Compare against the device's **ridge point** (peak FLOP/s ÷ peak bytes/s).
   Below the ridge → **memory-bound**; above → **compute-bound**.
3. Attack *only* the binding resource. Measure after every change.

Everything else on this page exists because steps 1–3 are easy to do *wrong*, and the repo's
most instructive moments are the wrong versions.

## The formulas

```
AI                    = compute_work_FLOPs / data_moved_bytes
attainable            = min(peak_compute, peak_bandwidth × AI)
ridge_point           = peak_compute / peak_bandwidth      (FLOP/byte)
achieved_GBps         = bytes_moved / time
achieved_TFLOPs       = FLOPs / time
```

One FMA = 2 FLOPs. For a GEMM `C = A·B` with all dimensions equal:

- FLOPs = `2·M³`, minimum bytes ≈ `6·M²` (read A, B; write C) → ideal AI ≈ `M/3`.
- **Tile-limited** AI: with tiles of size `B`, AI ≈ `B / sizeof(element)`.
  fp16 `16×16` tiles → AI ≈ 8; `64×64` → ≈ 32; `128×128` → ≈ 64.

That last line explains most of GEMM history: small tiles are *always* memory-bound regardless of
how clever the inner loop is.

## AI by kernel family

| Kernel | Typical AI | Verdict |
|---|---|---|
| Elementwise (GELU, clamp, scale) | ~0.1–1 | Always memory-bound |
| Reductions (RMSNorm, sums) | ~0.25–1 | Always memory-bound |
| Decode attention (gather-heavy) | ~0.3–2 | Memory-bound on the index/KV gather |
| Fused MoE at decode (M=1) | <0.1 counted, padding-dominated | Occupancy-bound, actually |
| bf16 GEMM, 64×64 tiles | ~31 | Memory-bound on every device tested |
| FlashAttention (scores stay on-chip) | high and growing with S | Can reach compute-bound |

The recurring lesson: **LLM serving at decode is a memory-latency problem wearing a compute
costume.** The FLOPs are trivial (M=1); the bytes (weights!) are enormous. This is why the entire
[[Kernel-Catalog]] is dominated by bandwidth and occupancy findings rather than FLOP/s findings.

## Getting the *byte model* right

The roofline is only as honest as your byte count. Two models matter:

- **Algorithmic bytes** — the minimum the answer requires (A once, B once, C once).
- **Actual bytes** — what *this schedule* moves. A two-phase tiled GEMM with no cross-tile reuse
  re-reads B `⌈M/BM⌉` times and A `⌈N/BN⌉` times:

```
actual = 2·M·K·⌈N/BN⌉ + 2·K·N·⌈M/BM⌉ + 2·M·N
```

The gap between the two models *is* the optimization opportunity — but you must compute both to
see it. On the K3 QKV shape (`M=8192, N=6288, K=7168`), the actual model gave AI ≈ 31 (not the
ideal ≈ 2378), capping the kernel at ~75 TFLOP/s ≈ 5.7% of the MFMA roof — a correct, unexciting,
*actionable* verdict ([[Kernel-Catalog]] → gemm_bf16).

### Finding: the roofline model can outlive the code that justified it

The KDA benchmark table tagged every config "memory-bound, 0.43 AI" — long after the kernel
stopped round-tripping its D×D state to HBM every token (the LDS cache, issue #70). The bench
still counted the legacy bytes. **Benchmarks drift out of sync with kernels; re-derive the model
when the data path changes**, or the "bound" column becomes folklore ([[Kernel-Catalog]] → KDA).

## Finding: the effective roof is not the peak roof

The single most consequential measurement in the repo: the dense bf16 GEMM at full grid saturation
reached **~2400 GB/s = 45% of MI300A's 5300 GB/s HBM** — never more, on any shape, any tile
(issue #29).

Why: the two-phase tile runs `load → __syncthreads → MFMA → __syncthreads`. During the MFMA phase
the memory bus idles; during the load phase the matrix cores idle. No amount of tiling fixes this
— it needs **overlap** (cp.async / double-buffering) or **more concurrent blocks** to hide it.

Consequences:

1. Any projection of the form "kernel should hit `AI × peak_BW`" was 2.2× optimistic.
2. "How fast is this kernel?" and "how fast is this *schedule*?" are different questions. The 45%
   is a property of the synchronous two-phase schedule, not of HBM.
3. Compare against **measured** device roofs, not datasheet numbers — see
   [[Benchmarking-Discipline]] for the in-binary probes (a copy kernel for bandwidth, a
   register-resident MMA loop for compute).

### A cautionary tale: the bogus compute roof

The first GB10 GEMM note used the GEMM itself to probe the "compute roof." The GEMM is
memory-bound (AI ≈ 32 ≪ 1108), so it "measured" 8 TFLOP/s — the *memory* roof, wearing a compute
costume. The fix is a kernel that cannot be memory-bound: 100 000 register-resident MMA
accumulations with HBM traffic O(1). That yielded the real 252 TFLOP/s. **A roof probe must be
incapable of hitting the other roof.**

## Sanity checks before interpreting any number

```
achieved_TFLOPs ≤ peak_TFLOPs          else your FLOP count or timing is broken
achieved_TBps   ≤ peak_TBps            else your byte count or timing is broken
AI × achieved_TBps ≤ peak_TFLOPs       else something above is broken
```

Also:

- **Ratios within one run are trustworthy; absolutes across nodes are not** (MI300A APU clocks
  throttle; ratios measured in the same job were reproducible while absolute µs swung ±30%).
- **Event timers have floors** (~0.5 µs on MI300A; a GB10 `cudaEventElapsedTime` glitch returned
  0 ms for batches ≥160 launches). Sub-floor rows should print `<res`, not `0 µs → ∞ TFLOP/s`
  ([[Benchmarking-Discipline]]).
- **Beware the model that flatters you.** The KDA chunked-vs-coop comparison (issue #83) was only
  conclusive because both kernels were measured with identical inputs, events, and byte model.

## Worked example: the audit flow, start to finish

1. `mhc_pre_gemm_sqrsum` measured 278 µs/layer at decode, 5.8 GB/s = **0.1% of HBM** (issue #79).
2. AI says memory-bound — but 0.1% of the roof means the roofline is *not* the story. Grid check:
   the kernel launches **one block** (one token) on 228 CUs.
3. Verdict: **occupancy/latency-bound**, not memory-bound. Fix = parallelism, not bandwidth:
   split output columns across blocks and break the serial FMA chain → 10.5×
   ([[Occupancy-Latency-and-the-Grid]] tells that story).

The roofline is step 1 of the diagnosis, not the diagnosis. When AI is far below the ridge *and*
utilization is far below the roof, look at the grid, the barriers, and the dependency chains.
