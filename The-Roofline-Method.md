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

[![Roofline animation](animations/media/Roofline.png)](animations/media/Roofline.mp4)
*▶ Animation: the two roofs, the ridge point, the serving GEMM at 36% of the real roof — and the
2.2×-optimistic roof you get by assuming peak bandwidth. (click to play)*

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
| KDA delta rule (D×D state per token) | **0.41–0.43** | Memory-bound, and the state traffic *is* the problem |
| Fused MoE at decode (M=1) | <0.1 counted, padding-dominated | Occupancy-bound, actually |
| bf16 GEMM, 64×64 tiles | ~31 | Memory-bound on every device tested |
| DSA sparse prefill | ~1.8–2.0 | Memory-bound, and the *best* attention configs in the repo (21–28% of HBM) |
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
ideal ≈ 2378), capping the kernel at ~75 TFLOP/s ≈ 5.8% of the MFMA roof — a correct, unexciting,
*actionable* verdict ([[Kernel-Catalog]] → gemm_bf16).

Three byte-model subtleties the repo learned the hard way:

1. **Fix the counting convention and publish it.** The DSA family counts KV bytes *once per head
   per pass*; a different tool counted once total, making our 430 GB/s "look like" 860 GB/s
   against theirs. Neither is wrong; comparing them without stating the convention is.
2. **Model bytes ≠ DRAM bytes on cached machines.** On GB10, ncu showed the *SM-side* L2 request
   volume matched the no-reuse model byte-for-byte (34.7 GB / 23.2 GB), but the L2→DRAM miss
   traffic was only ~11.8 GB for *both* tile sizes — L2 absorbs the modeled re-reads, and the
   misses are the first-touch of the B panel. Consequence: "this kernel moves X GB/s of DRAM"
   needs counters, not arithmetic ([[Same-Algorithm-Two-Chips]]).
3. **L2-resident benches report L2 bandwidth.** The MoE aux kernels (2246 GB/s) and DSA-topk run
   inside the 256 MB L2; their "94% of roof" claims are against the *measured* 3219 GB/s L2 copy
   roof, not the 5300 GB/s HBM number ([[Kernel-Catalog]]).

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

## The launch-bound doctrine: 0.1% of HBM can be *at* the speed of light

The kernel reference's most important preamble: every kernel must be judged against the roof of
**whichever resource actually binds it** — and for small kernels, that resource is a *floor*, not
a bandwidth ceiling:

- `mxfp4_moe_quant` etc. at 17–44 µs run at 3.6–7.8% of the L2 roof — but the honest SOL for a
  5.6 µs bookkeeping kernel is the **~2.8 µs dispatch floor** (`sort_scales` at 5.6 µs is within
  2× of it).
- `dsa_kpool` bookkeeping: 6–22 µs per step, ~15 ns/request marginal — labeled launch/occupancy-
  bound *by construction*; reading its 4%-of-HBM figure as "25× headroom" would be wrong.
- `mhc_post` at <0.5 µs is **at the event-timer floor** — the correct verdict is "free," not
  "0.05% of roof, optimize it."

Reading a 0.1%-of-HBM number on a launch-bound 20 µs kernel as "1000× headroom" is the audit's
named failure mode. The decision tree: AI far below ridge **and** utilization far below the
bandwidth roof → check grid size, dispatch floor, and dependency chains *before* believing any
bandwidth story ([[Occupancy-Latency-and-the-Grid]]).

## The measured speed-of-light table

The honest gap-to-SOL for every family, as recorded in the kernel reference (best measured
configuration at the headline serving shape):

| Kernel | Device | Achieved | Binding roof | % of roof |
|---|---|---|---|---:|
| gemm_bf16 serving (M=64) | MI300A | 1919 GB/s | 5300 HBM | 36 |
| gemm_bf16 warmup (M=8192) | MI300A | 76.2 TF, 2400 GB/s | 1307 TF / 5300 | 5.8 compute / **45 HBM** |
| gemm_bf16 serving (M=64) | GB10 | 826 GB/s (model) | 227 LPDDR | **~100** |
| glm_fp8_block_gemv (M=1) | MI300A | 751 GB/s | 5300 | 14 (instruction-issue bound) |
| fused_moe_mxfp4 prefill | MI300A | 26.0 TF | 1307 TF | 2.0 |
| fused_moe_mxfp4 decode | MI300A | 890 GF | 1307 TF | 0.07 (padding-dominated) |
| mxfp4_moe_sort | MI300A | 2253 GB/s | 3219 L2 | **70** |
| mxfp4_moe_scatter_reduce | MI300A | 1461 GB/s | 3219 L2 | 45 (atomic contention) |
| mla_fwd prefill (H=128) | MI300A | 2318 GB/s | 5300 | **44** |
| mla_fwd decode (split=228) | MI300A | 533 GB/s, 66.8 µs | 5300 | ~10 (82× vs unsplit) |
| kda_delta_rule_fwd | MI300A | 477 GB/s | 5300 | 9.0 |
| dsa_sparse_fwd prefill (DSv3) | MI300A | 1464 GB/s | 5300 | **28** |
| dsa_sparse_fwd_split decode | MI300A | 430 GB/s | 5300 | 8.1 (20× vs unsplit) |
| dsa_kpool bookkeeping | MI300A | 12–21 µs | 2.8 µs dispatch floor | ~4–7× floor |
| mhc_pre_gemm_sqrsum (pre-fix) | MI300A | 278 µs, 5.8 GB/s | 5300 | 0.1 (one block on 228 CUs) |
| qkv_projection (Triton) | MI300A | 70.1 µs | default BLAS 517 µs | **7.4×** |
| mhc_projection (Triton) | MI300A | 3.94 µs | default BLAS 146 µs | **37×** |
| glm_projection (Triton) | MI300A | 5.9–9.7 µs | tuned BLAS 5.4–8.0 | **no win — honest negative** |
| p2p_gather (48 MiB) | H100 NVL | ~240 GB/s | 265 NVLink | **~90** |
| p2p_kv_donate (prepared) | H100 NVL | 1.37 TB/s payload | 1.46 TB/s D2D copy | **~94** |
| pipeline_boundary | H100 NVL | 265 GB/s | 600 GB/s bidir | 44 |
| cross-node KV | GH200+IB | ~24 GB/s | ~25 GB/s one port | **~96** |

Two rows deserve a second look: the **~100% LPDDR** row (GB10 serving GEMM — the kernel is
finished; there is nothing left) and the **"no win"** row (glm_projection — the honest negative
that saved future effort: BLAS was already near-optimal at those shapes).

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

## Worked examples: the audit flow, start to finish

**Example 1 — the one-block pathology.**
1. `mhc_pre_gemm_sqrsum` measured 278 µs/layer at decode, 5.8 GB/s = **0.1% of HBM** (issue #79).
2. AI says memory-bound — but 0.1% of the roof means the roofline is *not* the story. Grid check:
   the kernel launches **one block** (one token) on 228 CUs.
3. Verdict: **occupancy/latency-bound**, not memory-bound. Fix = parallelism, not bandwidth:
   split output columns across blocks and break the serial FMA chain → 10.5×
   ([[Occupancy-Latency-and-the-Grid]] tells that story).

**Example 2 — the decode attention that "was memory-bound."**
1. `mla_fwd` decode (H=1, S_kv=8192): 5.5 ms, 6.5 GB/s = **0.12% of HBM**. The naive verdict —
   "make the memory access pattern better" — would have failed.
2. Grid check: H=1 → **one block** walks 8192 keys serially. The binding resource is a
   *dependency chain*, not bandwidth.
3. Fix: split-K (split=228 partials + combine) → 66.8 µs = **82×**, now ~10% of HBM with room to
   grow. The roofline told us the ceiling; the grid told us the disease.

The roofline is step 1 of the diagnosis, not the diagnosis. When AI is far below the ridge *and*
utilization is far below the roof, look at the grid, the barriers, and the dependency chains.
