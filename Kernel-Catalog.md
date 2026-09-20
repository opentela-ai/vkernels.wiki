# Kernel Catalog

> A guided tour of the kernels: what each one is, its headline measured numbers, its gap to
> speed-of-light, and the lesson it contributed to this wiki. Full per-kernel docs with repro
> scripts live in the repo (`docs/kernels/`, `docs/performance/`, `docs/kernels-reference.md`,
> `meta/benchmarks/`).

Legend: ⬅⬆ = win vs baseline; ❌ = measured, rejected (kept as evidence). All numbers are
measured medians from the repo's perf records; "roof" always means the *binding* roof
([[The-Roofline-Method]] — a launch-bound kernel's honest SOL is the dispatch floor, not HBM).

---

## Attention family

### `mla_fwd` — Multi-head Latent Attention decode (Kimi-K3 / DeepSeek-V3)

- **What:** GQA-lite attention where K/V share one latent; S_kv up to 8192.
- **The measured table** (MI300A, all memory-bound, AI ≤ 2.0):

| H | S_q | S_kv | time | GB/s | % of HBM roof |
|--:|--:|--:|--:|--:|--:|
| 128 | 512 | 512 (prefill) | 15.9 ms | 2318 | **44%** |
| 16 | 512 | 512 | 3.39 ms | 1358 | 26% |
| 1 | 8192 | 8192 | 58.7 ms | 1244 | 23% |
| 1 | 1 | 8192 (decode, unsplit) | 5510 µs | 6.5 | **0.12%** |
| 1 | 1 | 8192 (decode, split=228) | **66.8 µs** | 533 | ~10% — **82× vs unsplit** |

- **Mechanics:** the split-K decode path (partial key ranges, fp32 partials, fixed-order
  combine) — the serial-chain cure of [[Occupancy-Latency-and-the-Grid]] §2. On tilelang,
  `BLOCK_H=2` was 10× `BLOCK_H=16` — the same finding in tilelang's terms.
- **Lesson:** decode attention = gather problem → split the key range, not the arithmetic.

### `dsa_sparse_fwd` + `dsa_topk_logits` — Sparse attention + lightning indexer (GLM-5.3-Flash)

- **What:** two-stage decode: a paged gated-logit indexer picks `topk` keys; the sparse forward
  gathers only those keys (fp8 cache + per-128×128 block scales).
- **Decode, split vs unsplit** (`split_for` recommendation, MI300A):

| Shape | unsplit | split | speedup | split GB/s |
|---|---:|---:|---:|---:|
| GLM topk=128 | 203 µs | **45 µs** | 4.5× | 94 |
| GLM topk=256 | 397 µs | **59 µs** | 6.7× | 144 |
| GLM topk=2048 (full) | 3125 µs | **156 µs** | **20.0×** | 430 (8.1% HBM) |
| DSv3 topk=256 | 742 µs | **94 µs** | 7.9× | 56 |

- **Prefill is the family's best case**: 21–28% of HBM (1116–1464 GB/s; DSv3 topk=256/W=640 is
  the best attention configuration in the repo). Cross-check: the split kernel moves ~2.7× more
  bytes/s than FlyDSL at the same decode pattern — and FlyDSL is numerically wrong at D=256
  anyway ([[Debugging-Case-Files]] case 12).
- **The indexer** (`dsa_topk_logits`, mfma/auto variant): 264 µs at msl=512 = **10.3× vs the
  fp32-Q scalar baseline** (2717 µs); occupancy-bound at one wavefront; `split_kv=64` gives
  another 4.7× at msl=4096 (190 µs), scaling near-linearly to 64 CUs; batch scaling free to
  ~228.
- **Indexer campaign closed (issue #126, PR #125/#107 lineage):** the prefetch-ring attempt
  (PR #107, double-buffered fp8 K-tile staging) was correct but **+7% slower** — an honest
  negative preserved in-tree. The winning move was the opposite of adding machinery: a **native
  fp8-MFMA variant (16×16×32) with the LDS staging path deleted entirely** delivered **9× at
  msl=512 and 32× at msl=4096 (split=64)** over the pre-campaign target. The staging buffer was
  the latency, not the cure for it ([[The-Optimization-Ladder]] rung 7 postscript).
- **Lesson:** the roofline said "nothing is saturated"; the grid + serial-chain diagnosis said
  everything.

### `kda_fwd` — Gated delta-rule attention (Kimi-K3 / GLM-5.3-Flash)

- **What:** linear attention with a per-token delta-rule state update (D=128, per-key forget
  gates). Decode = cooperative per-token kernel; prefill = chunked **WY form**.
- **Headline:** the chunked WY rewrite is **1.95–3.91× at prefill** (S≥512) — and **2.5–5×
  slower at decode** (four fixed launches vs one token). Both ship; the launcher picks by
  regime ([[Serving-CUDA-Graphs-and-Capture]] §regimes).
- **Numbers:** baseline kernel 143 µs / 477 GB/s (9.0% HBM, AI≈0.43) at H=16 S=64 D=64; the
  D×D state hit HBM 3× per token — the LDS cache's target. Chunked prefill reached ~1.3 TB/s
  effective with LDS staging + float4 ([[The-Optimization-Ladder]] rungs 1+4).
- **Supporting kernels:** `kda_layer_norm_gated` 174 µs / 72 GB/s (1.4% — 32 blocks on 228 CUs,
  occupancy-capped by shape); `kda_gate_chunk_cumsum` 13 µs / 5 GB/s (launch-bound).
- **Wars fought:** the ~20× LDS bank conflict (stride `D+4`, [[LDS-and-Data-Layout]]); the LDS
  state cache (rung-1 win); the 4→3-barrier race ([[Debugging-Case-Files]] case 6); parallel-dot
  regression (latency-bound signature); a bench byte-model that outlived the kernel
  ([[The-Roofline-Method]]); the small-shape oracle failures that turned out to be a test bug
  ([[Debugging-Case-Files]] case 5).
- **Lesson:** a serial recurrence has a latency roof; chunking buys parallelism at a fixed launch
  cost — the crossover is real and measured.
- **Context parallelism** (commit `d9e4be2`): the chunked WY path gained a **context-parallel
  variant** in the C++ backend (sequence split across ranks for long-context prefill), with relex
  torch-op bindings and a gtest; contract and evidence in the repo's `docs/comm-context-parallel.md`.

### `mhc_pre` / `mhc_post` — Hyper-connection mixing (GLM-5.3-Flash / DeepSeek-V3)

- **What:** pre = `x·fn^T` + squared-sum; post = per-token combine. No tilelang baseline exists
  on gfx942 (JIT abort at >64 KB dynamic shared) — these HIP kernels run where the baseline
  can't even compile ([[Debugging-Case-Files]] case 12).
- **Headline:** pre sat at **278 µs on ONE CU** (5.8 GB/s, 0.1% of HBM) → blocked-order chain
  split gave **10.5×** (26.6 µs at NSLICE=64) with latency ∝ 16384/NSLICE exactly as predicted.
  The correctness gate (not the kernel) became the binding constraint
  ([[Numerics-and-Oracle-Contracts]] §gates).
- **mhc_post** is <0.5 µs — at the event-timer floor. Correct verdict: *free*; no work warranted.
- **Lesson:** [[Occupancy-Latency-and-the-Grid]] §1 and §2 in one kernel: one-block grid
  pathology *and* a serial accumulation chain.

### `dsa_kpool_*` — Pooled KV cache bookkeeping (GLM, ports to A100)

- **What:** assemble/decode-update kernels for the pooled sparse-attention cache; sub-µs to
  ~20 µs each; an fp8+scale overload (+10–20% latency) halves the persistent cache footprint and
  makes updates graph-capturable (`round_scale` is pure).
- **Numbers:** 12.2–21.5 µs/step on MI300A at ps=8/t=128, 256 pools; ~**15 ns/request marginal**
  (~7 ns on A100, where the port runs 6.0–15.7 µs). 4% of HBM worst-case on MI300A, 14.5% on
  A100 — **launch/occupancy-bound by construction**; the honest roof is the ~2.8 µs dispatch
  floor, and these kernels sit ~4–7× above it *at 256-pool scale*.
- **Lesson:** small bookkeeping kernels are a launch-overhead budget; the megakernel program
  ([[The-Compiler-and-Megakernel-Program]]) exists to delete that budget.

## MoE family (Kimi-K3 MXFP4, GLM block-FP8)

### `fused_moe_mxfp4` — Fused grouped GEMMs + SwiGLU (Kimi-K3)

- **What:** gate+up GEMM with inline E2M1→bf16 dequant + SwiGLU epilogue + down GEMM with
  atomicAdd combine. Decodes weights ~138 GB worth of expert storage **on the fly** — the only
  way it fits.
- **Decode (E=256, h=4096, i=512, k=6), MI250X vs MI300A vs torch loop:**

| M | MI250X | MI300A | xkernels torch (MI250X/MI300A) | MI300A speedup |
|--:|---:|---:|---:|---:|
| 1 | 0.65 ms | 0.45 ms | 6.0 / 4.4 ms | 9.8× |
| 8 | 3.4 ms | 0.89 ms | ~30 / ~15 ms | ~17× |
| 48 | 10.3 ms | 4.07 ms | 162 / 127 ms | **31.2×** |

- **Prefill (E=8, k=2), MI300A:** M=512 → 0.804 ms (16.0 TF, 1.2% of compute); M=2048 →
  1.981 ms (26.0 TF, **2.0% of compute**). The N-tile 64→16 ladder gave **1.67× (M=2048) /
  2.61× (M=128)** by grid growth ([[Occupancy-Latency-and-the-Grid]] §1); prefill crossover
  M≥512 (M≥256 on gfx90a); wavefront specialization ❌ 1815 vs 1140 µs; double-buffer ❌
  (reverted, decode −50%); `sB` pad ❌ (+28% at M=4, reverted, [[LDS-and-Data-Layout]]).
- **Decode's real ceiling is padding, not compute**: EM 3456 vs 288 real rows = **93.8% padding**
  at the K3 routing shape; the fused kernel's win over torch is never touching the 138 GB
  materialized bf16 buffer. Baseline caveat: xkernels' Triton backend SIGSEGVs under ROCm 6.2.4
  on both gfx90a and gfx942, so "baseline" means the torch loop.
- **Micro-primitives** (`bench_moe.hip`, single wavefront — dependent-chain floors, not device
  roofs): K16 MFMA chain 0.539 TFLOP/s (gfx942) / 0.431 (gfx90a); fp4 dequant 652 / 279 GElem/s;
  LDS fill 7090 / 4898 GB/s. The dequant:MFA issue ratio (~30×) is the
  wavefront-specialization killer ([[The-ISA-Level]]).
- **Numerics:** fusion is a *correctness* requirement (one rounding of the SwiGLU input);
  atomicAdd combine is admitted-nondeterministic (~1e-5, [[Numerics-and-Oracle-Contracts]]).
- **MoE aux ops** (the bookkeeping around the fused kernel, MI300A, K3 M=112/EM=2048):
  `sort` 24.4 µs at 2253 GB/s = **70% of the measured L2 roof** (the closest-to-roof kernel in
  the repo); `scatter_reduce` 42.4 µs, 1461 GB/s = 45% (atomicAdd contention, 16 rows/token);
  `quant`/`_q`/`sort_scales` 17.8/43.7/5.6 µs — quant is E2M1-round-trip compute-bound, sort_scales
  is at ~2× the launch floor. The host dequant A/B: **2.82× LUT vs reference, bit-exact across
  7.34 M bf16 values**.

### `glm_fp8_block_gemv` — GLM block-FP8 expert GEMV (issue-63 #64)

- **What:** E4M3FN weights `[N,K]` + fp32 scales per 128×128 block, x in bf16 (M≤2), fp32
  accumulation, one RNE at the end. Split-K partials (sk∈{1,2,4,8} picked for ≥2 blocks/CU), 8
  warps × 4 rows, block K-slice staged in LDS, one uint32 = 4 fp8 codes per lane, branchless
  decode (`(e<<23|m<<20)` × 2^120 — covers normals and subnormals in one op), warp-shuffle
  reduction, fixed-order reduce.
- **Measured** (vs a structure-matched materialized-BF16 GEMV + one-time dequant):

| shape | M | fused | mat-GEMV steady | win |
|---|--:|---:|---:|---:|
| gate/up [4096,4096] | 1 | 22.4 µs (751 GB/s) | 42.0 µs | **1.88×** |
| gate/up [4096,4096] | 2 | 29.5 µs | 62.2 µs | **2.11×** |
| down [4096,2048] | 1 | 16.4 µs | 17.4 µs | 1.06× |
| per decode token (top-8) | — | ~324 µs | ~529 µs + dequant buffer | **1.6×** |

- **The three structural rounds** ([[The-Optimization-Ladder]]): split-K partials 1.5× (from
  14%-occupancy row-parallel at 175 GB/s) → branchless decode + single weight pass for M=2:
  2.7× (the branchy decode serialized SIMT lanes) → SEGS unroll template: ~1.2×. Then a hard
  plateau at 500–800 GB/s on *every* variant: the op is **instruction-issue-bound**; further
  gains need hardware fp8 converts, MFMA, or a fused top-k gather — not tuning.
- **Correctness:** 8/8 configs vs CPU oracle (max_rel ≤ 7.5e-3 = one bf16 ulp), including SEGS
  instantiations and the odd-segment path (K=1152); NaN-encoding asymmetry documented at the
  contract level ([[Numerics-and-Oracle-Contracts]]).
- **Lesson:** fused dequant beats materialization, but the win hides in the *scratch and tile-map
  contracts*, not the inner loop — and instruction-issue plateaus are a *finish line*, not a
  challenge.

### MoE primitives (gfx942 gap-fill, issues #11–#17)

FlyDSL-class ops where CDNA4 hardware doesn't exist: direct-to-LDS fill (software fallback),
sw fp4→bf16 (no hw convert in ROCm 6.3/6.4), async-copy gate (measured false on gfx942),
K32→two-K16 MFMA split (94% of K16 throughput — the split is nearly free),
SiTU activation (K3's SwiGLU variant). Taught the bit tricks and platform-gating hygiene of
[[LDS-and-Data-Layout]]. *(Plus the launch-crash scratch bug fixed in #41 —
[[Serving-CUDA-Graphs-and-Capture]] rule 1.)*

## GEMM family

### `gemm_bf16` — Dense bf16 GEMM (issues #29, #77, #85)

- **What:** portable tiled GEMM (HIP + CUDA twin — line-for-line the same two-phase loop, K16
  MFMA vs 16×16×16 `mma_sync`), static LDS, synchronous and cp.async double-buffer variants,
  M-grouped cross-tile B-reuse variant, per-arch config tables, bounds-checked epilogues
  everywhere, shared CPU oracle (`gemm_bf16_cpu`, mathematically identical to torch CPU bf16
  matmul).
- **The K3 QKV projection (6288×7168) ladder, MI300A serving M=64:** (16,16) tile at 376 µs /
  1919 GB/s = **36% of HBM**; warmup M=8192 at 76.2 TFLOP/s / 2400 GB/s = **45% of effective
  HBM** — the repo's headline finding ([[The-Roofline-Method]]).
- **The GB10 ladder, same shape M=64:** pre-fix `(16,16)` synchronous **2248 µs** → arch config
  `(32,64)` 986 µs → cp.async `(16,64)` **547 µs** (4.1× total) → warmup M=8192: 95458 → 82288 →
  55400 → **53588 µs** with the reuse kernel (1.78×). Full autotuner matrices (7 tiles × 11
  shapes × 5 M values) on both kernels; ncu evidence for every rung
  ([[Same-Algorithm-Two-Chips]]).
- **Correctness:** all 11 K3 shapes at M∈{8,64}, M=8192 warmup paths, the unaligned cp.async
  fallback case (bit-exact), a 7-tile explicit sweep (bit-exact), the reuse sweep + fallback
  chain — `max_rel ≤ 0.78%` everywhere, against the *same* oracle on both chips.
- **Lesson:** the [[Same-Algorithm-Two-Chips]] centerpiece; per-arch config tables and
  measured (not datasheet) roofs are what made the cross-arch comparison fair.

### torch_ops projections (Triton, MI300A — Torch 2.9 + Triton 3.4/3.5)

| Operator | Shape (M=1) | Default BLAS | TunableOp | Fused Triton | Result |
|---|---|---:|---:|---:|---|
| `qkv_projection` | 3×[8192,4096] | 517.5 µs | 76.0 µs | **70.1 µs** | **7.4×** |
| `mhc_projection` | [24,16384] | 146.2 µs | 6.6 µs | **3.94 µs** | **37×** |
| `glm_projection` | N=64..1536 | 5.8–11.7 µs | 5.4–8.0 µs | 5.9–9.7 µs | **no win — honest negative** |

At M=2 the tuned BLAS wins qkv; mhc Triton stays flat (3.95 µs). The glm_projection negative is
as valuable as the wins: BLAS is already near-optimal at those shapes; the operator stays in-tree
for correctness and graph safety, and the *in-situ* 2.3–2.5 ms/token attribution didn't reproduce
as an isolated-GEMM problem (a fresh `[128,4096]` GEMV is ~6 µs) — the cost lives in the dispatch
path, and TunableOp is the cheap in-situ lever ([[Benchmarking-Discipline]]).

### torch_ops attention & fusion family (Triton — shipped, perf not yet journaled)

The Python-side operator layer grew its own hot-path family (all correctness-tested against
eager/oracle references, all behind the self-validating `OpNotEligible` contract — see
[[Numerics-and-Oracle-Contracts]]):

- **`triton_attn`** — paged single-token decode attention (fp32 accumulation, online softmax):
  plain decode with the **new-token KV store fused into the attention pass**, a **GQA-grouped
  variant** (per-KV-head programs walking the query-head group with tensor-core dots), and a
  **split-KV flash-decoding** path (per-split partials + cross-split reduce) for long-context
  small-batch decode. The fallback attention backend when FlashInfer is unavailable.
- **`qk_norm_rope`** — fused per-head QK-RMSNorm + rotary in one kernel; the rounding sequence
  matches the two-kernel chain exactly (rung-1 fusion with a numerics-preserving epilogue),
  saving a launch and a full q/k read+write per layer.
- **`glm_router.fused_router`** — GLM sigmoid top-k routing (bias, group mask, triple topk,
  renorm, scaling) in one launch, with a lowest-index tie-break making selection deterministic
  where `torch.topk`'s ordering is unspecified.
- **`mhc_compose`** — mHC stream collapse/compose with an exact-fp32-matmul oracle.
- **Vendored vLLM kernels** — fla **KDA chunked prefill** (`vllm_kda`/`vllm_kda_amd`, the
  portable graph-capture-safe tier alongside the HIP WY kernel) and Triton **sparse-MLA/DSA**
  (`vllm_sparse_mla`: ragged prefill + partial/reduce decode), plus the **AITER bridge**
  (`aiter_ops`) behind availability probes for per-site A/B knobs.

## Comm family (issues #1–#49)

KV layer gather/scatter, P2P run-list gathers, prepared fused KV donation/restoration, RCCL+OFI
transport, graph-capturable PP boundary.

- **`p2p_gather_runs` (adaptive, H100 NVL, 48 MiB real peer):** flat ~210 µs (≈240 GB/s = **~90%
  of the 265 GB/s measured NVLink unidir roof**) regardless of fragmentation, idle or under
  competing memory-bound compute (immune up to 4 blocks/SM). vs the copy loop: 1.00× at 1–2 runs,
  1.06–1.47× at 4–16, **8.5× at 192 runs**. Prepared plan: 0.158 ms once, 206.5 µs/execute,
  4.2 µs host enqueue. On GB10: up to **76.8×** vs a per-run loop at 2048×2 KiB (dispatch-floor
  removal).
- **`p2p_kv_donate` (prepared, H100 NVL):** D2D 6.0 µs/layer (1 page) → 36.9 µs/layer (48 MiB) =
  1.37 TB/s payload (2.73 TB/s touched) = **94% of the measured 1.46 TB/s D2D copy roof**; over an
  idle NVLink pair, 207.6 µs = **100% of the measured 206.7 µs peer copy roof**. Fused one-shot
  beats two-stage gather+copy by 4–48×. The page grid-stride (issue #84) removed a latent
  `num_pages > 65535` truncation.
- **`pipeline_boundary`:** peer copy saturates at ~265 GB/s (44% of the 600 GB/s bidirectional
  datasheet); captured replay ~3.3 µs payload-independent, 1.6–1.7× host-side vs eager — and the
  whole serving datapoint (1.39× K3 throughput, p50 92→62.5 s) is in
  [[Serving-CUDA-Graphs-and-Capture]].
- **Cross-node KV (GH200 + JSC IB HDR):** 2-rank p2p caps at ~24 GB/s = **~96% of one HDR-200
  port** vs 3.3 TB/s same-node HBM — the ~75× cross-node tax and the ≥3-rank ring requirement
  ([[Same-Algorithm-Two-Chips]] §3). The all-gather draft targets the unmeasured ~100 GB/s
  4-port aggregate.
- **RCCL/OFI:** cost model verified host-side (OFI 3.75×/3.04× vs Socket at 1/16 MiB); the
  on-hardware cross-node A/B needs a multi-node reservation — declared model-only today.
- **Lesson:** the fabric is an architecture ([[Same-Algorithm-Two-Chips]] §3); graph capture
  rules are contracts ([[Serving-CUDA-Graphs-and-Capture]]); judge copy-flavored kernels against
  copy roofs.

## The compiler/megakernel family (issues #86–#102)

Not one kernel but an inventory: rope (partial rotation), `gdn_conv`, `gdn_delta`, `gemv_fp8`,
gated `attention_values`, per-row lengths, slot-table indirection, MLA decode ops, DSA compressor
+ indexer top-k, MoE route→GEMV→combine, mHC mixing, `rms_norm_gated`, KDA decode ops — compiled
through schedule-driven codegen into single-launch persistent decode megakernels for Qwen3.5
(stage 1, logits 2.4e-15 vs fp64 mirror), DeepSeek-V4 (stage 2), and GLM-5.3-Flash (stage 3).
Details and evidence: [[The-Compiler-and-Megakernel-Program]].

---

## Present but unmeasured (declared, per [[Debugging-Case-Files]] case 12's honesty rule)

| Kernel / primitive | Status |
|---|---|
| `add`/`scale`/`relu`, `sum`/`max`, fp32 SGEMM | tier-1 infra; correctness-only (A100 ridge math in `gemm.md`) |
| `kda_delta_rule_fwd_chunked*` | correctness harness + bench exist; perf not yet recorded in the reference |
| `dsa_topk_transform` (pool-level top-k) | correctness only |
| `moe_align_block_size` | CPU today; the device kernel is the **top PP-pipeline follow-up** (it deletes the `topk_ids.cpu()` host sync) |
| `kv_gather_layer` / `kv_scatter_layer` | benches exist, no perf doc |
| `p2p_kv_restore` (fused + plan) | roof constants quoted via donate/cross-node docs |
| ring allreduce, OverlapExecutor, Channel/topology | correctness surface |
| cross-node KV all-gather (#49 draft) | implemented; multi-node perf unmeasured |
| RCCL OFI/CXI plugin | build + host-verified; transport A/B pending multi-node |
| `triton_attn` (decode/GQA/split-KV), `qk_norm_rope`, `fused_router`, `mhc_compose` | torch_ops family; oracle-tested, no measured µs yet |
| vendored `vllm_kda`/`vllm_kda_amd`/`vllm_sparse_mla`, `aiter_ops` bridge | vendored/probe tiers for the floe serving path; parity drivers in `bench/`, no perf journal |

---

## Caveats that apply to every number above

- **Clocks unpinned on MI300A clusters** (`rocm-smi --setperflevel` denied): absolute µs are
  upper bounds; ratios/scalings are the robust signals. Decode timings vary ±30% node-to-node.
- **Timing floors:** MI300A `hipEvent` ~0.5 µs + DVFS quirks (zero-sample discard built into all
  harnesses; sub-µs kernels batched 2000 launches/sample). GB10 capped at 80 iters
  ([[Benchmarking-Discipline]]).
- **Byte-model conventions** (DSA counts KV once per head per pass; L2-resident benches report
  L2 bandwidth; model bytes ≠ DRAM bytes when L2 absorbs re-reads) are per-family and documented
  in the perf docs ([[The-Roofline-Method]]).
- **Baselines:** tilelang/Triton are unavailable on gfx942 by construction (the reason vkernels
  exists); MoE baselines are torch loops; the honest per-kernel comparison is the roofline column.

## Speed-of-light scorecard (issue #75 audit snapshot, updated)

| Kernel | vs roof | Dominant resource | Next lever |
|---|---|---|---|
| mla_fwd split-K decode | 0.12% → ~10% HBM (**82×**) | HBM gather + key chain | deeper splits / L2-resident KV |
| dsa_sparse_fwd decode | 0.4–8% HBM (20× split) | serial key walk | indexer (1.2 ms) now dominates |
| dsa prefill | **21–28% HBM** | memory | best attention configs in the repo |
| mxfp4_moe_sort | **70% of L2** | data movement | done |
| mhc_post | sub-µs (floor) | none | none needed |
| mhc_pre | 0.04% HBM → 10.5× | one-block grid + serial chain | NSLICE=64 + gate revisit |
| kda chunked prefill | ~1.3 TB/s eff. | LDS staging + vectorization | done (issue #83) |
| kda cooperative decode | 0.24 TF/s, 13 GB/s | serial recurrence + barriers | regime switch only |
| fused MoE prefill | 2.0% compute | inline dequant ALU | dtype hw (gfx950) |
| fused MoE decode | 0.07% compute | **93.8% padding** + grid | padding-aware launch, align on device |
| gemm_bf16 (MI300A) | 36–45% eff. HBM | schedule sync | overlap schedule w/ ≥1536 threads/CU |
| gemm_bf16 (GB10 serving) | **~100% LPDDR** | memory | finished |
| glm_fp8 gemv | 14% HBM | **instruction issue** | hardware fp8 convert / MFMA / fused gather |
| p2p gather/donate | 90–100% of link/copy roofs | NVLink/D2D | done |
| torch_ops qkv/mhc | 7.4× / 37× vs BLAS | BLAS algorithm choice | shipped |
| dsa_topk_logits (native fp8-MFMA, #126) | 9× (msl=512) → **32×** (msl=4096, split=64) over pre-campaign target | staging was the latency — deleted it | done |

The pattern across the table: **the kernels that are "done" are done because their dominant
resource was addressed; the ones that aren't are waiting on either the grid, a chain, padding, or
hardware that doesn't exist yet.** That's the whole wiki in one table —
[[The-Roofline-Method]], [[The-Optimization-Ladder]], [[Occupancy-Latency-and-the-Grid]].
