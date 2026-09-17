# Kernel Catalog

> A guided tour of the kernels: what each one is, its headline numbers, and the lesson it
> contributed to this wiki. Full per-kernel docs with repro scripts live in the repo
> (`docs/kernels/`, `docs/performance/`, `meta/benchmarks/`).

Legend: ⬅⬆ = win vs baseline; ❌ = measured, rejected (kept as evidence).

---

## Attention family

### `mla_fwd` — Multi-head Latent Attention decode (Kimi-K3 / DeepSeek-V3)

- **What:** GQA-lite attention where K/V share one latent; S_kv up to 8192, H=16.
- **Headline:** a dedicated **split-K decode path** (128 key-splits × 16 query-heads, fp32
  partials + fixed-order combine) lifted the naive grid-limited launch by orders of magnitude;
  on tilelang, `BLOCK_H=2` was 10× `BLOCK_H=16` — the same [[Occupancy-Latency-and-the-Grid]]
  finding in tilelang's terms.
- **Numerics:** deterministic split combine ([[Numerics-and-Oracle-Contracts]]).
- **Lesson:** decode attention = gather problem → split the key range, not the arithmetic.

### `dsa_sparse_fwd` + `dsa_topk` — Sparse attention + lightning indexer (GLM-5.3-Flash)

- **What:** two-stage decode: a paged gated-logit indexer picks `topk` keys; the sparse forward
  gathers only those keys (fp8 cache + per-128×128 block scales).
- **Headline:** decode was 0.045 ms with a **serial key walk at 28% grid occupancy** → split-key
  partials + log2-domain merge gave **4.5–20×** (0.4 → 2–8% of HBM at topk 128→2048).
  *But* at GLM's actual topk=2048/step=64 config the indexer's 1.2 ms **dominates** the whole
  forward (~0.4 ms) — the next lever lives in the indexer ([[Benchmarking-Discipline]]:
  "next lever" column).
- **Lesson:** the roofline said "nothing is saturated"; the grid + serial-chain diagnosis said
  everything. See [[Occupancy-Latency-and-the-Grid]] §2.

### `kda_fwd` — Gated delta-rule attention (Kimi-K3 / GLM-5.3-Flash)

- **What:** linear attention with a per-token delta-rule state update (D=128, per-key forget
  gates). Decode = cooperative per-token kernel; prefill = chunked **WY form**.
- **Headline:** the chunked WY rewrite is **1.95–3.91× at prefill** (S≥512) — and **2.5–5×
  slower at decode** (four fixed launches vs one token). Both ship; the launcher picks by
  regime ([[Serving-CUDA-Graphs-and-Capture]] §regimes).
- **Wars fought:** the ~20× LDS bank conflict (stride `D+4`, [[LDS-and-Data-Layout]]); the LDS
  state cache (rung-1 win); the 4→3-barrier race ([[Debugging-Case-Files]] case 6); parallel-dot
  regression (latency-bound signature); a bench byte-model that outlived the kernel
  ([[The-Roofline-Method]]).
- **Lesson:** a serial recurrence has a latency roof; chunking buys parallelism at a fixed launch
  cost — the crossover is real and measured.

### `mhc_pre` / `mhc_post` — Hyper-connection mixing (GLM-5.3-Flash / DeepSeek-V3)

- **What:** pre = `x·fn^T` + squared-sum; post = per-token combine. No tilelang baseline exists
  on gfx942 (JIT abort at >64 KB dynamic shared) — these HIP kernels run where the baseline
  can't even compile.
- **Headline:** pre sat at **278 µs on ONE CU** (0.1% of HBM) → blocked-order chain split gave
  **10.5×** (26.6 µs at NSLICE=64) with latency ∝ 16384/NSLICE exactly as predicted. The
  correctness gate (not the kernel) became the binding constraint
  ([[Numerics-and-Oracle-Contracts]] §gates).
- **Lesson:** [[Occupancy-Latency-and-the-Grid]] §1 and §2 in one kernel: one-block grid
  pathology *and* a serial accumulation chain.

## MoE family (Kimi-K3 MXFP4, GLM block-FP8)

### `fused_moe_mxfp4` — Fused grouped GEMMs + SwiGLU (Kimi-K3)

- **What:** gate+up GEMM with inline E2M1→bf16 dequant + SwiGLU epilogue + down GEMM with
  atomicAdd combine. Decodes weights ~138 GB worth of expert storage **on the fly** — the only
  way it fits.
- **Headline:** prefill N-tile 64→16 gave **1.67× (M=2048) / 2.61× (M=128)** by grid growth;
  decode keeps BM=16/64-threads (grid-limited at 192 blocks). Prefill crossover M≥512.
- **Numerics:** fusion is a *correctness* requirement (one rounding of the SwiGLU input).
- **Lessons:** occupancy>pipelining (double-buffer reverted; ws-spec ❌ 1815 vs 1140 µs);
  K-major layout crossover at M≈8; the tile-map bug and the dequant-is-critical-path count
  ([[Debugging-Case-Files]] case 1, [[LDS-and-Data-Layout]]).

### `glm_fp8_block_gemm` — GLM block-FP8 expert GEMV (issue-63 #64)

- **What:** E4M3FN weights + per-128×128-block fp32 scales, split-key fp8 GEMV with fixed-order
  partial combine; branchless decode; **dequant-fused** (1.88–2.11× vs materialize-then-GEMV at
  steady state), decode path fused with the gate projection (1.15×), skip-merge for `k=1` (8.6×).
- **Headline:** the #58 NaN story — real-checkpoint routing exposed unwritten rows that
  synthetic routing never produced ([[Debugging-Case-Files]] case 1).
- **Lesson:** fused dequant beats materialization, but the win hides in the *scratch and tile-map
  contracts*, not the inner loop.

### MoE primitives (gfx942 gap-fill, issues #11–#17)

FlyDSL-class ops where CDNA4 hardware doesn't exist: direct-to-LDS fill (software fallback),
sw fp4→bf16 (no hw convert in ROCm 6.3/6.4), async-copy gate (measured false on gfx942),
K32→two-K16 MFMA split (94% of K16 throughput — the split is nearly free),
SiTU activation (K3's SwiGLU variant). Taught: **[LDS-and-Data-Layout]]** bit tricks and
platform-gating hygiene ([[LDS-and-Data-Layout]]). *(Plus the launch-crash scratch bug fixed in
#41 — [[Serving-CUDA-Graphs-and-Capture]] rule 1.)*

## GEMM family

### `gemm_bf16` — Dense bf16 GEMM (issues #29, #77, #85)

- **What:** portable tiled GEMM (HIP + CUDA twin), static LDS, single-phase and
  cp.async/double-buffer variants, per-arch config tables.
- **Headline numbers:** K3 QKV projection 17.1 → **2.4 ms** (7.1×) at fp32-precision; serving
  547 → **100 µs** (5.4×); the **45% effective HBM** measurement; the cross-arch ladder
  inversion (reuse ❌ on MI300A / ✅ on GB10); the `(16,16)` serving-tile saturation win; the
  Triton qkv GEMV at 70 µs vs default BLAS **517 µs** for the same M=1 projection (issue-63
  tuning + fusion).
- **Lesson:** the [[Same-Algorithm-Two-Chips]] centerpiece.

## Comm family (issues #1–#49)

KV layer gather/scatter, P2P run-list gathers, prepared fused KV donation/restoration, RCCL+OFI
transport, graph-capturable PP boundary.

- **Headlines:** in-graph device-adjacent boundary round trip = one ~3.3 µs `cudaGraphLaunch`
  (payload-independent) vs ~5.5 µs eager re-enqueue — 1.6–1.7×, with host coordination cut from
  ~1 µs→47 µs (eager, growing with payload) to a flat ~60 ns; fused peer-write plans beat
  two-stage copy by 1.08× at 1 page → **25.7× at 48 MiB/192 pages** (207 µs/layer, zero
  allocation, zero H2D sync, byte-verified); same-node HBM copies run 3292–3591 GB/s (98–107% of
  roof) while cross-node p2p converges to **one HDR-200 port ≈ 24 GB/s** — the ~75× tax
  ([[Same-Algorithm-Two-Chips]] §3).
- **Lesson:** the fabric is an architecture ([[Same-Algorithm-Two-Chips]] §3); graph capture
  rules are contracts ([[Serving-CUDA-Graphs-and-Capture]]).

---

## Speed-of-light scorecard (issue #75 audit snapshot)

| Kernel | vs roof | Dominant resource | Next lever |
|---|---|---|---|
| mla_fwd split-K decode | 97% HBM (naive) / split-K | HBM gather | done (issue #82) |
| dsa_sparse_fwd decode | 0.4–8% HBM | serial key walk | indexer (1.2 ms) now dominates |
| mhc_post | sub-µs (floor) | none | none needed |
| mhc_pre | 0.04% HBM | one-block grid + serial chain | NSLICE=64 + gate revisit |
| kda chunked prefill | ~1.3 TB/s eff. | LDS staging + vectorization | done (issue #83) |
| kda cooperative decode | 0.24 TF/s | serial recurrence + barriers | regime switch only |
| fused MoE prefill | ~30% dequant-bound | grid (fixed by BN=16) | dtype hw (gfx950) |
| fused MoE decode | grid-limited | grid 192/228 CUs | padding-aware launch |
| gemm_bf16 | 45% eff. HBM | schedule sync | per-arch tables (shipped) |
| comm p2p in-graph | ~98% of peer roof | launch overhead | done (issue #49) |

The pattern across the table: **the kernels that are "done" are done because their dominant
resource was addressed; the ones that aren't are waiting on either the grid, a chain, or
hardware that doesn't exist yet.** That's the whole wiki in one table —
[[The-Roofline-Method]], [[The-Optimization-Ladder]], [[Occupancy-Latency-and-the-Grid]].
