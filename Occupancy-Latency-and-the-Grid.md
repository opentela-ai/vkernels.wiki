# Occupancy, Latency, and the Grid

> "Occupancy" (how many wavefronts/threads reside per CU/SM) is not a quality metric — but the
> *grid* (how many blocks exist at all) is a hard ceiling. And some kernels are bound by neither
> bandwidth nor compute but by **serial dependency chains**.

This page collects the repo's findings about the *third* axis of performance. The roofline tells
you what the machine could do; this page is about why the machine never gets the chance.

[![Occupancy animation](animations/media/OccupancyVsPipelining.png)](animations/media/OccupancyVsPipelining.mp4)
*▶ Animation: narrowing the MoE tile (128×128 → 128×64 → 128×16) multiplies the blocks in flight
and fills the CUs — 1.5–2.7× faster despite more redundant weight traffic. (click to play)*

## 1. Grid parallelism beats resource efficiency

The pattern that recurs more than any other: a kernel with a "better" per-block schedule loses to
a kernel that simply launches **more blocks**.

### The MoE prefill N-tile (issue #76) — the canonical case

At the prefill shape (E=8, hidden=4096, ispp=512, M=2048), the baseline launched
`64 × 8 = 512` blocks against 228 CUs (~2.2 blocks/CU of total work) with 107 VGPRs admitting 2
resident blocks/CU. Diagnosis: **latency-bound** — SIMDs idle in a serialised
`load A → sync → dequant → sync → MFMA` chain.

The fix was not pipelining. It was narrowing the N tile **from 64 to 16**, which:

- cut live accumulator VGPRs 32 → 4 for free,
- and *increased* redundant A-tile traffic (~1.4% giveback at M=2048 — noise).

Result: **1.67× at M=2048, 2.61× at M=128** (acceptance job 640199, replicated ×5). Grid grew
512 → 2048 blocks (≈9 per CU); the total dequant and MFMA work was unchanged — only the *shape of
the grid* moved.

### The GEMM serving tile (issue #29)

At serving M ≤ 64, tile `(16,16)` — the *smallest, least-reuse* tile — beat `(16,64)` by
1.4–2.9× on every shape, because it launched `⌈N/16⌉ × ⌈M/16⌉` blocks (e.g. 1572) against 228 CUs
instead of 396. Effective HBM bandwidth at M=64 went 448 → 1919 GB/s from saturation alone.
The autotuner kept `(64,64)` only on three small-N/small-K shapes (11–15% better there).

### The one-block pathology (mhc_pre, issue #79)

`mhc_pre_gemm_sqrsum` launched **one block per token**: at decode, the entire GEMM sat on 1 of
228 CUs streaming a 1.5 MB matrix — 5.8 GB/s, 0.1% of HBM. n=7 tokens cost the *same* as n=1
(marginal per-token cost ~0.4 µs once the one-block floor is paid). The fix family: split output
columns across blocks (strict split made it *worse* — see §3 — the blocked-chain variant won).

**Takeaway:** before tuning anything inside the block, compute `grid_size / CU_count`. If it's
under ~2, the kernel is starved and no inner-loop improvement can show it.

### The gallery of one-block (and few-block) pathologies

The mhc case was not alone. Every member of this family has the same signature — a normal-looking
kernel whose grid is a rounding error against the machine:

| Kernel | Grid at decode | CUs idle | Symptom | Fix / status |
|---|---|---|---|---|
| `mhc_pre_gemm_sqrsum` | **1 block** | 227/228 | 278 µs, 0.1% HBM | blocked chain → 10.5× (issue #79) |
| `mla_fwd` decode H=1 | **1 block** | 227/228 | 5.5 ms walking 8192 keys | split-K=228 → 82× (issue #82) |
| `dsa_sparse_fwd` decode | 64 blocks | 164/228 (28%) | serial key walk, 0.4% HBM | split-key → up to 20× |
| `kda_layer_norm_gated` | 32 blocks | 196/228 | 174 µs, 72 GB/s (1.4%) | known; occupancy-capped by shape |
| `dsa_topk_logits` (indexer) | 1 wavefront | ~227/228 | 264 µs at msl=512 | mfma variant 10.3×; split_kv=64 → 4.7× more, near-linear to 64 CUs |
| GLM `[128,4096]` gate GEMV (BLAS) | **1 workgroup** | 227/228 | 2.483 ms/token attributed (issue #68) | counter-probe reproduced the single-workgroup dispatch + ~32× padded FLOPs; occupancy-aware GEMV is the fix |

Two of these (MLA decode, the GLM gate GEMV) were *BLAS/library* dispatches, not our kernels —
the lesson generalizes: **any GEMV-shaped call at M=1 can silently become a one-block kernel**,
and the way to catch it is a counter probe (`rocprof` on the exact shape), not reading docs
([[Benchmarking-Discipline]]).

The indexer case adds a twist: its `split_kv` scaled *near-linearly to 64 CUs* (190 µs at msl=4096,
4.7× vs split=1) and batch scaling was free to ~228 — i.e. once a kernel is occupancy-bound at
one wavefront, **every dimension of parallelism you can buy is profit**, and the serial-chain
analysis of §2 tells you which dimension to buy first.

### When the grid *can't* grow

The counterpoint: the MoE **decode** config at M=1 has grid 192 blocks for 228 CUs (0.84/CU) and
is **grid-limited**, not occupancy-limited — `__launch_bounds__` VGPR reductions changed nothing.
Split-K (splitting the K reduction across blocks) is the standard escape; the K-major weight
layout study added a subtlety: it coalesces beautifully but *reduces memory-level parallelism*,
so it lost at M ≤ 8 (fewer outstanding requests when the grid is already sub-1/CU) and won at
M ≥ 16. Crossover ≈ M=8. Even "obviously better" layouts are regime-dependent.

The decode config has a second, deeper grid problem: **padding**. EM (padded rows) was 3456
against 288 real routed rows — **93.8% of the compute is padding** at the K3 routing shape
(M=1, E=256, k=16). That is why the fused MoE decode numbers sit at 0.07% of the compute roof
and why the honest SOL for the MoE decode family is not a compute roof at all; it is
`align_block_size` + routing hygiene (the device-side `moe_align_block_size` is the named
follow-up, [[Kernel-Catalog]]). Occupancy tuning cannot rescue a grid whose work is mostly fake.

## 2. Latency chains are roofs too

A chain of dependent operations — each waiting for the previous — has a hard latency floor that
no amount of bandwidth or occupancy fixes, because there is nothing to overlap *within* the chain.

### mhc_pre: the length-16384 chain

The strict column-split (24 blocks × 1 active thread each) ran **2.9× slower** than the
one-block original: it just converted one long chain into 24 equally long chains. The blocked
variant split each column's chain across NSLICE in-order slices:

| variant | time (decode) | note |
|---|---:|---|
| pre-#79 (1 block, 24 chains) | ~278 µs | baseline |
| strict split (24×1) | 815 µs | chains unchanged, overlap lost |
| blocked ns=1 | 418 µs | = oracle chain |
| blocked ns=16 | 44.0 µs | first point under the 50 µs target |
| blocked ns=64 | **26.6 µs** | **10.5×** — latency ∝ 16384/NSLICE |

(Then the numerics gate, not the kernel, became the binding constraint — see
[[Numerics-and-Oracle-Contracts]] §gates.)

### DSA decode: the serial key walk

The sparse-attention decode kernel at GLM-5.3-Flash launched 64 blocks (one per query·head) on
228 CUs — 28% occupancy — and each block walked its `topk` selected keys **serially**
(~1.2 µs/key, load→use with no pipelining). At 0.4% of HBM bandwidth, the roofline was
irrelevant; the serial chain was everything. The split-key path (partial blocks over key ranges +
a normalized-partial combine in the log2 domain) delivered **4.5×/6.7×/20×** at topk=
128/256/2048, with the optimum at 8–32 keys per split (fitted as `min(ceil(sqrt(2·topk)), topk)`).

The same cure appears twice more in the catalog: **MLA decode** (split=228 → 82×, above) and the
**fp8 GEMV's split-K** (`sk ∈ {1,2,4,8}` picked by an occupancy rule — "enough partials for ≥2
blocks/CU", which is exactly this page's grid check written as a kernel parameter). Serial-chain
splitting with a small combine kernel is arguably the single highest-yield mechanism in the whole
repo: 10.5×, 82×, 20×, 7.4×, 37× — all from refusing to let one block do a chain's work.

### KDA: the serial recurrence and its four barriers

The cooperative per-token delta-rule kernel runs four barrier-separated phases per token (GATE →
PREDICT → UPDATE → OUTPUT). After the LDS state cache removed the HBM traffic
([[The-Optimization-Ladder]] rung 1 territory), the kernel sat at ~13 GB/s and ~0.24 TFLOP/s —
*neither* memory- nor compute-bound. Two experiments then localized the bottleneck:

1. **Removing the "redundant" 4th barrier → 5 of 6 configs fail** with systematic max_rel ≈ 1.4–2.0.
   The naive same-thread argument ("GATE-(t+1) rewrites what UPDATE-(t) wrote on the same thread")
   was wrong: GATE-(t+1) on thread A *writes* `srow[idx]` while OUTPUT-(t) on thread B is still
   *reading* that row for its dot product. **The post-OUTPUT barrier is a true dependency.** A
   barrier is not dead just because a same-thread argument says so — cross-thread reads make it
   live.
2. **Parallelising the length-D dots (butterfly shuffle reduce) → 0.88× at low H.** If per-block
   compute were binding, low-H (no occupancy fallback) would benefit most. It regressed 12%
   instead: the critical path was barrier/serial-recurrence latency, so the shuffle was pure
   overhead. (The 7% win at H ≥ 16 was occupancy-mediated, not a latency breakthrough.)

Conclusion: the kernel is **latency-bound on the serial per-token recurrence** — the only lever
that scales is inter-chunk parallelism (rung 8, the chunked WY form). Knowing *when to stop
tuning a block* is as valuable as knowing how to tune it.

## 3. Occupancy vs pipelining: the standing trade

[[The-Optimization-Ladder]] rung 5 records the trade; this is the decision rule distilled:

| Kernel state | Pipelining (double-buffer) | More blocks (smaller tiles / split) |
|---|---|---|
| Latency-bound, occupancy-rich (GB10 GEMM) | ✅ 1.3–1.8× | — |
| Memory-bound at effective roof (MI300A GEMM) | ❌ occupancy collapse ~2× loss | ✅ (BN=16 serving tile) |
| Occupancy-bound, LDS-capped (MoE decode) | ❌ 50% loss (reverted) | ✅ (BN 128→64 prefill) |
| Grid-starved (mhc_pre, DSA decode) | — | ✅✅ (split chains/keys) |

LDS double-buffering *spends* occupancy to buy overlap; narrow tiles *spend* reuse to buy
occupancy. On CDNA (64 KB LDS, register-file accumulators) the occupancy side of the trade won
every measured contest. On latency-bound GB10 the overlap side won. **The chips disagree; only
measurement settles it** ([[Same-Algorithm-Two-Chips]]).

## 4. Diagnosing which of the three you have

1. **Grid check**: blocks vs CUs. Under ~2 per CU → grid-starved. Fix: smaller tiles, split-K,
   split keys, blocked chains.
2. **Roof check** ([[The-Roofline-Method]]): AI vs ridge, achieved vs *effective* roof. Near the
   effective roof → memory-bound; the levers are byte-model (rungs 1–4) not scheduling.
3. **Latency check**: if neither roof is approached (KDA: 13 GB/s and 0.3% of compute), look for
   serial chains — barriers, per-token loops, dependency-ordered accumulations. Test by
   *parallelizing the chain* and watching for regressions at low occupancy (that's the signature).
4. **Barrier audit**: before removing any barrier, write down the cross-thread reads it protects.
   The KDA 4→3 experiment is the cautionary tale: the "obviously redundant" barrier was the only
   thing standing between GATE-(t+1) and OUTPUT-(t).
