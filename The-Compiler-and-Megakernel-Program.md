# The Compiler and Megakernel Program (Issues #86–#102)

> The endgame of launch discipline: instead of a decode step being 30+ kernel launches with the
> host in the loop, **capture the whole forward as an IR graph and compile it into one persistent
> launch**. This page documents the program's architecture, its op inventory, and the evidence
> from its three completed stages.

## Why megakernels

Decode is a *latency* regime ([[Serving-CUDA-Graphs-and-Capture]]): a step touches many small
ops — projections, attention stages, mixing, routing, recurrences — and every launch pays the
~3 µs dispatch floor plus host-side gaps. Three prior lines of evidence motivated the program:

1. **The graph-capture wins**: a captured PP boundary replays in ~3.3 µs vs ~5.5 µs eager, with
   host coordination cut 19×→618× ([[Serving-CUDA-Graphs-and-Capture]]); the K3 PP3 serving
   profile got **1.39× throughput** purely from a captured non-MoE graph.
2. **The launch-bound bookkeeping kernels**: `moe_aux` sort/quant at 5–43 µs sit near the
   dispatch floor; `dsa_kpool` bookkeeping is **launch/occupancy-bound by construction**
   (~4–7× the 2.8 µs floor at ~15 ns/request marginal) — fusing them into a step removes the
   floor entirely ([[Kernel-Catalog]]).
3. **The graph-starved small kernels**: one-block-per-token pathologies
   ([[Occupancy-Latency-and-the-Grid]]) disappear when the *step* is the unit of work and the
   grid is sized for the whole model, not each op.

The program's premise: **hand-built task graphs don't scale** — every new model re-plumbs
buffers, barriers, and schedules by hand. The alternative is an **op IR**: register each op kind
once (with its workspace needs, barriers, and proofs), then *compile* a model's decode step from
its forward definition.

## The pipeline

```
model forward.py ──capture──▶ IR graph (Region, registered op kinds)
                     │            · slot-table indirection (#94)
                     │            · per-row lengths/positions (#93)
                     ▼
        PhaseSchedule  (workspace planning, phase assignment)
                     │           · coverage / barrier proofs
                     │           · NaN canaries
                     │           · worker re-specialization — "for free"
                     ▼
        schedule-driven codegen  (codegen_triton.py + device_templates.py)
                     │           · one generic template per lowering kind
                     │           · unrolled phase bodies
                     │           · M0-verified grid_barrier per phase
                     ▼
        ONE persistent kernel, ONE launch per decode step
```

Each piece was landed as its own PR and validated before the next: the codegen bridge
(`62a5d45`, validated on **GB10** against an independent numpy oracle — the generic Llama-style
body with **11 op kinds** compiled through `compile_forward` with *no architecture module*,
matching oracle numerics over the full cache capacity with identical cache evolution and zero
writes beyond the page), then the model stages.

## The op inventory (issues #88–#101)

Each op kind is an issue with a contract, an oracle, and a lowering. The decode-step vocabulary:

| Op | Issue | What it covers | Model |
|---|---|---|---|
| `rope` (partial rotation, NeoX convention) | #88 ✅ | rotary embedding with `rotary_dim` | shared |
| `gdn_conv` | #89 ✅ | causal depthwise conv1d + silu decode step | Qwen3.5 GDN |
| `gdn_delta` | #90 ✅ (via #128) | per-head gated delta rule decode step | Qwen3.5 GDN |
| `gemv_fp8` | #91 ✅ | fp8-blockwise dequant-fused decode projection | DeepSeek-V4 / GLM |
| `attention_values` (gated) | #92 ✅ (via #128) | per-head sigmoid output gate, full attention | Qwen3.5 |
| IR: per-row valid lengths + positions | #93 ✅ | ragged decode (rows at different sequence positions) | all |
| IR: slot-table indirection in Region | #94 ✅ | paged/indirected index sets — cache slots are a runtime table, not a layout assumption | all |
| MLA decode family (`mla_scores`, `mla_values`, `conjugate_rope`, grouped-linear) | #95 / PR #127 ✅ | latent-attention decode | DeepSeek-V4 |
| DSA compressor ops (`compressor_append`, Ca/Cb entry compression) | #96 / PR #125 | sparse-attention cache maintenance | GLM, DeepSeek |
| Lightning-indexer top-k (`scores → top-k`) | #97 / PR #119 ✅ | indexer selection stage | GLM, DeepSeek |
| MoE decode ops (`moe_route` → indirected `expert_gemv` → `moe_combine` + shared expert) | #98 / PR #123 ✅ | routing + expert GEMV + combine | DeepSeek-V4, GLM |
| `mHC` mixing (pre/post streams + Sinkhorn comb) | #99 / PR #124 ✅ | hyper-connection residual mixing | DeepSeek-V4, GLM |
| `rms_norm_gated` (sigmoid-gated RMSNorm) | #100 ✅ | GLM `o_norm` | GLM |
| KDA decode ops (forget gate + gated delta rule + conv) | #101 ✅ (via #129/#130) | GLM linear-attention spine | GLM |

Two IR primitives deserve emphasis because they encode the *hard* serving realities:

- **Slot-table indirection (#94)**: a paged KV cache means "which physical slot is logical
  position p" is data, not code. The IR bakes an indirection table into the Region so every
  cache touch goes through it — and the stage-1 test deliberately uses a **non-identity per-row
  rotation** table so the indirection is genuinely exercised, not optimised away.
- **Per-row lengths (#93)**: ragged decode (one row at position 12, another at position 8192)
  means every recurrence and cache op needs per-row state offsets — a correctness minefield that
  belongs in the IR, not in 30 kernels' calling conventions.

## Stage evidence

| Stage | Model | What compiled | Evidence |
|---|---|---|---|
| 1 | **Qwen3.5 hybrid** (GDN + full attention) | whole decode step via generic `compile_forward`; PRs #112/#114/#118/#122 → **PR #128** | bare env, numpy only: 13 passed/1 gated skip. Logits vs fp64 mirror: **max\|diff\| 2.4e-15**; every post-step pool (conv/ssm state, k/v pools, dense caches) exact at 1e-9; slot table non-identity rotation genuinely exercised; single launch confirmed |
| 2 | **DeepSeek-V4** | MLA (#127) + DSA indexer top-k (#119) + compressor_append (#125) + MoE route→GEMV→combine (#123) + mHC (#124), over #93/#94/#91; **PR #129** | full decode step as one persistent megakernel |
| 3 | **GLM-5.3-Flash** | whole-graph capture (`model_glm53.py`, `glm53_arch.py`): KDA spine `gdn_conv → kda_delta` (forget gate + elementwise-decay delta), dense + published 0.6B-flash dims | whole-graph protocol: raveled 1-D flat externals, per-layer conv/ssm state pools as **pairwise-disjoint write slabs**, fp32 host mirrors with explicit sid→host tracking, fp64 oracle mirroring floe's `glm53flash/forward.py` |

### Post-landing hardening (the sweep that made it shippable)

Landing the three stages surfaced integration debt that a dedicated sweep cleared: duplicated
`kda_delta`/lowering registry entries from the #89+#90 union were removed (`d0355cf`), a shared
task-body launch helper fixed **five latent-broken device template launches** (`e7114e3`), the
device tests got a collection-order-proof CUDA CI gate (`4c11db5`, `47a3ebd`), and the
discovery-contract ordering (`mla_fwd_split_for` before `mla_fwd`) was pinned by test
(`2ed4a8a`-lineage). Lesson: a megakernel program's integration phase is its own measured
campaign — the per-PR GPU sweeps (455→552 passing) were the evidence trail.

The validation pattern is the repo's two-implementation model ([[Numerics-and-Oracle-Contracts]])
taken to its logical conclusion: an **fp64 mirror of the whole step** (not just one kernel) is
the oracle, and the megakernel must match it at *mirror precision* (2.4e-15) while every
persistent state pool evolves *identically* to the mirror's.

## Why "for free" features matter

The issue-#102 framing is worth internalizing — moving to IR-registered ops makes several
hard-won disciplines *automatic*:

- **Workspace planning** — the capture-scratch contract ([[Serving-CUDA-Graphs-and-Capture]]
  rule 1) becomes a compile-time allocation over the whole step, not per-kernel discipline.
- **Coverage/barrier proofs** — the barrier-live-or-dead question that bit KDA
  ([[Debugging-Case-Files]] case 6) becomes a provable property of the schedule.
- **NaN canaries** — the unwritten-row failure mode ([[Debugging-Case-Files]] case 1) is
  detectable by construction: every planned write has a coverage proof.
- **Worker re-specialization** — the decode/prefill regime switch ([[Serving-CUDA-Graphs-and-
  Capture]]) becomes a schedule parameter, not a per-kernel rewrite.

## Scope boundaries (as stated in the tracking issue)

- **Decode steps only.** Prefill, chunked GDN/KDA prefill, and spec-verify blocks are different
  targets (blocked kernels) — explicitly out of scope.
- The pipeline was validated **numpy-only first** (bare env), then on-device — the same
  oracle-first ordering as every kernel in the repo.

## Connection to the rest of the wiki

- The megakernel is the **rung 8 / persistent-kernel** idea ([[The-Optimization-Ladder]])
  applied to the whole step rather than one GEMM.
- Its grid-barriers-per-phase structure is the mhc/DSA lesson inverted: instead of splitting
  chains to add concurrency, the step's phases are scheduled so that *every* CU has work in
  every phase ([[Occupancy-Latency-and-the-Grid]]).
- Its numerics discipline is [[Numerics-and-Oracle-Contracts]] at step granularity.
