# vkernels Wiki — How to Program GPUs (Lessons from Production LLM Kernels)

This wiki distills what the [vkernels](https://github.com/opentela-ai/vkernels) project learned
writing hand-tuned GPU kernels for large-language-model serving — MLA/linear attention, sparse
attention, fused MoE, dense GEMM, and cross-node KV transfers — on **AMD CDNA** (MI300A/MI250X),
**NVIDIA** (GB10, A100, H100), and the fabrics between machines.

It is not documentation of the code. It is the **knowledge**: the methods that worked, the
intuition that turned out to be wrong, the bugs that cost days, and the measurements that settle
arguments. Every claim traces back to a measured number in the repo (issue numbers, job IDs, and
percentage-of-roof figures are cited where they matter).

**The one-sentence version:** *name the binding resource, attack only that, measure everything,
and keep a CPU oracle that defines "correct."*

---

## Map of the wiki

| Page | What it covers |
|---|---|
| [[Quick-Start-Tutorial]] | **Hands-on**: install, build, the Python bindings, the `torch_ops` `OpNotEligible` calling pattern, worked decode-attention / qk-norm-rope examples, gfx942 harness, C ABI/Rust — verified against the current tree. Start here if you want to *use* vkernels. |
| [[A-Field-Guide-to-the-Hardware]] | The chips (MI300A/MI250X, GB10, A100, H100), the vocabulary map (CU vs SM, wavefront vs warp, LDS vs SMEM), measured rooflines, and the numbers that matter. |
| [[The-Roofline-Method]] | How to classify a kernel *before* optimizing it: arithmetic intensity, ridge points, measured vs assumed roofs, the launch-bound vs SOL doctrine, sanity checks. |
| [[The-Optimization-Ladder]] | The ordered sequence of mechanisms that gets a kernel from naive to near-roof — each rung illustrated with real measured wins *and* losses from this repo. |
| [[Occupancy-Latency-and-the-Grid]] | The most counter-intuitive family of findings: more blocks usually beats deeper pipelines; some kernels are bound by *serial latency*, not bandwidth or compute; how to tell the three regimes apart. |
| [[Same-Algorithm-Two-Chips]] | Cross-architecture lessons: the same kernel on MI300A vs GB10 vs MI250X vs A100 reorders the optimization ladder; cross-node fabric caps; the per-arch config resolution. |
| [[Numerics-and-Oracle-Contracts]] | The two-implementation model (CPU oracle + device kernel), round-to-nearest-even, FP64-direct oracles, base-2 softmax, determinism, quality gates, and tuning-persistence contracts — plus the fp8 dialect map: e4m3fn (NVIDIA) vs e4m3fnuz (ROCm) and why the two are byte-incompatible. |
| [[LDS-and-Data-Layout]] | Shared-memory bank conflicts and the stride tricks that fix them, swizzling, vectorized loads, matrix-core fragment layouts, and inline fp4/fp8 dequantization. |
| [[The-ISA-Level]] | AMDGPU assembly: instruction classes, SGPR/VGPR budgets, the wait-counter model, MFMA variants, the pinned-VGPR asm trap — and why instruction counting settles design arguments. |
| [[Serving-CUDA-Graphs-and-Capture]] | CUDA/HIP graph capture rules, capture-safe scratch, decode-vs-prefill regimes, stream-safe ABI contracts, and end-to-end serving evidence. |
| [[The-Compiler-and-Megakernel-Program]] | Issues #86–#102: the op IR, slot tables, per-row lengths, schedule-driven codegen, and the three model stages compiled into single-launch decode megakernels. |
| [[Debugging-Case-Files]] | The war stories: NaNs that weren't NaNs, garbage from the wrong GPU, silent JIT failures, timer glitches — and the techniques that caught each. |
| [[Benchmarking-Discipline]] | Event-timer floors, node-to-node noise, batching strategies, in-binary roof probes, profiling-tool choice, and how a "measurement" can lie. |
| [[Kernel-Catalog]] | The per-kernel tour with headline measured numbers, percentage-of-roof for every family, and the lesson each kernel teaches. |

## Animations

Rendered Manim clips (sources + render recipe in `animations/`), embedded in their pages:

| Clip | Page | What it shows |
|---|---|---|
| Roofline | [[The-Roofline-Method]] | the two roofs, ridge point, and why peak-based projections lie 2.2× |
| Bank conflicts | [[LDS-and-Data-Layout]] | stride 1 vs 8 vs XOR-swizzle → cycle count |
| Occupancy | [[Occupancy-Latency-and-the-Grid]] | narrower tiles → more blocks → CUs finally full |
| fp8 dialects | [[Numerics-and-Oracle-Contracts]] | e4m3fn vs e4m3fnuz: same bytes, different numbers |

## Reading paths

- **"I just want to use vkernels."** → [[Quick-Start-Tutorial]] first, then the per-feature docs it links.
- **"I'm about to write a GPU kernel."** → [[A-Field-Guide-to-the-Hardware]] → [[The-Roofline-Method]] → [[The-Optimization-Ladder]] → [[LDS-and-Data-Layout]].
- **"My kernel is 100× off the roof and I don't know why."** → [[Occupancy-Latency-and-the-Grid]] first, then [[The-Roofline-Method]], then [[The-ISA-Level]] for instruction-level evidence.
- **"We're porting to a new GPU."** → [[Same-Algorithm-Two-Chips]] — the ladder itself reorders per chip.
- **"The output is garbage / NaN / wrong only in serving."** → [[Debugging-Case-Files]] → [[Numerics-and-Oracle-Contracts]].
- **"I'm wiring kernels into a serving stack (vLLM/sglang/floe)."** → [[Serving-CUDA-Graphs-and-Capture]] → [[The-Compiler-and-Megakernel-Program]].
- **"Just give me the numbers."** → [[Kernel-Catalog]].
- **"How do I measure honestly?"** → [[Benchmarking-Discipline]].

## The five findings worth remembering

1. **45% is the real bandwidth roof, not 100%.** A two-phase tiled GEMM (load → sync → compute)
   idles the memory bus during compute; MI300A's 5300 GB/s HBM delivers ~2400 GB/s effective.
   Roofline projections that assume peak bandwidth are 2.2× optimistic — and the serving GEMM ran
   at only 36% ([[The-Roofline-Method]]).
2. **Occupancy beats pipelining, more often than textbooks admit.** Narrowing a MoE tile from
   BN=128 to BN=64 (and later to 16) — *increasing* redundant weight traffic — was ~1.5–2.7×
   faster because it multiplied the grid and filled the CUs. Double-buffering (the textbook move)
   was implemented, measured, and reverted twice; wavefront specialization lost 1.6×
   ([[Occupancy-Latency-and-the-Grid]]).
3. **The optimization ladder reorders per architecture.** Cross-tile B-reuse: rejected ~2× slower
   on MI300A (occupancy collapse), adopted 26–52% faster on GB10 (an L1TEX lever there, not a DRAM
   lever). Same code, opposite verdict — the counters, not the theory, decide
   ([[Same-Algorithm-Two-Chips]]).
4. **A serial dependency chain is a roof too.** A tiny per-token GEMM ran 278 µs on one CU because
   a length-16384 fp32 accumulation chain dominated; splitting the chain 64 ways gave 10.5×.
   Removing a "redundant" barrier from KDA's recurrence produced a cross-thread race — every
   barrier was a true dependency. And a 5.5 ms MLA decode was *one serial key-walk*: split-K gave
   82× ([[Occupancy-Latency-and-the-Grid]]).
5. **"NaN in the output" usually means "rows nobody wrote."** The worst bugs were never math:
   uninitialized allocator memory (231k NaN survivors under poisoning), a weight-format contract
   mismatch, a Slurm job landing on the wrong GPU generation. The fix is always the same: make the
   oracle impossible to satisfy by accident ([[Debugging-Case-Files]]).

---

## Issue → wiki index

The source repo's issues and PRs are the primary evidence. Key threads mapped to wiki pages:

| Issue | Topic | Wiki page |
|---|---|---|
| #1–#8 | Fused KV layer scatter/gather, P2P run-list gathers, adaptive dispatch | [[Kernel-Catalog]] (comm) |
| #10, #49 | Graph-capturable PP boundary; cross-node transfer | [[Serving-CUDA-Graphs-and-Capture]], [[Kernel-Catalog]] |
| #11–#15 | gfx942 port of CDNA4-only MoE primitives (LDS fill, fp4 dequant, async gate, K16 split) | [[LDS-and-Data-Layout]], [[The-ISA-Level]] |
| #17–#22 | SiTU activation, distributed TP/PP/EP MoE, vLLM integration, orchestration ops | [[Kernel-Catalog]] |
| #19, #27, #36 | RCCL/OFI transport; prepared KV donate/restore | [[Kernel-Catalog]], [[Same-Algorithm-Two-Chips]] |
| #21 | MLA + KDA hybrid attention (Kimi-K3) | [[Kernel-Catalog]] |
| #29, #77, #85 | bf16 GEMM for K3 projections; B-reuse ladder; per-arch config | [[The-Roofline-Method]], [[Same-Algorithm-Two-Chips]] |
| #41, #76 | MoE fused: scratch contract, occupancy, prefill variants | [[The-Optimization-Ladder]], [[Serving-CUDA-Graphs-and-Capture]] |
| #43 | C ABI for HIP compute kernels | [[Numerics-and-Oracle-Contracts]], [[Serving-CUDA-Graphs-and-Capture]] |
| #45, #74 | Serving acceptance; degenerate-output post-mortem | [[Debugging-Case-Files]], [[Numerics-and-Oracle-Contracts]] |
| #51, #56, #57 | DSA sparse attention + MHC (GLM-5.3) on gfx942; unenforced preconditions | [[Kernel-Catalog]], [[Debugging-Case-Files]] |
| #58 | fp8 grouped-GEMM NaN investigation | [[Debugging-Case-Files]] |
| #60–#62 | DSA kpool-cache kernels for SM80; graph-capturable fp8+scale update | [[Kernel-Catalog]], [[Same-Algorithm-Two-Chips]] |
| #63–#70 | GLM-5.3-Flash roadmap: projections, block-FP8, tuning persistence, KDA chunked prefill, stream-safe bindings | [[Kernel-Catalog]], [[Numerics-and-Oracle-Contracts]], [[The-Optimization-Ladder]] |
| #67 | Tuning persistence: reproducibility vs quality | [[Numerics-and-Oracle-Contracts]] |
| #70, #83 | KDA LDS state cache; chunked WY kernel | [[Occupancy-Latency-and-the-Grid]], [[The-Optimization-Ladder]] |
| #74 | Degenerate serving output (weight-format contract) | [[Debugging-Case-Files]] |
| #75 | The performance-audit issue (gaps to speed of light, launch-bound vs SOL doctrine) | [[Kernel-Catalog]], [[The-Roofline-Method]] |
| #76 | MoE prefill occupancy campaign (BN ladder, wavefront-spec dead end) | [[Occupancy-Latency-and-the-Grid]], [[The-Optimization-Ladder]] |
| #77 | Reuse + double-buffer HIP port (measured, rejected) | [[Same-Algorithm-Two-Chips]], [[The-Optimization-Ladder]] |
| #78–#84 | The audit family: moe_align, mhc_pre split, dsa double-buffer, split-K, grid-stride pages | [[Kernel-Catalog]], [[Occupancy-Latency-and-the-Grid]] |
| #79 | mhc_pre serial-chain split + fp32 associativity gates | [[Occupancy-Latency-and-the-Grid]], [[Numerics-and-Oracle-Contracts]] |
| #85 | Per-arch GEMM config (GB10 (32,64) 1.4–2.3× at M≥16) | [[Same-Algorithm-Two-Chips]] |
| #107 → #126 | dsa_topk prefetch ring (honest negative, +7%) → native fp8-MFMA, staging deleted (9×–32×) | [[The-Optimization-Ladder]], [[Kernel-Catalog]] |
| #128, #129, #130 | Megakernel stage landings (Qwen3.5 / DeepSeek-V4 / GLM-5.3) + post-landing hardening sweep | [[The-Compiler-and-Megakernel-Program]] |
| #86–#101 | Compiler op IR: rope, GDN, gemv_fp8, MLA, DSA, MoE, mHC, KDA ops | [[The-Compiler-and-Megakernel-Program]] |
| #102 | Megakernel tracking: Qwen3.5 / DeepSeek-V4 / GLM-5.3 stages | [[The-Compiler-and-Megakernel-Program]] |
| #63–#70 (torch_ops) | Self-validating op contract (`OpNotEligible`), `triton_attn`, vendored vLLM KDA/sparse-MLA | [[Numerics-and-Oracle-Contracts]], [[Kernel-Catalog]] |
| KDA context parallel (`d9e4be2`) | Context-parallel chunked WY prefill (sequence split across ranks) | [[Kernel-Catalog]] (comm) |
