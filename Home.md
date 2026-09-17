# vkernels Wiki — How to Program GPUs (Lessons from Production LLM Kernels)

This wiki distills what the [vkernels](https://github.com/opentela-ai/vkernels) project learned
writing hand-tuned GPU kernels for large-language-model serving — MLA/linear attention, sparse
attention, fused MoE, dense GEMM, and cross-node KV transfers — on **AMD CDNA** (MI300A/MI250X),
**NVIDIA** (GB10, H100), and the fabrics between machines.

It is not documentation of the code. It is the **knowledge**: the methods that worked, the
intuition that turned out to be wrong, the bugs that cost days, and the measurements that settle
arguments. Every claim traces back to a measured number in the repo (issue numbers and job IDs are
cited where they matter).

**The one-sentence version:** *name the binding resource, attack only that, measure everything,
and keep a CPU oracle that defines "correct."*

---

## Map of the wiki

| Page | What it covers |
|---|---|
| [[A-Field-Guide-to-the-Hardware]] | The chips (MI300A/MI250X, GB10, H100/B200), the vocabulary map (CU vs SM, wavefront vs warp, LDS vs SMEM), and the numbers that matter. |
| [[The-Roofline-Method]] | How to classify a kernel *before* optimizing it: arithmetic intensity, ridge points, measured vs assumed roofs, sanity checks. |
| [[The-Optimization-Ladder]] | The ordered sequence of mechanisms that gets a kernel from naive to near-roof — each rung illustrated with a real measured win or loss from this repo. |
| [[Occupancy-Latency-and-the-Grid]] | The most counter-intuitive family of findings: more blocks usually beats deeper pipelines; some kernels are bound by *serial latency*, not bandwidth or compute. |
| [[Same-Algorithm-Two-Chips]] | Cross-architecture lessons: the same kernel on MI300A vs GB10 vs MI250X reorders the optimization ladder; cross-node fabric caps. |
| [[Numerics-and-Oracle-Contracts]] | The two-implementation model (CPU oracle + device kernel), round-to-nearest-even, FP64-direct oracles, base-2 softmax, determinism and gates. |
| [[LDS-and-Data-Layout]] | Shared-memory bank conflicts and the stride tricks that fix them, vectorized loads, matrix-core fragment layouts, and inline fp4 dequantization. |
| [[Serving-CUDA-Graphs-and-Capture]] | CUDA/HIP graph capture rules, capture-safe scratch, decode-vs-prefill regimes, and the megakernel program. |
| [[Debugging-Case-Files]] | The war stories: NaNs that weren't NaNs, garbage from the wrong GPU, silent JIT failures, timer glitches — and the techniques that caught each. |
| [[Benchmarking-Discipline]] | Event-timer floors, node-to-node noise, batching strategies, in-binary roof probes, and how a "measurement" can lie. |
| [[Kernel-Catalog]] | Per-kernel tour: MLA, KDA, DSA, MHC, fused MoE, bf16 GEMM, comm primitives — headline numbers and the lesson each one teaches. |

## Reading paths

- **"I'm about to write a GPU kernel."** → [[The-Roofline-Method]] → [[The-Optimization-Ladder]] → [[LDS-and-Data-Layout]].
- **"My kernel is 100× off the roof and I don't know why."** → [[Occupancy-Latency-and-the-Grid]] first, then [[The-Roofline-Method]].
- **"We're porting to a new GPU."** → [[Same-Algorithm-Two-Chips]] — the ladder itself reorders per chip.
- **"The output is garbage / NaN / wrong only in serving."** → [[Debugging-Case-Files]] → [[Numerics-and-Oracle-Contracts]].
- **"I'm wiring kernels into a serving stack (vLLM/sglang)."** → [[Serving-CUDA-Graphs-and-Capture]].
- **"Just give me the numbers."** → [[Kernel-Catalog]].

## The five findings worth remembering

1. **45% is the real bandwidth roof, not 100%.** A two-phase tiled GEMM (load → sync → compute)
   idles the memory bus during compute; MI300A's 5300 GB/s HBM delivers ~2400 GB/s effective.
   Roofline projections that assume peak bandwidth are 2.2× optimistic ([[The-Roofline-Method]]).
2. **Occupancy beats pipelining, more often than textbooks admit.** Narrowing a MoE tile from
   BN=128 to BN=64 (and later to 16) — *increasing* redundant weight traffic — was ~1.5–2.7×
   faster because it quadrupled the grid and filled the CUs. Double-buffering (the textbook move)
   was implemented, measured, and reverted twice ([[Occupancy-Latency-and-the-Grid]]).
3. **The optimization ladder reorders per architecture.** Cross-tile B-reuse: rejected 2× slower
   on MI300A (occupancy collapse), adopted 26–52% faster on GB10 (an L1TEX lever there, not a DRAM
   lever). Same code, opposite verdict — the counters, not the theory, decide
   ([[Same-Algorithm-Two-Chips]]).
4. **A serial dependency chain is a roof too.** A tiny per-token GEMM ran 278 µs on one CU because
   a length-16384 fp32 accumulation chain dominated; splitting the chain 64 ways gave 10.5×.
   Removing a "redundant" barrier from KDA's recurrence produced a cross-thread race — every
   barrier was a true dependency ([[Occupancy-Latency-and-the-Grid]]).
5. **"NaN in the output" usually means "rows nobody wrote."** The worst bugs were never math:
   uninitialized allocator memory, a weight-format contract mismatch, a Slurm job landing on the
   wrong GPU generation. The fix is always the same: make the oracle impossible to satisfy by
   accident ([[Debugging-Case-Files]]).

---

## Issue → wiki index

The source repo's issues and PRs are the primary evidence. Key threads mapped to wiki pages:

| Issue | Topic | Wiki page |
|---|---|---|
| #11–#15 | gfx942 port of CDNA4-only MoE primitives (LDS fill, fp4 dequant, async gate, K16 split) | [[Kernel-Catalog]], [[LDS-and-Data-Layout]] |
| #21 | MLA + KDA hybrid attention (Kimi-K3) | [[Kernel-Catalog]] |
| #29, #77, #85 | bf16 GEMM for K3 projections; B-reuse ladder; per-arch config | [[The-Roofline-Method]], [[Same-Algorithm-Two-Chips]], [[The-Optimization-Ladder]] |
| #41, #76 | MoE fused: scratch contract, occupancy, prefill variants | [[The-Optimization-Ladder]], [[Occupancy-Latency-and-the-Grid]], [[Serving-CUDA-Graphs-and-Capture]] |
| #45, #74 | Serving acceptance; degenerate-output post-mortem | [[Debugging-Case-Files]], [[Numerics-and-Oracle-Contracts]] |
| #49, #10 | Cross-node KV transfer; graph-capturable PP boundary | [[Kernel-Catalog]], [[Serving-CUDA-Graphs-and-Capture]], [[Same-Algorithm-Two-Chips]] |
| #51, #56, #57 | DSA sparse attention + MHC (GLM-5.3) on gfx942 | [[Kernel-Catalog]] |
| #58 | fp8 grouped-GEMM NaN investigation | [[Debugging-Case-Files]] |
| #63–#70 | GLM-5.3-Flash roadmap: projections, KDA chunked prefill, tuning persistence | [[Kernel-Catalog]], [[Numerics-and-Oracle-Contracts]] |
| #64 (issue-63) | GLM block-FP8 expert GEMV; decode stack | [[Kernel-Catalog]] |
| #70, #83 | KDA LDS state cache; chunked WY kernel | [[Occupancy-Latency-and-the-Grid]], [[The-Optimization-Ladder]] |
| #79 | mhc_pre serial-chain split + fp32 associativity gates | [[Occupancy-Latency-and-the-Grid]], [[Numerics-and-Oracle-Contracts]] |
| #75, #78–#84 | The performance-audit issue family (gaps to speed of light) | [[Kernel-Catalog]] |
| #86–#102 | Compiler/megakernel program (op IR → single-launch decode) | [[Serving-CUDA-Graphs-and-Capture]] |
