# Serving, CUDA Graphs, and Capture

> Serving an LLM is a real-time system with a per-token deadline. The kernels matter less than
> the *contracts* around them: capture-safety, scratch ownership, decode-vs-prefill regimes, and
> launch discipline.

## The graph-capture rules (learned the hard way)

CUDA/HIP graph capture records a launch sequence and replays it with **no host participation**.
Everything in this section exists because something violated that.

### Rule 1 — Fresh allocations break replay

A ctypes wrapper doing `torch.empty()` per call **faults under graph replay**: the fresh
caching-allocator storage is not replay-stable, so on replay the captured kernel dereferences
memory the allocator has recycled (`Memory access fault by GPU node-X`). The fix is structural:
**`CaptureSafeScratch`** sizes each `(device, key)` buffer once — on the eager warmup run, before
capture — and slices into it forever, refusing to grow while a capture session is active.

> Scratch is a *deployment* input, like weights. Allocate once, own it, reuse it. (Issue #41: a
> 61-layer model that allocated per call paid 122 allocator round-trips per token even *without*
> capture.)

### Rule 2 — Legacy stream 0 cannot be captured

The HIP DSA/MHC/KDA wrapper launches on the legacy default stream and **explicitly refuses graph
capture** (`is_current_stream_capturing()` → raise). That is the correct behavior for a kernel
that can't be captured: fail loudly during the warmup, never silently mid-serve. The refusal is
tested to fire *inside* an active capture.

### Rule 3 — Host work inside a captured segment deadlocks

The pipeline-parallel boundary bug: a captured `recv` waits forever for a host `send` the graph
never runs. The fix pattern (issue #10) is **eager break**:

```
graph.end();        // close the captured segment BEFORE the boundary
channel.send/recv(); // host progress, never captured
graph.begin();      // open the next segment AFTER the boundary
```

and for device-adjacent hops, a **capturable device path**: same-node = one peer-copy *kernel*
(not `cudaMemcpyAsync` D2D, which is **not** capturable cross-device on Hopper/CUDA 13 — a kernel
reading peer UVA is); cross-node = `ncclSend`/`ncclRecv` in-graph. Measured (4×H100 NVL): a
captured boundary round trip replays in a single ~3.3 µs `cudaGraphLaunch`,
payload-independent, vs ~5.5 µs eager re-enqueue — a 1.6–1.7× host-launch reduction, and the
PP>1 case holds one graph across both boundaries with no deadlock.

### Rule 4 — Warm up before capture, tune before capture, and make tuning replay-stable

- The Triton operators **refuse cold capture**: autotuning must complete eagerly, per device and
  shape, before capture begins.
- TunableOp state is **process-global and thread-unsafe**; loaded results persist; a captured
  graph keeps its baked choices forever. Serving rule: configure once at startup, single-threaded,
  before any capture; serialize against other BLAS work.
- Frozen artifacts are validated (arch, versions, source fingerprints) and fail loudly on
  mismatch — see [[Numerics-and-Oracle-Contracts]] §gates.

## Decode vs prefill: two regimes, two kernels

The single most consequential serving distinction. The same math has different optimal shapes:

| | Decode (M=1–64) | Prefill (M=128–8192) |
|---|---|---|
| Binding limit | grid size, serial chains, launch overhead | bandwidth, dequant ALU, occupancy |
| MoE tile | BM=16, 64 threads | BM=64 (later 16-wide N tiles), 256 threads |
| KDA kernel | cooperative per-token (LDS-resident state) | chunked WY (1.95–3.9× at S≥512) |
| MoE prefill crossover | — | wins from M≥512 (was M≥256 on gfx90a) |
| Pathology | padding waste: M=1 routes 6 rows into 96 padded rows | A-tile re-reads grow as 1/kBN |

Consequences:

- **Decode latency scales with routed experts, not tokens** (per-expert 16-row padding). A
  padding-aware launch is the known remaining lever for small M.
- **The regime switch must be explicit** (`block_size` 16 vs 64; `split_kv` = 1 vs
  `min(ceil(sqrt(2·topk)), topk)`), and measured — the naive "indexer floor formula" for split_kv
  was 5–6× off the measured optimum.
- **Accept decode noise**: MI300A APU clocks throttle under sustained load — decode timings swing
  ±30% across nodes; ratios within one run are the trustworthy currency
  ([[Benchmarking-Discipline]]).

## The end-to-end evidence: capture in production numbers

The graph-capture rules are not theory — the repo has the serving datapoints:

| Workload | Hardware | Metric | Eager | Captured (breakable cudagraph) |
|---|---|---|---:|---:|
| Kimi-K3 PP3/TP8 dummy | 6× MI300A | aggregate tok/s | 25.3 | **35.2 (1.39×)** |
| | | p50 latency | 92.0 s | **62.5 s** |
| PP boundary replay | 4× H100 NVL | per-boundary host cost | ~5.5 µs | **~3.3 µs, payload-independent** |
| Host coordination, KV boundary | 4× H100 NVL | relative | 19× | **618× fewer syncs** |

Two honest footnotes from the K3 profile ([[Kernel-Catalog]]): the 1.39× is entirely the captured
non-MoE graph — the MoE region is *unchanged* because it is gated by a **host sync
(`topk_ids.cpu()`) that consumes 97–100% of the MoE step** on PP0. The named fix is a device-side
`moe_align_block_size` (removing the sync) — capture amplifies whatever the host was doing, and
if the host was the bottleneck, capture just makes the idling cheaper. Second: p50 *latency*
improved more than throughput (92→62.5 s) — removing per-step host work helps tail latency more
than steady-state rate, which matters for serving SLOs.

## The decode stack, assembled

What a single decode token touches on GLM-5.3-Flash / Kimi-K3 (see [[Kernel-Catalog]] for
numbers): projections (tuned BLAS/TunableOp or Triton GEMV) → sparse-attention indexer (paged
gated logits, fp8) → split-key sparse forward → mHC pre/post → KDA/delta-rule update (or chunked
WY in prefill) → fused MoE (inline-dequant grouped GEMM ×2 + SwiGLU + atomicAdd combine) —
with the fp8 block-GEMV decode path (fused 1.88–2.11× vs materialize-then-GEMV steady-state)
behind a dispatch gate that itself had a launch-crashing bug (69e3bdf) worth its own
[[Debugging-Case-Files]] mention.

And the launch-overhead endgame: the **megakernel program** (issues #86–#102) compiles whole
decode steps — MLA, DSA, MoE, mHC, GDN/KDA recurrences — into **one persistent launch** from an
op IR: slot-table indirection for paged caches, per-row lengths, grid barriers between phases,
schedule-driven codegen. Stage 1–3 (Qwen3.5, DeepSeek-V4, GLM-5.3-Flash) validated whole-step
numerics at 2.4e-15 against fp64 mirrors — with the fp64-mirror technique
([[Numerics-and-Oracle-Contracts]]) doing the heavy lifting.

## Integration checklist for a new kernel

1. **CPU oracle first** (always compiled), host tests including a naive-vs-optimized cross-check.
2. **Caller-owned scratch**, zero per-call allocation, documented zero-init contracts
   (`out` must be zeroed for atomicAdd combine; zero-first is safer than trusting the caller).
3. **Explicit backend selection + logged fallback reasons**; never recover from a partial launch
   by silently continuing.
4. **Stream-safe ABI**: explicit stream parameter, no relaunch on stream 0, refuse capture rather
   than mis-capture. The HIP DSA/MHC/KDA wrapper is the worked example: capture refusal is
   *verified to fire* inside an active capture, eager execution verified on non-default streams
   and non-current devices — while the explicit-stream ABI that would *enable* capture remains
   the open item (issue #69). "Correct but incapable of capture" is a legitimate, declarable
   state; "silently uncapturable" is not.
5. **Regime selector** (decode vs prefill tile/kernel) measured, not guessed.
6. **Reproducible on-cluster runner** with `#SBATCH` partition pinned ([[Debugging-Case-Files]]
   case 3) and an ENV fingerprint.
7. **Acceptance = correctness gate + perf gate + quality gate**, in that order, with the quality
   gate able to veto ([[Numerics-and-Oracle-Contracts]]).
8. **Per-backend precision policies are contracts too**: the HIP mHC pre-GEMM path computes raw
   and rescales after; the Triton path normalizes and rounds BF16 *before* projection. Both are
   correct; they are not interchangeable, and the wrapper must record which one ran. The
   `_fn_f32` kernel cache must invalidate on device change *and* weight replacement — cache
   keys are part of the numerics surface (issue #69 findings).
9. **Retune after stack changes**: a captured graph bakes tuning choices; a new torch/Triton/
   ROCm version can invalidate them. Tuning cached in-process must be re-derived when the stack
   fingerprint changes — same rule as the frozen-artifact validators.
