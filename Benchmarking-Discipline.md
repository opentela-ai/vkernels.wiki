# Benchmarking Discipline

> A wrong measurement is worse than no measurement: it selects the wrong kernel and gives it
> confidence. This page is the repo's measurement hygiene, most of it paid for with a bad
> decision first.

## Floors, ceilings, and glitches

| Artifact | Symptom | Rule |
|---|---|---|
| MI300A event-timer floor (~0.5 µs) | tiny kernels report 0 µs → "infinite TFLOP/s" | Print `<res` instead of 0; batch ~2000 launches per sample when a precise number matters |
| GB10 rapid-relaunch glitch | batches ≥160 launches intermittently return 0 ms | Cap the timing loop (~80 iters) + zero-drop chrono fallback ([[Debugging-Case-Files]] case 7) |
| Legacy-event all-zero windows (ROCm 6.3) | whole latency rows vanish | Extrapolate from the scaling law and mark it, or re-batch |
| MI300A APU clock throttle | ±30% node-to-node decode swings | `--setperflevel high` often not permitted; report ratios within one run as primary |

The general shape: **absolute µs are upper bounds; ratios and scalings are the robust signals.**
Every perf doc in the repo carries this caveat block.

## The first sample lies: sync once, then sweep

The classic artifact: a first, unsynchronized launch absorbs allocation/JIT/driver setup, then
reports itself as ~0 latency. The harness pattern that fixed it:

```c
// sync-warmup: run the launch once, sync — first events/allocs never pollute a sample
launch_once(); hipStreamSynchronize(s);
// sweep: start event → N rapid launches → stop event → sync → total/N
```

Results for the fused op sweep: first-launch (no-sync) rows reported **~0 µs** (allocation on
device); sync-warmup rows reported **~1 µs** flat (cached, deserialized launch); single-launch
rows ranged 30–155 µs. The graph path (lazily re-captured per config to keep async
purely device-driven) replayed at ~6 µs and was **below the event-timer floor** — which is why
the eventual per-step recommendation shipped in *per-step* terms with the harness's own
limitations stated, rather than in µs.

## Batched steady-state vs per-launch — pick for the question

- **Batched sweeps** (`bench_moe.hip` pattern) measure throughput: pre-allocated scratch, variant
  order fixed, per-variant loop counts adjusted for the event floor, plus a **do-nothing launch
  as the harness baseline** — the harness itself is a candidate for sub-µs effects (128
  activations in 32 µs ≈ 250 ns/launch overhead measured this way on GB10).
- **Single-launch with sync** measures what serving actually experiences (the 30–155 µs numbers
  above, not the 1 µs number).
- **End-to-end paired variants** when local differences are small: run A then B, same job, same
  seed. The tuning record (`qkv_projection_tuning_metadata`, bench variant orders) exists so
  small deltas can be followed up *paired* rather than trusted from a mean.

## Measure the roof in the same binary, on the same job

Datasheet numbers are for datasheets. The reproducible pattern: every perf table computes
`roof = probe_on_the_same_device()`:

- **Memory roof** = a strided-copy kernel (read+write, big buffer) → measured GB/s. MI300A:
  2868 GB/s HBM, 3219 GB/s L2, 7090 GB/s LDS fill — three *different* copy roofs for three
  levels, and the right one depends on where your kernel's data actually lives.
- **Compute roof** = register-resident MMA loop (no memory traffic) → measured TFLOP/s
  (GB10: 252 TFLOP/s bf16).
- **Copy roof for copy-flavored kernels**: the p2p_kv_donate plan is judged against a plain D2D
  copy kernel (1.46 TB/s payload), not against the HBM read peak — it sits at 94% of the copy
  roof and 100% of the idle-NVLink-pair copy roof. Judged against the read peak it would look
  like 40% — a verdict-killing mislabel ([[The-Roofline-Method]], [[Same-Algorithm-Two-Chips]]).

The GB10 story ([[The-Roofline-Method]]) shows why in-binary probes matter: using the GEMM itself
as the "compute probe" measured the memory roof by accident (8 vs the real 252 TFLOP/s) and made
the kernel look 31× worse than it was. A roof probe must be *incapable* of hitting the other
roof.

And the cached-vs-uncached split for **L2-vs-DRAM** questions: separate prefill (unique pages,
cache-flush warmup per launch → DRAM) from decode (same repeated pages → L2) passes, and *report
the effective cache parameter per pass* (MI300A measured λ ≈ 0.1 prefill, 1.0 decode). A decode
kernel that "loses" to prefill numbers is usually just comparing L2 to DRAM.

## Harness hygiene that pays for itself

The benchmarking reference's checklist, as the repo applies it:

- **Warmup, then time** — a throwaway batch first; never include the first launch in the timed
  window (the §first-sample story).
- **Iteration count from variance, not habit** — keep doubling until `std/mean` settles (<1–2%);
  a fixed 100 iterations is a guess. Time enough that runtime ≥100× the timer granularity.
- **The right clock for the question** — HIP/CUDA events around the device window (+ sync before
  reading), `steady_clock` for host-side and overlap timing. A chrono-around-a-launch number
  measures launch overhead, not the kernel.
- **Record a distribution, not a number** — min (best achievable), median (typical), mean, std
  (reproducibility); the perf docs' tables are medians by convention, with the raw log linked.
- **Same harness for every version** — the only way a step's delta means anything. One job, one
  seed, one byte model ([[The-Optimization-Ladder]] meta-rule 3).
- **Idle-vs-loaded matters for comm**: peer-write H100 numbers were taken under concurrent
  memory-bound compute and labeled as such; the p2p_gather kernel is flat ~210 µs idle *or*
  under load (immune to 4 blocks/SM of competing work) — but you only know that by measuring
  both.

## The counters are the truth; the summary is the rumor

ncu/omniperf episodes that reversed the theory:

- **GB10 "DRAM-bound" GEMM**: summary said memory-bound; counters showed DRAM at 48–58% of roof,
  nothing saturated → *latency-bound*, which is why cp.async overlap won where a "more bandwidth"
  theory predicted a wall.
- **MI300A "reuse" win**: counters showed DRAM bytes unchanged by the reuse schedule → the win
  was L1TEX/register, a *different lever* than named ([[Same-Algorithm-Two-Chips]]).
- **The mislabeled roofline tag**: KDA's bench printed "memory-bound, 0.43 AI" for a kernel that
  had stopped moving those bytes two optimizations ago. Re-derive byte models when the data path
  changes ([[The-Roofline-Method]]).
- **The one-workgroup BLAS dispatch**: the GLM gate GEMV (`[128,4096]`) was attributed 2.483
  ms/token in a profile; the counter probe on the exact shape showed *why* — a single workgroup
  on 228 CUs with ~32× padded FLOPs. It also resolved an attribution puzzle honestly: a fresh
  isolated `[128,4096]` GEMV measures ~6 µs, ×34 layers ×2 sites ≈ 400 µs/token, not 6.5 ms — so
  the in-situ cost lives in the *dispatch path* (strides, launch gaps, attribution), and the
  cheap lever is TunableOp (8–32% recovered), not a better isolated kernel.

### Which profiler, and in what order

The profiling reference's choice matrix, distilled to the repo's practice:

| Tool | Scope | Use it for | AMD↔NVIDIA |
|---|---|---|---|
| **omnitrace** | whole-program timeline | launch gaps, host/device overlap, serial host work | ≈ nsys |
| **omniperf** | single kernel | utilization %, stall reasons, L2 hit rate | ≈ ncu |
| **rocprof** | raw counters | quick `--stats` timing; custom counter sets; the one-workgroup probe | ≈ CUPTI |
| `rocm-smi` / `nvidia-smi` | device state | clocks, throttle, memory — *first*, always | — |

The loop that worked: **state the hypothesis → one counter to test it → fix exactly one named
cause → re-benchmark (not re-profile)**. The benchmark, not the profiler, is the court of
appeal: profiler overhead distorts timing, and a single fix can move the bottleneck to a
different resource (that's expected — re-state the hypothesis and go again).

Counter names worth memorizing (AMD): `MemUnitStalled` (waiting on memory — coalescing/L2 miss),
`LDSBankConflict` (your pad is wrong), `MFMAInsts` vs `VALUInsts` (which unit is actually
working), `FetchSize`/`WriteSize` per request (coalescing quality). The stall reason names the
resource the wavefront is waiting on — read the top one, ignore the dashboard.

Profiling-order heuristic that emerged: **rocm-smi for clocks, one metric per hypothesis
(grid/CUs, DRAM%, unit busy%), and never three counters at once.**

## Environments bite

- **Wrong partition** (mi200 default vs mi300 intent) → garbage that looks like a numerics bug;
  pin `#SBATCH` and fingerprint the device ([[Debugging-Case-Files]] case 3).
- **Stale podman state on a shared node** (`/dev/shm` mknod leftovers after reboot) →
  `exec failed` / OCI runtime errors; needs root scrub + node reboot. When a *known-good* job
  suddenly fails on one node, suspect the node, then the container state, then your code — in
  that order.
- **GLM tuning on python3.11 nodes**: missing `Python.h` (see case 4), missing `packaging`
  module (`GLM_TUNING_PACKAGING_MISSING` → capture the import error and fail *after* recording
  what ran), `rocm-smi --showmemuse` parse failures (documented "not accessible on this cluster"),
  and `ROCM_VERSION`-vs-`HIP_VERSION` validator mismatch (case 9). A harness on a cluster must
  degrade loudly, not mysteriously.
- **Cross-node fabric measurement is topology measurement**: 2-rank ≈ one port (~24 GB/s HDR)
  regardless of protocol ([[Same-Algorithm-Two-Chips]]) — benchmark the *relationship*, not the
  "node bandwidth."

## The audit format that survived (issue #75)

Every kernel in [[Kernel-Catalog]] carries a perf doc with the same skeleton — workload,
environment+job, measured-vs-roof table, **dominant resource**, caveats (clocks, floors,
bench-vs-serving deltas), next lever, reproduce commands, raw log. The discipline:

1. One row per kernel: time, achieved TFLOP/s, achieved GB/s, AI, bound.
2. **"Dominant resource"** and **"next lever"** columns — the table must end in an action.
3. Est-limits *and* kernel-blocked causes listed separately; "1 block" and "sequential-only
   dequant" and "serial-only dots" are *named* limiters, not hidden in an average.
4. Ratios from the same job; absolutes caveated; every number reproducible via the logged script.
