# Debugging Case Files

> The failures that taught the most, and the reusable techniques each one produced. None of these
> were math bugs. All of them looked like math bugs.

## Case 1: The NaN that wasn't a NaN (issue #58)

**Symptom.** Real-checkpoint fp8 A/B produced **NaN NLL on random-token prompts** — but only
sometimes, and only on random prompts. Natural prompts stayed finite. Non-deterministic across
runs.

**The hunt.** One model load captured a bundle of tensors; diagnostics then iterated bundle-only
(no model reload). The NaN was born in the gate_up grouped GEMM — but a pure-torch oracle on the
*same tensors* was finite. Same inputs through the same kernel in a fresh process: clean.

**The smoking gun.** Poison the allocator: free 2 GiB of NaN-filled memory before the call. 231k
NaN values "survived" the kernel. Verdict: **the NaNs were `torch.empty()` garbage underneath
rows the kernel silently never wrote.**

**Root cause.** The tile map repeated each expert's segment *start* across all its row tiles, so
every tile of a multi-tile (hot) expert rewrote the expert's first 64 sorted slots and **slots
beyond the first 64 were written by no one**. Uniform synthetic routing never produces a
multi-tile expert at BM=64 (mean ~14 slots/expert even at T=1024) — only the real model's skewed
routing did. Synthetic parity benches had passed every time.

**Fix + verification.** Per-tile `r0 = seg_start + local*BM`. Post-fix: 0/16.7M mismatches vs
oracle, 5/5 deterministic, poison-clean. Full A/B re-run: NLL random 13.3988 vs bf16 13.4000 (was
NaN); prefill 1.76× faster.

**Techniques to keep:**
- *Allocator poisoning*: fill freed memory with NaNs before the suspect call; any NaN in output
  is now a proven unwritten row.
- *Bundle-only iteration*: pay the model load once, then debug from captured tensors.
- *Skew your synthetic tests*: uniform routing is the worst possible test data for expert-parallel
  code.

## Case 2: Degenerate serving output — "PASS" that wasn't (issues #74, #45)

**Symptom.** The MXFP4 fused-MoE serving backend produced garbage on Kimi-K3 — yet earlier
evidence said PASS.

**The errata.** Scanning raw continuations of every prior `gen_correctness_*.json` (text,
independent of verdict fields) showed the truth: the "PASS"es were **`GEN_CORRECTNESS_SMOKE=1`
non-empty-output checks**, which cannot distinguish coherent text from garbage. The degenerate
serve returned token id 0 — argmax of all-NaN logits — for *every* prompt. A coherent
`capital → Paris` from the same stack with a different backend proved the harness could tell the
difference when asked.

**Root cause (fixed).** A shim registered the vkernels expert class by hijacking the backend
selector for the wrong enum — weights went down the path un-converted, and the serving
weight-format contract was never applied. *(See also the #58 fix for the real format contract.)*

**Techniques to keep:**
- **Smoke checks are not correctness gates.** "Output non-empty" validates nothing about content.
- **The raw text is the honest signal** — read continuations, not verdict fields.
- An acceptance gate must be able to *fail* on the failure mode you care about; test the gate
  against a known-bad input before trusting its passes.

## Case 3: The wrong GPU (issue-63 cross-cutting #1)

**Symptom.** Every DSA correctness shape reported `r=1.000000` — 17/17 "failures."

**Root cause.** The bench scripts had **no `#SBATCH` partition directive**, so a plain `sbatch`
inherited the cluster default `mi200` partition (MI250X/gfx90a) and ran a **gfx942-built binary**
on the wrong GPU generation. Garbage, deterministically.

**Fix.** `#SBATCH --partition=mi300 --gres=gpu:1` in every script; verified with a plain sbatch.

**Technique to keep:** print the *device fingerprint* (name, arch, driver) in every run's first
lines — the ENV section of every harness in this repo exists because of this bug. "Do not equate
imported with selected" applies to GPUs too.

## Case 4: Triton can't JIT because Python.h is missing (torch-ops harness)

**Symptom.** Every GPU test and Triton benchmark dies with
`fatal error: Python.h: No such file or directory` — CPU contract tests pass.

**Root cause.** Compute nodes ship Python 3.11 but no `python3.11-devel`; Triton's AMD backend
JIT-compiles a host helper with `gcc -I/usr/include/python3.11`.

**Fix.** Bootstrap headers from a python-build-standalone tarball into the checkout and
`export CPATH=.../python3.11` — no root, no container, no Triton patch. (Standalone 3.11.16
headers are ABI-compatible with the system 3.11.13 runtime — verified by loading a compiled
extension.)

**Technique to keep:** the harness should *carry its own missing dependencies*; a reproducible
run is part of the deliverable.

## Case 5: A "real defect" that was a test bug (issue-63 #4 → #70)

**Symptom.** The KDA delta-rule forward failed 5 of 6 small chunked configs — `max_abs=inf`,
one `1.2e33`. Looked like a latent kernel defect about to be reused by an optimization.

**Resolution.** Proven a **test bug**, not a kernel defect — after which the LDS optimization
proceeded on a kernel known-correct vs the oracle. The huge `max_abs` (uninitialized memory
growing through a recurrence) was the tell: *infinity-shaped failures usually mean memory nobody
wrote, not arithmetic that overflowed.*

## Case 6: The barrier that wasn't redundant (KDA 4→3)

**Symptom.** A "dead" `__syncthreads` looked removable by a same-thread dependency argument.
Removing it: **5 of 6 configs fail** with clean, systematic `max_rel ≈ 1.4–2.0`.

**Root cause.** GATE-(t+1) on thread A *writes* a state element while OUTPUT-(t) on thread B is
still *reading* that row. The post-OUTPUT barrier is a **true cross-thread dependency**; the
same-thread argument only covered the same-thread write.

**Technique to keep:** before deleting a barrier, enumerate the *cross-thread* reads that span
it. Then run the experiment anyway — on shapes where the race is *not* masked by serialization
(it was worst at grid ≤ 4; high-H masked it). Negative results deserve the same rigor as
positive ones: the experiment, the shapes, and the verdict are written down in the docs so nobody
re-litigates it.

## Case 7: The timer that returned zero (GB10)

**Symptom.** Batches of ≳160 rapid re-launches intermittently returned `cudaEventElapsedTime`
`ms == 0` → `inf TFLOP/s` rows, on shapes that ran fine standalone.

**Resolution.** Root cause was batch size, not the kernel (outputs were correct for all
"failing" shapes). Cap the timing loop at 80 iters; keep a zero-drop + chrono fallback as a
backstop. Verified across 3 runs, zero spurious rows. *(MI300A has a cousin: sub-µs kernels fall
below the ~0.5 µs event floor — batch them or print `<res`. See
[[Benchmarking-Discipline]].)*

## Case 8: The register allocator and the inline asm

**Symptom.** MFMA accumulators corrupted (60 instead of 64 after 4 chained steps) and blocks
>64 threads faulted on gfx90a — with the pinned-VGPR `__asm__ __volatile__` MFMA wrapper.

**Resolution.** The compiler's register tracking breaks across ROCm versions with named-register
asm in loops. The fused kernels call the **clang builtin** `__builtin_amdgcn_mfma_*` directly:
reliable across versions, keeps register allocation correct. Keep the asm form as a standalone
primitive/reference only.

**Technique to keep:** when a "numerics" bug appears only in optimized builds or specific thread
counts, suspect the compiler/asm contract before the math.

## Case 9: The validator name that rejected every real artifact (issue-63 #67)

**Symptom.** The frozen-tuning loader rejected *every* genuine TunableOp CSV.

**Root cause.** The loader required a validator named `ROCM_VERSION`; PyTorch actually emits
`HIP_VERSION`. One string, total rejection. Fixed + regression test with a job-shaped artifact.

**Technique to keep:** validate your validator against a *real* artifact, not just synthetic
fixtures — the synthetic ones inherit your wrong assumptions.

## Case 10: The overflow that masqueraded as OOM (issue #86-adjacent)

**Symptom.** Bench at K3 shapes threw `std::length_error` or spurious `hipMalloc: out of memory`.

**Root cause.** Buffer sizes computed in **`int`**: 61.9 GB wraps negative, then converts to a
nonsense `size_t`. Fixed by computing sizes in `size_t` from the start. After the fix, shapes
that "didn't fit" ran cleanly — and the *real* limit (a fault at ispp ≥ 4096, issue #86) finally
became visible and investigable.

## Case 11: The grid that never launched (mhc "1 block on 228 CUs")

Not a crash — the worst kind of bug, one that **pays its rent on every decode step**: the pre
kernel launched one block per token, so decode sat on 1 of 304 CUs at 0.1% of HBM (issue #79).
No error, no warning, 278 µs/layer. Caught by the roofline audit habit: *when utilization is far
below every roof, count the blocks* ([[Occupancy-Latency-and-the-Grid]]).

## Case 12: The JIT that silently can't (tilelang on gfx942)

**Symptom.** The tilelang-based MLA/attention baseline — a plausible competitor on paper — aborts
at runtime on gfx942: its generated kernel wants more dynamic shared memory than the platform
exposes on this stack (the generated config exceeds the device's shared-memory cap; the
mitigation path, halving `hidden_block` 256→128, trades away the performance that justified the
port).

**Why it matters beyond one tool.** This is one of the *reasons vkernels exists*: the standard
baseline stack (tilelang, xkernels' Triton backend — which SIGSEGVs under ROCm 6.2.4 on both
gfx90a and gfx942) cannot run on the primary target. Consequences for measurement honesty:

- On gfx942, "delta to baseline" is **n/a by construction**; the honest comparison is against the
  roofline and against structure-matched reimplementations (e.g. the fused vs materialized GEMV
  pair), not against a competitor that won't launch.
- A tool that fails to JIT on your target is not "slow", it is **absent** — and absent baselines
  must be declared, not silently skipped, or every table built on them is unverifiable.
- Same family, different tool: **FlyDSL** (the ROCm DSL) ran but was *numerically wrong* at D=256
  and moved ~2.7× fewer bytes/second than the split DSA kernel at the same decode pattern.
  A baseline can be present, fast, and wrong — check its oracle before citing it.

**Technique to keep:** before benchmarking *against* a third-party kernel, run it through *your*
correctness harness first. A baseline that fails your oracle is not a baseline.

## Case 13: The partition that fixed itself (and the harness that didn't)

A companion to case 3 worth its own entry because it's about *time*, not correctness: the
`run_moe_aux_correct_mi300.sh` harness required a 20.8 GB container image (`vkernels-full-v2.tar`)
that later stopped existing on the cluster — the harness rotted while the code stayed healthy.
Environments are dependencies with expiry dates. The fix pattern: harnesses bootstrap what they
need (like case 4's Python.h) and their runners carry `#SBATCH` directives (case 3), ENV
fingerprints, and *no references to mutable cluster state*. A reproducible run is part of the
deliverable — this page and [[Benchmarking-Discipline]] keep saying it because it keeps being
true.

---

## The meta-techniques

| Technique | One-liner | Used in |
|---|---|---|
| Allocator poisoning | Fill freed memory with NaNs; output NaNs become proven unwritten rows | #58 |
| Bundle-only debugging | Capture tensors once, iterate without the model | #58 |
| Skewed synthetic routing | Uniform routing hides multi-tile experts; skew finds them | #58 |
| Read the raw text | Continuations, not verdict fields | #74/#45 |
| Device fingerprint first | Print GPU name/arch/driver in every run | #63 mislanding |
| Gate-the-gate | Test your correctness gate against known-bad input | #74 |
| Infinity = unwritten memory | inf/NaN-shaped failures → look for rows nobody wrote | #63#4, #58 |
| One-hot matrices | Verify fragment layouts empirically: one-hot in, identity out | MFMA C-layout |
| Poison + replay for capture bugs | Graph replay against recycled allocator memory faults loudly | [[Serving-CUDA-Graphs-and-Capture]] |
| Oracle-check your baselines | A third-party kernel must pass your correctness harness before it may appear in a table | tilelang/FlyDSL |
| Declare absent baselines | "n/a by construction" is honest; silently skipped is not | gfx942 Triton/tilelang |
| Negative results, written down | 3-barrier race, parallel dots, ws-split, reuse-on-gfx942, sB-pad revert — all documented to stop retries | throughout |
