# Numerics and Oracle Contracts

> A GPU kernel is only as trustworthy as the reference that defines "correct." This page is the
> repo's numerics playbook: the two-implementation model, the rounding rules, the gates, and the
> ways floating point will surprise you anyway.

## The two-implementation model

Every kernel ships as a pair:

| Layer | Role | Always compiled? |
|---|---|---|
| **CPU reference** (`*.cpp`) | The **oracle** — plain fp32 math, readable, runs in host CI with no GPU | Yes |
| **Device kernel** (`*.hip` / `.cu`) | The fast path, validated against the oracle | Only where a toolchain exists |

Rules that make this work:

- The CPU oracle is *the same arithmetic* as the kernel, not a different formulation: e.g.
  `gemm_bf16_cpu` is a per-output fp32 dot with the same single round-to-nearest-even bf16 store
  the device epilogue uses — which makes it mathematically identical to torch's CPU bf16 matmul.
- Host unit tests cross-check the *algorithmic refactor* against a *naive* second reference
  (chunked vs naive delta-rule at K3 head shapes) — so the chunked optimization is validated even
  on GPU-less CI.
- Device-vs-oracle tolerance is explicit per path: bf16-storage paths get `max_rel < 2e-2`
  (or ~1e-2); fp32-storage paths get ~2e-5; decode GEMV vs oracle hit 7.5e-3 (one bf16 ulp at
  output scale). A tolerance you can't explain is a bug you haven't met yet.
- The GLM fp8 GEMV's oracle cross-check is deliberately multi-layered: 8/8 configs vs the CPU
  oracle *including* the SEGS-template instantiations and the generic odd-segment path (K=1152),
  plus a GPU-vs-CPU oracle sweep on the MoE fused primitive (cpu-rel 0.0015–0.029 at M=1/2/4)
  and a **bit-exact** host dequant A/B (7.34 M bf16 values across 1792 tiles, LUT vs reference:
  zero mismatches). "Bit-exact" is achievable when both sides run the same integer LUT — and it
  is the strongest evidence type there is; use it whenever the op permits.
- The megakernel program extends the model to *whole steps*: an fp64 mirror of the entire decode
  step is the oracle, and the compiled kernel must match at mirror precision (2.4e-15 on logits)
  with every persistent state pool evolving identically ([[The-Compiler-and-Megakernel-Program]]).

## Rounding rules that matter

### bf16 = round-to-nearest-even, once

```cpp
uint16_t f32bits_to_bf16(uint32_t bits) {
    uint32_t lsb = (bits >> 16) & 1;
    bits += 0x7FFFu + lsb;      // half-ULP + tie-break to even
    return bits >> 16;
}
```

The "once" is the contract: **fuse so each value rounds once**. The fused MoE keeps gate and up
accumulators across the whole K-loop and rounds the SwiGLU product once in the epilogue — a
split 3-kernel pipeline introduced a *second* rounding of the intermediate and no longer matched
the oracle. Fusing was a correctness requirement before it was a performance one.

### The double-rounding trap → the FP64-direct oracle

Torch's `float64 → float32 → bfloat16` chain **double-rounds near midpoints**: a value just below
a bf16 midpoint can round up to the midpoint in fp32, then up again — while direct RNE from fp64
rounds down. The repo's quality oracle rounds **once, from the FP64 bit pattern** (`bf16_round_fp64`),
and the test suite includes constructed witnesses where the two paths disagree. If your quality
gate compares against a double-rounded reference, your gate is measuring the reference's bug.

### Explicit FMA on *both* sides (the `-ffp-contract` trap)

The mhc_pre split (issue #79) hit a classic gfx942 residual: device two-rounding
(`contract(off)`) vs oracle one-rounding FMA disagreed at ~1e-5. Fix: an **explicit single-rounding
`fmaf` on the device *and* `std::fma` in the oracle** — agreement no longer depends on either
compiler's implicit contraction mode. Never let a numerics contract rest on compiler flags.

### Base-2 softmax (the log2 trick)

FlashAttention-style numerics expressed in base 2: `sm_scale = (1/√d)·log2(e)`, weights
`w = 2^(score − lse)`, splits combined as `w_s = 2^(lse_s − max)`. Masked keys → weight 0;
all-masked row → output 0, lse = −inf. Same math, cheaper exponent handling, and the split/merge
algebra becomes trivial.

### Overflow by contract: the WY form's fine print

The KDA chunked WY derivation is arranged so **every `exp()` argument is ≤ 0** (products of gates
in (0,1]) — no overflow, graceful underflow. But the explicit `Ainv` form has a hidden contract:
**k must be L2-normalized**. By Cauchy–Schwarz, normalized k keeps `|M| ≤ 1` and `Ainv` bounded;
with unnormalized k, `Ainv` entries grow like `|M|^(chunk−1)` and **overflow at chunk=64**
(measured 1e14; the forward-substitution form is immune). The contract is encoded in both the CPU
test and the GPU test. Numerics contracts belong in tests, not comments.

### E4M3FN NaN encodings are a documented asymmetry

GLM block-FP8 GEMV: the NaN encodings (0x7F/0xFF) decode to NaN in the CPU oracle and to ±480
through the GPU's branchless path — documented, and never present in real weights. When two
decode paths *must* differ, document it at the contract level; otherwise the first garbage-weight
test will read as a kernel bug.

### E4M3FN vs E4M3FNUZ: two dialects of "fp8", not one

"E4M3" is a bit layout, not a numeric format — the exponent bias and NaN convention are part of
the *dialect*, and the two vendors standardized on different ones:

| | **e4m3fn** (NVIDIA / OCP) | **e4m3fnuz** (AMD / ROCm) |
|---|---|---|
| Exponent bias | **7** | **8** |
| Max finite | **448** = 1.75·2⁸ (0x7E) | **240** = 1.875·2⁷ (0x7F) |
| Min normal | 2⁻⁶ | 2⁻⁷ |
| Min subnormal | 2⁻⁹ | 2⁻¹⁰ |
| Infinities | none (that's the "fn") | none |
| NaN | S.1111.111 → 0x7F / 0xFF | **0x80 only** |
| Negative zero | yes (0x80) | none — zero is unsigned (0x00 only) |
| Names | CUDA `__nv_fp8_e4m3`, torch `float8_e4m3fn`, Triton `tl.float8e4nv` | HIP `__hip_fp8_e4m3_fnuz`, torch `float8_e4m3fnuz`, Triton `tl.float8e4b8` |

The consequences we care about, in contract form:

- **The same byte decodes to different values.** fnuz's bias is one larger, so every byte
  decodes to (roughly) half the fn value — 0x01 is the min subnormal 2⁻⁹ under fn but 2⁻¹⁰·(1/8)
  under fnuz rules. **Never memcpy fp8 payloads across the boundary.** Converting a checkpoint is
  decode (bias 7) → clamp ±240 → re-encode (bias 8), done once, loudly.
- **Every shipped FP8 checkpoint is e4m3fn.** The OCP/TransformerEngine/torch ecosystem standard
  is fn; that's what DeepSeek/GLM/Qwen FP8 weights contain. The ROCm serving stack (aiter,
  hipBLASLt, torch on gfx942) consumes **fnuz** — so any weight crossing from checkpoint to AMD
  GEMM passes through an explicit convert, not a view.
- **Scales are dialect-bound.** A per-block scale is derived from the format's max (`absmax/448`
  vs `absmax/240`); a fn scale reused on fnuz clips large values at 240, a fnuz scale reused on
  fn wastes 1.87× of range. Rescale factors travel with the bytes or get recomputed — copying
  them across is a silent 2×-ish corruption with no NaN to warn you.
- **NaN sentinels differ by construction.** fn tests NaN as 0x7F/0xFF; fnuz has exactly one NaN
  code, 0x80 — which under *fn* rules decodes to a large finite value. A byte-level "is this NaN"
  check is therefore itself dialect-bound; the safest check is always decode-then-compare.
- **Triton makes the trap compile-time-adjacent.** `tl.float8e4nv` and `tl.float8e4b8` are
  explicit dtype names; a kernel hardcoding one either fails to build on the other vendor or —
  if the name exists in both backends with different meanings — quantizes with the wrong max.
  Branch the dtype selection on the target, as with every other per-arch config.
- **Hardware agrees with the software dialect on gfx942**: the packed fp8 MFMA path consumes
  fnuz natively; fn inputs must go through convert instructions first. When we delete a dequant
  by feeding fp8 straight to MFMA (the #126 lesson), the operand must already be fnuz on AMD —
  the checkpoint's fn bytes have been converted upstream, and the convert is where the ±240
  clamp lives.

Rule of thumb: **fp8 has a vendor sign bit on the semantics, not just the name.** Write the
expected bias, max, and NaN code into the oracle contract per target — the same discipline as
the documented 0x7F/0xFF asymmetry above, generalized to the whole format.

[![FP8 dialects animation](animations/media/FP8Dialects.png)](animations/media/FP8Dialects.mp4)
*▶ Animation: the two byte layouts side by side, and byte 0x01 decoding to 2⁻⁹ (fn) vs 2⁻¹⁰
(fnuz) — same bytes, different numbers. (click to play)*

## Determinism

- **`atomicAdd` combine is order-nondeterministic** — the fused-MoE down-combine sums ~16 expert
  terms per token in arbitrary order; ~1e-5 wobble on values with rms ~27. The big-shape test
  deliberately admits it (and prints a `[determinism] NON-DETERMINISTIC (race)` marker so nobody
  "fixes" it by accident). If a consumer needs bitwise-stable outputs, the combine must become a
  deterministic reduction — that's a design change, not a flag.
- **Split-K with fixed-order partial reduce** is the deterministic alternative: fp32 partials +
  a fixed-order combine, used by both the GLM fp8 GEMV and the Triton projections.
- **Triton autotune pollutes outputs**: tuning trials with a larger SPLITK write partial slots
  the winning smaller-SPLITK config never rewrites — the reduce then sums stale trial data. Fix:
  zero the partial buffer after tuning, before the cached launch. And a kernel must never zero
  partial slots owned by *concurrently running* programs — only a launcher-side pre-launch memset
  is safe. (Both encoded in `glm_projection`'s tests.)

## Quality gates (issue #67)

Frozen tuning artifacts are deployment inputs, not benchmark exhaust. The framework:

- **Manifest sidecar**: CSV sha256, validators (device arch, CU count, torch/HIP versions),
  per-shape choices **including `Default` winners**, and source fingerprints. Any mismatch → load
  raises. Failure is loud; nothing is downgraded to a warning.
- **Recording ≠ promoting**: a `Default` autotuner winner is *recorded* (reproducibility) but can
  be *rejected* for promotion (quality) via `accept_default=False`. The original loader that
  rejected `Default` outright made the feature unconfigurable whenever the (nondeterministic)
  autotuner chose Default for M=1 — conflating the two concerns.
- **Declared-before-evaluation gates** (QKV): `max_abs/rel ≤ 0.008` vs the FP64-direct oracle,
  argmax agreement ≥ 0.95 (as **actual argmax IDs with margins**, never top-k tie order),
  reference-repeat identical, model NLL regression ≤ 0.005 — the NLL gate fails closed until a
  held-out measurement is supplied.
- **Perf-only reports are stamped** "not claimed — performance-only measurement." A fast kernel
  that hasn't passed quality gates is not a candidate; the speedup number doesn't vote.

Two implementation lessons from hardening the loader on real hardware (issue #63 investigation):

- **The validator-name bug**: the loader required a `ROCM_VERSION` validator, but PyTorch's
  `torch.cuda.tunable.write_file` emits `HIP_VERSION` — so it rejected *every* genuine artifact.
  Found only by running the real pipeline end-to-end on beverin (job 628932) and fixed with a
  regression test built from the real CSV schema. Test the *real* artifact format, not your
  memory of it.
- **The autotuner is nondeterministic across runs**: job 628932 picked a RocBLAS gemm for M=1;
  a re-run picked `Default` for M=1 and the gemm for M=2. Any contract that assumes the tuner's
  choice is stable — including "reject Default" — is standing on sand; record the choice and gate
  promotion separately.

And the tuning-persistence boundary condition: TunableOp settings are **process-global and
declared thread-unsafe for concurrent tuning**, so the frozen path must toggle settings under a
serialized-inference assumption and refuse graph capture. Concurrency and capture-invalidation
remain open acceptance items — declared, not hand-waved.

## When the gate binds, not the kernel

The issue-#79 endgame: NSLICE=64 gave 10.5× but ~1.1e-4 associativity drift — which is *exactly
the oracle's own fp32 deviation from the exact sum* on that row. Under the unchanged 1e-4
oracle-chain gate, only NSLICE=8 (4×) passed, with thin margin, and the margin was seed-dependent.
The honest conclusions:

1. A gate tighter than the reference's own rounding error doesn't measure the kernel — it
   measures the seed.
2. The recommendation shipped both paths: bitwise-exact strict split as the correctness path, and
   NSLICE=64 *if the gate is revisited* (e.g. an fp64-reference or blocked-aware gate).

> Gates are part of the performance design. A numerics gate you can't afford to pass is a
> performance ceiling wearing a correctness costume.

## The contract lives in the op (the `OpNotEligible` convention)

The oracle pair answers "is this output right?" — but a serving path also needs "can this fused
path take this input at all?" The torch_ops layer's answer is that **every op owns its full
eligibility check** (device/arch, dtype, shape, contiguity, backend availability) and signals a
routine miss with `OpNotEligible` — which deliberately subclasses *both* `ValueError` and
`TypeError` so historical call sites pinning either flavor keep working. Anything else is a
caller bug and propagates.

The design consequence is one-line call sites (`if knob: return op(...)`) with the
hardware/backend knowledge living next to the kernels it describes, and fallback-to-eager as a
first-class, expected path rather than an error path. It is the two-implementation model applied
to the *dispatch boundary*: the eager path is not a failure mode, it is the portability tier.

## Related

- [[Debugging-Case-Files]] — what happens when these contracts are violated in serving.
- [[Kernel-Catalog]] — per-kernel tolerance notes.
- The tuning-persistence framework: `docs/tuning-qualification.md` in the repo.
