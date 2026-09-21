# LDS, Data Layout, and the Instruction Level

> Between "correct algorithm" and "fast kernel" lies a layer of layout problems: bank conflicts,
> coalescing, fragment layouts, and the bit tricks of low-precision decode. These are the fixes
> that show up as multiples, not percentages.

## LDS bank conflicts: the silent 20×

[![Bank conflict animation](animations/media/BankConflicts.png)](animations/media/BankConflicts.mp4)
*▶ Animation: stride 1 lands one lane per bank; stride 8 collapses 32 lanes onto 4 banks
(8-way conflict); the XOR-swizzle restores one word per cycle. (click to play)*

LDS/SMEM has **32 banks** (4 B each). A wavefront's accesses are conflict-free only if the 64 (AMD)
lanes touch distinct banks. The classic killer: **2-D arrays with row stride = a multiple of 32**.

### Case 1: KDA state rows at stride D (D=128)

Storing the recurrent state as `sC[row][D]` put all 32 lanes in one bank on every state read —
the entire serial pass ran **~20× slow**. Fix: **stride `D+4`** — one word of padding kills the
conflict *and* keeps rows 16 B-aligned for `float4`. One character of code, 20× of speed.

### Case 2: MFMA A-fragments at stride 64

The MoE prefill `sA` rows at `kBK=64` made all 16 lanes of a row group hit the same bank during
the A-fragment read. Fix: **pad by 2 halfwords** (`kSA_P = kBK + 2`) — the decode kernels had
inherited this padding from day one; the prefill kernel hadn't. (Issue #76 pipeline variants.)

### Case 3: the padding that *regressed* (the counter-example)

Applying the same medicine to the other operand — padding `sB` — looked equally safe and
**regressed larger-M shapes up to +28%** (K3 MoE at M=4); the revert commit's message is the
testament: *"keep sA pad only"*. Padding costs LDS capacity and changes the store pattern; the
conflict it fixes may be rarer than the cost it adds. **Every pad is a hypothesis.** This is also
a [[Debugging-Case-Files]] pattern: the regression only appeared at one M in the sweep — a
single-point benchmark would have shipped it.

> **Heuristic:** every `__shared__` 2-D array gets a pad that makes its stride non-integral in
> banks (stride % 32 ≠ 0), chosen to preserve vector alignment — *unless measurement says the
> conflict doesn't bind*. Then verify with the profiler — or with the 20× you just lost.

## The conflict rules, precisely

From the layout reference, the rules that decide whether your pad is needed:

- `bank = (addr / 4) % 32`. Threads reading the **same** address broadcast — no conflict.
- A conflict is ≥2 threads **in the same half-wavefront** (lanes 0–31, or 32–63) hitting
  different addresses in one bank. A 64-lane wavefront does LDS in **two 32-lane cycles** —
  analyze each half separately; a pattern that conflicts on one half may be free on the other.
- Coalescing to global is the same story one level up: a wavefront touches memory in **64-byte
  cacheline segments**; 64 lanes × 4 B consecutive = 4 lines = ideal. Stride-N access costs N×
  the line fetches.
- NVIDIA's TMA can apply a swizzle on write transparently; **on AMD the swizzle is yours** — in
  the address arithmetic or via `ds_swizzle_b32` (`0x8000` lane-XOR, `0x80FF` broadcast,
  `0x8140` rotate-8, custom patterns). Producer, consumer, and the MFMA that reads the tile must
  all agree on the pattern, and the pattern must live *within an atom* whose size divides the
  tile's contiguous dimension — a mismatch reads correct bytes as wrong elements.

## Vectorize everything on the load path

- `uint4` (16 B) loads emit `global_load_dwordx4` — the LDS-fill primitive measured **7090 GB/s**,
  above the HBM roof (correctly LDS-bound).
- The KDA chunked kernel's measured lesson: *"float4 everything"* (grams, GEMM streams, state
  pass) — 4× fewer load instructions on latency-bound phases, ~1.15–1.3× end-to-end **on top of**
  the LDS staging win.
- LDS staging beats L2 hoping: streaming gram operands from global was L2-latency-bound at
  ~950 µs/block; staging k/L in LDS (all operands but q become LDS hits) + 512-thread blocks took
  it to 268 µs.
- AMD caveat: in device code the HIP compiler rejects `reinterpret_cast` on `void*` — use C-style
  casts (`(const uint32_t*)src`).

## Matrix-core fragment layouts (learn them once, reuse everywhere)

### AMD MFMA 16×16×16 bf16 (`v_mfma_f32_16x16x16bf16_1k`)

A whole 64-lane wavefront computes one tile; per lane:

| Fragment | Layout |
|---|---|
| A | `m = lane % 16`, `a[i] = A[m][k0+i]`, `k0 = (lane/16)·4` (1 row × 4 K) |
| B | `n = lane % 16`, `b[i] = B[k0+i][n]` (4 K × 1 col) |
| C | `col = lane % 16`, `row = (lane/16)·4 + i` — **4 consecutive rows × 1 column** |

That C layout is **not** a 4×4 sub-tile — it was verified empirically with one-hot matrices on
gfx90a, because the documentation is easy to misread and a wrong assumption here poisons every
epilogue. *(Debugging technique: one-hot in, identity out — see [[Debugging-Case-Files]].)*

- Use the **clang builtin** `__builtin_amdgcn_mfma_f32_16x16x16bf16_1k`, not pinned-VGPR inline
  asm: the asm form's register tracking breaks across ROCm versions (accumulator corruption after
  4 chained steps, faults >64 threads). The standalone primitive keeps the asm version as a
  reference; production kernels use the builtin.
- **K32 emulation**: gfx942 has no K32 bf16 MFMA — issue two K16s (low halves, high halves).
  Measured 94% of K16 throughput, i.e. the split is nearly free.
- NVIDIA twin: `wmma`/`mma_sync` 16×16×16 fragments — the CUDA GEMM is a line-for-line
  algorithmic twin of the HIP one ([[Same-Algorithm-Two-Chips]]).

### Sub-halfwarp idioms

Cooperative per-token recurrences (KDA) split D×D state rows across a block; with only `Db=32`
of 256 threads doing length-D dots, note that **parallelizing the dots made low-H slower**
([[Occupancy-Latency-and-the-Grid]]) — fragment-level cleverness is subject to the same
binding-resource discipline as everything else.

## Where the bytes live: the five spaces

Every layout decision is really an allocation into one of five spaces — know which, and the
conflict/coalesce/spill questions answer themselves ([[The-ISA-Level]] has the register
mechanics):

| Space | Ownership | Role | Failure mode |
|---|---|---|---|
| Global (HBM) | device-wide | persistent tensors | ~300+ cycle latency; coalescing or bust |
| **LDS** | per-workgroup | tile staging | 64 KB/CU, 32 banks; conflicts + capacity-vs-occupancy |
| **VGPR** | per-thread | fragments, accumulators | 256 max; spill cuts occupancy silently |
| **SGPR** | per-wavefront | uniform addresses/constants | 104 max; shared by all 64 lanes |
| Scratch | per-thread, invisible | **VGPR spill** | the worst place — it's global memory wearing a register name |

No distributed shared memory across CUs on AMD (no DSMEM), and no separate tensor memory — MFMA
accumulators *are* VGPRs, which is why accumulator count is occupancy policy
([[Occupancy-Latency-and-the-Grid]]). On MI300X-class packages the hierarchy extends outward:
8 GCDs, each its own device with its own HBM partition and L2 — cross-GCD is peer-copy territory,
not LDS territory.

## Low-precision decode: bit tricks and their cost

### MXFP4 E2M1 → fp32, branchlessly

E2M1 = `sign | 2-bit exp | 1-bit mantissa`, two values per byte, low nibble first; ue8m0 scale =
`2^(s−127)` (`s==0xFF` → 0). The GPU decode is branchless: place `(e<<23)|(m<<20)` into an f32
bit pattern and multiply by `2^120` (`s<<23`) — one op covering normals *and* subnormals, no
divergence (branchy per-value decode serialised SIMT lanes and cost 2.7× in the GLM fp8 GEMV
tuning story). The 16-entry LUT version (CPU oracle) is bit-exact by construction and 2.8× faster
than the branchy per-byte loop.

The same branchless trick decodes E4M3FN in the GLM block-FP8 GEMV (with the NaN-encoding
asymmetry documented in [[Numerics-and-Oracle-Contracts]]). Note the decode constants are
*e4m3fn* constants (bias 7, max 448, NaN 0x7F/0xFF) — the ROCm-native **e4m3fnuz** dialect
(bias 8, max 240, NaN 0x80, no −0) needs different bit tricks and different clamps; the two
formats are byte-incompatible ([[Numerics-and-Oracle-Contracts]]).

### The dequant is the critical path, not the MMA

Counted off the gfx942 ISA (issue #76): **~4 lane-ALU ops per fp4 element**, i.e. the dequant
costs ~30× the MFMA issue demand of the block it feeds. Consequences:

- Wavefront specialization (producers dequant, consumers MFMA) cannot help — both run on the same
  four SIMDs ([[The-Optimization-Ladder]] rung 7).
- K-major weight layout (one coalesced cache line per K-step instead of 16 scattered) is a
  *throughput* win at M ≥ 16 but a *latency* loss at M ≤ 8 (fewer outstanding requests) — the
  shipped default stays N-major, K-major behind a flag.
- The real fix is hardware: no `v_cvt_scalef32*`/fp4 MFMA exists for gfx942 in ROCm 6.3/6.4
  (checked against the builtin tables). When the ISA grows it, the whole ladder shifts.

### Gate the platform quirks, don't special-case call sites

`use_async_copy_default()` returns **false on gfx942** (async copy misbehaves there), true on
gfx950/host — with an env override. One gate at the platform layer beats scattered `#ifdef`s and
encodes the measurement where the decision is made.

## Layout decisions with measured verdicts (quick table)

| Decision | Verdict | Where |
|---|---|---|
| LDS state rows stride `D+4` | ✅ ~20× on the serial pass | KDA chunked |
| `sA` pad +2 halfwords | ✅ removes MFMA-fragment conflict | MoE prefill |
| `sB` pad (the symmetric fix) | ❌ **+28% at M=4** — reverted, "keep sA pad only" | MoE decode |
| float4 on all latency-bound streams | ✅ 1.15–1.3× | KDA chunked |
| K-major weight repack | ✅ M≥16 / ❌ M≤8 (crossover ~8) | MoE decode study |
| Narrow N tile (more A re-reads) | ✅ 1.67–2.66× (grid, not layout) | MoE prefill #76 |
| uint4 = 8 bf16 per lane, lane-major | ✅ 7090 GB/s LDS fill | MoE primitives |
| Pinned-VGPR asm MFMA in loops | ❌ corrupts accumulators; use the builtin | MoE primitives |
| XOR-swizzled LDS tile for dual-access | ✅ conflict-free row *and* column access — when producer/consumer/MFMA agree on the pattern | layout reference |
