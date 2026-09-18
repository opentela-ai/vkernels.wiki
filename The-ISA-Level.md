# The ISA Level (AMDGPU)

> HIP C++ is a high-level view of a machine that is not trying to hide from you. On AMD there is
> no PTX-style virtual layer — the assembly you write in `__asm__` blocks is close to what
> executes. Reading it is the debugging superpower: several of this repo's biggest findings came
> from *counting instructions* off the ISA.

## Why descend to the ISA at all

Three repo findings were only possible because someone read the generated assembly:

1. **The dequant is 30× the MMA.** Counting the gfx942 ISA for one K-block: **249–511 VALU
   warp-instructions vs 8–16 MFMA issues** for the fp4 dequant it feeds
   ([[LDS-and-Data-Layout]], [[The-Optimization-Ladder]] rung 7). That count killed the
   wavefront-specialization hypothesis in one page of arithmetic.
2. **`ds_write_b128` was the ladder's first big jump.** Checking that the vectorized LDS copy
   actually emitted `ds_read_b128`/`ds_write_b128` (not four `b32`s) confirmed the 64-thread ×
   16 B fill measured at **7090 GB/s** — above the HBM roof, i.e. correctly LDS-bound.
3. **No hardware fp4 convert exists on gfx942.** Grepping ROCm 6.3/6.4's builtin tables for
   `v_cvt_scalef32*`/fp4 MFMA settled a design argument: the dequant had to stay in software.

## Instruction classes: the five memory spaces are explicit

| Space | Instructions | Latency | Use |
|---|---|---|---|
| Scalar memory | `s_load_dword`, `s_buffer_load` | ~20 cyc | Kernel args, constants |
| Vector global | `global_load_dword`, `.dwordx4` | ~300+ cyc | HBM |
| LDS | `ds_read_b32/b128`, `ds_write_b32/b128` | ~20 cyc | Tile staging |
| Flat | `flat_load/store_dword` | variable | Generic pointers (global/LDS/scratch) |
| Scratch | `buffer_load/store_dword` | ~300+ cyc | VGPR spill (invisible, deadly) |

Unlike CUDA, there is no implicit global/shared resolution — every access names its space, which
makes addressing bugs *visible* and coalescing *auditable* in the assembly listing.

## Registers: three segregated files

| Register | Count | Scope | Notes |
|---|---|---|---|
| **SGPR** `s0–s103` | 104 | one per **wavefront** | Addresses, counters, uniform constants; written by scalar ALU (`s_add_u32`, `s_cmp_*`) |
| **VGPR** `v0–v255` | 256 | one per **thread** | SIMD data; written by vector ALU and MFMA |
| **AGFPR** `acc0–acc255` | — | accumulator | Wide MMA accumulators on CDNA |
| Special: `vcc` | 64-bit | per-wavefront | Vector condition code — per-thread compare results |
| Special: `scc` | 1-bit | per-wavefront | Uniform branch condition |
| Special: `exec` | 64-bit | per-wavefront | **Execution mask — applies to every vector instruction** |
| Special: `m0` | 32-bit | per-wavefront | LDS addressing parameter, must be set before LDS ops |

The VGPR budget is the occupancy budget: 256 architected VGPRs/thread max, and a kernel at 107
VGPRs × 256 threads fits only 2 blocks/CU (65536 registers per CU ÷ 256×107) — the MoE prefill
diagnosis ([[Occupancy-Latency-and-the-Grid]]) started from that division. `exec` is the
divergence mechanic: a wavefront executes *both* sides of a branch with complementary masks, which
is why branchy per-value decode serializes SIMT lanes ([[LDS-and-Data-Layout]]).

## The wait-counter model (AMD's answer to mbarrier)

AMDGPU memory ops are **not automatically ordered**. Program order proves a transfer *started*,
not that it *finished*. Three hardware counters track in-flight work:

| Counter | Tracks | Incremented by |
|---|---|---|
| `vmcnt` | vector memory (global/flat/buffer) | `global_load_*`, `buffer_load_*` |
| `lgkmcnt` | LDS, scalar memory, constants | `ds_read/write`, `s_load_*` |
| `expcnt` | exports | graphics interop |

```asm
; the canonical handoff: HBM → VGPR → LDS → consumer
global_load_dwordx4  v[0:3], v[addr], s[desc]   ; vmcnt++
s_waitcnt vmcnt(0)                              ; HBM→VGPR done
ds_write_b128  v[lds], v[0:3]                   ; lgkmcnt++
s_waitcnt lgkmcnt(0)                            ; LDS writes done
ds_read_b128   v[8:11], v[lds]                  ; safe now
```

`s_waitcnt vmcnt(N)` blocks until the counter is **at or below N** — so pipelining waits on
`vmcnt(1)` ("one batch may still be in flight") rather than `vmcnt(0)`. In HIP:

```cpp
__builtin_amdgcn_s_waitcnt(0, 0, 0);       // vmcnt(0) & lgkmcnt(0)
__builtin_amdgcn_s_waitcnt(0, 0x7F, 0);    // drain LDS traffic only (0x7F = "don't care")
```

Four standard handoffs: HBM→VGPR (`vmcnt`), VGPR→LDS (`lgkmcnt`),
LDS→MFMA (`lgkmcnt` — reads count too), MFMA→epilogue (MFMA is synchronous within a wavefront;
multiple writer wavefronts need `__syncthreads`).

> **Key difference from NVIDIA:** no TMA, no mbarrier phases, no `expect_tx`, no per-load byte
> tracking — you track *completion counts*. And no `accum=False`: MFMA **always accumulates**;
> zero the accumulator VGPRs explicitly before a fresh K-loop.

## Matrix-core instructions

```
v_mfma_f32_16x16x16bf16_1k  v[acc0:3], v[a0:1], v[b0:1], v[acc0:3]   ; gfx942 bf16
v_mfma_f32_16x16x32_f8f6f4  v[acc], v[a], v[b], v[acc]               ; gfx942 packed fp8
```

- Format: `v_mfma_<acc>_<M>x<N>x<K>_<input>`. One instruction occupies the **entire 64-lane
  wavefront** for several cycles; destination VGPRs are locked during execution.
- Fragment occupancy per instruction (16×16×16): **A = 2 VGPRs, B = 2 VGPRs, C = 4 VGPRs** for
  the whole 16×16 tile across the wavefront — the per-lane layout is in
  [[LDS-and-Data-Layout]].
- **No K32 bf16 on gfx942**: emulate with two K16s (low halves, then high halves). Measured at
  **94% of K16 throughput** — the split is nearly free.
- No NVIDIA-style `wgmma`/cooperative MMA: for larger tiles, wavefronts compute adjacent
  sub-tiles and accumulate independently, coordinating through LDS.

### The pinned-VGPR asm trap (measured, twice)

The MoE primitives originally used a pinned-VGPR `__asm__ __volatile__` MFMA wrapper. Results:
accumulator corruption (60 instead of 64 after 4 chained steps) and faults at >64 threads on
gfx90a — the compiler's register tracking breaks across ROCm versions when named-register asm
appears in loops. The **clang builtin** (`__builtin_amdgcn_mfma_f32_16x16x16bf16_1k`) is reliable
across versions and keeps register allocation correct. Rule: *builtins in kernels; keep the raw
asm form only in a standalone reference primitive* ([[Debugging-Case-Files]] case 8).

## Vector ALU essentials

```asm
v_fma_f32        v[d], v[a], v[b], v[c]     ; the workhorse
v_cmp_gt_f32     vcc, v[a], v[b]            ; sets vcc
v_cndmask_b32    v[d], v[else], v[then], vcc ; branchless select
v_mbcnt_lo_u32_b32 v[d], -1, 0              ; lane id (there is no %laneid on AMD)
v_lshlrev_b32    v[d], v[sh], v[s]          ; shifts (used in the bit-decode tricks)
```

Branchless select via `v_cndmask` + `exec` masking is how the E2M1/E4M3 decodes avoid divergence:
place the exponent/mantissa bits into an f32 pattern with shifts and multiply by a power of two —
one op covering normals *and* subnormals ([[LDS-and-Data-Layout]]).

## Performance directives

Assembly directives steer register allocation and occupancy: `.vgpr_max_limit N`,
`.workgroup_num_vgprs N`, `.occupancy N`. The HIP-level equivalents are
`__launch_bounds__(threads)` and `extern __shared__` sizing — both of which the repo measured as
*levers, not wins* (the `__launch_bounds__` VGPR reduction on grid-limited MoE decode changed
nothing; occupancy only helps when there is work to hide, see
[[Occupancy-Latency-and-the-Grid]]).

## HIP inline-assembly gotchas

- The HIP device compiler rejects `reinterpret_cast` on `void*` — use C-style casts
  (`(const uint32_t*)src`).
- Constraints: `"v"` = VGPR, `"s"` = SGPR, `"vcc"`/`"scc"` = special registers.
- Never let a numerics contract depend on implicit FMA contraction — write `fmaf` explicitly
  ([[Numerics-and-Oracle-Contracts]]).

## Toolchain quick reference

| Task | Command |
|---|---|
| Compile | `hipcc -x hip --offload-arch=gfx942` (or `gfx90a`) |
| Inspect ISA | `hipcc --save-temps` → `.s` file; or `roc-obj-ls`/`llvm-objdump -d` |
| Device info | `rocminfo`, `rocm-smi --showproductname` |
| Convert check | grep ROCm's `amdgcnintrin.h`/builtin tables for the `v_cvt_*` op |

**Completion criterion:** you can read a kernel's `.s` listing, name the register kind of every
operand, insert the correct `s_waitcnt` before consuming async data, and count the instruction
mix well enough to predict which unit binds before running anything
([[The-Roofline-Method]] is the classification that consumes this).
