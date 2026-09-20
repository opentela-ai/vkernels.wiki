# Quick-Start Tutorial — Using vkernels

> Everything in this page was verified against the current tree (commits up to
> `4277d6b`, September 2026). Commands are copy-pasteable from a fresh clone.
> This page is the *hands-on* entry point; the conceptual map is
> [[Home]], and the per-kernel numbers live in [[Kernel-Catalog]].

`vkernels` serves four consumer surfaces. Pick yours first:

| You are… | Surface | Section |
|---|---|---|
| A Python developer who wants the kernels *now* | Python bindings (numpy, no build needed) | [§3](#3-python-bindings-kernelscommcore) |
| A serving stack (floe / vLLM / sglang shim) on GPU | `torch_ops` Triton/HIP operators | [§4](#4-torch_ops-the-tritonhip-inference-operators) |
| A C++/Rust serving binary | C ABI (`libvkernels_hip`) / Rust crate | [§6](#6-the-c-abi-and-rust-surface) |
| A contributor | build + test + coverage | [§2](#2-build-and-test) |

---

## 1. Get the repo and the toolchain

```bash
git clone git@github.com:opentela-ai/vkernels.git
cd vkernels

# Pinned toolchains (python 3.12, uv, cmake, rust, clang-format, …)
mise trust      # one-time: trust the repo-level .mise.toml
mise install    # fetches everything; CUDA/HIP toolkits stay system-level
```

No GPU is needed for any of steps 2–3 — the CPU-reference-first design
([[Numerics-and-Oracle-Contracts]]) means the whole host build, the 100%-coverage
gate, and the pure-Python bindings run on a laptop.

---

## 2. Build and test

```bash
# Host build (no GPU required): configure, build, run the C++ suite
cmake --preset host
cmake --build --preset host
ctest --preset host

# The coverage gate (enforces 100% line coverage on src/c/)
mise run coverage        # equivalent to the three commands below
cmake --preset coverage && cmake --build --preset coverage && ctest --preset coverage
python3 meta/scripts/coverage.py --build-dir build/coverage --source-dir src/c --min 100

# With an NVIDIA toolkit present:
cmake --preset cuda && cmake --build --preset cuda && ctest --preset cuda

# Or take the container route (host only needs a driver):
docker build -t vkernels:cuda -f meta/docker/Dockerfile.nv .
docker run --rm --gpus all --ipc=host vkernels:cuda
```

The two-implementation model in one sentence: every kernel ships a **CPU
reference** (always compiled, the correctness oracle, the thing under the
coverage gate) and a **device implementation** (`.cu`/`.hip`, compiled only
when a toolkit is found, validated against the oracle).

---

## 3. Python bindings (kernels/comm/core)

The Python package dispatches to one of two interchangeable backends — a
compiled pybind11 extension that drives the real C++ library, or a pure-Python
(numpy) fallback that mirrors the CPU oracles. Both are cross-checked
bit-for-bit by the tests; you never need to care which one loaded.

```bash
uv sync                  # create .venv, install deps + the `vkl` CLI
uv run pytest            # or: make py-test
```

### 3.1 Discover what exists: `vkl`

`vkl` scans the C++/CUDA sources — the list always reflects the tree, no build
required:

```bash
uv run vkl list                  # kernels + comm primitives
uv run vkl list --comm --json    # machine-readable
uv run vkl info gemm             # one entry's details (CPU ref? CUDA? HIP?)
```

### 3.2 Call a kernel

```python
>>> from vkernels import kernels
>>> kernels.add([1, 2], [3, 4])
array([4., 6.])
>>> kernels.gemm(A, B)                    # float32 SGEMM, row-major
>>> kernels.sum(x)                        # float32-accumulated
>>> import vkernels
>>> vkernels.backend                      # 'compiled' or 'fallback'
```

The same modules cover `scale`/`relu`/`max`, and — for gfx942 work — the fp4
dequant / MFMA / MoE-align helpers (`kernels.fp4_to_bf16_dequant`,
`kernels.mfma_f32_16x16x16bf16`, `kernels.moe_align_block_size`). Full API:
`docs/python-bindings.md`.

### 3.3 Communication primitives

```python
import numpy as np
from vkernels import comm

# Ring all-reduce over in-process ranks (numpy arrays in, arrays out)
locals_ = [np.arange(4, dtype=np.float32) + r for r in range(4)]
results = comm.ring_allreduce(locals_)

# Topology/channels for the p2p gather family:
topos = comm.build_ring_topology(world=4)
channels = comm.make_ring_channels(world=4)
```

The p2p run-list gather, prepared KV donate/restore, and the graph-capturable
pipeline boundary live in the same module — see `docs/comm-*.md` and
[[Serving-CUDA-Graphs-and-Capture]] for the capture rules.

### 3.4 Devices and streams

```python
from vkernels.core import default_device, Stream
dev = default_device(); dev.set_current()
s = Stream(); s.sync()
print(dev.supports_peer(other_device))   # p2p eligibility
```

---

## 4. `torch_ops` — the Triton/HIP inference operators

`vkernels.torch_ops` is the operator layer that serves GLM-5.3-Flash,
DeepSeek-V4, Kimi-K3 and Qwen3.5 decode/prefill hot paths. Torch and Triton
load **lazily** — importing the package pulls in neither. All ops are
inference-only. Full module inventory: the repo's `docs/torch-ops.md`.

### 4.1 The one convention you must know: ops validate themselves

Every public op owns its **full eligibility check** — device/arch, dtype,
shape, contiguity, backend availability — and raises **`OpNotEligible`** on a
routine miss (CPU tensor, wrong dtype, shape outside the envelope, missing
Triton/AITER). That exception subclasses both `ValueError` and `TypeError`,
so generic `except` clauses keep working. Anything else is a caller bug and
propagates.

The model-side pattern is therefore one line:

```python
from vkernels.torch_ops import OpNotEligible

def attention_layer(...):
    if USE_FUSED:
        try:
            return fused_op(q, k, v, ...)
        except OpNotEligible:
            pass          # fall through to the eager path
    return eager_path(...)
```

Every op also ships a `*_reference` eager oracle in the same module — that is
your CPU-correct ground truth and your fallback in one.

### 4.2 A worked example: fused QK-norm + RoPE

```python
import torch
from vkernels.torch_ops.elementwise import qk_norm_rope, qk_norm_reference, rotary_reference

B, H, D = 2, 8, 128
q = torch.randn(B, H, D, dtype=torch.bfloat16, device="cuda")
k = torch.randn(B, H, D, dtype=torch.bfloat16, device="cuda")
q_norm = torch.nn.RMSNorm(D, eps=1e-6).to("cuda", torch.bfloat16)
k_norm = torch.nn.RMSNorm(D, eps=1e-6).to("cuda", torch.bfloat16)
cos = torch.randn(B, D, device="cuda", dtype=torch.bfloat16)   # one row per token
sin = torch.randn(B, D, device="cuda", dtype=torch.bfloat16)

oq, ok = qk_norm_rope(q, k, q_norm, k_norm, cos, sin)      # one fused kernel

# Oracle: the two-kernel eager chain (same rounding sequence)
rq, rk = qk_norm_reference(q, k, q_norm, k_norm)
eq, ek = rotary_reference(rq, rk, cos, sin)
torch.testing.assert_close(oq, eq)
torch.testing.assert_close(ok, ek)
```

### 4.3 Paged decode attention (`triton_attn`)

```python
from vkernels.torch_ops.triton_attn import decode_attention  # + _gqa, _split variants

B, n_q, n_kv, D = 2, 8, 2, 128          # GQA: n_q must be a multiple of n_kv
max_rows = 32
kc = torch.zeros(max_rows, n_kv, D, device="cuda")   # flat KV row pool
vc = torch.randn(max_rows, n_kv, D, device="cuda")
# block_table[b, t] = physical KV row of batch b's token t (any permutation:
# the indirection is real, not a layout assumption)
block_table = torch.stack([torch.randperm(max_rows) for _ in range(B)]).to(torch.int32)
seq_lens = torch.tensor([7, 13], dtype=torch.int32, device="cuda")
q = torch.randn(B, n_q, D, device="cuda")

out = decode_attention(q, kc, vc, block_table, seq_lens)   # [B, n_q, D], query dtype
# variants:
#   decode_attention_gqa(...)    per-KV-head programs + tensor-core dots
#   decode_attention_split(...)  flash-decoding (split-KV) for long contexts,
#                                optionally fusing the new-token KV store via
#                                k_new/v_new + scratch_slot
```

### 4.4 Which module for which model

| Model | Modules |
|---|---|
| GLM-5.3-Flash | `glm_router`, `glm_kda_decode`, `glm_expert_gemv`, `glm_fp8_blockwise_gemm`, `glm_mhc_mix`, `mhc_projection`, `qkv_projection`, `vllm_sparse_mla` (DSA), `vllm_kda`/`vllm_kda_amd` (KDA prefill) |
| DeepSeek-V4/V4.1 | `v41_fp8_gemm`, `v41_mxfp4_*`, `v41_dsa_indexer`, `v41_sparse_attention` |
| Qwen3.5 | `elementwise` (rms_norm family, `qk_norm_rope`, `store_kv`), `triton_attn` |
| Kimi-K3 | HIP path via the C ABI (§6); `relex` bindings |

On gfx942, `aiter_ops` wraps AMD's AITER kernels behind availability probes
(`aiter_ops.available()`, `aiter_ops.report()`) so each dispatch site can A/B
against the vkernels kernel with a per-site knob.

---

## 5. Running on AMD gfx942 (MI300A) — the reason vkernels exists

Vendor frameworks GPU-fault on CDNA3; vkernels is the portable re-implementation.
The MI300A validation harness for `torch_ops` is self-bootstrapping:

```bash
# from a beverin login node, repo at $SRC
sbatch meta/scripts/run_issue63_torchops_mi300.sh
# or interactively (~2 min for the test suite):
VK63_SECTIONS='1. ENV* 2. torch_ops*' \
  srun --partition=mi300 -N1 -G1 --time=00:12:00 \
  bash meta/scripts/run_issue63_torchops_mi300.sh
```

For HIP builds the CMake side detects ROCm automatically (`VKERNELS_HAS_HIP`);
the `bench/` directory carries the device A/B and parity drivers
(`bench_vllm_sparse_mla.py`, `vllm_kda_parity.py`, …). Known-beverin gotchas
(missing `Python.h` for Triton's JIT, clock pinning) are documented in
`docs/torch-ops-mi300.md` and [[Benchmarking-Discipline]].

---

## 6. The C ABI and Rust surface

Serving stacks consume vkernels through two `extern "C"` libraries built from
`src/c/` (full reference: `docs/serving-c-abi.md`):

- **`libvkernels_hip.so`** — the `vk_hip_*` device entry points. The
  `_stream` variants (e.g. `vk_hip_dsa_sparse_fwd_stream`,
  `vk_hip_mhc_pre_gemm_sqrsum_stream`) take a caller stream `void*` and
  perform **no allocation, free, or synchronisation** — that is exactly what
  CUDA/HIP graph capture requires. Status returns as
  `(int)hipGetLastError()`, never swallowed.
- **`libvkernels.so`** — host CPU oracles (`vk_mla_fwd`,
  `vk_kda_naive_delta_rule_fwd`) for in-process cross-validation
  (`VKERNELS_MLA_VALIDATE=1`).

Rust: `cargo test --manifest-path src/rust/Cargo.toml` — `vkernels-sys` links
the C++ library through the C ABI; the safe `vkernels` crate mirrors the
Python `kernels`/`comm`/`core` API with `Result`-based errors.

---

## 7. Suggested first week

1. **Day 1** — §1–3: build, `vkl list`, call `kernels.add` through both
   backends; read [[Numerics-and-Oracle-Contracts]].
2. **Day 2** — §4: run the torch_ops CPU-oracle suites (`uv run pytest
   tests/python`); write one `OpNotEligible`-guarded dispatch site of your own.
3. **Day 3** — §5–6: on a GPU box, run a `bench/` driver and a `ctest` GPU
   pass; skim [[The-Roofline-Method]] and [[Kernel-Catalog]].
4. **Deeper** — [[The-Optimization-Ladder]] before touching kernel code;
   [[The-Compiler-and-Megakernel-Program]] if your target is whole-step
   decode; [[Debugging-Case-Files]] when (not if) the GPU lies to you.
