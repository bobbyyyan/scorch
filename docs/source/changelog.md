# Changelog

Scorch is research software. Versions follow the source `__version__` in
`src/scorch/__init__.py`.

```{admonition} Research software
:class: warning
Scorch is at version **0.1.0**. The public API may change between releases as the
compiler and kernel set evolve.
```

## 0.1.0

- **Install from PyPI with `pip install scorchpy`** (in a uv project, `uv add scorchpy`).
  The package is still imported as `scorch`. The install compiles nothing; the first
  `import scorch` compiles Scorch's prebuilt kernels for the machine and caches them.
- **Generated kernels compile faster.** Each is now a plain shared library built
  without PyTorch's or Python's headers, which took about 26 s of a 32 s kernel compile
  with GCC 13 on x86.
- **Calls that differ only in shape reuse one compiled kernel.** Generated kernels no
  longer contain the operands' extents; they read them from the call.

Changes that can break code written for 0.0.1:

- **`@scorch.compile` is now `@scorch.fuse`.** `scorch.compile` is PyTorch's
  `torch.compile`, so under `import scorch as torch` the name means what it means in
  PyTorch.
- **Under `import scorch as torch`, every PyTorch module is PyTorch's.** Scorch's
  implementation moved into the private package `scorch._core`, so `torch.utils`,
  `torch.autograd`, `torch.ops`, `torch.trace`, `torch.compiler`, `torch.layout` and
  `torch.storage` no longer resolve to Scorch modules of the same name. The error
  classes stay public in `scorch.exceptions`.

Fixes:

- `x @ A` (dense `x`, sparse `A`) with a keyword such as `time_dict=` or
  `use_cache=False` returns a dense tensor and keeps its gradient, as it does without
  the keyword. It returned a CSR tensor.
- {func}`~scorch.sparse_softmax_csr` and {func}`~scorch.sparse_attention` accept
  float64, float16 and bfloat16 inputs. They raised a dtype error.
- The `learned` autotune level reads its model only from `$SCORCH_AUTOTUNE_MODEL` or
  the user's cache directory, not from a directory beside a source checkout.

## 0.0.1

Initial research release accompanying the [CGO 2026 paper](https://ieeexplore.ieee.org/abstract/document/11394842).

Highlights:

- **Sparse tensor compiler** — expressions lower through Compiler Index Notation
  (CIN) → LLIR → C++, which is JIT-compiled and cached as a shared library.
- **Format notation** — declare any layout as a per-mode sequence of level types
  (`d`, `s`/`c`, `o`); CSR is `"ds"`, COO is `"oo"`, DCSR is `"ss"`.
- **PyTorch shim** — `import scorch as torch` with fall-through to real PyTorch
  for anything Scorch does not define.
- **Core operations** — {func}`~scorch.matmul`, {func}`~scorch.einsum`, and SpMV
  / SpMM / SDDMM / SpGEMM via the compiler and hand-written prebuilt kernels.
- **Fused neural-network kernels** — {func}`~scorch.sparse_linear`,
  {func}`~scorch.sparse_linear_fm`, {func}`~scorch.sparse_attention`,
  {func}`~scorch.sparse_softmax_csr`, and {func}`~scorch.fast_transpose`.
- **Autotuning** — the `off` / `analytic` / `balanced` / `max` / `learned`
  optimization-level ladder over a no-regression SpMM tiling selector.
- **`@scorch.compile`** — an FX-based decorator that fuses contraction +
  elementwise chains.
```
