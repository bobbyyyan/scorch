<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/source/_static/img/scorch-logo-dark.svg">
  <img alt="Scorch" src="docs/source/_static/img/scorch-logo.svg" height="72">
</picture>

<h3>A sparse tensor compiler for PyTorch</h3>

[![CGO 2026 paper](https://img.shields.io/badge/CGO%202026-paper-E8431F?style=flat)](https://doi.org/10.1109/CGO68049.2026.11394842)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6+](https://img.shields.io/badge/pytorch-2.6%2B-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Linux | macOS](https://img.shields.io/badge/platform-linux%20%7C%20macOS-555?style=flat)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-007EC6?style=flat)](LICENSE)

[Installation](#installation) · [Quickstart](#quickstart) · [Formats](#storage-formats) ·
[How it works](#how-scorch-compiles-an-operation) · [Performance](#performance) ·
[Documentation](#documentation) · [Citation](#citation)

</div>

Scorch generates, compiles and caches a C++ kernel for each sparse tensor
operation and each combination of operand storage formats. It works on ordinary
PyTorch tensors: under `import scorch as torch`, `torch.matmul`, `torch.einsum` and
`torch.sparse.spsolve` run on Scorch, `torch.set_num_threads` also sets the thread
count of Scorch's kernels, and every other name is PyTorch's own.

```python
import scorch as torch                    # torch.matmul and torch.einsum now run on Scorch

dense = torch.rand(4096, 4096)
A = torch.where(dense < 0.01, dense, 0.0).to_sparse_csr()   # a PyTorch CSR tensor, 1% nonzero
X = torch.rand(4096, 256)

Y = torch.matmul(A, X)                    # Scorch's CSR × dense kernel; Y is a torch.Tensor
```

Storage formats are part of the program. Each mode of a tensor is dense,
compressed or coordinate, and Scorch compiles a kernel for the combination it is
given:

```python
import scorch

A = scorch.from_torch(dense, "A").to_sparse("ss")    # DCSR: compressed rows and columns
Y = scorch.einsum("ij,jk->ik", A, X, format="dd")    # first call compiles a DCSR × dense kernel
```

- **Formats.** One letter per mode: `"ds"` is CSR, `"ss"` is DCSR, `"oo"` is COO,
  `"dd"` is dense. Operands of a call can have different formats.
- **Compiler.** Generic operations are lowered from concrete index notation through
  iteration lattices to C++ with OpenMP. Loop order, tiling and parallelization
  are chosen automatically, as described in the
  [CGO 2026 paper](#citation).
- **Hand-written kernels** serve the common `matmul` cases (CSR × dense, CSR × vector,
  CSR × CSR, COO × dense, COO × COO) without compiling anything.
- **Autograd.** Gradients flow through `matmul` for sparse × dense products, to the
  dense operand and to a sparse operand that requires grad.

> [!NOTE]
> Scorch is research software (version 0.1.0). Its kernels run on the CPU and are
> tested on Linux and macOS. See [Current scope](#current-scope).

## Installation

```bash
pip install scorchpy    # in a uv project: uv add scorchpy
```

The distribution is named `scorchpy`, because `scorch` on PyPI is another
project; the package it installs is imported as `scorch`. To install the latest
commit instead, run `pip install git+https://github.com/bobbyyyan/scorch`.

Scorch needs Python 3.11 or newer, PyTorch 2.6 or newer, and a C++17 compiler,
because it compiles C++ while it runs: on Linux, GCC and Python's headers (for
example `sudo apt install g++ python3-dev`); on macOS, the Xcode Command Line
Tools (`xcode-select --install`). With Xcode 26 or newer, use PyTorch 2.8 or
newer: the headers of PyTorch 2.6 and 2.7 do not compile with Xcode 26's C++
library.

The first `import scorch` compiles Scorch's native extension, `scorch_ops`, for the
installed PyTorch and this machine's CPU. It takes about 25 seconds on an Apple M5
and happens once: the result is kept in `~/.cache/scorch` (set `SCORCH_CACHE_DIR` to
keep it elsewhere) and loaded by every later import. Another PyTorch, another CPU or
other compiler settings (`CC`, `CXX`, `CFLAGS` and the like) get a build of their
own. To compile ahead of time, run `python -c "import scorch"` on the machine that
will use it: the build is specific to its CPU, so a container image built on one
machine compiles again on a machine with a different CPU.

<details>
<summary>Install from a clone, for development</summary>

```bash
git clone https://github.com/bobbyyyan/scorch.git
cd scorch
./setup.sh
conda activate scorch         # or `source venv/bin/activate` when Conda is not installed
python scripts/verify_quickstart.py
```

`setup.sh` creates a Python 3.11 Conda environment named `scorch` (it first backs up
an existing environment of that name) or, without Conda, a `venv/` directory, and
installs Scorch into it in editable mode. After editing anything under
`src/scorch/csrc/`, import Scorch again: the import compiles `scorch_ops` from the
edited sources. The [installation guide](docs/source/getting_started/installation.md)
covers platform details and troubleshooting.

</details>

## Quickstart

### Run existing PyTorch code on Scorch

`import scorch as torch` replaces four functions with Scorch's: `torch.matmul`,
`torch.einsum`, `torch.sparse.spsolve`, and `torch.set_num_threads`, which also sets
the thread count of Scorch's kernels. Every other attribute is read from PyTorch,
`torch.compile` included, so the rest of the program is unchanged. Operands stay `torch.Tensor`s, sparse or dense, and a dense
result comes back as a `torch.Tensor`.

```python
import scorch as torch

dense = torch.rand(4096, 4096)
A = torch.where(dense < 0.01, dense, 0.0).to_sparse_csr()
X = torch.rand(4096, 256)

Y = torch.matmul(A, X)                    # SpMM on Scorch
y = torch.matmul(A, X[:, 0])              # SpMV
C = torch.matmul(A, A)                    # SpGEMM, returns a sparse CSR tensor
```

`torch.mm`, `torch.sparse.mm` and the `@` operator are not replaced; they run
PyTorch's own kernels.

### Choose a storage format

`scorch.from_torch` wraps a tensor as an `STensor`, Scorch's tensor type, and
`to_sparse` converts it to a format. `einsum` takes any supported combination of
formats and an explicit output format:

```python
import torch
import scorch

dense = torch.where(torch.rand(4096, 4096) < 0.01, torch.rand(4096, 4096), 0.0)
X = torch.rand(4096, 256)

A = scorch.from_torch(dense, "A").to_sparse("ss")     # DCSR
print(A.format)                                       # s,s

Y = scorch.einsum("ij,jk->ik", A, X, format="dd")    # STensor with format d,d
assert torch.allclose(Y.to_torch(), dense @ X, atol=1e-3, rtol=1e-3)
```

The first call compiles the kernel. On an Apple M5 Max this script compiled two
kernels (the conversion to DCSR and the product) in 21 s with an empty cache; run
again, it took 1.0 s in total, because both kernels load from the on-disk cache.

### Train through a sparse product

```python
import scorch as torch

A = torch.where(torch.rand(4096, 4096) < 0.01, torch.rand(4096, 4096), 0.0).to_sparse_csr()
X = torch.rand(4096, 256, requires_grad=True)

loss = torch.matmul(A, X).square().sum()
loss.backward()                           # X.grad = 2 Aᵀ(A X), computed with Scorch's kernels
```

## Storage formats

A format gives one level type per tensor mode, outermost first. A dense level
stores nothing but its size. A compressed level stores, for each position of the
level above it, the range of its children (`pos`) and their coordinates (`crd`). A
coordinate level stores one coordinate per stored entry. The figure shows one
matrix stored three ways; the arrays are the ones Scorch builds for it.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/formats-dark.svg">
  <img alt="A 4 × 6 matrix with 7 nonzeros and an empty row, stored as CSR, DCSR and COO, with the pos, crd and value arrays of each level" src="docs/assets/readme/formats-light.svg" width="880">
</picture>
</p>

| String | Level types | Common name |
|---|---|---|
| `"dd"` | dense, dense | dense matrix |
| `"ds"` | dense, compressed | CSR |
| `"ss"` | compressed, compressed | DCSR (doubly compressed) |
| `"oo"` | coordinate, coordinate | COO |

`s` and `c` are synonyms for compressed. A format can also be given as a list
(`["d", "s"]`) or a `scorch.TensorFormat`. `A.change_mode_order([1, 0])` stores a
CSR matrix by columns instead, which is CSC. The
[format guide](docs/source/user_guide/format_system.md)
covers constructors, conversion and mode orders. The `singleton` level type is
parsed but reserved: generated kernels support dense, compressed and coordinate
levels.

## How Scorch compiles an operation

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/pipeline-dark.svg">
  <img alt="Scorch's pipeline: a call is dispatched to PyTorch, to a hand-written kernel, or to the compiler, which goes through concrete index notation, scheduling, lowering with iteration lattices, C++ code generation, and a JIT compile whose result is cached" src="docs/assets/readme/pipeline-light.svg" width="880">
</picture>
</p>

1. **Dispatch.** A product of two dense tensors goes to `torch.matmul`. A `matmul`
   whose formats and dtype match a hand-written kernel in the `scorch_ops` extension
   runs that kernel. Everything else goes to the compiler.
2. **Concrete index notation.** The operation becomes a statement of `forall` loops,
   `where` statements and workspaces
   ([Kjolstad et al., CGO 2019](https://doi.org/10.1109/CGO.2019.8661185)).
3. **Scheduling.** Loop order, tiling, parallelization, vectorization and the output
   format are chosen by the heuristics in the CGO 2026 paper, which take
   milliseconds instead of a search over schedules.
4. **Lowering.** Iteration lattices
   ([Kjolstad et al., OOPSLA 2017](https://doi.org/10.1145/3133901)) merge the
   coordinates of the sparse operands into loops and conditionals.
5. **Code generation and caching.** The loops are emitted as C++ with OpenMP,
   compiled with `-O3 -march=native -ffast-math -funroll-loops -fopenmp`, and loaded
   as a shared library. The library is cached in memory and on disk (under
   `TORCH_EXTENSIONS_DIR`), so a later call with the same formats, including one in a
   new process, does not compile again.

This is the loop nest Scorch generated for the DCSR × dense product in the
quickstart (the branch for more than 8 columns, with the generated comments
removed):

```cpp
#pragma omp parallel for num_threads(scorch_nthreads(-1, pA0_end)) schedule(dynamic, scorch_chunk(pA0_end, -1))
for (int pA0 = A0_pos[0]; pA0 < pA0_end; pA0++) {
  int i = A0_crd[pA0];
  int pC0 = i;
  int pA1_end = A1_pos[pA0 + 1];
  for (int pA1 = A1_pos[pA0]; pA1 < pA1_end; pA1++) {
    if (pA1 + 1 < pA1_end) __builtin_prefetch(&B_val[A1_crd[pA1 + 1] * B1_size], 0, 1);
    int j = A1_crd[pA1];
    int pB0 = j;
    const float* __restrict__ _B_val_ptr = &B_val[pB0 * B1_size];
    for (int64_t k = 0; k < B1_size; k++) {
      int pC1 = pC0 * C1_size + k;
      C_values[pC1] += A_val[pA1] * _B_val_ptr[k];
    }
  }
}
```

The outer loop visits only the stored rows of `A` (its first level is compressed),
so empty rows cost nothing. For 8 or fewer columns the same kernel takes a second
loop nest that strip-mines `k` by 8 and accumulates each strip in a workspace held
in registers. The [compiler guide](docs/source/compiler/index.md) describes each
stage in detail.

## Operations

| Call | Computes | Notes |
|---|---|---|
| `scorch.matmul(a, b)` | SpMV, SpMM, SpGEMM, batched products | `torch.matmul` under the drop-in import. Returns a `torch.Tensor` for a dense result. |
| `scorch.einsum(expr, *operands, format=…)` | Contractions, elementwise products, SDDMM (`"ij,ik,kj->ij"`) | `torch.einsum` under the drop-in import. Takes every form `torch.einsum` takes, with broadcasting; returns an `STensor`. |
| `scorch.sparse_linear(x, weight, bias, activation)` | `F.linear` with a sparse weight | Bias and activation fused into the product. |
| `scorch.sparse_attention(crow, col, Q, K, V, scale)` | Multi-head attention masked by a CSR pattern | Fused; the mask is shared by all heads. |
| `scorch.sparse_softmax_csr(crow, values, scale)` | Row-wise softmax over the nonzeros of a CSR matrix | |
| `@scorch.fuse` | Traces a function with `torch.fx` | Fuses a contraction with the elementwise operations after it. |
| `scorch.set_autotune(level)`, `scorch.autotune(level)` | Tiling selection for CSR × dense SpMM | Levels `off` (default), `analytic`, `balanced`, `max`, `learned`. |
| `scorch.set_num_threads(n)` | Thread count | Applies to PyTorch and to every Scorch kernel. |

The [API reference](docs/source/api/index.md) lists every public name.

## Performance

Measured in December 2026 on an Intel Core i9-14900K with 24 threads and PyTorch 2.13,
with Scorch used through `import scorch as torch`. Each case compares Scorch with the
fastest other implementation of that case: PyTorch's own, `F.embedding_bag`,
FlexAttention or PyG. A speedup is that implementation's time divided by Scorch's. A
difference inside the run's A/A noise, measured by timing one Scorch implementation
twice, counts as neither faster nor slower. The SuiteSparse results use
[commit `8121e10d`](https://github.com/bobbyyyan/scorch/commit/8121e10d28e9ea19356016a7c173f9d954935ecc).

| Benchmark | Cases | Result |
|---|---|---|
| Graph convolutional network, 6 graphs from Cora to ogbn-products | 12 | Faster in all 12: 1.1× to 2.7× in inference, 1.4× to 10.5× in a training step |
| Sparse autoencoder, 64 to 32,768 tokens | 14 | Decode: slower than `F.embedding_bag` in 6 of 8, by 1.15× to 2.9×, and within the noise in 2. Whole autoencoder: within the noise in all 6 |
| Pruned autoencoder, MNIST, SVHN and STL-10, 50% to 99% zeros | 54 | Faster in 46, by up to 3.2×; within the noise in 4; slower than the dense `F.linear` in 4, by 1.07× to 2.1× |
| Sparse attention, Longformer and BigBird, 1,024 to 16,384 tokens | 40 | Slower in all 40 under the drop-in import, by 1.75× to 4.1×. `scorch.sparse_attention` is faster in 12, by up to 1.44×; within the noise in 3; slower in 25, by up to 1.72× |
| SpMM on SuiteSparse matrices, k = 16, 64 and 256 | 272 | Faster in 271 and within the noise in 1. Median speedups of 3.32×, 2.73× and 2.60×, respectively |
| SpMV on SuiteSparse matrices | 94 | Faster on 85, slower on 7 and within the noise on 2. Median speedup of 2.78× |
| SDDMM on SuiteSparse matrices, k = 64 | 92 | Faster on 6, slower on 80 and within the noise on 6. Median speedup of 0.38× |
| SpGEMM, A @ A, on SuiteSparse matrices | 57 | Faster on 51, slower on 4 and within the noise on 2. Median speedup of 2.68× |

[Benchmarks](https://pyscorch.com/docs/performance/benchmarks) lists every case with every
implementation's time and describes how to run the benchmarks on your machine; run
times on other CPUs differ.

## Examples

| Example | Contents |
|---|---|
| [Graph convolutional network](examples/gcn/README.md) | Node classification with the GCN of Kipf and Welling, trained on Scorch, on Cora, CiteSeer, PubMed, ogbn-arxiv, Reddit and ogbn-products |
| [Sparse autoencoder](examples/sparse_autoencoder/README.md) | OpenAI's TopK sparse autoencoders for GPT-2 small, with the decoder computed by Scorch |
| [Pruned autoencoder](examples/pruned_autoencoder/README.md) | Image autoencoders pruned to 50–99% sparse weights by gradual magnitude pruning, run on Scorch |
| [Sparse attention](examples/sparse_attention/README.md) | A Longformer or BigBird encoder trained on Scorch on the Long Range Arena text task (IMDB reviews as bytes) |

Their benchmarks are in [`bench/workloads/`](bench/workloads), and
[`bench/kernels/`](bench/kernels) times SpMV, SpMM, SDDMM and SpGEMM against PyTorch on
94 matrices of the SuiteSparse Matrix Collection;
[Benchmarks](docs/source/performance/benchmarks.md) describes how to run them.

## Current scope

- Kernels run on the CPU (x86-64 and ARM64) and are tested on Linux and macOS.
  Windows is untested. A native Windows build would need MSVC equivalents of the
  GCC/Clang flags Scorch compiles with. WSL2 provides a Linux environment where the
  Linux install should apply, but that is untested too.
- `import scorch as torch` replaces `torch.matmul`, `torch.einsum`,
  `torch.sparse.spsolve` and `torch.set_num_threads`. Importing Scorch also gives
  PyTorch's `+` and `-` of sparse CPU tensors, and `to_dense()` of a COO tensor,
  Scorch's kernels, with PyTorch's results (`SCORCH_TORCH_OPERATORS=0` keeps
  PyTorch's). `torch.mm`, `torch.sparse.mm` and the `@` operator run PyTorch's
  kernels.
- `torch.compile` cannot trace into Scorch's operations: each Scorch call ends a
  compiled graph and runs eagerly. `@scorch.fuse` fuses a Scorch product with the
  elementwise operations after it.
- `STensor` defines no `@` operator; call `scorch.matmul`.
- The first call for a new combination of operation, formats and dtype compiles
  C++, which takes several seconds. `scorch.precompile_kernels()` compiles the common
  SpMM and SpGEMM kernels ahead of time.
- The API can change between releases.

## Documentation

- [Getting started](docs/source/getting_started/index.md): installation, quickstart, key concepts
- [User guide](docs/source/user_guide/index.md): sparse tensors, formats, operations, neural-network layers, `scorch.fuse`, autotuning
- [Compiler](docs/source/compiler/index.md): concrete index notation, lowering, workspaces, code generation
- [Performance](docs/source/performance/index.md): benchmarks and tuning
- [API reference](docs/source/api/index.md)

## Development

```bash
conda activate scorch
pytest tests                      # full suite; compiles kernels on first use
pytest -m "not perf"              # skip the performance tests
bash pre-commit.sh                # black, mypy, flake8
```

Tests compare every result with a PyTorch reference (`atol = rtol = 1e-3`). Kernels
are cached, so after changing code generation, point `TORCH_EXTENSIONS_DIR` at an
empty directory (the test suite does this) to make sure the change is compiled.

## Citation

If you use Scorch in your research, please cite the CGO 2026 paper:

> Bobby Yan, Alexander J. Root, Trevor Gale, David Broman, and Fredrik Kjolstad.
> Fast Autoscheduling for Sparse ML Frameworks. In *2026 IEEE/ACM International
> Symposium on Code Generation and Optimization (CGO)*, pages 28–43, 2026.
> [DOI](https://doi.org/10.1109/CGO68049.2026.11394842) ·
> [PDF](https://fredrikbk.com/publications/scorch.pdf)

```bibtex
@inproceedings{yan2026fast,
  author    = {Yan, Bobby and Root, Alexander J. and Gale, Trevor and Broman, David and Kjolstad, Fredrik},
  title     = {Fast Autoscheduling for Sparse {ML} Frameworks},
  booktitle = {2026 IEEE/ACM International Symposium on Code Generation and Optimization (CGO)},
  pages     = {28--43},
  year      = {2026},
  doi       = {10.1109/CGO68049.2026.11394842}
}
```

## License

Scorch is released under the [MIT License](LICENSE).
