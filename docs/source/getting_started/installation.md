# Installation

Scorch is a CPU sparse-tensor library for PyTorch. It is installed from PyPI as
`scorch-sparse` and imported as `scorch`. This page covers the prerequisites, the
install itself, what the first import compiles and where it keeps the result, the
install from a clone for development, and how to verify the result.

Scorch runs on **Linux** and **macOS** (Apple Silicon and Intel). It is a **CPU
library — there is no CUDA build**. Windows is untested.

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | **3.10** or newer | `scorch_ops` uses a CPython 3.10 C API flag. |
| PyTorch | **2.6** or newer | **2.8** or newer on macOS with Xcode 26 or newer (see below). |
| C++ compiler | C++17 | Linux: GCC (`sudo apt install g++`). macOS: the Xcode Command Line Tools (`xcode-select --install`). |
| Python headers | — | Linux with the distribution's Python: `sudo apt install python3-dev` (Debian, Ubuntu) or `sudo dnf install python3-devel` (Fedora). Python from conda, uv, pyenv or python.org has them. |

The compiler is a run-time requirement, not only an install-time one: Scorch
generates and compiles a C++ kernel for each operation and combination of storage
formats it is given. OpenMP needs nothing extra. On Linux, GCC ships `omp.h` and
PyTorch bundles `libgomp`. On macOS, PyTorch's wheels ship `omp.h` and
`libomp.dylib`, and Scorch compiles and links against those, so Homebrew's
`libomp` is not needed.

:::{admonition} macOS with Xcode 26 or newer: use PyTorch 2.8 or newer
:class: important
PyTorch 2.6 and 2.7 specialize `std::is_arithmetic` in `c10/util/strong_type.h`,
which the C++ library of Xcode 26 (Apple clang 21) forbids, so no C++ extension
compiles against them there. Scorch's build error says so when it happens.
Upgrade with `pip install --upgrade torch`.
:::

## Install

```console
$ pip install scorch-sparse
```

or, in a [uv](https://docs.astral.sh/uv/) project,

```console
$ uv add scorch-sparse
```

The distribution is named `scorch-sparse` because `scorch` on PyPI is another
project; the package it installs is still `import scorch`. pip installs PyTorch
if it is not installed yet. On Linux, PyPI's PyTorch includes CUDA libraries that
Scorch does not use. To get the smaller CPU-only build, install PyTorch first from
its CPU index, or let uv choose it:

```console
$ pip install torch --index-url https://download.pytorch.org/whl/cpu
$ pip install scorch-sparse
```

```console
$ uv pip install scorch-sparse --torch-backend cpu
```

To install the latest commit from GitHub instead of a release:

```console
$ pip install git+https://github.com/bobbyyyan/scorch
```

(native-extension-and-openmp)=
## The first import compiles `scorch_ops`

Scorch's hand-written kernels (CSR × dense SpMM, SDDMM, sparse softmax and the
others in `src/scorch/csrc/`) live in a native extension, `scorch_ops`. It is
compiled against PyTorch's C++ API, parts of which change between PyTorch
releases, and with `-march=native`, so a compiled copy is valid for one PyTorch
installation and one kind of CPU. The wheel therefore carries the C++ sources,
and the first `import scorch` compiles them:

```console
$ python -c "import scorch"
scorch: compiling scorch_ops, Scorch's native extension, for this machine. This happens once per PyTorch installation and can take a few minutes (log: …/build.log).
scorch: compiled scorch_ops in 25 s; it is kept in ~/.cache/scorch/native/scorch_ops-torch2.15.0-cpython-311-…
```

That took 25 seconds on an Apple M5; machines with fewer cores take longer. Every
later import loads the compiled module directly. The build is keyed on everything
that changes what the compiler produces: the C++ sources, the compile flags,
PyTorch's version and location, the Python build, the compiler, the CPU, and the
environment variables setuptools and the compiler read (`CC`, `CXX`, `CFLAGS`,
`LDFLAGS`, `CPATH` and the others in `scorch._core._native.BUILD_ENVIRONMENT`). A
change to any of them gets a build of its own, so upgrading PyTorch or sharing a
home directory between machines with different CPUs never loads a module
compiled for something else.

- **Where builds are kept:** `$SCORCH_CACHE_DIR/native/`, else
  `$XDG_CACHE_HOME/scorch/native/`, else `~/.cache/scorch/native/`. Each build's
  directory holds the module, its `build.log`, `build.json` (what it was keyed on)
  and a copy of the sources it was compiled from. Deleting the directory is always
  safe: the next import compiles again.
- **Compiling ahead of time:** run `python -c "import scorch"` with the
  environment the program will run with, on a machine with the same CPU: a build
  is compiled with `-march=native`, so a container image built on one machine
  compiles again (and needs a compiler and a writable cache) on a machine with
  another CPU.
- **Upgrading the compiler in place** (a new Xcode or Command Line Tools, a
  distribution's GCC package) is detected from the compiler's files; a compiler
  reached through a wrapper the key cannot see into keeps the old build. Delete
  `~/.cache/scorch/native/` to compile again.
- **Concurrent first imports:** one process compiles while the others wait for it
  (a lock file beside the build directory) and then load its result. On a
  filesystem without `flock` each process compiles on its own, and the first to
  finish publishes its build. A build is
  compiled in a staging directory and renamed into place only when it succeeded,
  so a failed or killed build never leaves a partial module behind.
- **When the compile fails:** `import scorch` raises an `ImportError` with the end
  of the build log, the path of the whole log, and what Scorch needs to compile.

The flags are `-O3 -march=native -ffast-math -funroll-loops` plus OpenMP. On
macOS the extension is compiled with `-Xpreprocessor -fopenmp` and linked against
PyTorch's own `libomp.dylib` by its full path, so a second OpenMP runtime is
never loaded beside PyTorch's. On Linux it is compiled with `-fopenmp` and linked
against PyTorch's bundled `libgomp`.

## Install from a clone, for development

`setup.sh` makes a complete development environment:

```console
$ git clone https://github.com/bobbyyyan/scorch && cd scorch
$ bash setup.sh
```

When `conda` is available (the preferred path) `setup.sh` will:

1. Detect macOS and export `CC=/usr/bin/clang` / `CXX=/usr/bin/clang++`, so the
   system clang compiles rather than a Homebrew LLVM on `PATH`.
2. Back up any existing `scorch` environment, then create a fresh
   `conda create -n scorch python=3.11`.
3. Install `pybind11` via conda (pinning `mkl<2025` on x86-64), then install
   PyTorch and the rest via **pip** — not the conda `pytorch` channel, which
   pins an older torch that fails to compile under recent toolchains:

   ```bash
   pip install "torch>=2.6" "numpy<2" scipy ninja \
       black flake8 mypy pytest matplotlib pandas seaborn
   ```
4. On macOS, write conda `activate.d` / `deactivate.d` hooks so that every
   `conda activate scorch` re-pins `CC`/`CXX` to the system clang.
5. Install Scorch in editable mode, which installs Python
   code only.
6. Verify with `python3 -c "import scorch"`, which compiles `scorch_ops`.

If `conda` is not found, `setup.sh` falls back to a `venv/` virtual environment
(Python ≥ 3.10) and installs from `requirements.txt`. By hand, the same
sequence is:

```bash
python3 -m venv venv && source venv/bin/activate   # Python >= 3.10
pip install -r requirements.txt
pip install -e .
```

There is no rebuild step. After editing anything under `src/scorch/csrc/`, the
next `import scorch` sees different sources and compiles `scorch_ops` again; the
build for the old sources stays in the cache, so switching back to them loads it
without compiling.

## Verifying the install

A minimal end-to-end check — build two sparse tensors, multiply them, and confirm
the result matches a dense PyTorch reference:

```python
import torch
import scorch

A = scorch.from_torch(
    torch.tensor([[1., 0., 2.], [0., 3., 0.], [4., 0., 5.]]), "A"
)
B = scorch.from_torch(torch.tensor([[1., 2.], [3., 4.], [5., 6.]]), "B")

C = scorch.matmul(A, B)

expected = torch.tensor([[1., 0., 2.], [0., 3., 0.], [4., 0., 5.]]) @ \
    torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
assert torch.allclose(C.to_torch(), expected, atol=1e-3, rtol=1e-3)
```

The first call JIT-compiles a kernel, so it is slower than subsequent runs.

The repo also ships a script that runs the full README workflow (`from_torch` →
{func}`~scorch.matmul` → {func}`~scorch.einsum`):

```console
$ python scripts/verify_quickstart.py
```

It prints two identical 3×2 tensors. For a broader check, run the test suite
(skip the slow performance tests with `-m "not perf"`):

```console
$ pytest -m "not perf"
```

## Troubleshooting

**`ImportError: Scorch could not compile its native extension scorch_ops`.** The
message quotes the end of the build log and names the whole log. The usual causes
are a missing compiler or missing Python headers (`Python.h: No such file or
directory`; install them as in [Prerequisites](#prerequisites)), and on macOS with
Xcode 26 or newer, PyTorch 2.6 or 2.7 (upgrade PyTorch). The message names the
cause when it is one of these.

**`ImportError: Python found scorch_ops at …, which is not the build Scorch
compiled`.** A `scorch_ops*.so` from an install that compiled the extension ahead
of time (Scorch before it compiled on first import, or a
`build_ext --inplace`) is on the import path ahead of Scorch's own. Delete the
file the message names.

**`Scorch cannot write its cache directory`** or **`could not write its build`.**
Set `SCORCH_CACHE_DIR` to a writable directory with a few hundred megabytes free.

**`… has no scorch_ops…, and this filesystem has no file locks`.** A build
directory was damaged (its module deleted) on a filesystem where Scorch cannot lock
the cache, so it does not replace the directory while another process might be
writing there. Delete the directory the message names.

**Upgrading a clone installed before Scorch compiled on first import.** That
install's distribution was named `scorch`, and it left a compiled
`src/scorch_ops*.so` in the tree. Run `pip uninstall scorch`, delete the `.so`,
then `pip install -e .`.

(jit-kernel-cache-and-rebuilds)=
**A codegen change seems to have no effect (stale JIT cache).** Generic sparse
ops are lowered to C++ and JIT-compiled at runtime, then cached as shared
libraries keyed by their source. A stale cache can mask a codegen edit. The cache
lives under `TORCH_EXTENSIONS_DIR` (default `~/.cache/torch_extensions/…`); point
it at a fresh directory to force recompilation:

```bash
export TORCH_EXTENSIONS_DIR=$(mktemp -d)
```

The test suite already does this automatically via a session fixture, so tests
never see a stale kernel.

## Next steps

- {doc}`Quickstart </getting_started/quickstart>` — your first sparse matmul and
  einsum, end to end.
- {doc}`Building from source </development/building>` — deeper detail on the
  build system, compile flags, and the JIT codegen path.
