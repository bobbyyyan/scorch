# Installation

Scorch is installed from PyPI as `scorchpy` and imported as `scorch`. This
page lists the prerequisites, the install, what the first import compiles and
where it keeps the result, the install from a clone for development, and how to
check the result.

Scorch's kernels run on the CPU (x86-64 and ARM64) and are tested on Linux and
macOS. There is no CUDA build. Windows is untested: a native Windows build would
need MSVC equivalents of the GCC/Clang flags Scorch compiles with. WSL2 provides a
Linux environment where the Linux steps should apply, but that is untested too.

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.11 or newer | Python 3.10 reached its end of life in October 2026, and PyTorch 2.15 dropped it. |
| PyTorch | 2.6 or newer | 2.8 or newer on macOS with Xcode 26 or newer (see below). |
| C++ compiler | C++17 | Linux: GCC (`sudo apt install g++`). macOS: the Xcode Command Line Tools (`xcode-select --install`). |
| Python headers | Any | Linux with the distribution's Python: `sudo apt install python3-dev` (Debian, Ubuntu) or `sudo dnf install python3-devel` (Fedora). Python from Conda, uv, pyenv or python.org includes them. |

Scorch needs the compiler at run time as well as at install time: it generates and
compiles a C++ kernel for each operation and combination of storage formats it is
given. OpenMP needs nothing extra. On Linux, GCC ships `omp.h` and PyTorch bundles
`libgomp`. On macOS, PyTorch's wheels ship `omp.h` and `libomp.dylib`, and Scorch
compiles and links against those, so Homebrew's `libomp` is not needed.

:::{admonition} macOS with Xcode 26 or newer: use PyTorch 2.8 or newer
:class: important
PyTorch 2.6 and 2.7 specialize `std::is_arithmetic` in `c10/util/strong_type.h`,
which the C++ library of Xcode 26 (Apple clang 21) forbids, so no C++ extension
compiles against them there. Scorch's build error says so when it happens.
Upgrade with `pip install --upgrade torch`.
:::

## Install

```bash
pip install scorchpy
```

or, in a [uv](https://docs.astral.sh/uv/) project,

```bash
uv add scorchpy
```

The distribution is named `scorchpy` because `scorch` on PyPI is another
project; the package it installs is `scorch`. pip installs PyTorch if it is not
installed yet. On Linux, PyPI's PyTorch includes CUDA libraries that Scorch does
not use. To get the smaller CPU-only build, install PyTorch from its CPU index
first, or let uv choose it:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install scorchpy
```

```bash
uv pip install scorchpy --torch-backend cpu
```

To install the latest commit from GitHub instead of a release:

```bash
pip install git+https://github.com/bobbyyyan/scorch
```

(native-extension-and-openmp)=
## The first import compiles `scorch_ops`

Scorch's hand-written kernels (CSR × dense SpMM, SDDMM, sparse softmax and the
others in `src/scorch/csrc/`) are in a native extension, `scorch_ops`. It is
compiled against PyTorch's C++ API, parts of which change between PyTorch
releases, and with `-march=native`, so a compiled copy is valid for one PyTorch
installation and one kind of CPU. The wheel therefore carries the C++ sources, and
the first `import scorch` compiles them:

```console
$ python -c "import scorch"
scorch: compiling scorch_ops, Scorch's native extension, for this machine. This happens once per PyTorch installation and can take a few minutes (log: …/build.log).
scorch: compiled scorch_ops in 25 s; it is kept in ~/.cache/scorch/native/scorch_ops-torch2.13.0-cpython-311-…
```

That took 25 seconds on an Apple M5; machines with fewer cores take longer. Later
imports load the compiled module. The build is keyed on everything that changes
what the compiler produces: the C++ sources, the compile flags, PyTorch's version
and location, the Python build, the compiler, the CPU, and the environment
variables setuptools and the compiler read (`CC`, `CXX`, `CFLAGS`, `LDFLAGS`,
`CPATH` and the others in `scorch._core._native.BUILD_ENVIRONMENT`). A change to
any of them gets a build of its own, so upgrading PyTorch, or sharing a home
directory between machines with different CPUs, never loads a module compiled for
something else.

Where builds are kept
: `$SCORCH_CACHE_DIR/native/`, else `$XDG_CACHE_HOME/scorch/native/`, else
  `~/.cache/scorch/native/`. Each build's directory holds the module, its
  `build.log`, `build.json` (what the build was keyed on) and a copy of the sources
  it was compiled from. Deleting the directory is safe: the next import compiles
  again.

Compiling ahead of time
: Run `python -c "import scorch"` with the environment the program will run with,
  on a machine with the same CPU. A build is compiled with `-march=native`, so a
  container image built on one machine compiles again on a machine with another
  CPU, and needs a compiler and a writable cache there.

Upgrading the compiler in place
: A new Xcode or Command Line Tools, or a new version of a distribution's GCC
  package, is detected from the compiler's files. A compiler reached through a
  wrapper the key cannot see into keeps the old build; delete
  `~/.cache/scorch/native/` to compile again.

Concurrent first imports
: One process compiles while the others wait for it, on a lock file beside the
  build directory, and then load its result. On a filesystem without `flock` each
  process compiles on its own, and the first to finish publishes its build. A
  build is compiled in a staging directory and renamed into place only when it
  succeeded, so a failed or killed build never leaves a partial module behind.

When the compile fails
: `import scorch` raises an `ImportError` with the end of the build log, the path
  of the whole log, and what Scorch needs to compile.

The flags are `-O3 -march=native -ffast-math -funroll-loops` plus OpenMP. Both
`scorch_ops` and the generated kernels link the OpenMP runtime that ships with
PyTorch, so a process loads one OpenMP runtime:

macOS
: Compile with `-Xpreprocessor -fopenmp`. Link PyTorch's `libomp.dylib` by its
  full path, with an rpath to PyTorch's `lib` directory; if PyTorch has no
  `libomp.dylib`, link Homebrew's with `-lomp`. After linking `scorch_ops`, the
  build rewrites its reference to `libomp.dylib` with `install_name_tool`, because
  PyTorch's copy records an install name from the machine PyTorch was built on.

Linux
: Compile with `-fopenmp`. Link the `libgomp` in PyTorch's `lib` directory with an
  rpath when there is one, else link with `-fopenmp`.

## Install from a clone, for development

```bash
git clone https://github.com/bobbyyyan/scorch.git
cd scorch
bash setup.sh
conda activate scorch         # or `source venv/bin/activate` when Conda is not installed
python scripts/verify_quickstart.py
```

`setup.sh` creates a Python 3.11 Conda environment named `scorch` or, without
Conda, a `venv/` directory. With Conda, it runs these steps:

1. On macOS, set `CC=/usr/bin/clang` and `CXX=/usr/bin/clang++`, so that Apple's
   clang compiles rather than a Homebrew LLVM on `PATH`.
2. If an environment named `scorch` exists, clone it to
   `scorch_backup_<date>_<time>` and remove it. Then create `scorch` with
   `python=3.11`.
3. Install `pybind11` with Conda (with `mkl<2025` on x86-64), then install PyTorch
   and the other packages with pip. The Conda `pytorch` channel is not used for
   PyTorch: it provides an older PyTorch that fails to compile with recent
   toolchains.

   ```bash
   pip install "torch>=2.6" numpy scipy ninja black flake8 mypy pytest matplotlib pandas seaborn
   ```

4. On macOS, add Conda activation hooks that set `CC` and `CXX` to Apple's clang
   on every `conda activate scorch` and unset them on deactivation.
5. Upgrade `pip` and `setuptools`, then run
   `pip install -e . --no-build-isolation`, which compiles nothing.
6. Run `import scorch`, which compiles `scorch_ops`.

Without Conda, `setup.sh` checks that `python3` is 3.11 or newer, creates `venv/`
if it does not exist, installs `requirements.txt`, and then runs steps 5 and 6.
The same steps by hand are:

```bash
python3 -m venv venv && source venv/bin/activate   # Python 3.11 or newer
pip install -r requirements.txt
pip install -e .
```

There is no rebuild step. After you edit anything under `src/scorch/csrc/`, the
next `import scorch` sees different sources and compiles `scorch_ops` again. The
build for the old sources stays in the cache, so switching back to them loads it
without compiling.

## Verify the install

```bash
python scripts/verify_quickstart.py
```

The script converts a 3 × 3 matrix to CSR, multiplies it by a 3 × 2 matrix with
{func}`~scorch.matmul` and with {func}`~scorch.einsum`, checks both against
PyTorch, and prints the two results:

```text
tensor([[11., 14.],
        [ 9., 12.],
        [29., 38.]])
tensor([[11., 14.],
        [ 9., 12.],
        [29., 38.]])
```

For a broader check, run the test suite. `-m "not perf"` skips the performance
tests.

```bash
pytest -m "not perf"
```

## Troubleshooting

**`ImportError: Scorch could not compile its native extension scorch_ops`.** The
message quotes the end of the build log and names the whole log. The usual causes
are a missing compiler or missing Python headers (`Python.h: No such file or
directory`; install them as in [Prerequisites](#prerequisites)) and, on macOS with
Xcode 26 or newer, PyTorch 2.6 or 2.7 (upgrade PyTorch). The message names the
cause when it is one of these.

**`ImportError: Python found scorch_ops at …, which is not the build Scorch
compiled`.** A `scorch_ops*.so` from an install that compiled the extension ahead
of time (a Scorch that did not yet compile on first import, or a
`build_ext --inplace`) is on the import path ahead of Scorch's own. Delete the file
the message names.

**`Scorch cannot write its cache directory`** or **`could not write its build`.**
Set `SCORCH_CACHE_DIR` to a writable directory with a few hundred megabytes free.

**`… has no scorch_ops…, and this filesystem has no file locks`.** A build
directory was damaged (its module deleted) on a filesystem where Scorch cannot lock
the cache, so it does not replace the directory while another process might be
writing there. Delete the directory the message names.

**A clone installed before Scorch compiled on first import.** That install's
distribution was named `scorch`, and it left a compiled `src/scorch_ops*.so` in
the tree. Run `pip uninstall scorch`, delete the `.so`, then `pip install -e .`.

(jit-kernel-cache-and-rebuilds)=
**Where compiled kernels are stored.** Each generated kernel is a directory
`kernel_<hash>/scorch_<digest>/` holding `main.cpp` and the shared library, under
`TORCH_EXTENSIONS_DIR` when it is set. Otherwise the directory is PyTorch's
extension build root, for example `~/.cache/torch_extensions/py311_cpu` on Linux or
`~/Library/Caches/torch_extensions/py311_cpu` on macOS; the last component names
the Python version and the PyTorch build. The hash and the digest are computed
from the generated source, the compiler flags and the build options, so generated
code that differs is compiled into a new directory. To start from an empty cache,
point `TORCH_EXTENSIONS_DIR` at a new directory:

```bash
export TORCH_EXTENSIONS_DIR=$(mktemp -d)
```

The test suite sets `TORCH_EXTENSIONS_DIR` to a temporary directory for each run.

## Next steps

- {doc}`Quickstart </getting_started/quickstart>`: sparse products on PyTorch
  tensors and on Scorch tensors.
- {doc}`Building from source </development/building>`: the build system, compile
  flags and code generation in more detail.
