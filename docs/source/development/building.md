# Building from source

This page covers the developer build: the editable install, how the native
`scorch_ops` extension is compiled and cached, and how generated kernels are built
and cached. To install Scorch for use, follow the {doc}`installation guide
</getting_started/installation>`.

Scorch has three kinds of native code:

1. **The `scorch_ops` extension**: the hand-written kernels and the code that
   loads and calls generated kernels. The first `import scorch` compiles it from
   the C++ files in `src/scorch/csrc/` and keeps it in `~/.cache/scorch/native/`.
   An edit to those files needs no command: the next import compiles them.
2. **The `scorch_torch_sparse` extension**: the kernels Scorch registers for
   PyTorch's own `+` and `-` of sparse tensors and its COO `to_dense`. It is compiled
   and cached the same way, the first time it is needed: at `import scorch`, unless
   `SCORCH_TORCH_OPERATORS=0` keeps PyTorch's kernels.
3. **Generated kernels**: for each operation and combination of formats, code
   generation emits C++, which Scorch compiles into a shared library at run
   time, caches on disk and loads through `scorch_ops`. See
   {doc}`/compiler/codegen`.

## The development environment

`bash setup.sh` creates the environment. With Conda installed, it creates a
Python 3.11 environment named `scorch` (after backing up an existing one),
installs `pybind11` from Conda and `torch>=2.6`, `numpy`, `scipy`, `ninja`,
`black`, `flake8`, `mypy`, `pytest` and plotting packages with pip, and runs the
editable install. Without Conda it creates `venv/` and installs
`requirements.txt`. Run every `pip`, `pytest` and `python` command below in that
environment:

```bash
conda activate scorch        # or: source venv/bin/activate
```

On macOS, `setup.sh` compiles with the system compiler (`CC=/usr/bin/clang`,
`CXX=/usr/bin/clang++`); its comments give compatibility with PyTorch as the
reason for not using Homebrew's LLVM. With Conda, it also installs an activation
script that sets the same two variables whenever the environment is activated.
Generated kernels are compiled with `$CXX` too (`c++` when it is unset). On
x86-64 with Conda, `setup.sh` installs `mkl<2025`, because MKL 2025 and later
need `libittnotify.so`.

## The editable install

```bash
pip install -e .
```

The distribution is pure Python: the install needs neither PyTorch nor a
compiler. It installs the `scorch` package and `src/scorch_ops.py`, which makes
`import scorch_ops` load the compiled extension. Rerun it only when
`pyproject.toml` changes.

## How `scorch_ops` is compiled

`src/scorch/_core/_native.py` names the extension's translation units (`SOURCES`:
`ops.cpp`, `kernel_library.cpp`, `sealed_values.cpp`, `schedule_key.cpp`,
`generated_kernel.cpp`, `kernel_timing.cpp`) and its flags (`EXTRA_COMPILE_ARGS`:
`-DSCORCH_ABI_WATCH_OWNER=1 -O3 -march=native -ffast-math -funroll-loops`).

When `scorch` is imported, it computes a digest of everything that changes what
the compiler produces: every source and header in `src/scorch/csrc/`, those flags,
PyTorch's version and location, the Python build, the compiler drivers (and, on
macOS, the clang and SDK behind `/usr/bin/c++`), the CPU, and the environment
variables the build reads (`scorch._core._native.BUILD_ENVIRONMENT`). If
`~/.cache/scorch/native/<name>-<digest>/` holds a module, Scorch loads it.
Otherwise a child process runs `src/scorch/_core/_native_build.py`: setuptools'
`build_ext` with `ScorchBuildExtension`, a subclass of PyTorch's `BuildExtension`
that adds PyTorch's include and library directories and the OpenMP flags
described below. It compiles in a staging directory, which is renamed into place
when the compile succeeds. The child runs with the importing process's `sys.path`
and interpreter options, and refuses to build if it imports a different PyTorch.
One process compiles at a time; the others wait on its lock and load its result.

So an edit to `src/scorch/csrc/` needs no command: the next import sees new
sources, compiles them, and keeps the old build beside the new one. Two worktrees
with different sources each get their own build, and a worktree on `PYTHONPATH`
never loads another tree's `scorch_ops`. A `scorch_ops*.so` left on the import
path by an older ahead-of-time build is refused with an error that names it;
delete it.

Each of these environment variables gives a build of its own:

- `SCORCH_BUILD_DEFINES="-DNAME=VALUE ..."` adds `-D` flags, so two values of a
  compile-time setting can be compared on one tree.
- `SCORCH_BUILD_TUNE_HOOKS=1` adds `-DSCORCH_TUNE_HOOKS`, the instrumented build
  that `tools/autotune_policy.py` measures.
- `CC`, `CXX`, `CFLAGS`, `LDFLAGS` and the rest of `BUILD_ENVIRONMENT` reach the
  compiler as in any setuptools build. `tests/sanitizers/run_sanitizers.sh`
  compiles an AddressSanitizer and UndefinedBehaviorSanitizer build this way.

`SCORCH_CACHE_DIR` moves the builds from `~/.cache/scorch` to another directory.
Each build directory holds `build.log`, `build.json` (what the digest covered) and
the sources it compiled.

## How `scorch_kernels` is compiled

The hand-written kernels (`spmm.h`, `kernels.h`, `sparse_grad.h` and the translation
units that instantiate them) are a second shared library, `scorch_kernels`, which
`scorch_ops` loads right after it is imported. The library includes no PyTorch,
pybind11 or Python header: its sources are `KERNEL_LIBRARY_SOURCES` and
`KERNEL_LIBRARY_HEADERS` in `src/scorch/_core/_native.py`, it is compiled with
`KERNEL_LIBRARY_COMPILE_ARGS` (`-std=c++17 -fvisibility=hidden -O3 -march=native
-ffast-math -funroll-loops` and OpenMP), and it exports one symbol,
`scorch_kernel_library`, which returns the table of entry points declared in
`csrc/kernel_library_abi.h`. `scorch_ops` checks the operands, calls a kernel
through the table, and turns the arrays it returns into tensors. The kernels reach
PyTorch only through functions `scorch_ops` gives the library when it loads it:
PyTorch's allocator (for a result whose size the kernel computes, a tensor over the
buffer the kernel allocated, which the library frees when PyTorch drops the tensor),
`at::parallel_for` (each chunk gets its range and `at::get_thread_num()`), and the
thread count.

Its build has its own identity and directory,
`~/.cache/scorch/native/scorch_kernels-<machine>-<digest>/`: a digest of its own
sources and headers, its flags, the compiler, the CPU, the build-relevant
environment variables, and the OpenMP header and runtime it uses, by their contents.
PyTorch's and Python's versions are not part of it, so a PyTorch upgrade that ships
the same OpenMP runtime keeps the library, and only `scorch_ops` is compiled again.
An edit to a file outside the library's sources leaves the library as it is. When
both builds are missing, they compile in parallel.

Both libraries are compiled with `SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST`, the digest of
the library's sources. Before using a library, `scorch_ops` checks that digest, the
table's version, the `SCORCH_TUNE_HOOKS` setting, and that both resolve
`omp_get_thread_num` to one OpenMP runtime, and the import fails with
`native_kernel_library_mismatch` or `native_kernel_library_openmp` if any differs, or
`native_kernel_library_load_failed` if the file cannot be loaded.

On Linux the library holds its own copy of the C++ runtime. A process uses one
`libstdc++`, the first one loaded, and `import torch` loads the system's, which can
be older than the compiler's: conda-forge's gcc 13 compiles code that needs
`CXXABI_1.3.13`, which Ubuntu 20.04's `libstdc++` lacks. So the link adds
`-static-libstdc++ -static-libgcc` with the runtime's symbols kept local, which is
safe because nothing of the runtime crosses the library's interface: the table and
the functions `scorch_ops` gives it are C, and no exception leaves either side. If
the compiler driver finds no `libstdc++.a` and `libgcc_eh.a` (Fedora packages them
as `libstdc++-static`), or that link fails, the library links the shared runtime, as
on macOS, where `libc++` is part of the system. `build.json` in the library's
directory records which (`cxx_runtime_linked`). Generated kernels make the same
choice (see below).

## Loading a build you made

`SCORCH_OPS_LIBRARY=/path/to/scorch_ops....so` loads that compiled module instead
of the cache's, and `SCORCH_KERNEL_LIBRARY=/path/to/scorch_kernels.so` does the same
for the kernel library. Each replaces one build: with only `SCORCH_OPS_LIBRARY` set,
Scorch finds or compiles `scorch_kernels` in its cache as usual, and with both set it
compiles nothing. Scorch cannot check that a `scorch_ops` was compiled for the
installed PyTorch and this CPU, so use these only for builds you made. The test suite
sets both (see {doc}`testing`).

`CMakeLists.txt` and `src/scorch/csrc/pybind.cpp` are not part of the build.

## How `scorch_torch_sparse` is compiled

`TORCH_SPARSE` in `src/scorch/_core/_native.py` names its one translation unit,
`torch_sparse_operators.cpp`, and its flags: `-O3 -march=native -funroll-loops
-ffp-contract=off`. There is no `-ffast-math`, and `-ffp-contract=off` stops the
compiler from fusing a multiply and an add, because each value must be rounded where
PyTorch's kernel rounds it; the source writes a fused multiply-add explicitly where
PyTorch's kernel has one on the machine's architecture. It is a module of its own so
that the code of `scorch_ops` is unchanged by it.

Its digest, cache directory, staging, lock and build log work as for `scorch_ops`, and
the digest covers every file in `src/scorch/csrc/`, so an edit to any of them compiles
both modules again. `scorch._core._native.load_torch_sparse()` compiles or loads it; it
is not put in `sys.modules`. `SCORCH_TORCH_SPARSE_LIBRARY=/path/to/scorch_torch_sparse....so`
loads that compiled module instead of the cache's, with the same caution as
`SCORCH_OPS_LIBRARY`.

## OpenMP

`ScorchBuildExtension` links the OpenMP runtime that PyTorch ships, so that a
process loads one OpenMP runtime:

- **macOS.** Compiles with `-Xpreprocessor -fopenmp`. The header is Homebrew's
  `omp.h` when `libomp` is installed there, and otherwise the one in PyTorch's
  include directory. Links PyTorch's `lib/libomp.dylib` by its full path, with an
  rpath. PyTorch's copy records an install name from the machine it was built on,
  so after linking, `ScorchBuildExtension` rewrites that reference with
  `install_name_tool` to the path of PyTorch's copy. If PyTorch has no
  `libomp.dylib`, it links Homebrew's with `-lomp`. When Python is a universal
  build (python.org's, Apple's), Scorch sets `ARCHFLAGS` to this machine's
  architecture, since `-march=native` names a CPU of one architecture.
- **Linux.** Compiles with `-fopenmp` and links the `libgomp*.so*` in PyTorch's
  `lib/` directory with an rpath, or uses `-fopenmp` when there is none.

Generated kernels link the same runtime in the same way
(`src/scorch/_core/compiler/compile_options.py`).

## Generated kernels and their cache

When an operation has no hand-written kernel, Scorch generates C++ for it.
`src/scorch/_core/utils.py` compiles the source with `$CXX` (default `c++`) and
`-std=c++17 -fPIC -fvisibility=hidden -O3 -march=native -ffast-math
-funroll-loops` plus the OpenMP flags, then links it with `-shared`; on Linux
it links `libstdc++` and `libgcc` statically when a trial link succeeds. The
source includes no PyTorch, pybind11 or Python header. `scorch_ops` loads the
library and calls it. On an Apple M5 Max, `einsum("ij,jk->ik", A, X)` with a
4096 × 4096 DCSR matrix `A` (1% nonzero) and a 4096 × 256 dense `X` took 2.1 s
on the first call with an empty cache, and 0.02 s in a new process once the
kernel was on disk.

Kernels are cached at two levels:

- **In memory**, for the life of the process: the loaded library, and the
  generated kernel for each combination of operation, formats, dtypes and
  options, so a repeated call skips scheduling and lowering too.
- **On disk**, under `TORCH_EXTENSIONS_DIR`. When the variable is unset, this is
  PyTorch's extension directory: `~/.cache/torch_extensions/py311_cpu/` on
  Linux and `~/Library/Caches/torch_extensions/py311_cpu/` on macOS, for
  Python 3.11. Each kernel has a directory
  `kernel_<hash>/scorch_<digest>/` holding the source (`main.cpp`), the object
  file and the library. The hash covers the kernel's full source and the
  PyTorch version, and the digest covers the source, the flags and the
  compiler, so a change to code generation that changes a kernel's source
  builds a new kernel.

The in-memory caches outlive an edit to the compiler, so test a change to code
generation in a new process. To compile every kernel from scratch, point
`TORCH_EXTENSIONS_DIR` at an empty directory, as the test suite does:

```bash
export TORCH_EXTENSIONS_DIR=$(mktemp -d)
```

## Check the build

```bash
python scripts/verify_quickstart.py
```

The script multiplies a 3 × 3 CSR matrix by a dense matrix with `scorch.matmul`
and with `scorch.einsum`, checks both against `A_dense @ B`, and prints the two
results. Then run the tests without the performance tests:

```bash
pytest -m "not perf"
```

## Troubleshooting

`ImportError: Scorch could not compile its native extension scorch_ops`
: The message quotes the end of the build log and names the whole log, which is
  kept in the build's staging directory. On macOS with Xcode 26 or newer, PyTorch
  2.6 and 2.7 cannot compile any extension; the message says so. Upgrade PyTorch.

`ImportError: Python found scorch_ops at …, which is not the build Scorch compiled`
: A `scorch_ops*.so` from an ahead-of-time build (an editable install from before
  Scorch compiled on first import, or `build_ext --inplace`) is on the import
  path. Delete the file the message names.

An edit under `src/scorch/csrc/` has no effect
: A process that imported Scorch before the edit keeps the `scorch_ops` it
  loaded. Start a new process. If `SCORCH_OPS_LIBRARY` is set, Scorch loads that
  file and compiles nothing; unset it.

A change to code generation has no effect
: A process that imported Scorch before the change keeps its in-memory kernels.
  Start a new process. If the change does not alter the emitted C++, it does not
  change the kernel.

A generated kernel fails to compile
: Scorch raises `KernelBuildError` with the compiler's output. The build
  directory keeps the source the compiler read.

Link or symbol errors when compiling on macOS
: Check that `CC` and `CXX` name the system `clang` and `clang++` (activate the
  `scorch` Conda environment, whose activation script sets them).

`import scorch` cannot load `libomp.dylib` on macOS
: The build rewrites the extension's reference to PyTorch's `libomp.dylib` to
  that file's full path. If loading still fails, delete the build's directory
  under `~/.cache/scorch/native/` (the error names it) and import Scorch again.

`libittnotify.so` errors on x86-64
: MKL 2025 and later depend on it. Install `mkl<2025`, as `setup.sh` does.

## See also

- {doc}`/getting_started/installation`: first-time setup and requirements.
- {doc}`/compiler/codegen`: how generated kernels are produced.
- {doc}`/development/testing`: running the tests.
