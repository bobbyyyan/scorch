# Building from source

This page covers the developer build in detail: how the native `scorch_ops`
extension is compiled on first import and kept in a cache, what an edit to
`src/scorch/csrc/` does, and how Scorch's two-tier compile cache can quietly mask
codegen changes if you don't clear it. If you only want to *use* Scorch, the
shorter path is on the {doc}`installation page </getting_started/installation>`;
this page is for people hacking on the library itself.

Scorch has two independently compiled C++ layers, and most build confusion comes
from not knowing which one you're rebuilding:

1. **The prebuilt `scorch_ops` extension** — hand-optimized kernels in
   `src/scorch/csrc/` (`ops.cpp`, `spmm.h`, `kernels.h`, …), compiled by the first
   `import scorch` for each set of sources, PyTorch and machine, and kept in
   `~/.cache/scorch/native/` (`src/scorch/_core/_native.py`).
2. **JIT-generated kernels** — the generic sparse path lowers each operation to a
   C++ source string and compiles it at runtime, caching the shared library under
   `TORCH_EXTENSIONS_DIR`. See {doc}`/compiler/codegen`.

Editing `src/scorch/csrc/` affects (1); editing the compiler affects (2); they
have separate caches.

## Activate the `scorch` conda env first

Every `pip`, `pytest`, and `python` invocation in this repo assumes the `scorch`
conda environment:

```bash
conda activate scorch
```

On macOS, activating the env also runs an `activate.d` hook that re-pins the
compiler to system clang (`CC=/usr/bin/clang`, `CXX=/usr/bin/clang++`). This is
deliberate: torch's C++ ABI is built with the system toolchain, and building
`scorch_ops` with Homebrew LLVM instead produces link/runtime mismatches.

:::{note}
If you don't have conda, `setup.sh` falls back to a `venv/` and
`requirements.txt` (Python ≥ 3.10). The conda path is canonical for development;
the venv path is the no-conda fallback. Full first-time setup lives on the
{doc}`installation page </getting_started/installation>`.
:::

## The editable install

```bash
conda activate scorch
pip install -e .
```

The build is pure Python: it needs neither torch nor a compiler, and it installs
the `scorch` package and `scorch_ops.py`, which stands in for the extension until
its first import. Rerun it only when `pyproject.toml` changes.

## How `scorch_ops` is compiled

`src/scorch/_core/_native.py` names the extension's translation units (`SOURCES`) and
its flags (`EXTRA_COMPILE_ARGS`: `-DSCORCH_ABI_WATCH_OWNER=1 -O3 -march=native
-ffast-math -funroll-loops`). When `scorch` is imported it computes the build's
identity: a digest of every source and header in `src/scorch/csrc/`, those flags,
PyTorch's version and location, the Python build, the compiler drivers (and, on
macOS, the clang and SDK behind `/usr/bin/c++`), the CPU, and the build-relevant
environment variables (`scorch._core._native.BUILD_ENVIRONMENT`).
If `~/.cache/scorch/native/<name>-<digest>/` holds a module, it is loaded. If not,
a child process runs `src/scorch/_core/_native_build.py`, which is setuptools'
`build_ext` with `ScorchBuildExtension` (torch's `BuildExtension` plus the
PyTorch include/library paths and the platform-specific OpenMP flags), in a
staging directory that is renamed into place when the compile succeeds. The child
runs with the importing process's `sys.path` and interpreter options, and refuses
to build if it imports a different PyTorch. One process compiles at a time; the
others wait for its lock and load its result.

So an edit to `src/scorch/csrc/` needs no command at all: the next import sees
new sources, compiles them, and keeps the old build beside the new one. Two
worktrees with different sources each get their own build, and a worktree on
`PYTHONPATH` can never load another tree's `scorch_ops`. A `scorch_ops*.so` left
on the import path by an older, ahead-of-time build is refused with an error that
names it; delete it.

Build variants are environment variables, and each gets its own cache entry:

- `SCORCH_BUILD_DEFINES="-DNAME=VALUE ..."` adds `-D` flags, so a configuration
  that is compile-time by design can be compared by flipping a variable on one
  tree.
- `SCORCH_BUILD_TUNE_HOOKS=1` builds the instrumented extension
  `tools/autotune_policy.py` sweeps (`-DSCORCH_TUNE_HOOKS`).
- `CC`, `CXX`, `CFLAGS`, `LDFLAGS` and the rest of `BUILD_ENVIRONMENT` reach the
  compiler as they do in any setuptools build (`tests/sanitizers/run_sanitizers.sh`
  compiles an ASan/UBSan `scorch_ops` this way).

Set `SCORCH_CACHE_DIR` to keep builds somewhere other than `~/.cache/scorch`.
Each build directory holds `build.log`, `build.json` (its identity) and the
sources it compiled, so a build can always be traced back to what made it.

`SCORCH_OPS_LIBRARY=/path/to/scorch_ops....so` loads that compiled module instead
of the cache's and compiles nothing. Scorch cannot check that the file was compiled
from the current sources for the installed PyTorch and this CPU, so use it only for
a build you made. The test suite sets it (see {doc}`testing`).

:::{note}
`CMakeLists.txt` and `src/scorch/csrc/pybind.cpp` exist in the tree but are
**legacy / IDE-indexing only** — they are not the supported build path.
:::

## The two-tier JIT cache and `TORCH_EXTENSIONS_DIR`

Operations that don't hit a prebuilt kernel go through the compiler pipeline
({doc}`/compiler/codegen`): Scorch emits a C++ source string and compiles it at
runtime with `torch.utils.cpp_extension.load_inline`. To avoid recompiling on
every call, results are memoized at two levels:

Operation and kernel caches (in-memory)
: Keyed by canonical operation, layout, dtype, output-format, schedule, and build
  identity in `ops.py`. They live only for the process.

On-disk `.so` cache
: torch writes the compiled shared objects under `TORCH_EXTENSIONS_DIR` (default
  `~/.cache/torch_extensions/…`). This persists across processes, so the compile
  cost for a given kernel is paid once and reused forever after.

Both caches are what make Scorch fast to *use*. They are also what make codegen
changes frustrating to *develop*: after you edit the compiler, an unchanged cache
key will happily serve you the **old** compiled kernel, and your change appears to
do nothing.

:::{warning}
When you change codegen or a C++ template and your edit seems to have no effect,
suspect a stale cache first. Clear the JIT build directory so the next run
recompiles from your new source:

```bash
rm -rf ~/.cache/torch_extensions        # or wherever TORCH_EXTENSIONS_DIR points
```

Or point `TORCH_EXTENSIONS_DIR` at a throwaway directory for the session:

```bash
export TORCH_EXTENSIONS_DIR=$(mktemp -d)
```
:::

The test suite handles this automatically. A session-scoped autouse fixture in
`tests/conftest.py` redirects `TORCH_EXTENSIONS_DIR` to a fresh temporary
directory for the whole run and restores the original afterward — so `pytest`
always exercises freshly generated kernels rather than a cache from a previous
edit. When reproducing a codegen bug outside pytest, replicate that isolation
manually with the commands above.

## Platform-specific OpenMP linking

Scorch's kernels are OpenMP-parallel, and the trickiest part of the build is
linking OpenMP *without* introducing two conflicting OpenMP runtimes into the same
process. `ScorchBuildExtension` (`src/scorch/_core/_native_build.py`) handles this per
platform, preferring the copy that PyTorch itself already loaded:

**macOS (Darwin).** Compiled with `-Xpreprocessor -fopenmp`; the header is the
`omp.h` PyTorch's wheels ship in their include directory. For *linking*, it
prefers torch's bundled `libomp.dylib` — linking the full path and adding an
rpath so it resolves at runtime — precisely to stop the linker from picking up
Homebrew's separate libomp and creating a dual-runtime conflict. If torch's copy
is missing, it falls back to `-lomp` against Homebrew's libomp. When Python
itself is a universal build (python.org's, Apple's), Scorch sets `ARCHFLAGS` to
this machine's architecture, since `-march=native` names a CPU only that
architecture has.

**Linux.** Compiled with `-fopenmp`. For linking, it prefers torch's bundled
`libgomp*.so*` (globbed from torch's `lib/` directory) plus an rpath, again to
avoid a PyTorch-copy-vs-system-copy conflict. Fallback is plain `-fopenmp`.

## Verify the build

After building, confirm the extension imports and a real op runs end to end:

```bash
python scripts/verify_quickstart.py
```

or inline — this mirrors the project's correctness convention of checking against
a dense PyTorch reference:

```python
import torch
import scorch

A = scorch.from_torch(
    torch.tensor([[1., 0., 2.], [0., 3., 0.], [4., 0., 5.]]), "A"
)
B = scorch.from_torch(torch.tensor([[1., 2.], [3., 4.], [5., 6.]]), "B")

C = scorch.matmul(A, B)
ref = torch.matmul(
    torch.tensor([[1., 0., 2.], [0., 3., 0.], [4., 0., 5.]]),
    torch.tensor([[1., 2.], [3., 4.], [5., 6.]]),
)
assert torch.allclose(C.to_torch(), ref, atol=1e-3, rtol=1e-3)
```

Then run the suite (skip the slow perf-marked tests for a quick check):

```bash
pytest -m "not perf"
```

## Troubleshooting

`ImportError: Scorch could not compile its native extension scorch_ops`
: The message quotes the end of the build log and names the whole log, which is
  kept in the build's staging directory. On macOS with Xcode 26 or newer, PyTorch
  2.6 and 2.7 cannot compile any extension; the message says so; upgrade PyTorch.

`ImportError: Python found scorch_ops at …, which is not the build Scorch compiled`
: A `scorch_ops*.so` from an ahead-of-time build (an editable install from before
  Scorch compiled on first import, or `build_ext --inplace`) is on the import
  path. Delete the file the message names.

A codegen/compiler change appears to do nothing
: A stale JIT kernel is being served from cache. Clear `TORCH_EXTENSIONS_DIR`
  (`rm -rf ~/.cache/torch_extensions`) or point it at a fresh temp directory, then
  re-run. See {doc}`/compiler/codegen`.

Wrong compiler picked up on macOS (link/ABI errors, symbol mismatches)
: Make sure you're in the `scorch` conda env so the `activate.d` hook pins
  `CC`/`CXX` to system clang. Building with Homebrew LLVM against torch's
  system-clang ABI produces exactly these errors.

`scorch_ops` fails to `dlopen` on Apple Silicon (libomp resolves to the wrong path)
: The build rewrites the extension's reference to torch's `libomp.dylib` to that
  file's full path. If loading still fails, delete the build's directory under
  `~/.cache/scorch/native/` (the error names it) and import Scorch again.

`libittnotify.so` / VTune ITT errors on x86_64 macOS/Linux
: Newer MKL (2025+) introduced this dependency. `setup.sh` pins `mkl<2025` on
  x86_64 to avoid it; do the same in a manual environment.

## Next steps

- {doc}`/getting_started/installation` — first-time setup, prerequisites, and the
  conda vs. venv paths.
- {doc}`/compiler/codegen` — how JIT kernels are generated and compiled, and what
  the cache actually stores.
- {doc}`/development/contributing` — dev workflow, style, and the performance
  policy for kernel changes.
