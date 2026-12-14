# Architecture

This page maps the repository: which file implements each stage of the compiler,
where the native code lives, and where new code goes. The
{doc}`compiler section </compiler/index>` and the {doc}`pipeline walk-through
</compiler/pipeline>` explain what each stage does.

## Repository layout

```text
scorch/
├── src/scorch/                  # the Python package
│   ├── __init__.py              #   public names; other attributes are read from torch
│   ├── sparse.py                #   scorch.sparse: torch.sparse with Scorch's spsolve
│   ├── exceptions.py            #   ScorchError and its subclasses
│   ├── csrc/                    #   C++ sources and headers
│   └── _core/                   #   the implementation, a private package
│       ├── ops.py               #     matmul, einsum, spmv, the fused layer functions
│       ├── stensor.py           #     STensor and its conversions
│       ├── format.py            #     TensorFormat, LevelFormat, LevelType
│       ├── storage.py           #     SparseStorage, TensorIndex: values and index arrays
│       ├── layout.py            #     TensorLayout, TensorMetadata, TensorSpec
│       ├── prebuilt_kernels.py  #     which hand-written kernel serves which product
│       ├── tiling.py            #     tiling selector and autotune levels
│       ├── plan.py              #     cached call plans for repeated CSR × dense products
│       ├── matmul_rules.py      #     torch.matmul's rank rules as einsum expressions
│       ├── broadcasting.py      #     every torch.einsum form and broadcast in the compiler's form
│       ├── elementwise.py       #     STensor + - * / // with torch's broadcasting; squeeze, expand
│       ├── torch_operators.py   #     Scorch's kernels for torch's own sparse + and -, COO to_dense
│       ├── autograd.py          #     gradients of sparse × dense products
│       ├── stensor_grad.py      #     autograd for an STensor's values
│       ├── einsum_grad.py       #     gradients of einsum
│       ├── threads.py           #     set_num_threads
│       ├── trace.py             #     @scorch.fuse
│       ├── utils.py             #     building, caching and loading generated kernels
│       ├── _native.py           #     compiles or loads scorch_ops and scorch_torch_sparse
│       ├── _native_build.py     #     the build_ext command that compiles them
│       └── compiler/            #     the sparse tensor compiler
├── src/scorch_ops.py            # makes `import scorch_ops` load the compiled extension
├── tests/                       # pytest suite
├── examples/                    # GCN, sparse autoencoder, sparse transformer, kernels
├── bench/                       # benchmark harnesses
├── tools/                       # benchmarking and tuning scripts
├── docs/                        # this documentation
├── pyproject.toml               # package metadata (a pure-Python distribution)
├── setup.sh                     # creates the development environment
└── pre-commit.sh                # black, mypy and flake8
```

On this page, a path that starts with `csrc/` is in `src/scorch/`, and a path
that does not start with `src/`, `csrc/` or `tests/` is in `src/scorch/_core/`.

`import scorch` defines `matmul`, `einsum` and the other names in
`scorch.__all__`. A module-level `__getattr__` in `src/scorch/__init__.py`
returns `getattr(torch, name)` for every other name, which is what makes
`import scorch as torch` work.

## Stages and files

| Stage | What it does | Files |
|---|---|---|
| Dispatch | sends a call to PyTorch, a hand-written kernel or the compiler | `ops.py`, `prebuilt_kernels.py`, `tiling.py`, `plan.py` |
| Concrete index notation | represents the operation as `forall`, `where` and assignment statements | `compiler/cin.py` |
| Scheduling | chooses loop order, workspaces, tiling and parallel loops | `compiler/scheduler.py` |
| Lowering | merges sparse operands with iteration lattices and emits LLIR, Scorch's low-level loop IR | `compiler/cin_lowerer.py`, `compiler/iterator.py`, `compiler/iter_lattice.py` |
| LLIR passes | rewrites the loops before code generation | `compiler/llir_pass_manager.py`, `compiler/*_pass.py` |
| Code generation | prints LLIR as C++ | `compiler/codegen.py` |
| Build and load | compiles the C++ into a shared library, caches it, loads it | `utils.py`, `compiler/compile_options.py`, `csrc/generated_kernel.cpp` |
| Execution | calls the kernel and wraps its arrays as a result | `ops.py`, `stensor.py` |

```{mermaid}
flowchart TD
    U["scorch.matmul / scorch.einsum"] --> D["Dispatch<br/>ops.py"]
    D -->|two dense operands| T["torch.matmul / torch.einsum"]
    D -->|hand-written kernel matches| K["scorch_ops kernel<br/>csrc/"]
    D -->|otherwise| C["Concrete index notation<br/>compiler/cin.py"]
    C --> S["Scheduling<br/>compiler/scheduler.py"]
    S --> L["Lowering<br/>compiler/cin_lowerer.py"]
    L --> P["LLIR passes<br/>compiler/llir_pass_manager.py"]
    P --> CG["Code generation<br/>compiler/codegen.py"]
    CG --> J["Build, cache, load<br/>utils.py"]
    J --> E["Run kernel, wrap result<br/>ops.py"]
    K --> E
```

### Dispatch

`ops.matmul` sends two dense operands to `torch.matmul`. Otherwise
`prebuilt_kernels.resolve_prebuilt_matmul` looks up the operand formats, ranks
and dtype in a table of hand-written kernels; for a float32 CSR × dense product,
`tiling.py` may pick a tiled variant. A product with no hand-written kernel
becomes an `einsum` call, or an `spmv` call for a matrix times a vector. The
tiling selector is separate from the compiler's scheduler: it picks among
hand-written kernels during dispatch and never touches the compiler's IRs.
`ops.einsum` sends a call whose operands are all dense to `torch.einsum` and
compiles everything else. `ops.lower_and_exec_cin` runs a hand-built statement
in concrete index notation through the rest of the pipeline; tests use it to
reach the compiler directly.

### Reusing a kernel

A native call plan keeps the kernel and the properties of the inputs that
led dispatch to select it. Each call reads the current values. If a required
property changes, Scorch falls back to ordinary dispatch.

For a compressed sparse row (CSR) matrix times a dense PyTorch vector or
matrix, the second matching call can install a plan on the sparse structure.
Later calls check the index arrays, dense shape, dtype and scheduling policy
before running the kernel. A vector of length `k` and a matrix of shape
`(k, 1)` have separate plans because their result ranks differ. When PyTorch
creates the index arrays in inference mode, they have no version counters.
The plan then compares their contents with the checked indices on each call.

For generated `einsum` kernels, the dispatch cache can keep a plan when the
schedule needs no layout conversions. The expression, operand layouts,
shapes, dtypes and compilation options identify the cache entry. Two sparse
operands with the same layout can store different coordinates, so these plans
validate the current arrays before invoking the generated code. The cache
holds no input tensors.

Set `SCORCH_DISPATCH_PLAN=0` before importing Scorch to disable these plans.

### The compiler package

`compiler/cin.py`
: Concrete index notation: `IndexVar`, `TensorVar`, `Workspace`, `TensorAccess`,
  `BinaryOp`, and the statements `ForAll`, `Where` and `TensorAssign`.

`compiler/scheduler.py`
: The `Scheduler` class orders the loops (`select_loop_order`), inserts
  workspaces (`insert_workspace`) and chooses tiling (`auto_schedule`). It also
  defines `Schedule`, `TileSpec` and `RelayoutSpec`, which a caller passes as
  `schedule=` to fix these choices, and `schedule_force`.

`compiler/cin_lowerer.py`
: `CINLowerer` lowers a scheduled statement to LLIR and wraps it in the kernel's
  entry function. `iterator.py` turns each level type into position and
  coordinate arithmetic (a dense level computes positions, a compressed level
  walks `pos` and `crd`, a coordinate level reads `crd`). `iter_lattice.py`
  builds the iteration lattice that merges the coordinates of several sparse
  operands into loops and conditionals.

`compiler/llir.py`
: LLIR, a typed loop-level IR whose nodes (`ForLoop`, `IfThenElse`, `Assign`,
  `VarInit`, `Function` and others) map to C++ statements. A `ForLoop` carries
  its OpenMP schedule and thread count.

`compiler/llir_pass_manager.py`
: Runs seven LLIR passes in a fixed order: OpenMP parallelization of compressed
  `where` statements, result writes, sparse prefetching, hoisting of dense
  pointers, removal of single-iteration loops, hoisting of loop-invariant
  factors, and dynamic vector accesses. Each pass is in its own
  `*_pass.py` file.

`compiler/codegen.py`
: `LLIRLowerer` prints LLIR as C++, including the OpenMP pragmas. The kernel's
  source starts with the preamble from `csrc/kernel_runtime.h`.

`compiler/compile_options.py`
: A snapshot of the compiler flags, the C++ compiler and the other build
  settings, read from the environment.

`compiler/loopir/`
: A second lowering path, from concrete index notation through a loop plan to
  LLIR, under development. `matmul` and `einsum` do not call it, and
  `import scorch` does not import it.

## Native code (`src/scorch/csrc`)

The first `import scorch` compiles two extension modules and caches them.
`scorch_ops`, from the six C++ files listed in `SOURCES` in `_native.py`, holds the
hand-written kernels and the loader for generated kernels. `scorch_torch_sparse`, from
`torch_sparse_operators.cpp` (`TORCH_SPARSE` in `_native.py`), holds the kernels Scorch
registers for PyTorch's own `+` and `-` of sparse tensors and its COO `to_dense`
(`torch_operators.py`); it is compiled without `-ffast-math`, because its results must
equal PyTorch's bit for bit, and only when it is needed.

| File | Contents |
|---|---|
| `ops.cpp` | the pybind11 module definition and the hand-written kernel entry points |
| `spmm.h` | CSR and COO SpMM kernels with their tiled variants, the fused layer, attention and softmax kernels, and the transpose |
| `spmm_gathered.cpp`, `spmm_panelled.cpp`, `spmm_int64.cpp` | three more instantiations of the SpMM kernel (a gathered call, a panel of rows, int64 index arrays), each in its own translation unit |
| `kernels.h` | CSR SpMV, CSR and COO SpGEMM, and COO SDDMM kernels |
| `plan.h`, `planned_matmul.h`, `torch_structures.h` | call plans and the C entry point of `scorch.matmul` |
| `sparse_grad.h` | kernels for the gradients of a sparse × dense product |
| `generated_kernel.cpp` | loads a generated kernel's shared library and calls it |
| `kernel_abi.h` | the C interface between `scorch_ops` and a generated kernel |
| `kernel_runtime.h`, `kernel_support.h`, `scorch_policy.h` | the preamble of every generated kernel; `scorch_policy.h` holds the rules for thread counts and OpenMP chunk sizes, which the hand-written kernels use too |
| `header.h`, `native_abi.h` | PyTorch-facing types and the argument checks of `scorch_ops` |
| `sealed_values.cpp`, `schedule_key.cpp` | C implementations of immutable value objects and of the schedule cache key |
| `torch_sparse_operators.cpp` | `scorch_torch_sparse`: the COO, CSR and CSC merges, the dense-plus-sparse kernels and COO `to_dense`, registered for PyTorch's `SparseCPU` and `SparseCsrCPU` dispatch keys |

A generated kernel includes no PyTorch, pybind11 or Python header. It exports
the C interface declared in `kernel_abi.h`; `scorch_ops` checks each call
against it, passes pointers and lengths, and turns the result arrays into torch
tensors. `utils.py` reads the preamble headers from the installed package with
`importlib.resources`, so a kernel's build directory needs no header files.

`CMakeLists.txt` and `csrc/pybind.cpp` are not part of the build. The build is
`_native.py`, which compiles `scorch_ops` and `scorch_torch_sparse` at the first import
with the `build_ext` command in `_native_build.py`; see {doc}`/development/building`.

## Tests

`tests/test_scorch/` holds the unit tests, with code generation tests in
`tests/test_scorch/codegen/`. `tests/packaging/` and `tests/sanitizers/` hold the
install smoke test and the AddressSanitizer and UndefinedBehaviorSanitizer
checks that CI runs. {doc}`/development/testing` describes the conventions.

## Where to add code

A new sparse operation
: Add it to `ops.py`: build the statement in concrete index notation and run it
  with `lower_and_exec_cin`, or express it as an `einsum`. Test it in
  `tests/test_scorch/test_kernels*.py` against a PyTorch reference. To time it on
  SuiteSparse matrices, add it to `bench/kernels/kernels.py`.

A new level type
: Add it to `LevelType` in `format.py` and to the format parser, give it
  position and coordinate arithmetic in `compiler/iterator.py`, and handle it in
  the iteration lattice in `compiler/iter_lattice.py`. Test it in
  `tests/test_scorch/test_format_*.py`.

A new scheduling or code generation optimization
: Work in `compiler/scheduler.py`, in an LLIR pass, or in `compiler/codegen.py`.
  Test it in `tests/test_scorch/codegen/`, including
  `test_codegen_perf_optimizations.py`.

A new hand-written kernel
: Write it in `csrc/kernels.h` (or `csrc/spmm.h` for SpMM), bind it in
  `ops.cpp`, and add it to the table in `prebuilt_kernels.py`. A new `.cpp` file
  goes in `SOURCES` in `_native.py`. The next `import scorch` compiles it. Test it in
  `tests/test_scorch/test_prebuilt_kernel_registry.py`.

## See also

- {doc}`/compiler/index`: the compiler's stages in detail.
- {doc}`/development/building`: how `scorch_ops` and generated kernels are built
  and cached.
- {doc}`/development/contributing`: style, checks and the performance
  requirements for a change.
