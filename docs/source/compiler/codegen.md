# Code generation and the kernel build

This page covers the last stages of the compiler: LLIR, the LLIR passes, the printer
that turns LLIR into C++, and the build that turns the C++ into a shared library that
`scorch_ops` loads and calls. For the stages before, see
{doc}`the compiler pipeline </compiler/pipeline>` and
{doc}`lowering </compiler/lowering>`.

```{contents}
:local:
:depth: 2
```

## LLIR

LLIR (`compiler/llir.py`) is a typed tree of C++ constructs. `CINLowerer` produces it
and `LLIRLowerer` prints it. Every node is an `Expr` or a `Stmt`, and most nodes print
as one C++ construct.

Types are the `DataType` enum, whose values are C++ spellings: scalars
(`INT64 = "int64_t"`, `FLOAT32 = "float"`), pointers (`PTR_FLOAT32 = "float*"`),
`std::vector` types for sparse results, the `coo_workspace<T, N>` workspace types,
and the kernel interface types (`CONST_PTR_SCORCH_KERNEL_CALL =
"const ScorchKernelCall*"`, `INT64_SPAN = "scorch_native::span<const int64_t>"`).
The printer writes a type as its value.

| Statement | Prints as |
|---|---|
| `VarDecl`, `VarInit`, `DirectInit` | a declaration, with `= value` or with constructor arguments |
| `Assign` | `name op value;`, with `op` an `AssignOp` such as `ADD_ASSIGN` (`+=`) |
| `FixedStackArrayDecl` | `type name[extent] = {};` |
| `ForLoop`, `ForLoopAuto`, `WhileLoop` | `for`, range-based `for` and `while` loops |
| `IfThenElse` | an `if` / `else if` / `else` chain |
| `Function` | a function definition |
| `FunctionCallStmt`, `MemberCallStmt`, `GuardedCallStmt` | calls |
| `Return`, `Break`, `Continue`, `Comment`, `BlankLine`, `RawStmt` | the statement or text |

Expressions are `Var`, `Literal`, `QualifiedName`, `BinOp` (with `Add` and `Mul`),
`UnaryOp`, `Cast`, `Select`, `Sizeof`, `AddressOf`, `FunctionCall`, `MemberAccess`,
`MemberCall`, `Array` and `ArrayAccess`.

A `ForLoop` carries its OpenMP decisions as fields: `omp_parallel_for`,
`omp_num_threads` (the expression for `num_threads(...)`), `omp_schedule` and
`omp_chunk_expr` (the `schedule(...)` clause), `unroll` and `simd` (`#pragma unroll`,
`#pragma omp simd`), and statement lists placed before the parallel region
(`before_parallel_body`) or inside it around the loop (`pre_parallel_body`,
`post_parallel_body`). The lowerer sets these fields and the printer writes them.

This builds the innermost update of the SpMM in {doc}`/compiler/pipeline` inside a
parallel row loop and prints it:

```python
from scorch._core.compiler import llir
from scorch._core.compiler.codegen import LLIRLowerer

D = llir.DataType

def element(array, position):
    return llir.ArrayAccess(array=llir.Var(array, D.PTR_FLOAT32),
                            index=llir.Var(position, D.INT))

update = llir.Assign(
    var=element("C_values", "pC1"),
    value=llir.Mul(element("A_val", "pA1"), element("B_val", "pB1")),
    op=llir.AssignOp.ADD_ASSIGN,
)
loop = llir.ForLoop(
    init=llir.VarInit(var=llir.Var("i", D.INT64), value=llir.Literal(0, D.INT64)),
    cond=llir.BinOp(op="<", left=llir.Var("i", D.INT64),
                    right=llir.Var("A0_size", D.INT64)),
    update=llir.Increment(llir.Var("i", D.INT64)),
    body=[update],
    omp_parallel_for=True,
    omp_num_threads="scorch_nthreads(A1_pos[A0_size], A0_size)",
    omp_chunk_expr="scorch_chunk(A0_size, A1_pos[A0_size])",
)
print(LLIRLowerer().lower_llir(loop))
```

```text
#pragma omp parallel for num_threads(scorch_nthreads(A1_pos[A0_size], A0_size)) schedule(dynamic, scorch_chunk(A0_size, A1_pos[A0_size]))
for (int64_t i = 0; i < A0_size; i++) {
  C_values[pC1] += A_val[pA1] * B_val[pB1];
}
```

A `Function` built by the lowerer also carries a `KernelInterface`: the dtype, level
types and mode order of each operand, and the level types of the result. The printer
emits it as the library's interface table (described below). It holds no extents:
the kernel reads them from each call, and its entry compares the extents of every
index that two operand dimensions share.

## LLIR passes

After lowering a statement, `CINLowerer` runs seven passes over the LLIR, in this
order (`compiler/llir_pass_manager.py`, `CURRENT_LLIR_PASSES`):

| Pass | What it does |
|---|---|
| `transform_compressed_where_for_openmp` | Makes the row loop that fills a compressed result in parallel: a counting pass, a prefix sum, and a filling pass (see {doc}`/compiler/workspaces`) |
| `rewrite_result_writes` | Rewrites the compressed result's writes for the counting and filling passes |
| `insert_sparse_prefetch` | In a loop over a compressed level, prefetches the dense row that the next stored coordinate will read (`__builtin_prefetch`) |
| `hoist_dense_pointers` | Moves the address of a dense row out of the inner loop into a `__restrict__` pointer |
| `eliminate_single_iteration_loops` | Removes loops that run once |
| `hoist_loop_invariant_factors` | Rewrites `acc += s * x` in a loop where `s` does not change as `acc += x`, followed by `acc *= s` after the loop |
| `rewrite_dynamic_vector_accesses` | Writes indexed stores into `std::vector` results through the checked `scorch_vector_set` |

The listing on {doc}`/compiler/pipeline` shows the prefetch and the hoisted
`_B_val_ptr`.

## C++ generation

`LLIRLowerer` (`compiler/codegen.py`) prints LLIR as C++. `lower_generated_source`
prints a kernel's function and returns the text; `lower_llir` dispatches on the exact
type of each node. Lists of statements are joined by newlines, expressions go to
`lower_expression`, loops to `lower_loop_construct`, conditionals to
`lower_conditional` and functions to `lower_function_definition`. A node of an
unknown type is refused with a `CodegenError` that carries a code.

`lower_loop_construct` prints a `ForLoop` in one of four forms:

- a plain `for`;
- `#pragma omp parallel for` with `num_threads(...)` and
  `schedule(dynamic, <chunk>)` (or `schedule(<omp_schedule>)`), optionally followed by
  `#pragma unroll` and `#pragma omp simd`;
- a parallel region, `#pragma omp parallel { ... #pragma omp for ... }`, when there
  are statements to run in each thread before or after the loop;
- a parallel region whose threads take chunks of the iterations from a shared atomic
  counter.

The thread count comes from `scorch_nthreads(work, rows)` in `csrc/scorch_policy.h`.
By default it gives each thread at least 16 rows and 500 units of work (stored
entries, in the listing above), and it uses no more threads than the processors
available or the count set with `scorch.set_num_threads`. `scorch_chunk` gives the
dynamic schedule's chunk size from the same quantities.

Without torch's headers, a kernel's identifiers meet the macros of the C and C++
library headers directly. `utils.kernel_macro_names` asks the build's compiler which
macros are defined where the kernel's code begins (`-dM -E`) and keeps the answer
on disk; codegen renames any variable that has one of those names, and brackets the
kernel's code with `#pragma push_macro`, `#undef` and `#pragma pop_macro` for each
identifier it uses.

## The kernel's interface

A generated kernel's function has one parameter:

```cpp
SCORCH_KERNEL_BODY void evaluate(const ScorchKernelCall* scorch_call)
```

It reads the shapes, level arrays and values of its operands through helpers such as
`scorch_input_level<int>(scorch_call, 0, 2)` and
`scorch_input_values<float>(scorch_call, 0)`, allocates its result arrays through
`scorch_array_empty`, and hands them back with `scorch_result_assign`. After the function the library defines two C symbols
(`csrc/kernel_abi.h`):

- `scorch_kernel_interface`, the interface table;
- `scorch_kernel_run`, the entry point.

Only C types cross this interface, and no C++ exception does: a failure is reported
through a callback, and `scorch_ops` raises it in Python.

## The build

`utils.py` assembles the source and builds it:

1. **Source.** The preamble (`jit_preamble_text`: `csrc/kernel_runtime.h` with
   `kernel_abi.h`, `kernel_support.h` and `scorch_policy.h` expanded into it), then the
   generated code. It includes no torch, pybind11 or Python header.
2. **Name.** `kernel_` and the first 12 hex digits of the MD5 digest of the source and
   `torch.__version__` (`_kernel_name`).
3. **Directory.** `<root>/kernel_<hash>/scorch_<digest>/`, where `<root>` is
   `$TORCH_EXTENSIONS_DIR` or, when it is not set, PyTorch's per-user extension
   directory, and `<digest>` is a SHA-256 digest of the source, the flags and the
   toolchain.
4. **Compile and link**, in a private staging directory:

   ```text
   c++ -std=c++17 -fPIC -fvisibility=hidden <cflags> -c main.cpp -o main.o
   c++ -shared <link flags> main.o -o kernel_<hash>.so <ldflags>
   ```

5. **Publish.** `main.cpp`, `main.o` and then the library are moved into the
   directory; the library appears whole or not at all.

The compiler is `$CXX`, or `c++` when it is not set. When `ccache` or `sccache` is on
`PATH`, the compiler runs through it, unless `TORCH_NO_COMPILER_WRAPPER` is set. The
flags:

| | Linux | macOS |
|---|---|---|
| `cflags` | `-O3 -march=native -ffast-math -funroll-loops -fopenmp` | `-O3 -march=native -ffast-math -funroll-loops`, the SDK's libc++ include directory, `-Xpreprocessor -fopenmp`, the Homebrew `libomp` include directory when it exists, and PyTorch's include directory when it holds `omp.h` |
| link flags | a version script that exports only the two symbols, and `-static-libstdc++ -static-libgcc` when a trial link with them succeeds | none beyond `-shared` |
| `ldflags` | PyTorch's bundled `libgomp` with an rpath, else `-fopenmp` | PyTorch's bundled `libomp.dylib` with an rpath, else Homebrew's `libomp` |

Kernels link the OpenMP runtime that PyTorch loads, so a process holds one. On an
Apple M5 Max, compiling and linking one generated kernel took 0.3 to 0.5 s.

`scorch_ops.load_generated_kernel` opens the library with `dlopen`, checks the
interface table's ABI version, and returns an object whose `evaluate(...)` checks
each call's operands against the table, passes pointers to their arrays, makes the
result arrays torch tensors, and returns them. A library it cannot load is refused
with a `ScorchRuntimeError` that carries a code.

This reads the source of the kernel a call ran:

```python
import os
import torch
import scorch

torch.manual_seed(0)
dense = torch.where(torch.rand(256, 512) < 0.05, torch.rand(256, 512), 0.0)
A = scorch.from_torch(dense, "A").to_sparse("ds")
B = torch.rand(512, 32)

with scorch.timing() as t:
    C = scorch.einsum("ik,kj->ij", A, B, format="dd")
build_dir = os.path.dirname(t.records[0].path)
print(sorted(f for f in os.listdir(build_dir) if not f.startswith(".")))
source = open(os.path.join(build_dir, "main.cpp")).read()
print("void evaluate(const ScorchKernelCall* scorch_call)" in source)   # True
```

On macOS the first `print` shows `['kernel_<hash>.so', 'main.cpp', 'main.o']`; a
Linux build directory also holds `exports.map`, the version script.

## Caches

A kernel is reused at three levels: `einsum`'s dispatch cache and the generated-kernel
caches in `ops.py` and `stensor.py`, the loaded-library cache in `utils.py`
(`_so_cache`), and the library on disk. A call that misses the in-memory caches but
finds the library on disk loads it without compiling, including in a new process.
The source holds no extents, so a call at a new shape loads the same library unless
the shape changes one of the lowering's choices; {doc}`/compiler/pipeline` shows
this.

The kernel's name is a digest of its source, so a change to code generation or to
the packaged headers that changes the emitted source builds a new library on its
next call. A running process keeps the kernels it has loaded. The test suite points
`TORCH_EXTENSIONS_DIR` at a new temporary directory for each session
(`tests/conftest.py`). `scorch.clear_autotune_cache` clears the tiling selector's
cache and does not touch kernel libraries.

## See also

- {doc}`/compiler/pipeline`: the stages from dispatch to the running kernel.
- {doc}`/compiler/lowering`: how CIN and iteration lattices produce LLIR.
- {doc}`/compiler/workspaces`: the workspaces the generated loops use.
- {doc}`/user_guide/autotuning`: the tiling selector for hand-written SpMM kernels.
- {doc}`/development/building`: the toolchain and OpenMP setup.
