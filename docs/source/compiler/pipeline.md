# The compilation pipeline

When no hand-written kernel matches a call, Scorch generates a C++ kernel for it,
compiles the kernel into a shared library, and caches the library. The kernel is
specialized to the expression, the level formats and dtypes of the operands and of
the result, and the schedule; it reads the extents from each call. This page follows one call,
$C_{ij} = \sum_k A_{ik} B_{kj}$ with `A` in CSR and `B` dense, through each stage and
names the code that implements it.

## Stages

```{mermaid}
flowchart TD
    U["scorch.matmul / scorch.einsum"]
    D["<b>1. Dispatch</b><br/>ops.py"]
    C["<b>2. Concrete index notation</b><br/>compiler/cin.py"]
    S["<b>3. Scheduling</b><br/>compiler/scheduler.py"]
    L["<b>4. Lowering to LLIR</b><br/>compiler/cin_lowerer.py"]
    CG["<b>5. C++ generation</b><br/>compiler/codegen.py"]
    J["<b>6. Build and load</b><br/>utils.py"]
    E["<b>7. Run</b><br/>scorch_ops"]

    U --> D
    D -->|"dense operands"| PT["PyTorch"]
    D -->|"hand-written kernel matches"| PB["scorch_ops kernel"]
    D -->|"otherwise"| C
    C --> S --> L --> CG --> J --> E
```

| Stage | What it does | Code |
|---|---|---|
| 1. Dispatch | Chooses PyTorch, a hand-written kernel, or the compiler | `ops.py`, `prebuilt_kernels.py` |
| 2. Concrete index notation | Builds the statement: index variables, tensor accesses, `forall` loops | `compiler/cin.py` |
| 3. Scheduling | Chooses the loop order, inserts workspaces, strip-mines loops | `compiler/scheduler.py` |
| 4. Lowering | Turns the statement into LLIR loops with iteration lattices, then runs seven LLIR passes | `compiler/cin_lowerer.py`, `iterator.py`, `iter_lattice.py`, `llir_pass_manager.py` |
| 5. C++ generation | Prints the LLIR as C++ with OpenMP pragmas | `compiler/codegen.py` |
| 6. Build and load | Compiles and links a shared library, or loads one from the cache | `utils.py` |
| 7. Run | Checks the operands, calls the kernel, returns the result arrays as torch tensors | `csrc/generated_kernel.cpp` in `scorch_ops` |

## Dispatch

`scorch.matmul` tries these routes in order:

1. Two dense `torch.Tensor`s go to `torch.matmul`.
2. Two PyTorch CSR tensors go to Scorch's hand-written CSR × CSR kernel when it
   takes their dtype, and the result is a PyTorch CSR tensor.
3. Other operands are wrapped as `STensor`s. Two dense `STensor`s go to
   `torch.matmul`. A sparse matrix stored in a non-default mode order is converted
   to row-major order.
4. `resolve_prebuilt_matmul` (`prebuilt_kernels.py`) looks for a hand-written kernel
   in the `scorch_ops` extension that matches the ranks, formats, requested output
   format and dtype: CSR × dense, CSR × CSR, COO × COO, COO × dense and CSR × vector.
   For CSR × dense the tiling selector chooses among kernel variants (see
   {doc}`/user_guide/autotuning`).
5. Anything else is compiled. A matrix times a vector compiles an SpMV
   (`scorch._core.ops.spmv`). Other products call `einsum` with `torch.matmul`'s rank
   rules, `"ij,jk->ik"` for two matrices.

`use_cache=False` skips the hand-written kernels and the tiling selector, and
`schedule=` forces the compiler. `scorch.einsum` sends a call whose operands and
result are all dense to `torch.einsum` and compiles everything else. Its one
hand-written kernel, SDDMM (`"ij,ik,jk->ij"` with a float32 COO first operand),
is also skipped by `use_cache=False`.

The examples in this section call `einsum`, so that their calls reach the
compiler:

```python
import torch
import scorch

torch.manual_seed(0)
dense = torch.where(torch.rand(1024, 1024) < 0.01, torch.rand(1024, 1024), 0.0)
A = scorch.from_torch(dense, "A").to_sparse("ds")      # CSR
B = torch.rand(1024, 64)

with scorch.timing() as t:
    C = scorch.einsum("ik,kj->ij", A, B, format="dd")
print(C.format)                                          # d,d
assert torch.allclose(C.to_torch(), dense @ B, atol=1e-3, rtol=1e-3)
```

`t.seconds` is the kernel's run time in seconds, and `t.records[0].path` is the path
of the library that ran (see {func}`~scorch.timing`).

## Concrete index notation

`einsum` builds one `IndexVar` per index letter, one `TensorVar` per operand and one
for the result, a `TensorAssign` whose right side is the product of the tensor
accesses, and one `ForAll` per index variable. Printed with `str()`, the statement for
this call is:

```text
∀{i} (∀{k} (∀{j} (C:d,d[0, 1][i, j] = (A:d,s[0, 1][i, k] * B:d,d[0, 1][k, j]))))
```

Each tensor name is followed by its format and mode order. `i` and `j` index the
result and are free variables; `k` appears only on the right and is a reduction
variable, which the lowered code sums with `+=`. When `format=` is omitted, `einsum`
infers the result format per level: compressed if an operand level indexed by the
same letter is compressed, coordinate if one is coordinate, dense otherwise. See
{doc}`/compiler/index_notation`.

## Scheduling

`Scheduler.select_loop_order` orders the loops with a cost model; here the order is
`i, k, j`. A workspace is inserted when a free variable follows the last reduction
variable, and for a dense result only when a loop will be strip-mined. For this
pattern, a dense result and a sparse operand, `einsum` schedules the statement twice:
once with `j` strip-mined by 8 and the partial sums of each strip kept in an
8-element dense workspace, and once without. The kernel holds both loop nests and
takes the first when `B` has 8 or fewer columns. `SCORCH_REGBLOCK_DUAL=0` turns this
off. See {doc}`/compiler/lowering` and {doc}`/compiler/workspaces`.

## Lowering to LLIR

`CINLowerer` turns the scheduled statement into LLIR, a typed tree of C++ loops,
conditionals and assignments. Each loop is shaped by the level it iterates: `i`
iterates `A`'s dense row level with a counted loop, `k` iterates `A`'s compressed
column level through its `pos` and `crd` arrays, and `j` iterates the dense levels of
`B` and `C` with a counted loop. When several operands share an index variable, an
iteration lattice decides how their coordinates are merged. Seven LLIR passes then
rewrite the tree; two of them add the prefetch and the hoisted row pointer in the
listing below. See {doc}`/compiler/lowering`.

## C++ generation

`LLIRLowerer` (`codegen.py`) prints the LLIR as one C++ function. This is the loop
nest of the branch for more than 8 columns, as this tree generates it for the call
above, with the generated comments removed:

```cpp
#pragma omp parallel for num_threads(scorch_nthreads(A1_pos[A0_size], A0_size)) schedule(dynamic, scorch_chunk(A0_size, A1_pos[A0_size]))
for (int64_t i = 0; i < A0_size; i++) {
  int pA0 = i;
  int pC0 = i;
  int pA1_end = A1_pos[pA0 + 1];
  for (int pA1 = A1_pos[pA0]; pA1 < pA1_end; pA1++) {
    if (pA1 + 1 < pA1_end) __builtin_prefetch(&B_val[A1_crd[pA1 + 1] * B1_size], 0, 1);
    int k = A1_crd[pA1];
    int pB0 = k;
    const float* __restrict__ _B_val_ptr = &B_val[pB0 * B1_size];
    for (int64_t j = 0; j < B1_size; j++) {
      int pC1 = pC0 * C1_size + j;
      C_values[pC1] += A_val[pA1] * _B_val_ptr[j];
    }
  }
}
```

`A1_pos` and `A1_crd` are the position and coordinate arrays of `A`'s second level.
See {doc}`/compiler/codegen`.

## Build, load and run

The kernel's source is a packaged preamble (`csrc/kernel_runtime.h` with
`kernel_abi.h`, `kernel_support.h` and `scorch_policy.h` expanded into it) followed by
the generated code. It includes no torch, pybind11 or Python header. Its name is
`kernel_` and the first 12 hex digits of an MD5 digest of the source and the PyTorch
version. `utils.py` compiles it with `c++` (or `$CXX`) and
`-O3 -march=native -ffast-math -funroll-loops`, OpenMP and `-std=c++17`, and links it
as a shared library. The library exports two C symbols: an interface table that
describes its operands (dtypes, level types and mode orders, but no extents), and an
entry point.

`scorch_ops.load_generated_kernel` opens the library. On each call it checks the
operands against the interface table, passes pointers to their arrays, and makes the
result arrays torch tensors. `einsum` wraps them in an `STensor` with the result
format; `matmul` returns a dense result as a `torch.Tensor`. See
{doc}`/compiler/codegen` for the build command, flags and file layout.

## Caching

A compiled kernel is kept at three levels:

- `einsum` keeps it in memory, keyed by the expression, the operands' formats, shapes,
  mode orders and dtypes, the output format and the schedule. A repeated call skips
  scheduling, lowering and code generation.
- `utils.py` keeps the loaded library in memory, keyed by its name and a digest of
  its source, flags and toolchain.
- The library stays on disk under PyTorch's extension directory
  (`$TORCH_EXTENSIONS_DIR` when it is set), so a new process loads it without
  compiling.

The source holds no extents, so a call at a new shape runs scheduling, lowering and
code generation again, gets the same source, and loads the library without
compiling:

```python
A2 = scorch.from_torch(dense[:512], "A").to_sparse("ds")
with scorch.timing() as t2:
    C2 = scorch.einsum("ik,kj->ij", A2, B, format="dd")
print(t2.records[0].path == t.records[0].path)          # True
```

The extents still steer some of the lowering's choices, such as the scheduler's
cost estimates and how a conversion sizes its position arrays. A shape that changes
one of them gives a different source and a new kernel.

To build a kernel before its first call, call `einsum` with `compile_only=True` and
`scorch.TensorSpec` operands; it returns a `TensorSpec` for the result.
`scorch.precompile_kernels()` builds five common SpMM and SpGEMM kernels this way,
for float32 values and int32 indices.

The library's name is a digest of its full source, and its directory a digest of
the source, flags and toolchain, so a change to code generation or to the packaged
headers that changes the emitted source builds a new library. Kernels a process has
loaded stay in its memory until it exits.

## See also

- {doc}`/compiler/index_notation`: the CIN node types and how `einsum` builds them.
- {doc}`/compiler/lowering`: the scheduler's cost model, level iterators and
  iteration lattices.
- {doc}`/compiler/workspaces`: dense, scalar and sparse workspaces.
- {doc}`/compiler/codegen`: LLIR, the C++ printer, the build and the caches.
