# Scheduling and lowering

Lowering turns a concrete index notation statement (see
{doc}`/compiler/index_notation`) into LLIR, a typed tree of C++ loops, conditionals
and assignments. For a statement built by `einsum`, the `Scheduler`
(`compiler/scheduler.py`) first fixes the loop order and inserts workspaces and
tiles; `scorch._core.ops.lower_and_exec_cin` lowers a statement as written. The `CINLowerer`
(`compiler/cin_lowerer.py`) then walks the statement from the outermost `ForAll`
inward. For each loop it builds an iteration lattice (`compiler/iter_lattice.py`)
over the tensors indexed by the loop's variable, and the lattice emits the loop with
one `ModeIterator` (`compiler/iterator.py`) per tensor level it visits.

```{mermaid}
flowchart LR
    CIN["CIN statement"] --> SCH["Scheduler<br/>loop order, workspaces, tiles"]
    SCH --> LOW["CINLowerer<br/>one ForAll at a time"]
    LOW --> LAT["IterationLattice<br/>ModeIterator per level"]
    LAT --> LLIR["LLIR"]
    LLIR --> P["LLIR passes"]
    P --> CG["codegen: C++"]
```

## Iterating one level

A format gives each mode a level type (see {doc}`/user_guide/format_system`). A
`ModeIterator` is built for one tensor access, one index variable and one level, and
from the level type it derives the loop bounds, the position variable and the
coordinate. Positions are named `p<tensor><level>`, so `pA1` is a position in `A`'s
second level.

Dense
: Stores no arrays. A loop over the level counts coordinates from 0 to the level's
  size, and the position is computed from the parent's:
  `int pB1 = pB0 * B1_size + j;`.

Compressed
: Stores a `pos` array and a `crd` array. The loop visits the positions
  `A1_pos[pA0]` to `A1_pos[pA0 + 1]` and reads each coordinate from `A1_crd`:

  ```cpp
  for (int pA1 = A1_pos[pA0]; pA1 < pA1_end; pA1++) {
    int j = A1_crd[pA1];
    ...
  }
  ```

Coordinate
: Stores a `crd` array with one coordinate per stored entry. At the first level the
  loop runs over the whole array. A coordinate level below another one visits the run
  of positions whose parent coordinate is the same. For COO (`"oo"`) this tree
  generates:

  ```cpp
  for (int pA0 = 0; pA0 < pA0_end; pA0 = pA1_end) {
    int i = A0_crd[pA0];
    pA1_end = pA0 + 1;
    while (pA1_end < pA0_end && A0_crd[pA1_end] == i) {
      pA1_end++;
    }
    int pC0 = i;
    for (int pA1 = pA0; pA1 < pA1_end; pA1++) {
      int k = A1_crd[pA1];
      ...
    }
  }
  ```

  with `pA0_end = A0_crd_length`.

The `singleton` level type is parsed but has no lowering: `iterator.py` and
`iter_lattice.py` handle dense, compressed and coordinate levels only.

## Iteration lattices

When a loop's index variable indexes more than one tensor, the lowerer coiterates
them. `IterationLattice.gen_lattice_points` builds the lattice from the right side of
the statement. An access through a dense level gives a lattice point that locates
into that tensor by coordinate. An access through a compressed or coordinate level
gives a point that iterates the tensor's stored coordinates. A product intersects the
points of its operands (`intersect_lattice_points`), because a product is nonzero only
where both operands are. A sum takes their union (`union_lattice_points`): each
operand alone and both together. `get_lattice_loops` then emits the loops. The OOPSLA
2017 TACO paper ([Kjolstad et al.](https://doi.org/10.1145/3133901)) calls this
structure a merge lattice.

The loop that results depends on the level types:

- **All dense.** One counted loop; every tensor is located by coordinate.
- **One sparse operand in a product.** A loop over the sparse operand's stored
  coordinates, which locates into the dense operands. In the SpMM of
  {doc}`/compiler/pipeline`, the loop over `k` visits only `A`'s stored columns and
  reads row `k` of `B`.
- **Several sparse operands.** A `while` loop advances one position per operand,
  takes the smallest current coordinate, runs the lattice points whose operands hold
  that coordinate, and advances the positions that matched.

This is the loop over `j` that this tree generates for the sum of two CSR matrices
into a CSR result, with the generated comments removed. Each branch appends a value
and a coordinate to the result row; two more loops, shortened here, copy what is
left of `A`'s row and of `B`'s row after the other runs out:

```cpp
while (pA1 < pA1_end && pB1 < pB1_end) {
  int j_A = A1_crd[pA1];
  int j_B = B1_crd[pB1];
  int j = std::min({j_A, j_B});
  if (j_A == j && j_B == j) {
    C_values.emplace_back(A_val[pA1] + B_val[pB1]);
    C1_crd.emplace_back(j);
    pC1++;
  } else if (j_A == j) {
    C_values.emplace_back(A_val[pA1]);
    C1_crd.emplace_back(j);
    pC1++;
  } else if (j_B == j) {
    C_values.emplace_back(B_val[pB1]);
    C1_crd.emplace_back(j);
    pC1++;
  }
  pA1 += (int)(j_A == j);
  pB1 += (int)(j_B == j);
}
while (pA1 < pA1_end) { ... }
while (pB1 < pB1_end) { ... }
```

For the elementwise product (`scorch.einsum("ij,ij->ij", X, Y, format="ds")`) the
lattice has one point, so the loop keeps only the first branch and has no loops for
the rest of either row. `A + B` on two `STensor`s compiles the same loops under other
variable names. The listing comes from the statement written by hand and run with
`scorch._core.ops.lower_and_exec_cin`:

```python
import torch
import scorch
from scorch._core.compiler.cin import ForAll, IndexVar, TensorAssign, TensorVar
from scorch._core.ops import lower_and_exec_cin

torch.manual_seed(0)
a = torch.where(torch.rand(6, 5) < 0.4, torch.rand(6, 5), 0.0)
b = torch.where(torch.rand(6, 5) < 0.4, torch.rand(6, 5), 0.0)
A = scorch.from_torch(a, "A").to_sparse("ds")
B = scorch.from_torch(b, "B").to_sparse("ds")

i, j = IndexVar("i"), IndexVar("j")
At = TensorVar("A", shape=(6, 5), fmt="ds")
Bt = TensorVar("B", shape=(6, 5), fmt="ds")
Ct = TensorVar("C", shape=(6, 5), fmt="ds")
stmt = ForAll(i, ForAll(j, TensorAssign(Ct[i, j], At[i, j] + Bt[i, j])))

C = lower_and_exec_cin(stmt, (6, 5), A, B)
print(C.format)                                          # d,s
assert torch.allclose(C.to_torch().to_dense(), a + b, atol=1e-3, rtol=1e-3)
```

### Writing the result

A dense result is zero-filled and written at a computed position
(`pC1 = pC0 * C1_size + j`), with `+=` where a reduction sums into it. A compressed
result level is appended to: each new coordinate goes to the end of its `crd` array,
and its `pos` array records where each row ends. A sparse result whose entries are sums over a
reduction is accumulated in a workspace first; see {doc}`/compiler/workspaces`.

## Choosing the loop order

`Scheduler.select_loop_order` returns the loop order in three steps:

1. `init_loop_order` puts first the index variables that let a sparse operand skip
   iterations: those that index a sparse level of one operand and a dense level of
   another, or that are missing from another operand. Variables that index more
   sparse levels come earlier, and ties go to variables of outer levels.
2. `optimize_loop_order` tries moving each of those variables to each later position
   and keeps a move when the cost model says the new order is cheaper.
3. `apply_mode_order_constraints` reorders the loops so that each sparse operand's
   levels are visited in storage order. When two operands disagree, the constraint of
   the operand with the fewest estimated nonzeros is dropped, and `einsum` converts
   that operand to the order the loops need.

For a sparse result with a reduction, if no free variable follows the last
reduction variable, the last free variable is moved to the end, because the lowerer
needs the innermost loop to index a result level and a workspace needs a free
variable to span. A coordinate result whose entries are one input's entries, as in
SDDMM, keeps its order.

### The cost model

The cost of a loop order is

$$\alpha \cdot \text{computation} + \beta \cdot \text{workspace} + \gamma \cdot \text{transposition}.$$

- **Computation** is the product of the loops' estimated iteration counts. A loop over
  a sparse level is assumed to visit a fraction $\rho$ of its extent per sparse level.
- **Workspace** is zero for a dense result. Otherwise it is
  $c_\text{insert}$ × insertions × workspace dimensions plus
  $c_\text{sort}$ × entries × dimensions × $\log_2$(entries).
- **Transposition** is $c_\text{trans}$ times the estimated nonzeros of each sparse
  operand whose storage order disagrees with the loop order.

The constants are the fields of `SchedulerCostModel` (`compiler/compile_options.py`):

| Constant | Value | Role |
|---|---|---|
| `alpha` | 2.975 | weight of the computation term |
| `beta` | 0.1005 | weight of the workspace term |
| `gamma` | 43.55 | weight of the transposition term |
| `c_insert` | 85.34 | cost per workspace insertion |
| `c_sort` | 1.741 | cost per workspace entry sorted |
| `c_trans` | 40.61 | cost per nonzero transposed |
| `rho` | 0.0014 | assumed density of a sparse level |
| `default_dim_size` | 1024 | extent used when a shape is unknown |

### Workspaces and tiles

`Scheduler.auto_schedule` rebuilds the loop nest in the chosen order. If
`should_insert_workspace` finds a free variable after the last reduction variable,
`insert_workspace` adds a `Where` with a workspace; for a dense result it does so
only when a loop will be strip-mined. `_apply_tiling_heuristics` strip-mines only
nests that received a workspace and have a dense result. It picks index variables
that index only dense levels and appear in an access that lacks another index
variable. It skips the outermost loop and any variable whose tile loop would enclose
a sparse loop, which would then be traversed once per tile. The default width
is 32.

`einsum` adds one more schedule for a dense result and a sparse operand: the
strip-mined form with a width of 8 and the outer tile loop directly inside the
outermost loop. The kernel holds both loop nests and takes the strip-mined one when
the free extent is 8 or less (`SCORCH_REGBLOCK_DUAL=0` turns this off).

## Explicit schedules

`scorch.Schedule` states a schedule instead of letting the scheduler choose. Passing
one to `scorch.matmul` or `scorch.einsum` forces the compiler even where a
hand-written kernel matches, and the schedule is part of every cache key.
`Scheduler.apply_schedule` applies it. An empty `Schedule()` gets the scheduler's
automatic choices; a non-empty one replaces them, and no automatic tiles are added.

- `loop_order` names the logical index variables in order. The result's levels must
  be visited in storage order; an input whose storage order disagrees is
  converted.
- `tiles` holds `scorch.TileSpec`s, applied in order. A tile splits `k` into `k_out`
  and `k_in`. `placement` puts the outer loop `"outermost"`, at
  `"child_of:<var>"` or at `"at_depth:<n>"`; the inner loop stays where `k` was.
  `kind="affine"` tiles a dense range; `kind="panel"` tiles a compressed level's
  coordinates into windows found with `std::lower_bound`. `accum` chooses where an
  affine tile accumulates: `"direct"` into the result, `"stack"` into a tile-sized
  workspace (the default), or `"heap"` into a buffer of the result's rows by the
  tile width, copied out when the tile ends.
- `relayout` (`scorch.RelayoutSpec`) copies a dense operand into strips
  `strip_width` wide before the loops that read it, again at each iteration of the
  `scope_var` loop.
- `parallel_loop` names the loop that gets `#pragma omp parallel for`.

`matmul` names its indices `i`, `j`, `k` for $C_{ik} = \sum_j A_{ij} B_{jk}$. This
schedule strip-mines `k` by 4 inside the row loop and keeps each strip's sums in a
4-element workspace:

```python
dense = torch.where(torch.rand(512, 512) < 0.05, torch.rand(512, 512), 0.0)
A = scorch.from_torch(dense, "A").to_sparse("ds")
X = torch.rand(512, 64)

schedule = scorch.Schedule(
    loop_order=("i", "j", "k"),
    tiles=(scorch.TileSpec("k", 4, placement="child_of:i", accum="stack"),),
)
Y = scorch.matmul(A, X, schedule=schedule)
assert torch.allclose(Y, dense @ X, atol=1e-3, rtol=1e-3)
```

A schedule the compiler cannot build is refused with an error that carries a code,
before any C++ is generated. Four more fields concern sparse results and vector
loops: `assembly` and `accumulator` choose how a sparse result is assembled and
accumulated, `vector_loops` names the loops that get `#pragma omp simd`, and
`entries_of` names the input whose entries a COO result stores. The `Schedule`
docstring in `compiler/scheduler.py` lists their values.

This scheduler orders and tiles the generated loop nest. The tiling selector
(`scorch.set_autotune`, {doc}`/user_guide/autotuning`) chooses among hand-written
CSR × dense kernels at dispatch and does not use it.
`scorch.compiler_schedule_search_space` lists tiled `Schedule` choices for a sparse
× dense product and `scorch.schedule_from_tuner_choice` turns one into a `Schedule`,
for a tuner of the generated kernel.

## See also

- {doc}`/compiler/index_notation`: the statements lowering consumes.
- {doc}`/compiler/workspaces`: dense, scalar and sparse workspaces.
- {doc}`/compiler/codegen`: the LLIR passes and the C++ printer.
- {doc}`/user_guide/format_system`: level types and the arrays each one stores.
