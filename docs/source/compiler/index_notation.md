# Concrete index notation (CIN)

The compiler's highest intermediate representation is concrete index notation, the
statement language Kjolstad et al. introduced for TACO
([CGO 2019](https://doi.org/10.1109/CGO.2019.8661185)). A statement names the index
variables, the tensor accesses and the arithmetic, and binds each index variable with
a `forall`. Formats are attached to the tensors, so one statement lowers to a
different kernel for each combination of formats. The node classes are in
`src/scorch/_core/compiler/cin.py`.

For where CIN sits in the compiler, see {doc}`the compiler pipeline
</compiler/pipeline>`. For how it becomes loops, see
{doc}`lowering </compiler/lowering>`.

## Nodes

| Node | Meaning |
|------|---------|
| `IndexVar` | An index variable such as `i`, `j` or `k`. |
| `TensorVar` | A tensor operand or result: name, shape, format, dtype and mode order. |
| `TensorAccess` | A tensor indexed by index variables, `A[i, j]`. It reads the level type of each mode from the tensor's format. |
| `BinaryOp` | Two expressions combined by an `Operation`: `ADD`, `SUB`, `MUL` or `DIV`. `*`, `+` and `-` on expressions build it. |
| `TensorAssign` | `lhs = rhs`, or a compound assignment such as `lhs += rhs` (`op=Operation.ADD`). |
| `ForAll` | Binds one index variable and runs a statement for each of its values. |
| `Where` | A `producer` statement that writes a workspace and a `consumer` statement that reads it. |
| `Workspace` | A temporary tensor, a subclass of `TensorVar`. |

Indexing a `TensorVar` builds a `TensorAccess` (`A[i, j]`), and assigning to one
records a `TensorAssign` (`C[i, k] = A[i, j] * B[j, k]`). Strip-mining splits a
variable into an outer and an inner variable, and the lowered code recomputes it as
their sum (`j = j_out + j_in`); `TileSizeVar` and `IndexVarAdd` hold that split.
Bias and activation operations fused after a product (`PostOps`) are passed to the
lowerer beside the statement.

## Free and reduction variables

An index variable that indexes the result is free; one that appears only on the
right side is a reduction variable. `CINIndexVariablesGetter` computes the two sets
from the statement. In

$$C_{ik} = \sum_j A_{ij} B_{jk},$$

`i` and `k` are free and `j` is a reduction variable. `einsum` writes this as a plain
assignment, `C[i, k] = A[i, j] * B[j, k]` inside `forall`s over `i`, `j` and `k`, and
the lowered code sums over `j` with `+=`.

## Loop order

A `ForAll` binds a variable to its range and does not by itself fix an execution
order. The lowerer turns nested `ForAll`s into nested loops in the order they appear,
so the order is decided before lowering. `einsum` builds the nest in an initial order
and the scheduler reorders it (see {doc}`/compiler/lowering`).
`scorch._core.ops.lower_and_exec_cin` lowers a statement you write in the order you write
it.

## Workspaces and `where`

In concrete index notation, $S_c \;\text{where}\; S_p$ runs the producer $S_p$,
which writes a workspace, and then the consumer $S_c$, which reads it. Scorch's
`Where` node holds the two statements as `producer` and `consumer`. The generated SpMV
uses a scalar workspace `w` for each row:

$$\forall_i \big( y_i = w \;\text{where}\; \forall_j\, w \mathrel{+}= A_{ij}\, x_j \big)$$

This is the statement `scorch._core.ops.spmv` builds, written by hand and run with
`lower_and_exec_cin`:

```python
import torch
import scorch
from scorch._core.compiler.cin import (
    ForAll, IndexVar, Operation, TensorAssign, TensorVar, Where, Workspace,
)
from scorch._core.ops import lower_and_exec_cin

torch.manual_seed(0)
dense = torch.where(torch.rand(6, 5) < 0.4, torch.rand(6, 5), 0.0)
A = scorch.from_torch(dense, "A").to_sparse("ds")     # CSR
x = scorch.from_torch(torch.rand(5), "x")

i, j = IndexVar("i"), IndexVar("j")
At = TensorVar("A", shape=(6, 5), fmt="ds")
xt = TensorVar("x", shape=(5,), fmt="d")
yt = TensorVar("y", shape=(6,), fmt="d")
w = Workspace("w", dim=0, dtype=torch.float32)       # a scalar

stmt = ForAll(
    i,
    Where(
        producer=ForAll(
            j,
            TensorAssign(w.get_default_access(), At[i, j] * xt[j], op=Operation.ADD),
        ),
        consumer=TensorAssign(yt[i], w.get_default_access()),
    ),
)

y = lower_and_exec_cin(stmt, (6,), A, x)                # an STensor
print(y.format)                                         # d
assert torch.allclose(y.to_torch(), dense @ x.to_torch(), atol=1e-3, rtol=1e-3)
```

The input `STensor`s are matched to the right-side tensor accesses from left to
right. The scheduler inserts `Where` nodes and workspaces itself when a schedule
needs them; {doc}`/compiler/workspaces` describes when.

## How `einsum` builds a statement

`scorch.einsum` parses the expression, which must name its output (`"ik,kj->ij"`),
and then:

1. creates one `IndexVar` per letter and one `TensorVar` per operand, with the
   operand's format, shape, dtype and mode order;
2. creates the result `TensorVar` with the format given by `format=`, or an inferred
   one;
3. builds the right side as the product of the operands' accesses and assigns it to
   the result's access;
4. wraps the assignment in one `ForAll` per letter.

The inferred format has one level per result index. A level is compressed if some
operand level indexed by the same letter is compressed, coordinate if one is
coordinate, and dense otherwise; a sparse level directly above a dense level is made
dense. If the result then has a sparse level, the expression has a reduction, and an
operand with a sparse level has the same indices as the result (the SDDMM pattern),
every result level is coordinate.

```python
d1 = torch.where(torch.rand(64, 64) < 0.1, torch.rand(64, 64), 0.0)
A = scorch.from_torch(d1, "A").to_sparse("ds")
Q, K = torch.rand(64, 8), torch.rand(64, 8)

print(scorch.einsum("ik,kj->ij", A, A).format)              # d,s
print(scorch.einsum("ik,kj->ij", A, Q).format)              # d,d
print(scorch.einsum("ij,ik,jk->ij", A, Q, K).format)        # o,o
```

The statement then goes to the scheduler. A call that `scorch.matmul` serves with a
hand-written kernel, or that `einsum` sends to `torch.einsum`, builds no statement
(see {doc}`/compiler/pipeline`).

## See also

- {doc}`/compiler/pipeline`: where CIN sits between dispatch and the C++ kernel.
- {doc}`/compiler/lowering`: scheduling and lowering CIN to loops.
- {doc}`/compiler/workspaces`: dense, scalar and sparse workspaces.
