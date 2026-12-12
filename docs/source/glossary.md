# Glossary

Terms used in the Scorch documentation and source, grouped by topic: data model and
formats, the compiler, sparse operations, and autotuning. Each entry links to the
page that covers the topic.

## Data model and formats

:::{glossary}
CSC
: Compressed Sparse Column: a matrix stored by columns, with a dense column level
  and a compressed row level. In Scorch it is the format `"ds"` with mode order
  `[1, 0]`. `A.change_mode_order([1, 0])` stores a CSR {class}`~scorch.STensor` this
  way, and `scorch.from_torch` stores a PyTorch CSC tensor this way. See
  {doc}`the format system </user_guide/format_system>`.

COO
: Coordinate format: every mode is a {term}`coordinate` level, format `"oo"`. Each
  stored entry has its row and column coordinates and its value.
  {func}`~scorch.from_coo` and `scorch.from_torch` (on a PyTorch COO tensor) produce
  it.

CSR
: Compressed Sparse Row: a dense row level and a compressed column level, format
  `"ds"`. Stored as a `pos` array of row offsets, a `crd` array of column indices
  and the values. `scorch.from_csr` and `scorch.from_torch` (on a PyTorch CSR tensor)
  produce it.

DCSR
: Doubly Compressed Sparse Row: both levels compressed, format `"ss"`. Only the
  nonempty rows are stored, which saves space and iterations on matrices with many
  empty rows.

compressed
: A {term}`level type` (`s` or `c`, both `LevelType.COMPRESSED`). For each position
  of the level above it, a compressed level stores the range of its children in a
  `pos` array and their coordinates in a `crd` array. Iteration visits
  `crd[pos[p]]` to `crd[pos[p + 1] - 1]` for parent position `p`.

coordinate
: A {term}`level type` (`o`, `LevelType.COORDINATE`) that stores one coordinate per
  stored entry in a `crd` array.

dense
: A {term}`level type` (`d`, `LevelType.DENSE`) that stores only the size of the
  mode. Every coordinate is present, and a position is computed as
  `parent_pos * size + i`. Iteration is a counted loop over `0 .. size - 1`.

fill value
: The value of every entry that is not stored. In Scorch it is always `0.0`
  (`TensorFormat._fill_value`).

format notation
: The string that names a format, one letter per mode: `d` for dense, `s` or `c` for
  compressed, `o` for coordinate. `"ds"` is CSR, `"oo"` is COO, `"dd"` is a dense
  matrix. A format can also be given as a comma-separated string (`"d,s"`), a list of
  level names (`["dense", "compressed"]`) or a {class}`~scorch.TensorFormat`;
  {term}`singleton` has no letter and is written out. See
  {doc}`the format system </user_guide/format_system>`.

level type
: The storage of one tensor mode: {term}`dense`, {term}`compressed`,
  {term}`coordinate` or {term}`singleton` (`scorch.LevelType`). A
  {class}`~scorch.TensorFormat` is a list of level types, one per mode, and the
  compiler generates loops from it.

mode order
: The order in which a tensor's modes are stored. `scorch.from_torch` takes a
  `mode_order` argument, and `STensor.change_mode_order` changes it in place;
  `to_torch` returns the tensor in its original axis order. A CSR format with mode
  order `[1, 0]` is {term}`CSC`.

nnz
: Number of nonzeros: the number of stored entries of a sparse tensor. Only these
  are stored and visited by {term}`compressed` and {term}`coordinate` levels.

singleton
: A {term}`level type` (`LevelType.SINGLETON`, written `"singleton"`; it has no
  one-letter name) that stores one coordinate for each parent position, as in
  TACO's COO format. Scorch parses it but reserves it: generated kernels support
  dense, compressed and coordinate levels, and `einsum` refuses a singleton output
  level.

sparsity
: The fraction of a tensor's entries that equal the {term}`fill value`:
  `1 - nnz / numel`. A sparse format stores and visits only the other entries.

STensor
: Scorch's tensor type ({class}`~scorch.STensor`): stored values, coordinate arrays
  and a {class}`~scorch.TensorFormat`. Built with {func}`~scorch.from_torch`,
  {func}`~scorch.from_coo` or `scorch.from_csr`, and converted to a dense
  `torch.Tensor` with `to_torch`. See {doc}`sparse tensors </user_guide/sparse_tensors>`.

TensorFormat
: The format of a whole tensor ({class}`~scorch.TensorFormat`): a list of
  {term}`level type`s, one per mode. It can be built from a {term}`format notation`
  string (`TensorFormat("ds")`), a list of level names, or `LevelFormat` objects.
  `str()` gives the comma-separated form (`"d,s"`). See
  {doc}`the format system </user_guide/format_system>`.
:::

## Compiler pipeline

:::{glossary}
CIN
: Concrete index notation (Kjolstad et al., CGO 2019): the representation of an
  operation as `forall` loops, `where` statements and {term}`workspace`s before
  lowering. Scorch implements it in `compiler/cin.py` (`ForAll`, `Where`,
  `TensorAssign`, `IndexVar`, `TensorVar`, `Workspace`). See
  {doc}`index notation </compiler/index_notation>`.

codegen
: Code generation: the stage that emits C++ source, including OpenMP pragmas, from
  {term}`LLIR` (`LLIRLowerer.lower_llir` in `compiler/codegen.py`). See
  {doc}`code generation </compiler/codegen>`.

generated kernel
: A kernel produced by the compiler for one combination of operation, operand
  formats, output format and dtype, compiled to a shared library that `scorch_ops`
  loads. It reads the operands' extents from each call. Compare {term}`prebuilt kernel`.

iteration lattice
: The structure that describes how to iterate over the coordinates of several
  operands together (Kjolstad et al., OOPSLA 2017). Multiplication iterates over the
  intersection of the operands' coordinates and addition over their union; each
  lattice point is a loop over a subset of the operands. Scorch's implementation is
  `IterationLattice` and `LatticePoint` in `compiler/iter_lattice.py`. See
  {doc}`lowering </compiler/lowering>`.

JIT
: Just-in-time compilation: the first call for a new combination of operation,
  formats and dtype compiles a C++ kernel with OpenMP and
  `-O3 -march=native -ffast-math -funroll-loops`, and caches the shared library in
  memory and on disk, so later calls, including calls in a new process, load it. See
  {doc}`the compiler pipeline </compiler/pipeline>`.

LLIR
: Scorch's low-level IR (`compiler/llir.py`): typed loops, conditionals and
  assignments that map almost one-to-one to C++. A `ForLoop` node records whether
  and how the loop is parallelized with OpenMP. See {doc}`lowering </compiler/lowering>`.

prebuilt kernel
: A hand-written C++ kernel compiled into the `scorch_ops` extension
  (`src/scorch/csrc/spmm.h`, `src/scorch/csrc/kernels.h`). `resolve_prebuilt_matmul`
  selects one before the compiler is reached, for example `spmm_csr_float_v2` for
  float32 CSR × dense SpMM. Compare {term}`generated kernel`.

scheduler
: The compiler stage (`compiler/scheduler.py`) that chooses loop order, tiling,
  parallelization, vectorization, {term}`workspace`s and the output format, with the
  heuristics described in the CGO 2026 paper. It is separate from the
  {term}`autotune level`, which selects among prebuilt SpMM kernels at run time.

workspace
: A temporary tensor that holds intermediate results (Kjolstad et al., CGO 2019).
  In {term}`CIN` a `where` statement fills it and then reads it, for example a dense
  row accumulator in SpMM or a sparse accumulator for an output whose nonzero
  pattern is not known in advance (`Workspace` in `compiler/cin.py`). See
  {doc}`workspaces </compiler/workspaces>`.
:::

## Operations

:::{glossary}
SDDMM
: Sampled dense-dense matrix multiplication: a dense product computed only at the
  nonzeros of a sparse matrix $S$. `"ij,ik,kj->ij"` in {func}`~scorch.einsum` computes
  $S \odot (A B)$ and `"ij,ik,jk->ij"` computes $S \odot (A B^\top)$. The second, with a
  float32 COO $S$ and dense $A$ and $B$, runs a hand-written kernel. See
  {doc}`the SDDMM tutorial </tutorials/sddmm>`.

SpGEMM (SpMSpM)
: Sparse general matrix-matrix multiplication: a sparse matrix times a sparse matrix
  with a sparse result, $C_{ik} = \sum_j A_{ij} B_{jk}$. {func}`~scorch.matmul` of two
  CSR matrices returns a CSR matrix. See {doc}`the SpGEMM tutorial </tutorials/spgemm>`.

SpMM
: Sparse matrix-dense matrix multiplication, $C_{ik} = \sum_j A_{ij} B_{jk}$ with $A$
  sparse and $B$ dense. It is the main operation of GCN layers and of sparse linear
  layers, and the operation the {term}`autotune level` applies to (for CSR $A$). See
  {doc}`the SpMM tutorial </tutorials/spmm>`.

SpMV
: Sparse matrix-vector multiplication, $y_i = \sum_j A_{ij} x_j$ with $A$ sparse and
  $x$ dense. Call {func}`~scorch.matmul` with a 1-D right operand; `scorch._core.ops.spmv`
  is not exported. See {doc}`the SpMV tutorial </tutorials/spmv>`.
:::

## Autotuning and performance

:::{glossary}
autotune level
: The setting that controls how CSR × dense {term}`SpMM` selects a tiling: `off`
  (the default: no tiling), `analytic` (a cost model picks a tiling, which one timed
  comparison with the untiled kernel confirms), `balanced` (times the untiled kernel
  and several tilings on the first call and keeps the fastest), `max` (as `balanced`,
  with the results saved on disk per machine) or `learned` (a trained cost model;
  `analytic` when no model exists). Set it with {func}`~scorch.set_autotune` or the
  {class}`~scorch.autotune` context manager and read it with
  {func}`~scorch.get_autotune`. See {doc}`autotuning </user_guide/autotuning>`.

tile-j
: A prebuilt SpMM kernel (`spmm_csr_float_tilej`) that tiles the contraction index
  `j`: it processes the rows of the dense operand $B$ in panels sized to fit in the
  last-level cache, so each panel is reused across rows of $A$. It is considered only
  when $B$ is larger than the last-level cache and $A$ has enough nonzeros per
  column on average. See {doc}`the tuning guide </performance/tuning_guide>`.

tile-ijk
: A prebuilt SpMM kernel (`spmm_csr_float_tileijk`) for wide dense operands. It
  copies $B$ into contiguous panels of columns and tiles `j` within each panel. It is
  considered only when $B$ has at least 512 columns (`SCORCH_TILING_NIJK_MIN`), in
  addition to the conditions for {term}`tile-j`. See
  {doc}`the tuning guide </performance/tuning_guide>`.
:::

## See also

- {doc}`Key concepts </getting_started/key_concepts>`: the same ideas with examples.
- {doc}`The format system </user_guide/format_system>`: level types and format
  notation in full.
- {doc}`The compiler pipeline </compiler/pipeline>`: how concrete index notation,
  LLIR and code generation fit together.
