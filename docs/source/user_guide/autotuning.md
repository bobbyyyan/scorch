# Autotuning

The autotune level controls one decision: which hand-written kernel computes a
float32 CSR × dense product (SpMM). The default kernel streams each sparse row
against the whole dense operand. When the dense operand does not fit in the
last-level cache, two tiled kernels can be faster, and the level sets how Scorch
chooses among them: not at all (`off`, the default), from a cost model checked by
one timing (`analytic`), by timing every candidate (`balanced`), by timing and
saving the result on disk (`max`), or from a trained model (`learned`).

By default no kernel is timed at run time: every float32 CSR × dense product runs
`spmm_csr_float_v2`, and the first call on a shape costs the same as the later
ones. Every other level can choose a tiled kernel, and pays for the choice on the
first call for each new product in a process (`max`: on the first call on the
machine). For a product that meets the three conditions below, that first call
runs the candidate kernels several times: with `analytic`, `spmm_csr_float_v2`
six times and the tiled kernel four times.

## Scope

The level applies to two kinds of float32 product of a CSR matrix and a dense
2-D operand:

- `scorch.matmul(A, B)` with `A` a CSR {class}`~scorch.STensor` (format `d,s`)
  or a PyTorch CSR tensor, and `B` dense, which runs the hand-written kernel
  `spmm_csr_float_v2`. Under `import scorch as torch` this includes
  `torch.matmul`.
- The fused kernel that {doc}`@scorch.fuse </user_guide/scorch_fuse>` uses
  for `scorch.matmul(A, B) + bias`, optionally followed by `torch.relu`. There
  the tiled kernels are timed against the fused kernel, with the bias add and
  ReLU run as a separate pass after them.

It does not affect float64 products, `einsum`, SpMV, SDDMM, SpGEMM, the kernels
the compiler generates, or dense × dense products (which go to
`torch.matmul`).

:::{note}
If your program makes no float32 CSR × dense product, the autotune level has no
effect on it.
:::

## Kernels

For $C_{ik} = \sum_j A_{ij} B_{jk}$ with `A` a CSR matrix of shape `M × J` and
`B` a dense `J × N` matrix, the candidates are three kernels in `scorch_ops`:

`spmm_csr_float_v2`
: The default. Each row of `A` is multiplied against the whole of `B`. Every
  product that fails the conditions in the next section runs this kernel.

`spmm_csr_float_tilej`
: Tiles the contraction dimension `j`. `B` is processed in panels of `Jc` rows,
  sized so that one panel (`Jc · 4 · N` bytes) fits in the last-level cache,
  with `Jc = max(256, C / (4N))` for a cache of `C` bytes. Rows of `A` that touch
  the same panel reuse it from cache. The output is read and written once per
  panel.

`spmm_csr_float_tileijk`
: Also splits the `N` columns into strips of `Nc` columns, with `Nc` chosen so
  that an `M × Nc` block of the output and a panel of `B` fit in the cache
  together. The kernel copies `B` into contiguous strips on every call and reads
  all of `A` once per strip. It is a candidate only when `N ≥ 512` and `Nc` is
  smaller than `N`.

## Which products can be tiled

At every level except `off`, a product is a candidate for tiling only when all
three conditions hold. Otherwise it runs `spmm_csr_float_v2` and nothing is
timed.

1. The dense operand does not fit in the last-level cache: `4 · J · N > C`.
2. The average number of nonzeros per column, `nnz / J`, exceeds
   `max(64, 2 · 4 · J · N / C)`.
3. The nonzeros of a row are spread across the columns: over 64 sampled rows,
   the mean distance between a row's first and last column, divided by `J`,
   exceeds 0.3. Banded matrices fail this test.

`C` is the size Scorch queries from the OS: the performance-core L2 cache on
macOS (`hw.perflevel0.l2cachesize`), the largest cache level of CPU 0 in sysfs on
Linux. Set `SCORCH_LLC_BYTES` to override it. Products with more than
$2^{31}-1$ nonzeros always run `spmm_csr_float_v2`.

## Levels

| Level | Behavior for a product that meets the three conditions |
|-------|---------------------------------------------|
| `off` | **Default.** No tiling: always `spmm_csr_float_v2`. |
| `analytic` | A model of DRAM traffic picks `spmm_csr_float_tilej` at width `Jc`, or `spmm_csr_float_tileijk` when the model predicts it moves fewer bytes. The pick is then timed once against `spmm_csr_float_v2` and kept only if it is faster (see below). |
| `balanced` | Times `spmm_csr_float_v2`, `spmm_csr_float_tilej` at widths `Jc`, `Jc/2`, `Jc/4` and `Jc/8`, and `spmm_csr_float_tileijk` when it is a candidate, and keeps the fastest. |
| `max` | As `balanced`, and the choice is also written to a file, so later processes on the same machine reuse it without timing. |
| `learned` | Experimental. A gradient-boosted tree model predicts each candidate's run time, and the predicted fastest is timed against `spmm_csr_float_v2` as in `analytic`. Without a model file for the machine, it behaves as `analytic`. |

Every level that times kernels uses the same rule. The candidates are listed
with `spmm_csr_float_v2` at both ends, each is run once untimed, and then all are
timed in two interleaved rounds; each keeps its best time. The two timings of
`spmm_csr_float_v2` form an A/A control. A tiled kernel is chosen only if its
time, multiplied by the ratio of the two `spmm_csr_float_v2` timings, is still
below the faster of them, so a difference within the measured noise keeps
`spmm_csr_float_v2`. If a tiled candidate raises an exception, it is dropped
with a `RuntimeWarning`.

The choice is remembered for the rest of the process, keyed by the matrix's
dimensions, its number of nonzeros, `N`, four sampled index values and the
level. The timing happens on the first call for a new product; later calls run
the chosen kernel directly. The tiled kernels sum in a different order, so their
results agree with `spmm_csr_float_v2` up to floating-point rounding.

### The `max` cache

The `max` level writes its choices to `$XDG_CACHE_HOME/scorch/autotune.json`
(`~/.cache/scorch/autotune.json` when `XDG_CACHE_HOME` is unset). Entries are
keyed by a hash of the OS, the CPU architecture and model, the core count and
the last-level cache size, so a file copied to another machine is not used
there.

### The `learned` model

The `learned` level loads a model file trained on the same machine: the path in
`SCORCH_AUTOTUNE_MODEL`, or else `$XDG_CACHE_HOME/scorch/autotune_model_<machine
id>.json` (under `~/.cache` when `XDG_CACHE_HOME` is unset), where
`python bench/autotune/autotune.py train` writes it (see
{doc}`/performance/benchmarks`). A file made for another machine
or another model version is ignored. With a model loaded, only the first of the
three conditions applies, and the model and the timing decide the rest;
`SCORCH_AUTOTUNE_WIDEN=0` applies all three.

## The API

All four names are in the top-level `scorch` namespace.

{func}`~scorch.set_autotune`
: Sets the level for the whole process. The level is case- and
  whitespace-insensitive. An unknown level raises `ValueError`; a value that is
  not a string raises `TypeError`.

{func}`~scorch.get_autotune`
: Returns the level in force in the calling thread: the innermost
  `scorch.autotune` scope if one is active, otherwise the process level.

{class}`~scorch.autotune`
: Sets the level for the current thread only, as a context manager or a
  decorator, in the manner of `torch.no_grad`. On exit the previous level is
  restored, so scopes nest. Other threads are not affected.

{func}`~scorch.clear_autotune_cache`
: Deletes the `max` level's file and its in-memory copy. It does not clear the
  choices already made in this process, or the compiled-kernel cache. A missing
  file is not an error.

### Example

```python
import torch
import scorch

print(scorch.get_autotune())          # off

# Process-wide level
scorch.set_autotune("off")            # always spmm_csr_float_v2
scorch.set_autotune("balanced")       # time the candidates on the first call
print(scorch.get_autotune())          # balanced

# A CSR operand and a dense operand
A_dense = torch.tensor([[1., 0., 2.], [0., 3., 0.], [4., 0., 5.]])
A = scorch.from_torch(A_dense, "A").to_sparse("ds")
B = torch.randn(3, 128)

# Scoped level, restored on exit
with scorch.autotune("max"):
    # Too small to tile: spmm_csr_float_v2 at every level
    C = scorch.matmul(A, B)
print(scorch.get_autotune())          # balanced

assert torch.allclose(C, A_dense @ B, atol=1e-3, rtol=1e-3)

# Decorator form
@scorch.autotune("analytic")
def run(A, B):
    return scorch.matmul(A, B)

C = run(A, B)

# Delete the max level's file
scorch.clear_autotune_cache()

# scorch.set_autotune("aggressive")   # ValueError: unknown autotune level
```

`C` is a dense `torch.Tensor`. A product that can be tiled has a dense
operand larger than the last-level cache, for example a graph with hundreds of
nonzeros per column multiplied by a feature matrix with hundreds of columns.

## Environment variables

The Python API above is the main interface. These variables set the initial
level, the constants used in choosing a kernel, and the `max` and `learned`
files:

| Environment variable | Effect |
|----------------------|--------|
| `SCORCH_AUTOTUNE` | Initial level (`off`, `analytic`, `balanced`, `max`, `learned`). An invalid value is ignored. |
| `SCORCH_TILING=0` | Initial level `off`, when `SCORCH_AUTOTUNE` is not set. |
| `SCORCH_TILING_PROBE=0` / `=1` | Initial level `analytic` / `balanced`, when neither of the above sets it. |
| `SCORCH_AUTOTUNE_CACHE=<path>` | Location of the `max` file; `0` disables reading and writing it. |
| `SCORCH_LLC_BYTES=<n>` | Last-level cache size in bytes, in place of the size queried from the OS. |
| `SCORCH_TILING_DEG_FLOOR`, `SCORCH_TILING_LOC_MIN` | The constants of conditions 2 and 3 (defaults 64 and 0.3). |
| `SCORCH_TILING_NIJK_MIN` | The smallest `N` at which `spmm_csr_float_tileijk` is a candidate (default 512). |
| `SCORCH_AUTOTUNE_MODEL=<path>` / `=0` | Model file for `learned` (default `$XDG_CACHE_HOME/scorch/autotune_model_<machine id>.json`); `0` disables the model, so `learned` behaves as `analytic`. |
| `SCORCH_AUTOTUNE_WIDEN=0` | `learned` with a model applies all three conditions. |
| `SCORCH_AUTOTUNE_MARGIN` | `learned` leaves `spmm_csr_float_v2` only for a candidate predicted to be faster by this fraction (default `0.03`). |
| `SCORCH_AUTOTUNE_CONFIRM=0` | `analytic` and `learned` use their pick without timing it against `spmm_csr_float_v2`. Use it only to measure what the timing check changes. |

Set them before `import scorch`; most are read only once, at import or at first
use. To set a level for one run:

```bash
SCORCH_AUTOTUNE=max python train.py
```

## See also

- {doc}`Tuning guide </performance/tuning_guide>`: compile caching, threads and
  the neural-network kernels.
- {doc}`Benchmarks </performance/benchmarks>`: the harnesses, including those
  for the autotune levels.
- {doc}`Operations </user_guide/operations>`: the {func}`~scorch.matmul` call
  whose CSR × dense path the level controls.
