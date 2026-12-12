# Testing

The tests run each operation with Scorch and compare the result with the same
computation in PyTorch, so no test hardcodes expected values. This page covers
running the tests, the correctness convention, the fixtures every test session
uses, the tests that record compiler gaps, and continuous integration.

## Running the tests

In the `scorch` environment:

```bash
pytest tests
```

`pytest.ini` sets `testpaths = tests`, so a bare `pytest` runs the same tests.
The unit tests are in `tests/test_scorch/`, and the code generation tests in
`tests/test_scorch/codegen/`.

Select one test with `::`, one file by its path, or tests by name with `-k`:

```bash
pytest tests/test_scorch/test_kernels_comprehensive.py::TestSpMV::test_spmv_square
pytest tests/test_scorch/test_tensor.py -q
pytest tests/test_scorch/test_kernels_comprehensive.py -k SpMV
```

Performance tests carry the `perf` marker. Skip them with:

```bash
pytest -m "not perf"
```

They assert that one kernel's time stays within a bound of another's, so run them
on an otherwise idle machine, or skip them. When other processes occupy cores, a
kernel whose OpenMP team has more threads than there are free cores waits on
threads the operating system has descheduled. On an Intel Core i9-14900K with
about 16 of its 32 hardware threads busy, the generated kernel that
`test_perf_large.py` times took 18 ms with 24 threads, against 0.9 ms with the
machine idle, and the test failed.

`pytest.ini` declares the marker and hides PyTorch's warning that sparse CSR
support is in beta:

```ini
[pytest]
testpaths = tests
markers =
    perf: performance tests
filterwarnings =
    ignore:Sparse CSR tensor support is in beta state:UserWarning
```

The first test that uses a combination of operation and formats compiles a
kernel, so a fresh session spends part of its time compiling.

## The correctness convention

A test runs the Scorch operation, computes the same result with PyTorch, and
checks that the two agree within `atol = rtol = 1e-3`. The helper in
`tests/test_scorch/test_kernels_comprehensive.py` converts an `STensor` result
to a dense tensor first:

```python
import torch
from scorch import STensor

ATOL = 1e-3
RTOL = 1e-3


def assert_close(scorch_result, expected):
    """Compare an STensor result against a torch.Tensor reference."""
    if isinstance(scorch_result, STensor):
        actual = scorch_result.to_torch(layout=torch.strided)
    else:
        actual = scorch_result
    assert torch.allclose(actual, expected, atol=ATOL, rtol=RTOL), (
        f"Max diff: {(actual - expected).abs().max().item()}"
    )
```

The SpMV test in the same file runs one body for three formats of the matrix:
CSR (`"ds"`), DCSR (`"ss"`) and COO (`"oo"`). A bug that affects one format
fails one parameter.

```python
import pytest
from scorch import einsum


def make_sparse_2d(m, n, sparsity, seed):
    """Return a (m x n) torch.Tensor with the given sparsity ratio zeroed out."""
    torch.manual_seed(seed)
    t = torch.rand(m, n)
    mask = (torch.rand(m, n) > sparsity).float()
    return t * mask


class TestSpMV:
    """SpMV: y[i] = A[i,j] * x[j]  verified against torch.mv"""

    @pytest.mark.parametrize("matrix_fmt", ["ds", "ss", "oo"])
    def test_spmv_square(self, matrix_fmt):
        torch.manual_seed(42)
        a_torch = make_sparse_2d(30, 30, 0.8, seed=42)
        x_torch = torch.rand(30)

        a_st = STensor.from_torch(a_torch).to_sparse(matrix_fmt)
        x_st = STensor.from_torch(x_torch)

        result = einsum("ij,j->i", a_st, x_st, format="d")
        expected = torch.mv(a_torch, x_torch)
        assert_close(result, expected)
```

Write new tests the same way: seed the random number generator, build the
sparse operands, compute the reference with the closest PyTorch call, and
compare with `torch.allclose(..., atol=1e-3, rtol=1e-3)`.

## Session fixtures

`tests/conftest.py` defines four session fixtures with `autouse=True`, so every
test runs under them:

- `TORCH_EXTENSIONS_DIR` points at a new temporary directory, so the session
  compiles every kernel it uses instead of loading one built before the change
  under test.
- `SCORCH_AUTOTUNE_CACHE` and `SCORCH_AUTOTUNE_MODEL` point into another
  temporary directory, so the tests neither read nor write the autotune cache
  file and model of the user running them.
- `SCORCH_VALIDATE_KERNEL_RESULTS=1` turns on a check of the index arrays of
  every result a generated kernel returns. Outside the tests the check is off.
  With it on, a malformed result raises `TensorIndexError` in the test that
  produced it.
- `SCORCH_OPS_LIBRARY` names the `scorch_ops` the session loaded, so processes
  that tests start load the same build. A child process given a compiler wrapper
  or flags of its own, for the kernels it generates, would otherwise have a
  different `scorch_ops` build key and compile all of `scorch_ops` first.
  `tests/test_scorch/test_native_build.py`, which tests that compile, removes the
  variable from the processes it starts.
- `SCORCH_KERNEL_LIBRARY` does the same for `scorch_kernels`, the library of
  Scorch's hand-written kernels that `scorch_ops` loads. The same fixture sets it and
  `SCORCH_OPS_LIBRARY`.
- `SCORCH_TORCH_SPARSE_LIBRARY` does the same for `scorch_torch_sparse`, the module of
  Scorch's kernels for PyTorch's own sparse `+` and `-`, which `import scorch` loads.

The `TORCH_EXTENSIONS_DIR` fixture:

```python
import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def _set_torch_extensions_dir(tmp_path_factory):
    old_value = os.environ.get("TORCH_EXTENSIONS_DIR")
    ext_dir = tmp_path_factory.mktemp("torch_extensions")
    os.environ["TORCH_EXTENSIONS_DIR"] = str(ext_dir)
    try:
        yield
    finally:
        if old_value is None:
            os.environ.pop("TORCH_EXTENSIONS_DIR", None)
        else:
            os.environ["TORCH_EXTENSIONS_DIR"] = old_value
```

Outside the tests, kernels are cached in PyTorch's extension directory; see
{doc}`/development/building`.

## Compiler gap tests

Four files, `tests/test_scorch/test_known_compiler_gaps*.py`, hold two kinds of
tests:

- Regression tests for combinations of format, mode order and loop order that
  once failed: a transposed mode order, a vector operand broadcast along a
  mode, a forced loop order, a product of dense `STensor`s. They pass.
- Tests marked `pytest.mark.xfail(strict=True)` for gaps that remain, for
  example a sparse solve with an `STensor` system and a dense workspace whose
  lowering does not compile. A strict `xfail` fails when the test starts to
  pass, so the change that closes a gap must also turn its test into an
  ordinary one.

Many of these tests build a statement in concrete index notation by hand and run
it with `lower_and_exec_cin`, which bypasses the dispatch in `matmul` and
`einsum`. This one computes an SpMM whose operands and result are stored in
column-major mode order:

```python
import torch
from scorch import STensor
from scorch._core.compiler.cin import ForAll, IndexVar, Operation, TensorAssign, TensorVar
from scorch._core.ops import lower_and_exec_cin

torch.manual_seed(0)
n = 16
a_torch = torch.rand(n, n)
b_torch = torch.rand(n, n) * (torch.rand(n, n) > 0.9)
a = STensor.from_torch(a_torch, "A", mode_order=[1, 0]).to_dense()
b = STensor.from_torch(b_torch, "B", mode_order=[1, 0]).to_sparse("ds")

i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
C = TensorVar("C", fmt="dd", mode_order=[1, 0])
A = TensorVar("A", fmt="dd", mode_order=[1, 0])
B = TensorVar("B", fmt="ds", mode_order=[1, 0])
body = TensorAssign(C[i, k], A[i, j] * B[j, k], op=Operation.ADD)
stmt = ForAll(i, ForAll(j, ForAll(k, body)))

result = lower_and_exec_cin(stmt, (n, n), a, b)
assert torch.allclose(result.to_torch(), a_torch @ b_torch, atol=1e-4, rtol=1e-4)
```

Before you assume that a combination of formats, mode orders or schedules is
unsupported, or after you fix one, look for it in these files.

## Continuous integration

Four GitHub Actions workflows run on pull requests to `main`:

- `pytest` installs PyTorch's CPU build, `requirements.txt` and an editable
  install on Ubuntu with Python 3.11 and 3.15, compiles `scorch_ops` once, and runs
  `pytest tests -m "not perf"`.
- `packaging` builds the wheel and the source distribution, installs each into a
  clean virtual environment outside the checkout, and runs
  `tests/packaging/smoke_install.py`, which loads `scorch_ops` and builds a
  generated kernel. It also runs on pushes to `main`.
- `sanitizers` runs `tests/sanitizers/run_sanitizers.sh` on Ubuntu and macOS 14:
  it rebuilds `scorch_ops` and the generated kernels with AddressSanitizer and
  UndefinedBehaviorSanitizer and runs the tests in `tests/sanitizers/`. It runs
  when a change touches `src/scorch/csrc/`, `src/scorch/_core/compiler/`,
  `src/scorch/_core/utils.py`, the build files or the sanitizer tests.
- `website` builds the landing page and this documentation when a change touches
  `website/`, `docs/source/` or `src/scorch/`, and deploys them on pushes to
  `main`.

No workflow runs Black, mypy or Flake8. Run `bash pre-commit.sh` before you push;
see {doc}`/development/contributing`.

## See also

- {doc}`/development/contributing`: checks and conventions for a change.
- {doc}`/development/building`: how `scorch_ops` and generated kernels are built
  and cached.
- {doc}`/development/architecture`: the compiler stages the tests exercise.
