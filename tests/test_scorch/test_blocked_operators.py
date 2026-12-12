"""STensor's arithmetic operators in C for blocked operands (csrc/blocked_operators.h).

ops.py replaces STensor's ``__add__``, ``__sub__``, ``__mul__``, ``__rmul__``,
``__truediv__`` and ``__neg__`` by C methods that serve ``S + T``, ``S - T``, ``S * T``,
``S * D``, ``D * S``, ``S * c``, ``c * S``, ``S / c`` and ``-S`` for STensors stored in
PyTorch's block layouts, and hand every other call to the Python methods they replace.

These tests check that a served call's result is the Python method's, field by field (the
values bit for bit, the shared metadata and index arrays, the validation stamp and the
kernels' reading the storage carries); that each call the C methods leave to the Python
methods reaches them, with the Python methods' result or error; and the switch, the
validation flag, the call record and the order of loading.
"""

import contextlib
import os
import subprocess
import sys

import pytest
import torch

import scorch
from scorch._core import _native, blocked
from scorch._core import ops as ops_module
from scorch._core import storage as storage_module
from scorch._core.stensor import STensor

_SCORCH_OPS = _native.load()
pytestmark = pytest.mark.skipif(
    not hasattr(_SCORCH_OPS, "install_blocked_operators"),
    reason="this scorch_ops predates the C operators",
)


@pytest.fixture(autouse=True, scope="module")
def _kernels_loaded():
    """scorch_blocked loaded, as after any first blocked call: until then every operator
    call goes to the Python methods (TestInstall.test_before_the_kernels_load)."""
    blocked._kernels()


FORMS = ["torch bsr", "torch bsc", "bsr", "bsc", "bsr column-major"]
BLOCKS = [(2, 2), (1, 3), (3, 1), (3, 2)]
DTYPES = [torch.float32, torch.float64]
_BITS = {torch.float32: torch.int32, torch.float64: torch.int64}


def _served():
    return _SCORCH_OPS.blocked_operators_served()


@contextlib.contextmanager
def _python_methods():
    """Every operator call goes to the Python methods meanwhile."""
    enabled = ops_module._BLOCKED_OPERATORS_ENABLED
    previous = enabled[0]
    enabled[0] = False
    try:
        yield
    finally:
        enabled[0] = previous


def _matrix(block, block_rows, block_cols, dtype, seed, density=0.5):
    generator = torch.Generator().manual_seed(seed)
    br, bc = block
    keep = torch.rand(block_rows, block_cols, generator=generator) < density
    keep[1] = False  # a block row with no block
    mask = keep.repeat_interleave(br, 0).repeat_interleave(bc, 1)
    values = torch.randn(block_rows * br, block_cols * bc, generator=generator)
    return (values.to(torch.float64) * mask).to(dtype)


def _operand(form, dense, block, index_dtype=torch.int64):
    """A blocked STensor of ``dense`` with its kernels' reading made (blocked.kernel_arrays),
    as the first operation on it makes it."""
    if form in ("torch bsr", "torch bsc"):
        if form == "torch bsr":
            source = dense.to_sparse_bsr(block)
            compressed, indices = source.crow_indices(), source.col_indices()
            build = torch.sparse_bsr_tensor
        else:
            source = dense.to_sparse_bsc(block)
            compressed, indices = source.ccol_indices(), source.row_indices()
            build = torch.sparse_bsc_tensor
        tensor = STensor.from_torch(
            build(
                compressed.to(index_dtype),
                indices.to(index_dtype),
                source.values(),
                source.shape,
            )
        )
    else:
        tensor_format = {
            "bsr": scorch.bsr(block),
            "bsc": scorch.bsc(block),
            "bsr column-major": scorch.bsr(block, inner="column"),
        }[form]
        tensor = scorch.from_torch(dense).to_sparse(tensor_format)
    assert blocked.kernel_arrays(tensor._storage) is not None
    return tensor


def _second(dense, pattern, seed):
    """A matrix of ``dense``'s shape and blocks: the same blocks, some of them, none of
    them, or no block at all."""
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(dense.shape, generator=generator, dtype=torch.float64)
    values = values.to(dense.dtype)
    if pattern == "same blocks":
        return values * (dense != 0)
    if pattern == "empty":
        return values * 0
    other = torch.rand(dense.shape, generator=generator) < 0.5
    if pattern == "disjoint":
        return values * (dense == 0) * other
    return values * other


def _same_values(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.view(_BITS[a.dtype]), b.view(_BITS[b.dtype]))
    )


def _assert_same_result(served, reference, source):
    """``served`` (a C method's result) is ``reference`` (the Python method's) for an
    operator whose result is built on ``source``."""
    assert type(served) is STensor and type(reference) is STensor
    assert sorted(served.__dict__) == sorted(reference.__dict__)
    assert served._metadata is source._metadata
    assert reference._metadata is source._metadata
    mine, theirs = served._storage, reference._storage
    assert type(mine) is type(theirs)
    assert list(mine.__dict__) == list(theirs.__dict__)
    assert mine._layout is theirs._layout is source._storage._layout
    source_modes = source._storage._mode_indices
    assert (mine._mode_indices is source_modes) == (
        theirs._mode_indices is source_modes
    )
    assert len(mine._mode_indices) == len(theirs._mode_indices)
    for levels in zip(mine._mode_indices, theirs._mode_indices, source_modes):
        assert len(levels[0]) == len(levels[1])
        for a, b, kept in zip(*levels):
            assert (a is kept) == (b is kept)
            assert a.dtype == b.dtype and torch.equal(a, b)
    assert mine._value.is_contiguous() and _same_values(mine._value, theirs._value)
    # The stamp SparseStorage._kernel_result gives these arrays and values.
    expected = storage_module.SparseStorage._kernel_result(
        source._storage, mine._mode_indices, mine._value
    )
    assert getattr(mine, "_checked", None) == getattr(expected, "_checked", None)
    assert (getattr(mine, "_checked", None) is None) == (
        getattr(theirs, "_checked", None) is None
    )
    # The reading blocked.carry_kernel_arrays gives it, which is kernel_arrays' own.
    mine_kept = mine.__dict__.get(blocked._KERNEL_ARRAYS)
    theirs_kept = theirs.__dict__.get(blocked._KERNEL_ARRAYS)
    assert (mine_kept is None) == (theirs_kept is None)
    if mine_kept is None:
        return
    source_kept = source._storage.__dict__[blocked._KERNEL_ARRAYS]
    assert mine_kept[0] is mine._layout
    assert mine_kept[1] is mine._mode_indices
    assert mine_kept[2] is mine._value
    if mine._mode_indices is source_modes:
        assert mine_kept[3] is source_kept[3] and mine_kept[4] is source_kept[4]
    else:
        assert mine_kept[4] == [None] and mine_kept[4] is not source_kept[4]
        fresh = blocked._kernel_form(mine._layout, mine._mode_indices, mine._value)
        assert mine_kept[3][0] is fresh[0] and mine_kept[3][1] is fresh[1]
        assert mine_kept[3][2:] == fresh[2:]
        assert theirs_kept[3][2:] == mine_kept[3][2:]


def _check(call, source):
    """``call()`` is served by a C method, and its result is the Python method's."""
    before = _served()
    served = call()
    assert _served() == before + 1
    with _python_methods():
        reference = call()
    assert _served() == before + 1
    _assert_same_result(served, reference, source)
    return served


def _left(call):
    """``call()`` is not served: it reaches the Python method, whose result or error it
    gives. Returns the result, or the error's type and text."""
    before = _served()
    try:
        outcome = call()
    except Exception as error:  # noqa: BLE001 - compared with the Python method's
        outcome = (type(error), str(error))
    assert _served() == before
    with _python_methods():
        try:
            reference = call()
        except Exception as error:  # noqa: BLE001
            reference = (type(error), str(error))
    if isinstance(reference, tuple):
        assert outcome == reference
    else:
        assert type(outcome) is type(reference)
        expected = reference.to_torch(layout=torch.strided)
        got = outcome.to_torch(layout=torch.strided)
        assert torch.equal(got, expected)
    return outcome


# ----------------------------------------------------------------- served calls
class TestServed:
    @pytest.mark.parametrize("dtype", DTYPES, ids=str)
    @pytest.mark.parametrize("block", BLOCKS, ids=str)
    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize(
        "operation",
        [
            "x * 2.5",
            "x * -3",
            "2.5 * x",
            "x / 0.75",
            "x / 3",
            "-x",
            "x * nan",
            "x / 0.0",
            "x * 2**53",
        ],
    )
    def test_value_maps(self, operation, form, block, dtype):
        dense = _matrix(block, 4, 5, dtype, seed=1)
        x = _operand(form, dense, block)
        call = {
            "x * 2.5": lambda: x * 2.5,
            "x * -3": lambda: x * -3,
            "2.5 * x": lambda: 2.5 * x,
            "x / 0.75": lambda: x / 0.75,
            "x / 3": lambda: x / 3,
            "-x": lambda: -x,
            "x * nan": lambda: x * float("nan"),
            "x / 0.0": lambda: x / 0.0,
            "x * 2**53": lambda: x * 2**53,
        }[operation]
        _check(call, x)

    @pytest.mark.parametrize("dtype", DTYPES, ids=str)
    @pytest.mark.parametrize("block", BLOCKS, ids=str)
    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize(
        "pattern", ["one tensor", "same blocks", "overlap", "disjoint", "empty"]
    )
    @pytest.mark.parametrize("operation", ["x + y", "x - y", "x * y"])
    def test_sums_and_products(self, operation, pattern, form, block, dtype):
        dense = _matrix(block, 4, 5, dtype, seed=2)
        x = _operand(form, dense, block)
        y = (
            x
            if pattern == "one tensor"
            else _operand(form, _second(dense, pattern, seed=3), block)
        )
        call = {
            "x + y": lambda: x + y,
            "x - y": lambda: x - y,
            "x * y": lambda: x * y,
        }[operation]
        result = _check(call, x)
        reference = {"x + y": torch.add, "x - y": torch.sub, "x * y": torch.mul}[
            operation
        ](dense.double(), _dense(y).double())
        assert torch.equal(_dense(result).double(), reference.to(dtype).double())

    @pytest.mark.parametrize("dtype", DTYPES, ids=str)
    @pytest.mark.parametrize("block", BLOCKS, ids=str)
    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize(
        "dense_form", ["matrix", "row", "column", "one", "vector", "transposed"]
    )
    @pytest.mark.parametrize("order", ["x * d", "d * x"])
    def test_dense_products(self, order, dense_form, form, block, dtype):
        dense = _matrix(block, 4, 5, dtype, seed=4)
        x = _operand(form, dense, block)
        rows, cols = dense.shape
        generator = torch.Generator().manual_seed(5)
        d = {
            "matrix": lambda: torch.randn(rows, cols, generator=generator),
            "row": lambda: torch.randn(1, cols, generator=generator),
            "column": lambda: torch.randn(rows, 1, generator=generator),
            "one": lambda: torch.randn(1, 1, generator=generator),
            "vector": lambda: torch.randn(cols, generator=generator),
            "transposed": lambda: torch.randn(cols, rows, generator=generator).t(),
        }[dense_form]().to(dtype)
        call = (lambda: x * d) if order == "x * d" else (lambda: d * x)
        result = _check(call, x)
        reference = (dense * d) if order == "x * d" else (d * dense)
        assert torch.equal(_dense(result), reference)

    @pytest.mark.parametrize("form", ["torch bsr", "torch bsc"])
    def test_int32_indices(self, form):
        block = (2, 2)
        dense = _matrix(block, 4, 5, torch.float32, seed=6)
        x = _operand(form, dense, block, torch.int32)
        y = _operand(form, _second(dense, "overlap", seed=7), block, torch.int32)
        d = torch.randn(dense.shape)
        for call in (lambda: x + y, lambda: x * y, lambda: x * d, lambda: x * 2.0):
            result = _check(call, x)
            level = result._storage._mode_indices[1]
            assert level[0].dtype == level[1].dtype == torch.int32

    def test_no_block_stored(self):
        block = (2, 2)
        x = _operand("bsr", torch.zeros(6, 8), block)
        y = _operand("bsr", torch.zeros(6, 8), block)
        for call in (
            lambda: x + y,
            lambda: x * y,
            lambda: x * torch.ones(6, 8),
            lambda: -x,
        ):
            _check(call, x)

    def test_results_serve_the_next_call(self):
        """A result carries its kernels' reading, so the next operator on it is served
        too, whatever its index arrays."""
        block = (2, 2)
        dense = _matrix(block, 4, 5, torch.float32, seed=8)
        x = _operand("bsr", dense, block)
        y = _operand("bsr", _second(dense, "overlap", seed=9), block)
        before = _served()
        z = ((x + y) * 2.0 - x) * y
        w = -(z / 4.0)
        assert _served() == before + 6
        reference = -((((dense + _dense(y)) * 2.0 - dense) * _dense(y)) / 4.0)
        assert torch.allclose(_dense(w), reference)

    def test_inference_mode(self):
        block = (2, 2)
        dense = _matrix(block, 4, 5, torch.float32, seed=10)
        x = _operand("bsr", dense, block)
        y = _operand("bsr", _second(dense, "overlap", seed=11), block)
        with torch.inference_mode():
            for call in (lambda: x + y, lambda: x * 2.0):
                result = _check(call, x)
                assert result._storage._value.is_inference()

    @pytest.mark.parametrize("validating", [False, True])
    def test_validation_flag(self, validating):
        """Results are served with kernel-result validation on (the suite's setting) and
        off, and the check runs on them when it is on."""
        block = (2, 2)
        dense = _matrix(block, 4, 5, torch.float32, seed=12)
        x = _operand("bsr", dense, block)
        y = _operand("bsr", _second(dense, "overlap", seed=13), block)
        flag = storage_module._VALIDATE_KERNEL_RESULTS
        previous = flag[0]
        flag[0] = validating
        try:
            _check(lambda: x + y, x)
            _check(lambda: x * 3.0, x)
        finally:
            flag[0] = previous

    def test_the_call_record(self):
        record = []
        _SCORCH_OPS.set_planned_matmul_blocked_record(record)
        try:
            block = (2, 2)
            dense = _matrix(block, 4, 5, torch.float32, seed=14)
            x = _operand("bsr", dense, block)
            y = _operand("bsr", _second(dense, "overlap", seed=15), block)
            x + y, x * y, x * torch.ones(dense.shape), x * 2.0
        finally:
            _SCORCH_OPS.set_planned_matmul_blocked_record(None)
        assert record == [
            "block_sum",
            "block_elementwise_product",
            "block_sample",
            "scaled_values",
        ]


# ------------------------------------------------------- calls left to Python
def _pair(form="bsr", block=(2, 2), dtype=torch.float32, seed=20):
    dense = _matrix(block, 4, 5, dtype, seed=seed)
    x = _operand(form, dense, block)
    y = _operand(form, _second(dense, "overlap", seed=seed + 1), block)
    return dense, x, y


class TestLeftToPython:
    @pytest.mark.parametrize("grad_mode", [True, False])
    def test_an_stensor_that_requires_grad(self, grad_mode):
        dense, x, y = _pair()
        x.requires_grad_(True)
        with torch.set_grad_enabled(grad_mode):
            for call in (
                lambda: x + y,
                lambda: x * y,
                lambda: x * dense,
                lambda: x * 2.0,
                lambda: -x,
            ):
                _left(call)

    def test_a_second_operand_that_requires_grad(self):
        dense, x, y = _pair()
        y.requires_grad_(True)
        _left(lambda: x + y)
        _left(lambda: x * y)
        with torch.no_grad():
            _check(lambda: x + y, x)

    def test_a_dense_operand_with_a_gradient_or_a_tangent(self):
        import torch.autograd.forward_ad as fwad

        dense, x, _ = _pair()
        d = torch.randn(dense.shape, requires_grad=True)
        _left(lambda: x * d)
        with fwad.dual_level():
            dual = fwad.make_dual(torch.randn(dense.shape), torch.randn(dense.shape))
            before = _served()
            try:
                x * dual
            except Exception:  # noqa: BLE001 - only the route is checked here
                pass
            assert _served() == before

    @pytest.mark.parametrize(
        "operand",
        [
            "float64 dense",
            "0-d tensor",
            "3-d tensor",
            "parameter",
            "wider",
            "taller",
            "wrong width",
            "unblocked STensor",
            "dense STensor",
        ],
    )
    def test_other_operands(self, operand):
        dense, x, _ = _pair()
        rows, cols = dense.shape
        other = {
            "float64 dense": lambda: torch.randn(rows, cols, dtype=torch.float64),
            "0-d tensor": lambda: torch.tensor(2.0),
            "3-d tensor": lambda: torch.randn(2, rows, cols),
            "parameter": lambda: torch.nn.Parameter(
                torch.randn(rows, cols), requires_grad=False
            ),
            "wider": lambda: torch.randn(rows, 2 * cols),
            "taller": lambda: torch.randn(2 * rows, cols),
            "wrong width": lambda: torch.randn(cols + 1),
            "unblocked STensor": lambda: scorch.from_torch(dense).to_sparse("ds"),
            "dense STensor": lambda: scorch.from_torch(dense),
        }[operand]()
        _left(lambda: x * other)
        if isinstance(other, torch.Tensor):
            _left(lambda: other * x)
        _left(lambda: x + other)
        _left(lambda: x - other)

    @pytest.mark.parametrize(
        "number", [True, 2**53 + 1, -(2**60), complex(1, 2)], ids=str
    )
    def test_other_numbers(self, number):
        _, x, _ = _pair()
        _left(lambda: x * number)
        _left(lambda: number * x)
        _left(lambda: x / number)

    def test_a_float_subclass(self):
        class Number(float):
            pass

        _, x, _ = _pair()
        _left(lambda: x * Number(2.0))

    @pytest.mark.parametrize(
        "second",
        ["bsc", "other block size", "float64", "int32 indices", "other shape"],
    )
    def test_pairs_the_kernels_do_not_take(self, second):
        block = (2, 2)
        dense = _matrix(block, 4, 5, torch.float32, seed=30)
        x = _operand("torch bsr", dense, block)
        other = _second(dense, "overlap", seed=31)
        y = {
            "bsc": lambda: _operand("bsc", other, block),
            "other block size": lambda: _operand("bsr", other, (2, 1)),
            "float64": lambda: _operand("bsr", other.double(), block),
            "int32 indices": lambda: _operand("torch bsr", other, block, torch.int32),
            "other shape": lambda: _operand(
                "bsr", _matrix(block, 4, 6, torch.float32, seed=32), block
            ),
        }[second]()
        _left(lambda: x + y)
        _left(lambda: x * y)

    def test_a_tensor_without_a_reading(self):
        """A blocked format PyTorch cannot hold (here, a ragged shape that pads the last
        blocks) has no kernels' reading: the Python method maps it, keeping the padding
        zero."""
        dense = torch.randn(5, 7)
        x = scorch.from_torch(dense).to_sparse(scorch.bsr((2, 2)))
        assert blocked.kernel_arrays(x._storage) is None
        _left(lambda: x * 2.0)
        _left(lambda: x * float("inf"))
        _left(lambda: -x)

    @pytest.mark.parametrize("operation", ["x + y", "x * y"])
    def test_index_arrays_out_of_order(self, operation):
        """A segment whose indices are out of order, as an in-place write to the index
        array leaves it (from_torch sorts each segment): the kernels refuse the pair
        (bsr.h, block_sum_counts), over few block columns or many, and the Python method
        takes the call to the unblocked route."""
        values = torch.arange(1, 17, dtype=torch.float32).reshape(4, 2, 2)
        crow = torch.tensor([0, 4])

        def pair(ordered, given, extent):
            shape = (2, 2 * extent)
            x = STensor.from_torch(
                torch.sparse_bsr_tensor(crow, torch.tensor(ordered), values, shape)
            )
            y = STensor.from_torch(
                torch.sparse_bsr_tensor(crow, torch.tensor([0, 1, 2, 3]), values, shape)
            )
            assert blocked.kernel_arrays(x._storage) is not None
            assert blocked.kernel_arrays(y._storage) is not None
            indices = x._storage._mode_indices[1][1]
            assert indices.tolist() == ordered
            indices.copy_(torch.tensor(given))
            return x, y

        for ordered, given, extent in (
            ([0, 1, 2, 3], [2, 0, 3, 1], 8),
            ([0, 1, 2, 5000], [0, 5000, 1, 2], 200000),
        ):
            x, y = pair(ordered, given, extent)
            _left({"x + y": lambda: x + y, "x * y": lambda: x * y}[operation])

    def test_calls_the_c_methods_do_not_serve(self):
        dense, x, y = _pair()
        _left(lambda: x.__add__(other=y))
        _left(lambda: x.__rmul__(y))
        with pytest.raises(TypeError):
            x.__neg__(1)

    def test_the_switch(self):
        _, x, y = _pair()
        with _python_methods():
            before = _served()
            x + y, x * y, -x, x * 2.0
            assert _served() == before


# ------------------------------------------------------------------ plumbing
class TestInstall:
    @pytest.mark.parametrize("name", sorted(ops_module._STENSOR_PYTHON_OPERATORS))
    def test_each_method_is_c_with_the_python_docstring(self, name):
        method = STensor.__dict__[name]
        python = ops_module._STENSOR_PYTHON_OPERATORS[name]
        assert type(method).__name__ == "method_descriptor"
        assert method is not python
        assert method.__doc__ == python.__doc__
        assert method.__name__ == name

    def test_a_second_install_is_refused(self):
        with pytest.raises(TypeError):
            _SCORCH_OPS.install_blocked_operators(
                STensor,
                storage_module.SparseStorage,
                {
                    name: STensor.__dict__[name]
                    for name in ops_module._STENSOR_PYTHON_OPERATORS
                },
                ops_module._BLOCKED_OPERATORS_ENABLED,
                storage_module._VALIDATE_KERNEL_RESULTS,
                storage_module._validate_index_storage,
            )

    def test_before_the_kernels_load(self, tmp_path):
        """In a fresh process, the first operator call on a blocked STensor goes to the
        Python method, which loads scorch_blocked; the next is served."""
        module, _ = blocked._kernels()
        script = (
            "import torch, scorch\n"
            "from scorch._core import _native, blocked\n"
            "from scorch._core.stensor import STensor\n"
            "ops = _native.load()\n"
            "x = STensor.from_torch(torch.eye(4).to_sparse_bsr((2, 2)))\n"
            "assert blocked._module is None\n"
            "first = x * 2.0\n"
            "after_first = ops.blocked_operators_served()\n"
            "second = x * 2.0\n"
            "print(after_first, ops.blocked_operators_served())\n"
        )
        env = dict(os.environ)
        env[_native.BLOCKED_LIBRARY_VARIABLE] = module.__file__
        completed = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.split() == ["0", "1"]


def _dense(tensor):
    if isinstance(tensor, STensor):
        return tensor.to_torch(layout=torch.strided)
    return tensor
