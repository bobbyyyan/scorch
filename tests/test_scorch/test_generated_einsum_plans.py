"""Native dispatch of generated kernels after einsum has resolved the layout."""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

import scorch
from scorch import STensor, TensorSpec
from scorch._core import ops, plan
from scorch._core.compiler.cin import PostOp, PostOps


@pytest.fixture(autouse=True)
def plans_on(fresh_kernel_caches):
    was_enabled = plan.enabled()
    plan.set_enabled(True)
    try:
        yield
    finally:
        plan.set_enabled(was_enabled)


def _matrix():
    return torch.tensor([[0.0, 2.0, -3.0, 0.0], [0.0] * 4, [-4.0, 0.0, 0.0, 1.0]])


def _check(result, expected):
    assert isinstance(result, STensor)
    torch.testing.assert_close(result.to_torch(layout=torch.strided), expected)


@pytest.mark.parametrize("sampled", [False, True], ids=["elementwise", "csr_sddmm"])
def test_planned_call_reads_current_operands_and_times_the_same_kernel(sampled):
    dense = _matrix()
    sample = STensor.from_torch(dense.to_sparse_csr())
    left = torch.arange(12.0).reshape(3, 4)
    right = torch.arange(16.0).reshape(4, 4)

    def call(sparse):
        if sampled:
            return scorch.einsum("ij,ik,jk->ij", sparse, left, right)
        return sparse * left

    def reference(matrix):
        return matrix * (left @ right.T if sampled else left)

    _check(call(sample), reference(dense))
    (entry,) = ops._einsum_dispatch_cache.values()
    native = entry[9].native
    assert native.served == 0
    sample.values.mul_(-2)
    left.add_(3)
    right.mul_(-1)
    with scorch.timing() as timing:
        result = call(sample)
    _check(result, reference(-2 * dense))
    assert native.served == 1
    (record,) = timing.records
    assert (record.kind, record.path) == ("generated", entry[0].path)

    # No input handle can be kept by the plan. A different sparsity pattern
    # with the same physical layout is eligible for the very same entry.
    owner = weakref.ref(sample)
    values = weakref.ref(sample._raw_values)
    del sample
    gc.collect()
    assert owner() is None and values() is None
    other = torch.eye(3, 4)
    _check(call(STensor.from_torch(other.to_sparse_csr())), reference(other))
    assert native.served == 2


def test_plan_obeys_dispatch_options_shapes_and_module_replacement():
    dense = _matrix()
    sample = STensor.from_torch(dense.to_sparse_csr())
    factor = torch.ones_like(dense)
    args = ("ij,ij->ij", sample, factor)
    _check(scorch.einsum(*args, format="ds"), dense)
    ((key, entry),) = ops._einsum_dispatch_cache.items()
    native = entry[9].native

    reshaped = STensor.from_torch(factor.reshape(4, 3))
    assert native.run((sample, reshaped)) is None
    assert native.run((sample,)) is None
    missing = type(native)(None, dense.shape, [dense.shape, factor.shape], STensor)
    assert missing.run((sample, STensor.from_torch(factor))) is None

    plan.set_enabled(False)
    _check(scorch.einsum(*args, format="ds"), dense)
    plan.set_enabled(True)
    spec = scorch.einsum(*args, format="ds", compile_only=True)
    assert isinstance(spec, TensorSpec)
    relu = PostOps(ops=[PostOp("relu", None)], extra_tensors=[])
    _check(scorch.einsum(*args, format="ds", _post_ops=relu), dense.relu())
    assert native.served == 0

    def replacement(*arguments):
        return entry[0].evaluate(*arguments)

    ops._einsum_dispatch_cache[key] = (
        SimpleNamespace(evaluate=replacement),
        *entry[1:],
    )
    _check(scorch.einsum(*args, format="ds"), dense)
    assert native.served == 0
    ops._einsum_dispatch_cache[key] = entry
    smaller = STensor.from_torch(dense[:2].to_sparse_csr())
    _check(scorch.einsum(args[0], smaller, factor[:2], format="ds"), dense[:2])
    assert len(ops._einsum_dispatch_cache) == 2
    assert native.served == 0
    _check(scorch.einsum(*args, format="ds"), dense)
    assert native.served == 1


def test_operand_relayout_stays_on_the_conversion_path():
    dense = torch.arange(60.0).reshape(4, 3, 5)
    tensor = STensor.from_torch(dense).to_sparse("dsd")
    for _ in range(2):
        _check(scorch.einsum("ijk->i", tensor, format="s"), dense.sum(dim=(1, 2)))
    (entry,) = ops._einsum_dispatch_cache.values()
    assert entry[4][0] != list(tensor.mode_order)
    assert entry[9] is None
