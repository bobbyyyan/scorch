"""``import scorch as torch`` keeps every PyTorch name Scorch does not replace.

The ``scorch`` package answers the names it defines and hands every other name to
PyTorch (its module ``__getattr__``). Under the alias, a name both packages define is
Scorch's, so each such name must be one Scorch replaces on purpose. These tests fail when
a name in ``scorch`` hides a PyTorch name outside ``REPLACEMENTS``, whether Scorch added
the name or PyTorch did, and they cover private names as well as public ones.
"""

import importlib
import pkgutil

import pytest
import torch

import scorch

# The PyTorch names that ``scorch`` answers itself.
REPLACEMENTS = {"einsum", "matmul", "set_num_threads", "sparse"}

# The ``torch.sparse`` names that ``scorch.sparse`` answers itself.
SPARSE_REPLACEMENTS = {"spsolve"}

# PyTorch names that Scorch names used to hide: seven Scorch modules, and the fusion
# decorator, which is ``scorch.fuse`` now.
TORCH_NAMES = [
    "autograd",
    "compile",
    "compiler",
    "layout",
    "ops",
    "storage",
    "trace",
    "utils",
]


def _import_every_submodule():
    """Import all of ``scorch``: importing a module binds its name in its package."""

    for module in pkgutil.walk_packages(scorch.__path__, "scorch."):
        importlib.import_module(module.name)


def _is_dunder(name):
    return name.startswith("__") and name.endswith("__")


def test_scorch_hides_only_the_names_it_replaces():
    _import_every_submodule()
    hidden = {
        name
        for name in vars(scorch)
        if not _is_dunder(name)
        and hasattr(torch, name)
        and getattr(scorch, name) is not getattr(torch, name)
    }
    assert hidden == REPLACEMENTS


def test_scorch_sparse_hides_only_the_names_it_replaces():
    hidden = {
        name
        for name in dir(torch.sparse)
        if not _is_dunder(name)
        and getattr(scorch.sparse, name) is not getattr(torch.sparse, name)
    }
    assert hidden == SPARSE_REPLACEMENTS


@pytest.mark.parametrize("name", TORCH_NAMES + ["_native"])
def test_a_torch_name_is_torchs_under_the_alias(name):
    if not hasattr(torch, name):
        pytest.skip(f"this PyTorch has no torch.{name}")
    _import_every_submodule()
    assert getattr(scorch, name) is getattr(torch, name)


def test_torch_calls_through_the_alias_run_torch():
    alias = scorch
    x = torch.arange(9, dtype=torch.float64).reshape(3, 3).requires_grad_()

    assert alias.trace(x).item() == 12.0
    assert torch.equal(alias.ops.aten.add(x, x), x + x)
    (gradient,) = alias.autograd.grad(alias.trace(x), x)
    assert torch.equal(gradient, torch.eye(3, dtype=torch.float64))
    assert issubclass(alias.autograd.Function, torch.autograd.Function)

    loader = alias.utils.data.DataLoader(list(range(6)), batch_size=4)
    assert [batch.tolist() for batch in loader] == [[0, 1, 2, 3], [4, 5]]

    assert alias.compiler.disable is torch.compiler.disable
    assert alias.layout is torch.layout and x.layout is alias.strided
    assert alias.storage.UntypedStorage is torch.storage.UntypedStorage


@pytest.mark.parametrize(
    "name",
    ["compiler.scheduler", "format", "layout", "stensor", "storage", "tiling", "trace"],
)
def test_a_module_name_from_before_the_move_imports_without_hiding_torch(name):
    """Pickles written before ``scorch._core`` name these modules."""

    module = importlib.import_module(f"scorch.{name}")
    assert module is importlib.import_module(f"scorch._core.{name}")
    top = name.split(".")[0]
    assert top not in vars(scorch)
    if hasattr(torch, top):
        assert getattr(scorch, top) is getattr(torch, top)
