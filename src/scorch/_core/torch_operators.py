"""torch's ``+`` and ``-`` of sparse tensors, computed by Scorch.

``a + b``, ``a - b``, ``a += b``, ``a -= b``, ``torch.add``, ``torch.sub`` and
``Tensor.add``/``sub`` (and their in-place forms) on torch COO, CSR and CSC tensors reach the
kernels torch registers for ``aten::add.Tensor``, ``aten::sub.Tensor``, ``aten::add_.Tensor``
and ``aten::sub_.Tensor`` under its ``SparseCPU`` and ``SparseCsrCPU`` dispatch keys.  Importing
Scorch replaces those kernels with Scorch's (``csrc/torch_sparse_operators.cpp``, the
``scorch_torch_sparse`` extension module, which ``_native.load_torch_sparse`` compiles the
first time it is needed), so a program that keeps torch's tensors and
operators runs Scorch's kernels without a change.  A call takes one of three paths:

- **Scorch's native kernels**, for operands of one shape: two COO tensors, or two CSR (two
  CSC) matrices, merged; or a strided tensor and a sparse one, in either order and in place
  into a strided tensor.  Where torch's kernel computes the call, the result is torch's -- for
  two COO tensors its coordinates in torch's order, its values, dtype, coalesced flag and nnz.
- **torch's own kernel**, for every other call, called directly: its result and its errors
  are torch's. That includes the few calls whose result in torch depends on how a BLAS rounds
  or on a path Scorch's kernels do not take: COO values that are not contiguous, complex values
  with an alpha that has an imaginary part (handed to a BLAS axpy), a CSR matrix added to
  itself, and complex CSR + CSR with alpha other than one where torch has MKL.
- **Scorch's element-wise sum** (``elementwise.add`` and ``sub``), for a call
  torch's kernel refuses and Scorch computes: operands that broadcast, a sparse operand plus
  a number, operands of two sparse layouts (:func:`_route`).  When Scorch does not compute
  it either, torch's error stands.

Importing Scorch also replaces torch's ``aten::_to_dense`` kernel for COO tensors, because
torch's own (2.13) is ``zeros(...).add_(coo)``, whose ``add_`` is now Scorch's: Scorch's
version makes the same additions with the zero fill done block by block just before each
block's entries are added, so the result is written once instead of twice.

The kernels sit below torch's autograd key: torch records each call and computes its
derivative as it does for its own kernel, so gradients are torch's.

``SCORCH_TORCH_OPERATORS=0`` in the environment at import keeps torch's kernels;
:func:`uninstall` and :func:`install` switch at run time, and :func:`torch_kernels` gives
torch's kernels back for the duration of a ``with`` block.  Dense tensors never reach these
kernels: their ``+`` is torch's, at torch's cost.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

import torch

import scorch_ops as _compiled  # type: ignore[import-not-found]

from . import elementwise as _elementwise
from ..exceptions import (
    BroadcastShapeError,
    ElementwiseAlphaError,
    ElementwiseDeviceError,
    ElementwiseLayoutError,
    ElementwiseOperandTypeError,
    ScorchImportError,
    UnsupportedDtypePromotionError,
)
from ._native import load_torch_sparse as _load_module
from ._native import loaded_torch_sparse as _loaded_module
from .layout import SUPPORTED_VALUE_DTYPES

# The layouts Scorch's element-wise sum reads (elementwise._Operand).
_READ_LAYOUTS = (torch.strided, torch.sparse_coo, torch.sparse_csr, torch.sparse_csc)
# What Scorch raises for a call it does not compute: torch's own error stands instead.
_NOT_COMPUTED = (
    BroadcastShapeError,
    ElementwiseAlphaError,
    ElementwiseDeviceError,
    ElementwiseLayoutError,
    ElementwiseOperandTypeError,
    UnsupportedDtypePromotionError,
)


def _readable(tensor: torch.Tensor) -> bool:
    if tensor.device.type != "cpu" or tensor.layout not in _READ_LAYOUTS:
        return False
    if tensor.layout is torch.sparse_coo:
        return tensor.dense_dim() == 0
    if tensor.layout is not torch.strided:
        return tensor.dim() == 2 and tensor.dense_dim() == 0
    return True


def _route(
    name: str, first: torch.Tensor, second: torch.Tensor, alpha: Any
) -> Optional[torch.Tensor]:
    """``first + alpha * second`` (``name`` "add") or ``first - alpha * second`` ("sub"),
    for a call torch's kernel refused: Scorch's sum, or None when Scorch does not compute
    the call either, so torch's error stands.

    Called by the kernel below torch's autograd key, which records the call: Scorch computes
    the values only (``torch.no_grad``)."""

    if not (_readable(first) and _readable(second)):
        return None
    if torch.overrides.has_torch_function((first, second)):
        return None
    if torch.result_type(first, second) not in SUPPORTED_VALUE_DTYPES:
        return None
    entry = _elementwise.add if name == "add" else _elementwise.sub
    with torch.no_grad():
        try:
            return entry(first, second, alpha=alpha)
        except _NOT_COMPUTED:
            return None


def install() -> None:
    """Serve torch's ``+`` and ``-`` of sparse tensors with Scorch's kernels.

    The module records its kernels in ``scorch.timing()`` and gives ``torch.profiler``
    an event for each through scorch_ops's timing state, which it receives as the capsule
    ``scorch_ops.timing_api`` (``csrc/kernel_timing_api.h``); it refuses a capsule from a
    scorch_ops compiled from other sources."""

    module = _load_module()
    try:
        module.install(_route, getattr(_compiled, "timing_api", None))
    except ValueError as refused:
        raise ScorchImportError(
            "scorch_torch_sparse and scorch_ops were not compiled from the same sources: "
            f"{refused}",
            code="native_timing_api_mismatch",
        ) from refused


def uninstall() -> None:
    """Give torch its own kernels back."""

    module = _loaded_module()
    if module is not None:
        module.uninstall()


def installed() -> bool:
    module = _loaded_module()
    return module is not None and bool(module.installed())


def counts() -> Dict[str, int]:
    """How many calls each path served since the last :func:`reset_counts`: "native"
    (Scorch's native kernels), "routed" (Scorch's element-wise sum) and "torch" (torch's
    kernel)."""

    return dict(_load_module().counts())


def reset_counts() -> None:
    _load_module().reset_counts()


@contextmanager
def torch_kernels() -> Iterator[None]:
    """torch's own kernels inside the block, Scorch's again after it (when they were
    installed before it)."""

    was = installed()
    uninstall()
    try:
        yield
    finally:
        if was:
            install()


def install_from_environment() -> None:
    """:func:`install`, unless ``SCORCH_TORCH_OPERATORS`` is "0"."""

    if os.environ.get("SCORCH_TORCH_OPERATORS", "1") != "0":
        install()
