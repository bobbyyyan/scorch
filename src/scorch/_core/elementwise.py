"""Element-wise arithmetic with torch's broadcasting, for sparse operands.

``add``, ``sub`` (``subtract``), ``rsub``, ``mul`` (``multiply``), ``div`` (``divide``,
``true_divide``), ``floor_divide`` and ``neg`` (``negative``), each with the arguments of
the torch function of its name, and the STensor operators and methods that call them:
``+``, ``-``, ``*``, ``/``, ``//``, unary ``-``, ``add``, ``sub``, ``mul``, ``div`` and
their in-place forms ``add_``, ``sub_``, ``mul_``, ``div_``.  Also the shape functions
broadcasting is made of: ``squeeze``, ``unsqueeze``, ``broadcast_to`` (the STensor methods
``expand``, ``expand_as``, ``broadcast_to``) and ``broadcast_tensors``.  The package does
not bind these names: under ``import scorch as torch`` they stay torch's
(``scorch/__init__.py``), so the STensor operators and methods are their public entries.

**Routing.**  A call whose operands are all dense -- torch strided tensors and Python
numbers -- is torch's own call (drop-in note, section 0.1).  So is a call with no STensor
that torch's override protocol holds (an operand defines ``__torch_function__``), or
whose torch operands are not all on the CPU: torch's CUDA sparse kernels serve it until
scorch's GPU backend does.  Every other call, one with an STensor or a torch COO, CSR or
CSC operand, is computed here.

**Broadcasting** is torch's: shapes are aligned at the right, and each pair of extents is
equal or has a 1 (``torch.broadcast_shapes``).  An operand broadcast along a mode -- one
it lacks, or holds with extent 1 -- is constant along it: it is squeezed
(``broadcasting.squeeze``, which moves no value) and accessed without that mode's index
variable, which is what broadcasting means in index notation.

**Sums** (``add``, ``sub``, ``rsub``) are one generated kernel over the CIN statement
``A[i] = B[i_B] + s * C[i_C]``: ``i_B`` and ``i_C`` are the result's index variables each
operand carries, and ``s`` is ``alpha`` (``-alpha`` for ``sub``), a rank-0 operand read
when the kernel runs, present only when it is not 1.  The merge lattice gives an addend
without a loop's index variable the whole extent of that loop (TACO's dimension
iterator), so the result stores the union of the operands' structures, each broadcast to
the result's shape.  A Python number or a 0-d tensor is a rank-0 operand, with ``alpha``
folded in.  Two STensors of one shape give the statement and kernel ``+`` always gave.

**Products** (``mul``) are ``scorch.einsum`` over labels aligned at the right
(``"ij,j->ij"``), which stores the intersection.  A factor that is a Python number or a
0-d tensor, and a divisor that is one (``div``, ``floor_divide``), and ``neg``, map the
stored values and keep the structure: zero maps to zero, so no implicit entry changes,
which is torch's rule for its sparse tensors.  A division by a tensor of rank one or
more, and a division by a sparse tensor, are refused: the first is not zero where the
dividend's implicit zeros meet a zero divisor, and the second is infinite or undefined at
each of the divisor's implicit zeros.

**Dtype** is torch's: ``torch.result_type`` of the operands, Python numbers and 0-d
tensors taking part by torch's rule.  A dtype Scorch does not store is refused
(``UnsupportedDtypePromotionError``), as torch refuses a floating ``alpha`` for an integral
result (``ElementwiseAlphaError``).

**Result type.**  An STensor operand, or a ``format=`` (``output_format=``) or
``output_mode_order=`` keyword, makes the result an STensor.  Its format and mode order,
unless the keywords give them, are those of the first operand that is a tensor of the
result's shape -- a torch operand read in its own format: strided ``d...``, COO
``o...``, CSR ``ds``, and CSC ``ds`` with its columns outermost -- or else of the first of
the result's rank, or else of the first tensor, with dense levels outermost for the
leading modes it lacks.  ``mul`` looks among the sparse operands first, since a product
stores no more than its sparsest factor holds.  For two STensors of one shape this is
the left operand's format and mode order, which ``+`` always gave.

Without an STensor or those keywords the result is a torch tensor of the type torch
gives (torch 2.13: ``~/.cache/scorch-codex/broadcasting/elementwise/torch_parity_probe.out``):
for a sum with a dense operand (a strided tensor, a number or a 0-d tensor), strided,
since the sum is nonzero wherever that operand is; for a product, and for a sum of sparse
operands, the layout of the first sparse operand when it can hold the result (COO any
rank, CSR and CSC rank 2), else COO.  A COO result is coalesced, as torch's is.  Where
torch refuses a call -- a sparse operand that broadcasts, sparse plus dense in that order,
CSR minus CSR, sparse plus a number -- Scorch computes it, with these types.

**Autograd.**  A sum is recorded as ``_SumValues``: operand ``k``'s gradient is
``alpha_k G`` summed over the modes it was broadcast along -- on an STensor's stored
coordinates (a match of coordinates when it was not broadcast, else ``einsum_grad``'s
sampled einsum), everywhere for a dense operand, and for a torch sparse operand
torch's gradient, unmasked, in its layout (dense where ``G`` is dense, and for CSC:
``einsum_grad``'s module note).  A forward-mode tangent is the sum of the operands'
tangents; as for ``einsum``, an STensor result carries one only with the history of its
values (``STensorForwardTangentError`` otherwise).  A product's derivative is ``einsum_grad``'s, and a map of the stored values is
recorded by torch.

**Shapes.**  ``squeeze`` and ``unsqueeze`` remove and insert modes of extent 1 without
moving a value (``broadcasting.squeeze`` and ``broadcasting.unsqueeze``), so the values
keep their history unchanged.  ``broadcast_to`` of a sparse tensor cannot be a view, as
torch's of a strided tensor is: a sparse format stores an entry once per coordinate, so
the broadcast tensor is computed, by the sum kernel with one addend, and its derivative
is a sum's.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union, cast

import torch
import torch.autograd.forward_ad as _fwad


from . import ops as _ops
from .autograd import wanted as _gradient_wanted
from . import broadcasting as _broadcasting
from .compiler.cin import ForAll, IndexStmt, IndexVar, TensorAssign, TensorVar
from .compiler.compilation_context import CompilationContext
from .einsum_grad import _as_torch, _einsum, _sparse_keywords, _to_torch_layout
from ..exceptions import (
    BroadcastShapeError,
    DimensionOutOfRangeError,
    DimensionRepeatedError,
    DimensionTypeError,
    DivisorNotScalarError,
    ElementwiseAlphaError,
    ElementwiseDeviceError,
    ElementwiseLayoutError,
    ElementwiseOperandTypeError,
    ElementwiseOutError,
    ExpandSizeError,
    ImaginaryPartOfRealError,
    InplaceDtypeError,
    InplaceLeafError,
    ScorchAssertionError,
    SparseDivisorError,
    STensorForwardTangentError,
    TorchSparseForwardTangentError,
    UnsupportedDtypePromotionError,
    raise_if_native_coded,
)
from .format import LevelFormat, LevelType, TensorFormat, parse_format
from .layout import SUPPORTED_VALUE_DTYPES, TensorMetadata, common_value_dtype

# Read through their modules at call time: tests lower the position bound
# (``result_bound.MAX_INDEX_POSITION``), empty the caches (``stensor._RESULT_BOUNDS``) and
# replace the build (``stensor._generated_kernel``) by setting the module attributes.
from . import result_bound as _result_bound
from . import stensor as _stensor
from .result_bound import EntryBound, entry_bound
from . import blocked as _blocked
from .blocked import padding_mask
from .level_map import LevelMap
from .stensor import (
    STensor,
    _call_compilation,
    _call_options,
    _nested_conversion_options,
    _wrap_generated_result,
)
from .stensor_grad import drop as _drop
from .stensor_grad import history as _history
from .stensor_grad import values_of as _values_of
from .stensor_grad import (
    _gather,
    _positions,
    _Structure,
    attach,
    make_leaf,
)
from .stensor_grad import is_leaf as _is_leaf
from .storage import SparseStorage

_SPARSE_LAYOUTS = (torch.sparse_coo, torch.sparse_csr, torch.sparse_csc)
_COMPRESSED_LAYOUTS = (torch.sparse_csr, torch.sparse_csc)
# The keywords the element-wise entries take: the result's storage.
_KEYWORDS = frozenset({"format", "output_format", "output_mode_order"})
# The result's labels when a sum's derivative or a product is written as an einsum.
_LABELS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
# The CIN names of a sum's operands, in argument order: the result is "A", the first
# operand "B" and the second "C", the names ``+`` always gave.
_OPERAND_NAMES = ("B", "C")

# Kinds of operand.
_NUMBER = "number"
_DENSE = "dense"
_SPARSE = "sparse"
_STENSOR = "stensor"


# --------------------------------------------------------------------------- #
# Operands, shapes and dtypes
# --------------------------------------------------------------------------- #


class _Operand:
    """One operand as the call gave it: its kind, logical shape and dtype."""

    __slots__ = ("given", "kind", "shape", "dtype")

    def __init__(self, given: Any, entry: str) -> None:
        self.given = given
        if isinstance(given, STensor):
            self.kind = _STENSOR
            self.shape: Tuple[int, ...] = tuple(given.logical_shape)
            self.dtype: Optional[torch.dtype] = given.dtype
        elif isinstance(given, torch.Tensor):
            if given.layout is torch.strided:
                self.kind = _DENSE
            elif given.layout in _SPARSE_LAYOUTS:
                if given.layout in _COMPRESSED_LAYOUTS and given.dim() != 2:
                    raise ElementwiseLayoutError(
                        f"{entry}(): a torch {given.layout} operand of rank "
                        f"{given.dim()} (batched) is not read; Scorch reads CSR and CSC "
                        "matrices"
                    )
                self.kind = _SPARSE
            else:
                raise ElementwiseLayoutError(
                    f"{entry}(): a torch operand of layout {given.layout} is not read; "
                    "Scorch reads strided, COO, CSR and CSC tensors"
                )
            self.shape = tuple(given.shape)
            self.dtype = given.dtype
        elif isinstance(given, numbers.Number):
            self.kind = _NUMBER
            self.shape = ()
            self.dtype = None
        else:
            raise ElementwiseOperandTypeError(
                f"{entry}(): an operand must be an STensor, a torch tensor or a number, "
                f"not {type(given).__name__}"
            )

    @property
    def scalar(self) -> bool:
        """A number, or a tensor of rank 0."""
        return not self.shape

    def stand_in(self) -> Any:
        """What ``torch.result_type`` reads for this operand: the number, the strided
        tensor, or an empty tensor of its dtype and its rank's category (0-d or not)."""

        if self.kind in (_NUMBER, _DENSE):
            return self.given
        return torch.empty((0,) if self.shape else (), dtype=self.dtype)


def _is_sparse(x: Any) -> bool:
    return isinstance(x, torch.Tensor) and x.layout is not torch.strided


def _torch_serves(a: Any, b: Any) -> bool:
    """Whether the call is torch's own: no STensor, and either no sparse operand, an
    operand the override protocol holds, or a torch operand off the CPU."""

    if isinstance(a, STensor) or isinstance(b, STensor):
        return False
    if not (_is_sparse(a) or _is_sparse(b)):
        return True
    if torch.overrides.has_torch_function((a, b)):
        return True
    return any(isinstance(x, torch.Tensor) and x.device.type != "cpu" for x in (a, b))


def _on_cpu(operands: Sequence[_Operand], entry: str) -> None:
    """Refuse a torch operand off the CPU in a call Scorch computes (one with an
    STensor, whose kernels run on the CPU)."""

    for operand in operands:
        given = operand.given
        if isinstance(given, torch.Tensor) and given.device.type != "cpu":
            raise ElementwiseDeviceError(
                f"{entry}(): an operand on {given.device} with an STensor, whose "
                "kernels run on the CPU; move it to the CPU"
            )


def _broadcast_shape(operands: Sequence[_Operand], entry: str) -> Tuple[int, ...]:
    """torch's broadcast shape of the operands: aligned at the right, each pair of
    extents equal or one of them 1 (an extent 0 broadcasts only against 1).  Written
    out rather than ``torch.broadcast_shapes``, whose symbolic-shape checks cost more
    than a small sum's kernel; the shapes here are concrete integers."""

    shapes = [operand.shape for operand in operands]
    result = list(shapes[0])
    for shape in shapes[1:]:
        if shape == tuple(result):
            continue
        if len(shape) > len(result):
            result = [1] * (len(shape) - len(result)) + result
        lead = len(result) - len(shape)
        for mode, extent in enumerate(shape):
            have = result[lead + mode]
            if extent == have or extent == 1:
                continue
            if have != 1:
                raise BroadcastShapeError(
                    f"{entry}(): shapes {', '.join(str(list(s)) for s in shapes)} do "
                    "not broadcast: aligned at the right, each pair of extents must be "
                    "equal or have a 1"
                )
            result[lead + mode] = extent
    return tuple(result)


def _result_dtype(operands: Sequence[_Operand], entry: str) -> torch.dtype:
    """torch.result_type of the operands; refused when Scorch does not store it."""

    a, b = operands
    if a.shape and b.shape:
        # Two tensors of rank one or more: torch.result_type is promote_types, which
        # common_value_dtype applies and refuses as the other sums do.
        return common_value_dtype(
            cast(torch.dtype, a.dtype),
            cast(torch.dtype, b.dtype),
            operation=f"{entry}()",
        )
    if a.kind == _NUMBER and b.kind == _NUMBER:
        dtype = torch.result_type(torch.tensor(a.given), b.given)
    else:
        dtype = torch.result_type(a.stand_in(), b.stand_in())
    if dtype not in SUPPORTED_VALUE_DTYPES:
        raise UnsupportedDtypePromotionError(
            f"{entry}() of operands with dtypes "
            f"{', '.join(str(op.dtype or type(op.given).__name__) for op in operands)} "
            f"needs {dtype}, which Scorch does not store"
        )
    return dtype


def _checked_alpha(alpha: Any, dtype: torch.dtype, entry: str) -> Any:
    """``alpha`` as a Python number, refused as torch refuses it for ``dtype``."""

    if type(alpha) is int:
        # Not a bool, real and integral: every check below passes.
        return alpha
    if isinstance(alpha, torch.Tensor) and alpha.dim() == 0:
        alpha = alpha.item()
    if not isinstance(alpha, numbers.Number):
        raise ElementwiseOperandTypeError(
            f"{entry}(): alpha must be a number, not {type(alpha).__name__}"
        )
    if isinstance(alpha, bool) and dtype is not torch.bool:
        raise ElementwiseAlphaError(
            f"{entry}(): a boolean alpha is only supported for boolean results"
        )
    if not isinstance(alpha, numbers.Real) and not dtype.is_complex:
        raise ElementwiseAlphaError(
            f"{entry}(): for non-complex input tensors, alpha must not be a complex "
            "number"
        )
    if (
        not dtype.is_floating_point
        and not dtype.is_complex
        and not isinstance(alpha, numbers.Integral)
    ):
        raise ElementwiseAlphaError(
            f"{entry}(): for integral input tensors, alpha must not be a floating "
            "point number"
        )
    return alpha


# --------------------------------------------------------------------------- #
# The result's type, format and mode order
# --------------------------------------------------------------------------- #


def _own_layout(operand: _Operand) -> Tuple[TensorFormat, List[int]]:
    """An operand's format and mode order: an STensor's, or a torch tensor's read as
    Scorch stores it."""

    rank = len(operand.shape)
    if operand.kind == _STENSOR:
        given = cast(STensor, operand.given)
        return given.format, list(given.mode_order)
    if operand.kind == _DENSE:
        return TensorFormat([LevelFormat(LevelType.DENSE)] * rank), list(range(rank))
    layout = cast(torch.Tensor, operand.given).layout
    if layout is torch.sparse_coo:
        levels = [LevelFormat(LevelType.COORDINATE)] * rank
        return TensorFormat(levels), list(range(rank))
    order = [0, 1] if layout is torch.sparse_csr else [1, 0]
    return parse_format("ds"), order


def _is_dense_format(operand: _Operand) -> bool:
    if operand.kind == _STENSOR:
        return bool(cast(STensor, operand.given).format.is_dense())
    return operand.kind != _SPARSE


def _default_layout(
    operands: Sequence[_Operand], shape: Tuple[int, ...], product: bool
) -> Tuple[TensorFormat, List[int]]:
    """The result's format and mode order when the call names none (module note)."""

    rank = len(shape)
    tensors = [op for op in operands if op.kind != _NUMBER and op.shape]
    if product:
        tensors = [op for op in tensors if not _is_dense_format(op)] or tensors
    if not tensors:
        return TensorFormat([LevelFormat(LevelType.DENSE)] * rank), list(range(rank))
    pick = None
    for op in tensors:
        if op.shape == shape:
            pick = op
            break
    if pick is None:
        pick = next((op for op in tensors if len(op.shape) == rank), tensors[0])
    tensor_format, order = _own_layout(pick)
    lead = rank - len(pick.shape)
    if not lead:
        return tensor_format, order
    own = list(tensor_format.get_level_formats())
    # The leading modes the operand lacks are outermost levels: dense, or coordinate
    # levels in front of a coordinate run, which keeps a COO format COO.
    padding = (
        LevelType.COORDINATE
        if tensor_format.level_types[0] is LevelType.COORDINATE
        else LevelType.DENSE
    )
    levels = [LevelFormat(padding)] * lead + own
    return TensorFormat(levels), list(range(lead)) + [mode + lead for mode in order]


def _requested_layout(
    kwargs: Dict[str, Any],
    operands: Sequence[_Operand],
    shape: Tuple[int, ...],
    product: bool,
    entry: str,
) -> Tuple[TensorFormat, List[int]]:
    """The result's format and mode order: those the keywords give, the rest by
    :func:`_default_layout`."""

    tensor_format, order = _default_layout(operands, shape, product)
    if not kwargs:
        return tensor_format, order
    requested = _ops._require_output_format_rank(
        kwargs.get("format"), len(shape), entry
    )
    if requested is not None:
        tensor_format = requested
    if kwargs.get("output_mode_order") is not None:
        order = _ops._checked_output_mode_order(kwargs["output_mode_order"], len(shape))
    return tensor_format, order


def _torch_layout(
    operands: Sequence[_Operand], rank: int, product: bool
) -> torch.layout:
    """The torch layout of a result with no STensor operand (module note)."""

    if not product and any(op.kind in (_NUMBER, _DENSE) for op in operands):
        return torch.strided
    if rank == 0:
        return torch.strided
    first = next(
        cast(torch.Tensor, op.given).layout for op in operands if op.kind == _SPARSE
    )
    if first in _COMPRESSED_LAYOUTS and rank != 2:
        return torch.sparse_coo
    return first


def _storage_for(layout: torch.layout, rank: int) -> Tuple[TensorFormat, List[int]]:
    """The format and mode order a result of torch ``layout`` is computed in: one
    whose arrays are that layout's (``_as_torch_layout``)."""

    if layout is torch.strided:
        return TensorFormat([LevelFormat(LevelType.DENSE)] * rank), list(range(rank))
    if layout is torch.sparse_csc:
        return parse_format("ds"), [1, 0]
    keywords = _sparse_keywords(layout, _LABELS[:rank])
    return parse_format(keywords["format"]), list(keywords["output_mode_order"])


def _index_dtype(operands: Sequence[_Operand]) -> torch.dtype:
    """A torch compressed result's index dtype: its first compressed operand's."""

    for op in operands:
        if op.kind == _SPARSE:
            given = cast(torch.Tensor, op.given)
            if given.layout is torch.sparse_csr:
                return given.crow_indices().dtype
            if given.layout is torch.sparse_csc:
                return given.ccol_indices().dtype
    return torch.int64


def _as_torch_layout(
    result: STensor, layout: torch.layout, index_dtype: torch.dtype = torch.int64
) -> torch.Tensor:
    """``result``, stored as :func:`_storage_for` gives, as a torch tensor of ``layout``
    over its arrays and its values -- the tensor autograd tracks for them, when they
    have one, so a torch constructor's own backward carries the history on."""

    if layout is torch.strided:
        dense = cast(torch.Tensor, result.to_torch(layout=torch.strided))
        return _ops._not_a_view(dense)
    values = _values_of(result)
    if values.dtype != result.dtype:
        values = values.to(result.dtype)
    shape = tuple(int(n) for n in result.logical_shape)
    levels = result.format.level_types
    order = list(result.mode_order)
    indices = result._native_mode_indices()
    if levels == (LevelType.DENSE, LevelType.COMPRESSED):
        positions, coordinates = indices[1]
        stored = int(positions[-1])
        coordinates, values = coordinates[:stored], values[:stored]
        if layout is torch.sparse_coo and order == [0, 1]:
            pairs = torch._convert_indices_from_csr_to_coo(
                positions.long(), coordinates.long()
            )
            return torch.sparse_coo_tensor(pairs, values, shape, is_coalesced=True)
        if layout is torch.sparse_csr and order == [0, 1]:
            return torch.sparse_csr_tensor(
                positions.to(index_dtype), coordinates.to(index_dtype), values, shape
            )
        if layout is torch.sparse_csc and order == [1, 0]:
            if values.requires_grad:
                return cast(
                    torch.Tensor,
                    _CompressedColumnsFromValues.apply(
                        values, positions, coordinates, shape, index_dtype
                    ),
                )
            return torch.sparse_csc_tensor(
                positions.to(index_dtype), coordinates.to(index_dtype), values, shape
            )
    elif (
        layout is torch.sparse_coo
        and order == list(range(len(levels)))
        and all(level is LevelType.COORDINATE for level in levels)
    ):
        return cast(torch.Tensor, _to_torch_layout(result, torch.sparse_coo))
    raise ScorchAssertionError(
        f"an element-wise result stored as {result.format} in mode order {order} "
        f"returned as {layout}",
        code="elementwise_torch_layout_unexpected",
    )


class _CompressedColumnsFromValues(torch.autograd.Function):
    """A torch CSC tensor over given arrays whose values carry history: torch's
    autograd engine accepts no CSC gradient (``einsum_grad``'s module note), so the
    tensor is a leaf of this Function, and the gradient of its values is read from a
    dense or sparse gradient at the stored coordinates."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        values: torch.Tensor,
        positions: torch.Tensor,
        rows: torch.Tensor,
        shape: Tuple[int, ...],
        index_dtype: torch.dtype,
    ) -> torch.Tensor:
        counts = (positions[1:] - positions[:-1]).long()
        columns = torch.repeat_interleave(torch.arange(counts.numel()), counts)
        ctx.coordinates = (rows.long(), columns)
        return torch.sparse_csc_tensor(
            positions.to(index_dtype).clone(),
            rows.to(index_dtype).clone(),
            values.detach(),
            shape,
        )

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> Tuple[Any, ...]:  # type: ignore[override]
        rows, columns = ctx.coordinates
        dense = grad.to_dense() if grad.layout is not torch.strided else grad
        return dense[rows, columns], None, None, None, None


def _values_of_torch_sparse(given: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """A torch sparse tensor coalesced (COO), and its values with its history: torch's
    ``values()`` for COO and CSR, a recorded read for CSC (whose gradient is dense)."""

    if given.layout is torch.sparse_coo:
        if not given.is_coalesced():
            given = given.coalesce()
        return given, given.values()
    if given.layout is torch.sparse_csr or not given.requires_grad:
        return given, given.values()
    return given, cast(torch.Tensor, _ValuesOfColumns.apply(given))


class _ValuesOfColumns(torch.autograd.Function):
    """A CSC tensor's values, recorded: the gradient of the tensor is dense, the values'
    gradient placed at their coordinates (torch accepts no CSC gradient for a leaf)."""

    @staticmethod
    def forward(ctx: Any, given: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        positions = given.ccol_indices()
        counts = (positions[1:] - positions[:-1]).long()
        columns = torch.repeat_interleave(torch.arange(counts.numel()), counts)
        ctx.coordinates = (given.row_indices().long(), columns)
        ctx.shape = tuple(given.shape)
        return given.values().detach()

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> Tuple[Any, ...]:  # type: ignore[override]
        rows, columns = ctx.coordinates
        dense = grad.new_zeros(ctx.shape)
        dense.index_put_((rows, columns), grad, accumulate=True)
        return (dense,)


# --------------------------------------------------------------------------- #
# Sums: the kernel
# --------------------------------------------------------------------------- #


class _Term:
    """One addend as the kernel reads it: an STensor (squeezed, without history), the
    result modes it carries in its own logical order, and a rank-0 scale, or None."""

    __slots__ = ("tensor", "modes", "scale", "squeezed")

    def __init__(
        self,
        tensor: STensor,
        modes: Tuple[int, ...],
        scale: Optional[STensor],
        squeezed: Tuple[int, ...],
    ) -> None:
        self.tensor = tensor
        self.modes = modes
        self.scale = scale
        # The operand's own modes that were squeezed away (extent 1, broadcast).
        self.squeezed = squeezed


def _rank_zero(value: Any, dtype: torch.dtype) -> STensor:
    """A rank-0 STensor holding ``value`` (a number or a 0-d tensor) as ``dtype``."""

    if isinstance(value, torch.Tensor):
        tensor = value.detach().to(dtype).reshape(())
    else:
        tensor = torch.tensor(value, dtype=dtype)
    return cast(STensor, STensor.from_torch(tensor))


def _term(
    operand: _Operand,
    coefficient: Any,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    recorded: bool = True,
) -> _Term:
    """``coefficient * operand`` as an addend of a result of ``shape``: a number or 0-d
    tensor folded into one rank-0 operand; any other operand squeezed along the modes it
    is broadcast along, with a rank-0 scale when ``coefficient`` is not 1.

    ``recorded``: the call is recorded for autograd, so the term is the operand detached
    (its derivative reads that snapshot, which a later in-place write to the operand does
    not reach).  An unrecorded call reads an STensor without history as it is."""

    if operand.kind == _NUMBER:
        return _Term(_rank_zero(operand.given * coefficient, dtype), (), None, ())
    if operand.kind in (_DENSE, _SPARSE) and not operand.shape:
        value = cast(torch.Tensor, operand.given).detach()
        if value.layout is not torch.strided:
            value = value.to_dense()
        value = value.to(dtype)
        if coefficient != 1:
            value = value * coefficient
        return _Term(_rank_zero(value, dtype), (), None, ())
    given = operand.given
    if recorded or not isinstance(given, STensor) or _history(given) is not None:
        # No squeeze below records history of its own.
        given = given.detach()
    own = operand.shape
    lead = len(shape) - len(own)
    broadcast: Tuple[int, ...] = ()
    if own == shape[lead:]:
        modes = tuple(range(lead, len(shape)))
    else:
        broadcast = tuple(
            mode
            for mode, extent in enumerate(own)
            if extent == 1 and shape[lead + mode] != 1
        )
        given = _broadcasting.squeeze(given, broadcast)
        modes = tuple(lead + mode for mode in range(len(own)) if mode not in broadcast)
    tensor = given if isinstance(given, STensor) else STensor.from_torch(given)
    scale = None if coefficient == 1 else _rank_zero(coefficient, dtype)
    return _Term(tensor, modes, scale, broadcast)


def _access_key(index_vars: Sequence[IndexVar]) -> Any:
    if len(index_vars) == 1:
        return index_vars[0]
    return tuple(index_vars)


def _sum_bound(
    key: tuple,
    shape: Tuple[int, ...],
    tensor_format: TensorFormat,
    order: Sequence[int],
    terms: Sequence[_Term],
) -> Optional[EntryBound]:
    """The position bound of a sum (patch 0056), for addends that carry some of the
    result's modes: at most every stored entry of each, times the extents of the modes
    it is broadcast along.  Kept with the conversions' bounds, by kernel key."""

    bounds = _stensor._RESULT_BOUNDS
    if key in bounds:
        return bounds[key]
    names = [f"m{order[level]}" for level in range(len(order))]
    bound = entry_bound(
        "addition",
        names,
        [shape[mode] for mode in order],
        tensor_format.level_types,
        [[(k, [f"m{mode}" for mode in term.modes])] for k, term in enumerate(terms)],
    )
    bounds[key] = bound
    return bound


def _sum_kernel(
    terms: Sequence[_Term],
    shape: Tuple[int, ...],
    tensor_format: TensorFormat,
    order: Sequence[int],
    dtype: torch.dtype,
) -> STensor:
    """The sum of ``terms``, a result of logical ``shape`` stored in ``tensor_format``
    and mode ``order``, computed by one generated kernel (module note)."""

    rank = len(shape)
    order = list(order)
    physical = tuple([shape[mode] for mode in order])
    loop_position = dict(zip(order, range(rank)))
    options = _call_options(None, None, None)
    compilation_context: Optional[CompilationContext] = None
    if options.requested_schedule is not None:
        # As for ``+`` always: the relayouts and the sum share one context, and the
        # schedule reaches each lowering, which refuses it.
        compilation_context = CompilationContext(compile_options=options.options())
    read: List[_Term] = []
    for term in terms:
        tensor = term.tensor
        # An operand's levels in the loops' order, as the lowering reads them.
        levels = [loop_position[term.modes[mode]] for mode in tensor.mode_order]
        if levels != sorted(levels):
            wanted = sorted(
                range(len(term.modes)), key=lambda mode: loop_position[term.modes[mode]]
            )
            tensor = tensor.copy()
            tensor.change_mode_order(
                wanted, **_nested_conversion_options(options, compilation_context)
            )
            term = _Term(tensor, term.modes, term.scale, term.squeezed)
        read.append(term)
    compilation = _call_compilation(options, compilation_context)
    key = (
        "elementwise_sum",
        tensor_format,
        tuple(order),
        physical,
        dtype,
        tuple(
            [
                (
                    term.tensor.layout,
                    term.tensor.dtype,
                    term.tensor.device,
                    term.modes,
                    None if term.scale is None else term.scale.dtype,
                )
                for term in read
            ]
        ),
        options.reuse_key,
    )

    def build_cin() -> IndexStmt:
        index_vars = [IndexVar(f"i{mode}") for mode in range(rank)]
        result = TensorVar(
            name="A", fmt=tensor_format, shape=physical, dtype=dtype, mode_order=order
        )
        rhs: Any = None
        for k, term in enumerate(read):
            tensor = term.tensor
            operand = TensorVar(
                name=_OPERAND_NAMES[k],
                fmt=tensor.format,
                shape=tensor.shape,
                dtype=tensor.dtype,
                mode_order=list(tensor.mode_order),
            )
            access: Any = operand[
                _access_key([index_vars[mode] for mode in term.modes])
            ]
            if term.scale is not None:
                scale = TensorVar(
                    name=f"s{_OPERAND_NAMES[k]}",
                    fmt=term.scale.format,
                    shape=(),
                    dtype=term.scale.dtype,
                    mode_order=[],
                )
                access = scale[()] * access
            rhs = access if rhs is None else rhs + access
        statement: IndexStmt = TensorAssign(result[_access_key(index_vars)], rhs)
        for mode in reversed(order):
            statement = ForAll(index_vars[mode], statement)
        return statement

    if math.prod(shape) >= _result_bound.MAX_INDEX_POSITION:
        bound = _sum_bound(key, shape, tensor_format, order, read)
        if bound is not None:
            bound.refuse_past_limit(
                [term.tensor._storage._value.numel() for term in read]
            )
    module = _stensor._generated_kernel(
        key, options, compilation, build_cin, _stensor._compile_with_default_filter
    )
    # The stored values tensors themselves, as ops hands them to native code: not
    # ``storage.value``, a new detached alias per read (``STensor._raw_values``).
    arguments: List[Any] = [physical]
    for term in read:
        if term.scale is not None:
            arguments += [
                (),
                term.scale._native_mode_indices(),
                term.scale._raw_values,
            ]
        tensor = term.tensor
        arguments += [tensor.shape, tensor._native_mode_indices(), tensor._raw_values]
    try:
        computed = module.evaluate(*arguments)
    except RuntimeError as error:
        raise_if_native_coded(error)
        raise
    # As every generated kernel's result: the arrays the kernel just allocated are
    # adopted, a dense result's fixed parts are shared (``_wrap_generated_result``).
    return _wrap_generated_result(physical, tensor_format, computed, mode_order=order)


# --------------------------------------------------------------------------- #
# Sums: the derivative
# --------------------------------------------------------------------------- #


class _TermRecord:
    """What a sum's derivative reads of one operand."""

    __slots__ = (
        "kind",
        "coefficient",
        "shape",
        "modes",
        "squeezed",
        "snapshot",
        "structure",
        "layout",
        "dense",
    )

    def __init__(self, operand: _Operand, term: _Term, coefficient: Any) -> None:
        self.kind = operand.kind
        self.coefficient = coefficient
        self.shape = operand.shape
        self.modes = term.modes
        self.squeezed = term.squeezed
        self.layout = (
            cast(torch.Tensor, operand.given).layout
            if operand.kind == _SPARSE
            else None
        )
        # The squeezed STensor before any relayout: its values are the operand's own, in
        # their order.
        self.snapshot: Optional[STensor] = (
            term.tensor if operand.kind in (_STENSOR, _SPARSE) else None
        )
        self.structure = (
            _Structure.of(term.tensor) if operand.kind == _STENSOR else None
        )
        self.dense = self.snapshot is not None and bool(self.snapshot.format.is_dense())


class _SumProgram:
    """A sum the forward computed, as its derivative reads it: each operand's record,
    the result's structure (an STensor result held without history) or None for a
    strided torch result, and the result's labels and storage."""

    __slots__ = (
        "records",
        "result",
        "result_structure",
        "result_dense",
        "shape",
        "format",
        "order",
        "dtype",
    )

    def __init__(
        self,
        records: List[_TermRecord],
        result: Optional[STensor],
        shape: Tuple[int, ...],
        tensor_format: TensorFormat,
        order: Sequence[int],
        dtype: torch.dtype,
    ) -> None:
        self.records = records
        self.result = None if result is None else result.detach()
        self.result_structure = None if result is None else _Structure.of(result)
        self.result_dense = result is None or bool(result.format.is_dense())
        self.shape = shape
        self.format = tensor_format
        self.order = list(order)
        self.dtype = dtype

    @property
    def labels(self) -> str:
        return _LABELS[: len(self.shape)]

    def output_gradient(self, g: torch.Tensor) -> Any:
        """``G``: a torch tensor in the result's logical layout when it is dense, else
        an STensor over the result's arrays."""

        if self.result is None:
            return g
        if not self.result_dense:
            return self.result._over_structure(g)
        layout = self.result._storage.layout
        inverse = [0] * len(layout.permutation)
        for level, mode in enumerate(layout.permutation):
            inverse[mode] = level
        return g.reshape(layout.physical_shape).permute(inverse)

    def _reduced(self, grad_output: Any, modes: Tuple[int, ...]) -> torch.Tensor:
        """``G`` summed over every mode but ``modes``, dense, over ``modes`` in order."""

        if isinstance(grad_output, torch.Tensor):
            others = [mode for mode in range(len(self.shape)) if mode not in modes]
            return grad_output.sum(others) if others else grad_output
        stored = _values_of(grad_output)
        if not modes:
            return stored.sum()
        target = "".join(self.labels[mode] for mode in modes)
        computed = _einsum(
            f"{self.labels}->{target}", grad_output, format="d" * len(target)
        )
        return _as_torch(computed)

    def gradient(self, k: int, grad_output: Any) -> Optional[torch.Tensor]:
        record = self.records[k]
        if record.kind == _NUMBER:
            return None
        if record.kind == _STENSOR and not record.dense:
            grad = self._sampled(record, grad_output)
        elif record.kind == _STENSOR:
            # A dense STensor's values in storage order (the squeezed tensor's, whose
            # values are the operand's in their order).
            snapshot = cast(STensor, record.snapshot)
            dense = self._reduced(grad_output, record.modes)
            permutation = list(snapshot._storage.layout.permutation)
            grad = (
                dense.permute(permutation).reshape(-1)
                if permutation
                else dense.reshape(-1)
            )
        elif record.kind == _DENSE:
            grad = self._reduced(grad_output, record.modes).reshape(record.shape)
        else:
            grad = self._torch_sparse(record, grad_output)
        if record.coefficient != 1:
            # ``alpha * x`` is holomorphic in x, and torch's gradient of it is
            # ``conj(alpha) * G`` (its derivative of add: ``grad * alpha.conj()``).
            coefficient = record.coefficient
            if isinstance(coefficient, complex):
                coefficient = coefficient.conjugate()
            grad = grad * coefficient
        return grad

    def _sampled(self, record: _TermRecord, grad_output: Any) -> torch.Tensor:
        """An STensor operand's gradient on its stored coordinates."""

        snapshot = cast(STensor, record.snapshot)
        structure = cast(_Structure, record.structure)
        if len(record.modes) == len(self.shape):
            # Not broadcast: the operand's coordinates are the result's.
            if isinstance(grad_output, torch.Tensor):
                return grad_output.reshape(-1)[structure.keys()]
            stored = _values_of(grad_output)
            found, at = _positions(_Structure.of(grad_output), structure)
            return _gather(stored, found, at)
        pattern = snapshot._over_structure(
            torch.ones(snapshot._storage._value.numel(), dtype=snapshot.dtype)
        )
        term = "".join(self.labels[mode] for mode in record.modes)
        sampled = _einsum(f"{term},{self.labels}->{term}", pattern, grad_output)
        if not isinstance(sampled, STensor):
            sampled = STensor.from_torch(sampled)
        stored = _values_of(sampled)
        found, at = _positions(_Structure.of(sampled), structure)
        return _gather(stored, found, at)

    def _torch_sparse(self, record: _TermRecord, grad_output: Any) -> torch.Tensor:
        """A torch sparse operand's gradient: torch's, unmasked, in its layout -- dense
        when ``G`` is dense, and for CSC (module note)."""

        layout = cast(torch.layout, record.layout)
        if isinstance(grad_output, torch.Tensor) or layout is torch.sparse_csc:
            return self._reduced(grad_output, record.modes).reshape(record.shape)
        target = "".join(self.labels[mode] for mode in record.modes)
        if not target:
            return self._reduced(grad_output, ()).reshape(record.shape)
        if not record.squeezed and target == self.labels:
            computed = grad_output
            if not self._readable_as(computed, layout):
                computed = _einsum(
                    f"{self.labels}->{target}",
                    grad_output,
                    **_sparse_keywords(layout, target),
                )
            return cast(torch.Tensor, _to_torch_layout(computed, layout))
        computed = _einsum(
            f"{self.labels}->{target}",
            grad_output,
            **_sparse_keywords(torch.sparse_coo, target),
        )
        gradient = cast(torch.Tensor, _to_torch_layout(computed, torch.sparse_coo))
        for mode in record.squeezed:
            gradient = gradient.unsqueeze(mode)
        if layout is torch.sparse_csr:
            gradient = gradient.to_sparse_csr()
        return gradient

    @staticmethod
    def _readable_as(tensor: STensor, layout: torch.layout) -> bool:
        """Whether ``_to_torch_layout`` reads ``tensor`` as ``layout`` without a copy."""

        levels = tensor.format.level_types
        order = list(tensor.mode_order)
        if levels == (LevelType.DENSE, LevelType.COMPRESSED) and order == [0, 1]:
            return layout in (torch.sparse_csr, torch.sparse_coo)
        return (
            layout is torch.sparse_coo
            and order == list(range(len(levels)))
            and all(level is LevelType.COORDINATE for level in levels)
        )

    def tangent(
        self, operands: Sequence[_Operand], tangents: Sequence[Any]
    ) -> torch.Tensor:
        """The forward-mode tangent of the result's stored values: each operand's
        tangent, scaled and broadcast, in the result's storage, summed."""

        total: Optional[torch.Tensor] = None
        for record, operand, tangent in zip(self.records, operands, tangents):
            if tangent is None or record.kind == _NUMBER:
                continue
            if record.kind == _STENSOR:
                carrier = cast(STensor, record.snapshot)._over_structure(tangent)
                term = _Term(carrier, record.modes, None, record.squeezed)
                if record.coefficient != 1:
                    term.scale = _rank_zero(record.coefficient, self.dtype)
            else:
                term = _term(
                    _Operand(tangent, "tangent"),
                    record.coefficient,
                    self.shape,
                    self.dtype,
                )
            part = _sum_kernel([term], self.shape, self.format, self.order, self.dtype)
            if self.result_structure is None:
                values = cast(torch.Tensor, part.to_torch(layout=torch.strided))
            else:
                found, at = _positions(_Structure.of(part), self.result_structure)
                values = _gather(part._storage._value, found, at)
            total = values if total is None else total + values
        if total is None:
            raise ScorchAssertionError(
                "forward AD asks for a tangent only with some operand's",
                code="elementwise_tangent_without_operand",
            )
        return total


class _SumValues(torch.autograd.Function):
    """A sum's stored values (or its dense torch result) as a function of each
    operand's (``_SumProgram``)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        values: torch.Tensor,
        program: _SumProgram,
        operands: Any,
        *inputs: Any,
    ) -> torch.Tensor:
        ctx.program = program
        ctx.operands = operands
        ctx.save_for_backward(*inputs)
        return (
            values.detach()
        )  # not ``values`` itself: the note above autograd._in_layout

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> Tuple[Any, ...]:  # type: ignore[override]
        program: _SumProgram = ctx.program
        for record in program.records:
            if record.structure is not None:
                record.structure.check()
        if program.result_structure is not None:
            program.result_structure.check()
        grad_output = program.output_gradient(g)
        grads: List[Optional[torch.Tensor]] = [None, None, None]
        for k, needed in enumerate(ctx.needs_input_grad[3:]):
            grads.append(program.gradient(k, grad_output) if needed else None)
        return tuple(grads)

    @staticmethod
    def jvp(  # type: ignore[override]
        ctx: Any, _values: Any, _program: Any, _operands: Any, *tangents: Any
    ) -> torch.Tensor:
        return ctx.program.tangent(ctx.operands, tangents)


def _tangent_of(tensor: torch.Tensor) -> bool:
    if _fwad._current_level < 0:
        return False
    try:
        return _fwad.unpack_dual(tensor).tangent is not None
    except RuntimeError:
        return False


def _recorded_input(operand: _Operand) -> Optional[torch.Tensor]:
    """What a sum records for an operand: an STensor's tracked values (or its stored
    ones), a torch tensor itself, nothing for a number."""

    if operand.kind == _NUMBER:
        return None
    if operand.kind == _STENSOR:
        given = cast(STensor, operand.given)
        return cast(torch.Tensor, _values_of(given))
    return cast(torch.Tensor, operand.given)


# --------------------------------------------------------------------------- #
# Sums: the entries
# --------------------------------------------------------------------------- #


def _scalar_sum(
    operands: Sequence[_Operand],
    coefficients: Sequence[Any],
    dtype: torch.dtype,
    stensor_result: bool,
) -> Union[torch.Tensor, STensor]:
    """A sum of rank-0 operands: a dense scalar, computed by torch, recorded by it."""

    total: Any = None
    for operand, coefficient in zip(operands, coefficients):
        if operand.kind == _STENSOR:
            given = cast(STensor, operand.given)
            value = _values_of(given)
            value = value.reshape(()).to(dtype)
        elif operand.kind == _NUMBER:
            value = torch.tensor(operand.given, dtype=dtype)
        else:
            value = cast(torch.Tensor, operand.given)
            if value.layout is not torch.strided:
                value = value.to_dense()
            value = value.to(dtype).reshape(())
        if coefficient != 1:
            value = value * coefficient
        total = value if total is None else total + value
    if stensor_result:
        return cast(STensor, STensor.from_torch(total))
    return cast(torch.Tensor, total)


def _sum(
    entry: str,
    first: Any,
    second: Any,
    alpha: Any,
    negate: bool,
    out: Any,
    kwargs: Dict[str, Any],
) -> Union[torch.Tensor, STensor]:
    """``first + alpha * second``, or ``first - alpha * second`` when ``negate``, for a
    call torch does not serve (module note)."""

    if out is not None:
        raise ElementwiseOutError(
            f"{entry}(): out= is not taken when Scorch computes the call; use the "
            "returned tensor"
        )
    if kwargs:
        _ops._entry_keywords(kwargs, _KEYWORDS, entry)
    operands = (_Operand(first, entry), _Operand(second, entry))
    _on_cpu(operands, entry)
    shape = _broadcast_shape(operands, entry)
    dtype = _result_dtype(operands, entry)
    alpha = _checked_alpha(alpha, dtype, entry)
    coefficients = (1, -alpha if negate else alpha)
    stensor_result = (
        operands[0].kind == _STENSOR
        or operands[1].kind == _STENSOR
        or "format" in kwargs
        or "output_mode_order" in kwargs
    )
    if not shape:
        return _scalar_sum(operands, coefficients, dtype, stensor_result)
    if not kwargs:
        summed = _blocked_kernel_sum(first, second, coefficients[1])
        if summed is not None:
            return summed
    # An STensor operand in a blocked format is computed through its unblocked
    # counterpart (ops._blocked_entry); the format's field, read in place.
    if (
        (
            operands[0].kind == _STENSOR
            and first._metadata.layout.format._level_map is not None
        )
        or (
            operands[1].kind == _STENSOR
            and second._metadata.layout.format._level_map is not None
        )
        or (kwargs and _ops._blocked_request(kwargs))
    ):
        # Through the operands' unblocked counterparts (ops._blocked_entry).
        return _ops._blocked_entry(
            lambda x, y, **keywords: _sum(entry, x, y, alpha, negate, None, keywords),
            (first, second),
            kwargs,
            lambda result: _ops._aligned_sources((first, second), len(result.shape)),
            "sum",
        )
    layout = None if stensor_result else _torch_layout(operands, len(shape), False)
    return _summed(entry, operands, coefficients, shape, dtype, kwargs, layout)


def _blocked_kernel_sum(first: Any, second: Any, beta: Any) -> Optional[STensor]:
    """``first + beta * second`` by scorch_blocked's block sum (``blocked.block_sum``)
    for two blocked STensors stored in one of PyTorch's block layouts with no batch or
    dense dimensions (``ops._kernel_block_arrays``), of one shape, dtype, index dtype,
    block size and storage (both BSR or both BSC), with no gradient to record: an STensor
    of ``first``'s format, as the route through the unblocked counterparts gives, whose
    blocks are the union of the operands'. It shares ``first``'s index arrays when both
    store the same blocks. ``None`` for every other pair, and for index arrays that are
    not ascending within a block row, which that route answers."""

    a = _ops._kernel_block_arrays(first)
    if a is None:
        return None
    b = _ops._kernel_block_arrays(second)
    if b is None:
        return None
    compressed_a, indices_a, blocks_a, shape_a, by_columns_a = a
    compressed_b, indices_b, blocks_b, shape_b, by_columns_b = b
    if (
        shape_a != shape_b
        or by_columns_a != by_columns_b
        or blocks_a.shape[1:] != blocks_b.shape[1:]
        or blocks_a.dtype is not blocks_b.dtype
        or compressed_a.dtype is not compressed_b.dtype
        or isinstance(beta, complex)
    ):
        return None
    if _gradient_wanted(first, second):
        return None  # recorded by the route through the unblocked counterparts
    br, bc = blocks_a.shape[1], blocks_a.shape[2]
    summed = _blocked.block_sum(
        (compressed_a, indices_a, blocks_a),
        (compressed_b, indices_b, blocks_b),
        1.0,
        float(beta),
        shape_a[0] // br if by_columns_a else shape_a[1] // bc,
    )
    if summed is None:
        return None
    return _blocked_result(first, *summed)


def _blocked_result(
    first: STensor,
    compressed: torch.Tensor,
    indices: torch.Tensor,
    blocks: torch.Tensor,
) -> STensor:
    """An STensor of ``first``'s layout (a blocked STensor the kernels read) over the
    compressed level's arrays and the (count, br, bc) blocks a scorch_blocked kernel
    returned, in ``first``'s order inside the blocks. The arrays are not copied: a kernel
    that keeps ``first``'s pattern returns ``first``'s own."""

    # The stored values in storage order: blocks is row-major, or the transpose of a
    # row-major (blocks, bc, br) for column-major blocks.
    if blocks.is_contiguous():
        values = blocks.reshape(-1)
    else:
        values = blocks.transpose(1, 2).reshape(-1)
    storage = first._storage
    layout = storage.layout
    arrays = tuple(tuple(level) for level in storage._mode_indices)
    arrays = arrays[:1] + ((compressed, indices),) + arrays[2:]
    built = SparseStorage(
        layout,
        values,
        _trusted_index=True,
        _audited_index=(layout.format, arrays, layout.permutation, layout.index_dtype),
    )
    # As in STensor._over_structure: ``first``'s metadata serves when it names what the
    # result's would.
    metadata = first._metadata
    if metadata.requires_grad or metadata.dtype != values.dtype:
        metadata = TensorMetadata._from_owned_layout(
            metadata.name, values.dtype, values.device, layout, False
        )
    result = object.__new__(STensor)
    result._set_state(metadata, built, fresh_storage=True)
    return result


# Python ints a blocked value map takes to scorch_blocked: those a double holds exactly,
# so the kernel's cast to float32 rounds once, as torch's cast of an int does.
_EXACT_INTEGER = 2**53
_PLAIN_NUMBERS = frozenset({int, float})
_BLOCK_KERNEL_DTYPES = (torch.float32, torch.float64)
# Under round-to-nearest-even, a double cast to float32 is infinite from this magnitude
# up (FLT_MAX plus half its ulp, a tie that rounds to the even 2**128) and zero up to
# 2**-150 (half the least subnormal, a tie that rounds to the even zero).
_FLOAT32_INFINITE_FROM = 2.0**128 - 2.0**103
_FLOAT32_ZERO_UP_TO = 2.0**-150


def _keeps_padding_zero(number: float, operation: int, dtype: torch.dtype) -> bool:
    """Whether ``0 * number`` (or ``0 / number`` for blocked.DIVIDED) is zero once
    ``number`` is cast to ``dtype``, as the kernel casts it: whether the cast is finite,
    and for a quotient also nonzero. NaN is neither."""

    magnitude = abs(number)
    if dtype is torch.float32:
        if not magnitude < _FLOAT32_INFINITE_FROM:
            return False
        return operation != _blocked.DIVIDED or magnitude > _FLOAT32_ZERO_UP_TO
    if not magnitude < math.inf:
        return False
    return operation != _blocked.DIVIDED or magnitude > 0


def _blocked_value_map(tensor: Any, number: Any, operation: int) -> Optional[STensor]:
    """``tensor * number``, ``tensor / number`` or ``-tensor`` (``operation``: one of
    blocked.SCALED, DIVIDED, NEGATED) by scorch_blocked, for an STensor in a blocked
    format whose values are float32 or float64, with no gradient or tangent to record,
    and a Python float or int (``number``; ignored for NEGATED): new values over the
    tensor's own index arrays (``STensor._over_structure``), each the value torch
    computes. ``None`` for every other call, which the general route answers; it is the
    one that masks padding where the number would leave it nonzero (0 * inf, 0 / 0)."""

    if type(tensor) is not STensor:
        return None
    metadata = tensor._metadata
    if (
        metadata.layout.format._level_map is None
        or metadata.dtype not in _BLOCK_KERNEL_DTYPES
    ):
        return None
    if operation != _blocked.NEGATED:
        kind = type(number)
        if not (
            kind is float
            or (kind is int and -_EXACT_INTEGER <= number <= _EXACT_INTEGER)
        ):
            return None
        if not _keeps_padding_zero(number, operation, metadata.dtype):
            layout = metadata.layout
            level_map = cast(LevelMap, layout.format._level_map)
            if level_map.has_padding(layout.logical_shape):
                return None
    if _gradient_wanted(tensor, number):
        return None
    values = _blocked.scaled_values(
        tensor._storage._value,
        0.0 if operation == _blocked.NEGATED else number,
        operation,
    )
    return tensor._over_structure(values)


def _blocked_kernel_mul(
    first: Any, second: Any, shape: Tuple[int, ...]
) -> Optional[STensor]:
    """``first * second`` by scorch_blocked, with no gradient or tangent to record: for
    two blocked STensors the kernels read (``ops._kernel_block_arrays``) of one shape,
    dtype, index dtype, block size and storage, the blocks both store
    (``blocked.block_elementwise_product``), in ``first``'s format; for one such STensor
    and a dense operand of its dtype (a strided torch tensor or an unblocked dense
    STensor) that broadcasts to its shape, in either order, the blocked operand's blocks
    times the dense operand at their entries (``blocked.block_sample``), in the blocked
    operand's format over its own index arrays. ``None`` for every other pair, which the
    route through the unblocked counterparts answers."""

    if _gradient_wanted(first, second):
        return None
    a = _ops._kernel_block_arrays(first)
    b = _ops._kernel_block_arrays(second)
    if a is not None and b is not None:
        compressed_a, indices_a, blocks_a, shape_a, by_columns_a = a
        compressed_b, indices_b, blocks_b, shape_b, by_columns_b = b
        if (
            shape_a != shape_b
            or by_columns_a != by_columns_b
            or blocks_a.shape[1:] != blocks_b.shape[1:]
            or blocks_a.dtype is not blocks_b.dtype
            or compressed_a.dtype is not compressed_b.dtype
        ):
            return None
        br, bc = blocks_a.shape[1], blocks_a.shape[2]
        product = _blocked.block_elementwise_product(
            (compressed_a, indices_a, blocks_a),
            (compressed_b, indices_b, blocks_b),
            shape_a[0] // br if by_columns_a else shape_a[1] // bc,
        )
        return None if product is None else _blocked_result(first, *product)
    if a is not None:
        blocked_operand, dense_operand = first, second
    elif b is not None:
        blocked_operand, dense_operand = second, first
    else:
        return None
    arrays = _blocked.kernel_arrays(blocked_operand._storage)
    dense = _ops._dense_operand(dense_operand)
    if (
        arrays is None
        or dense is None
        or dense.dtype is not arrays.blocks.dtype
        or dense.device.type != "cpu"
        or dense.dim() > 2
        or tuple(shape) != arrays.shape
    ):
        return None
    sampled = _blocked.block_sample(arrays, dense.broadcast_to(arrays.shape))
    return _blocked_result(blocked_operand, arrays.compressed, arrays.indices, sampled)


def _summed(
    entry: str,
    operands: Sequence[_Operand],
    coefficients: Sequence[Any],
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    kwargs: Dict[str, Any],
    layout: Optional[torch.layout],
) -> Union[torch.Tensor, STensor]:
    """The sum of ``coefficients[k] * operands[k]`` over a result of ``shape`` (rank one
    or more) and ``dtype``, by one generated kernel: an STensor stored as ``kwargs`` ask
    or by default when ``layout`` is None, else a torch tensor of ``layout``; recorded
    for autograd (``_SumValues``) when an operand's values have history or a tangent."""

    if layout is None:
        tensor_format, order = _requested_layout(kwargs, operands, shape, False, entry)
    else:
        tensor_format, order = _storage_for(layout, len(shape))
    recorded = _gradient_wanted(operands[0].given, operands[-1].given)
    terms = [
        _term(op, c, shape, dtype, recorded) for op, c in zip(operands, coefficients)
    ]
    result = _sum_kernel(terms, shape, tensor_format, order, dtype)
    if recorded:
        records = [
            _TermRecord(op, term, c)
            for op, term, c in zip(operands, terms, coefficients)
        ]
        inputs = [_recorded_input(op) for op in operands]
        if layout is torch.strided:
            program = _SumProgram(records, None, shape, tensor_format, order, dtype)
            dense = cast(torch.Tensor, result.to_torch(layout=torch.strided))
            return cast(
                torch.Tensor, _SumValues.apply(dense, program, operands, *inputs)
            )
        program = _SumProgram(records, result, shape, tensor_format, order, dtype)
        tracked = _SumValues.apply(result._storage._value, program, operands, *inputs)
        if layout is not None and _tangent_of(tracked):
            raise TorchSparseForwardTangentError(
                f"{entry}(): a result returned as a torch sparse tensor carries no "
                "forward-mode tangent: pass format= for an STensor result"
            )
        if tracked.requires_grad:
            attach(result, tracked)
        elif _tangent_of(tracked):
            raise STensorForwardTangentError(
                f"{entry}(): the result is an STensor, which carries a forward-mode "
                "tangent only with the history of its values: make an operand require "
                "grad as well, or compute with torch operands for a dense torch result"
            )
    if layout is None:
        return result
    return _as_torch_layout(result, layout, _index_dtype(operands))


def add(
    input: Any, other: Any, *, alpha: Any = 1, out: Any = None, **kwargs: Any
) -> Any:
    """``input + alpha * other`` with broadcasting, as ``torch.add``; see the module
    note for the result's type and storage, which ``format=`` and
    ``output_mode_order=`` set for an STensor result."""

    if _torch_serves(input, other):
        if out is None:
            return torch.add(input, other, alpha=alpha, **kwargs)
        return torch.add(input, other, alpha=alpha, out=out, **kwargs)
    return _sum("add", input, other, alpha, False, out, kwargs)


def sub(
    input: Any, other: Any, *, alpha: Any = 1, out: Any = None, **kwargs: Any
) -> Any:
    """``input - alpha * other`` with broadcasting, as ``torch.sub``."""

    if _torch_serves(input, other):
        if out is None:
            return torch.sub(input, other, alpha=alpha, **kwargs)
        return torch.sub(input, other, alpha=alpha, out=out, **kwargs)
    return _sum("sub", input, other, alpha, True, out, kwargs)


subtract = sub


def rsub(input: Any, other: Any, *, alpha: Any = 1, **kwargs: Any) -> Any:
    """``other - alpha * input``, as ``torch.rsub``."""

    if _torch_serves(input, other):
        return torch.rsub(input, other, alpha=alpha, **kwargs)
    return sub(other, input, alpha=alpha, **kwargs)


# --------------------------------------------------------------------------- #
# Maps of the stored values: a number factor or divisor, negation
# --------------------------------------------------------------------------- #


def _with_values(tensor: STensor, values: torch.Tensor) -> STensor:
    """An STensor of ``tensor``'s format and mode order over copies of its index arrays,
    whose stored values are ``values`` (one per stored entry, in storage order); values
    that carry history are attached as the result's, and a forward-mode tangent without
    history is refused (``STensorForwardTangentError``), as ``einsum`` refuses it."""

    values = values.contiguous()
    storage = tensor._storage
    layout = storage.layout
    if layout.format._level_map is not None:
        # Padding past the shape stays zero whatever the map gives it (0 * inf).
        padding = padding_mask(layout, storage._mode_indices, values.numel())
        if padding is not None:
            values = values.masked_fill(padding, 0)
        # A blocked tensor's map keeps its pattern: the result shares its arrays, as the
        # results of scorch_blocked's kernels share an operand's (_blocked_result).
        result = tensor._over_structure(values)
    else:
        arrays = tuple(
            tuple(array.clone() for array in level) for level in storage._mode_indices
        )
        built = SparseStorage(
            layout,
            values.detach(),
            _trusted_index=True,
            _audited_index=(
                layout.format,
                arrays,
                layout.permutation,
                layout.index_dtype,
            ),
        )
        metadata = TensorMetadata._from_owned_layout(
            tensor._metadata.name,
            built._value.dtype,
            built._value.device,
            layout,
            False,
        )
        result = object.__new__(STensor)
        result._set_state(metadata, built, fresh_storage=True)
        if values.requires_grad:
            attach(result, values)
    if not values.requires_grad and _tangent_of(values):
        raise STensorForwardTangentError(
            "the result is an STensor, which carries a forward-mode tangent only with "
            "the history of its values: make an operand require grad as well"
        )
    return cast(STensor, result)


def _mapped(operand: _Operand, function: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """``operand`` (an STensor or a torch sparse tensor) with ``function`` applied to its
    stored values, the structure kept; torch records ``function``."""

    if operand.kind == _STENSOR:
        given = cast(STensor, operand.given)
        values = _values_of(given)
        return _with_values(given, function(values))
    sparse, values = _values_of_torch_sparse(cast(torch.Tensor, operand.given))
    mapped = function(values)
    if sparse.layout is torch.sparse_coo:
        return torch.sparse_coo_tensor(
            sparse.indices().clone(), mapped, sparse.shape, is_coalesced=True
        )
    if sparse.layout is torch.sparse_csr:
        return torch.sparse_csr_tensor(
            sparse.crow_indices().clone(),
            sparse.col_indices().clone(),
            mapped,
            sparse.shape,
        )
    if mapped.requires_grad:
        return _CompressedColumnsFromValues.apply(
            mapped,
            sparse.ccol_indices(),
            sparse.row_indices(),
            tuple(sparse.shape),
            sparse.ccol_indices().dtype,
        )
    return torch.sparse_csc_tensor(
        sparse.ccol_indices().clone(),
        sparse.row_indices().clone(),
        mapped,
        sparse.shape,
    )


def _factor_value(operand: _Operand) -> Any:
    """A number, or a 0-d tensor (with its history) as a dense 0-d tensor."""

    if operand.kind == _NUMBER:
        return operand.given
    if operand.kind == _STENSOR:
        given = cast(STensor, operand.given)
        return _values_of(given).reshape(())
    given_tensor = cast(torch.Tensor, operand.given)
    if given_tensor.layout is not torch.strided:
        given_tensor = given_tensor.to_dense()
    return given_tensor.reshape(())


def _scalar_value(operand: _Operand, dtype: torch.dtype) -> torch.Tensor:
    """A scalar operand as a dense 0-d tensor of ``dtype``, with its history."""

    if operand.kind == _NUMBER:
        return torch.tensor(operand.given, dtype=dtype)
    return cast(torch.Tensor, _factor_value(operand)).to(dtype)


def _cast_operand(operand: Any, dtype: torch.dtype) -> Any:
    """An STensor or torch tensor with values of ``dtype``, its history carried."""

    if isinstance(operand, STensor):
        if operand.dtype == dtype:
            return operand
        values = _values_of(operand)
        return operand._over_structure(values.to(dtype))
    if isinstance(operand, torch.Tensor) and operand.dtype != dtype:
        return operand.to(dtype)
    return operand


def mul(input: Any, other: Any, *, out: Any = None, **kwargs: Any) -> Any:
    """``input * other`` with broadcasting, as ``torch.mul``; see the module note."""

    if _torch_serves(input, other):
        if out is None:
            return torch.mul(input, other, **kwargs)
        return torch.mul(input, other, out=out, **kwargs)
    if out is None and not kwargs:
        # A blocked STensor and a number, in either order (_blocked_value_map).
        if type(other) in _PLAIN_NUMBERS:
            mapped = _blocked_value_map(input, other, _blocked.SCALED)
            if mapped is not None:
                return mapped
        elif type(input) in _PLAIN_NUMBERS:
            mapped = _blocked_value_map(other, input, _blocked.SCALED)
            if mapped is not None:
                return mapped
    entry = "mul"
    if out is not None:
        raise ElementwiseOutError(
            f"{entry}(): out= is not taken when Scorch computes the call; use the "
            "returned tensor"
        )
    if kwargs:
        _ops._entry_keywords(kwargs, _KEYWORDS, entry)
    operands = (_Operand(input, entry), _Operand(other, entry))
    _on_cpu(operands, entry)
    shape = _broadcast_shape(operands, entry)
    dtype = _result_dtype(operands, entry)
    a, b = operands
    stensor_result = any(op.kind == _STENSOR for op in operands) or bool(kwargs)
    if not shape:
        product = _scalar_value(a, dtype) * _scalar_value(b, dtype)
        if stensor_result:
            return STensor.from_torch(product)
        return product
    if not kwargs:
        # A factor that is a number or a 0-d tensor scales the other's stored values.
        scaled = None
        if b.scalar and a.kind in (_STENSOR, _SPARSE):
            factor = _factor_value(b)
            scaled = _mapped(a, lambda values: values.to(dtype) * factor)
        elif a.scalar and b.kind in (_STENSOR, _SPARSE):
            factor = _factor_value(a)
            scaled = _mapped(b, lambda values: factor * values.to(dtype))
        if scaled is not None:
            if stensor_result and not isinstance(scaled, STensor):
                scaled = STensor.from_torch(scaled)
            return scaled
    if not kwargs:
        on_blocks = _blocked_kernel_mul(input, other, shape)
        if on_blocks is not None:
            return on_blocks
    # An STensor operand in a blocked format is computed through its unblocked
    # counterpart (ops._blocked_entry); the format's field, read in place. A value map
    # such as ``S * 2.5`` returned above, keeping the blocks.
    if (
        (a.kind == _STENSOR and input._metadata.layout.format._level_map is not None)
        or (b.kind == _STENSOR and other._metadata.layout.format._level_map is not None)
        or (kwargs and _ops._blocked_request(kwargs))
    ):
        # Through the operands' unblocked counterparts (ops._blocked_entry).
        return _ops._blocked_entry(
            mul,
            (input, other),
            kwargs,
            lambda result: _ops._aligned_sources((input, other), len(result.shape)),
            "product",
        )
    rank = len(shape)
    if rank > len(_LABELS):
        raise BroadcastShapeError(
            f"{entry}(): a result of rank {rank} has more modes than einsum's "
            f"{len(_LABELS)} labels"
        )
    labels = _LABELS[:rank]
    terms = [labels[rank - len(op.shape) :] for op in operands]
    if stensor_result:
        layout = None
        tensor_format, order = _requested_layout(kwargs, operands, shape, True, entry)
    else:
        layout = _torch_layout(operands, rank, True)
        tensor_format, order = _storage_for(layout, rank)
    factors = []
    for op in operands:
        if op.kind == _NUMBER:
            factors.append(torch.tensor(op.given, dtype=dtype))
        else:
            factors.append(_cast_operand(op.given, dtype))
    result = _ops.einsum(
        f"{terms[0]},{terms[1]}->{labels}",
        *factors,
        format=tensor_format,
        output_mode_order=list(order),
    )
    if isinstance(result, torch.Tensor):
        # An all-dense product is torch's, returned as a torch tensor.
        result = STensor.from_torch(result)
        if list(result.mode_order) != list(order):
            result.change_mode_order(list(order))
    if layout is None:
        return result
    return _as_torch_layout(cast(STensor, result), layout, _index_dtype(operands))


multiply = mul


def _divided(
    entry: str, input: Any, other: Any, rounding_mode: Optional[str], out: Any
) -> Any:
    if out is not None:
        raise ElementwiseOutError(
            f"{entry}(): out= is not taken when Scorch computes the call; use the "
            "returned tensor"
        )
    dividend, divisor = _Operand(input, entry), _Operand(other, entry)
    _on_cpu((dividend, divisor), entry)
    # torch.div's operands are promoted first; true division then makes an integral
    # quotient floating.
    dtype = _result_dtype((dividend, divisor), entry)
    if divisor.kind in (_STENSOR, _SPARSE) and not divisor.scalar:
        raise SparseDivisorError(
            f"{entry}(): the divisor is sparse, and each of its implicit zeros makes "
            "the quotient infinite or undefined"
        )
    if not divisor.scalar:
        raise DivisorNotScalarError(
            f"{entry}(): a sparse dividend is divided only by a number or a 0-d "
            "tensor: by a tensor of rank one or more the quotient is not zero where an "
            "implicit zero meets a zero divisor"
        )
    if dividend.scalar:
        # Two scalars, one of them a rank-0 STensor or a torch sparse tensor: a dense
        # scalar, an STensor when one operand is.
        quotient = torch.div(
            _scalar_value(dividend, dtype),
            _scalar_value(divisor, dtype),
            rounding_mode=rounding_mode,
        )
        if dividend.kind == _STENSOR or divisor.kind == _STENSOR:
            return STensor.from_torch(quotient)
        return quotient
    factor = _factor_value(divisor)
    if dividend.kind in (_DENSE, _NUMBER):
        # A dense dividend and a rank-0 STensor divisor: a dense quotient, an STensor.
        return STensor.from_torch(
            torch.div(dividend.given, factor, rounding_mode=rounding_mode)
        )
    mapped = _mapped(
        dividend, lambda values: torch.div(values, factor, rounding_mode=rounding_mode)
    )
    if divisor.kind == _STENSOR and not isinstance(mapped, STensor):
        return STensor.from_torch(mapped)
    return mapped


def div(
    input: Any, other: Any, *, rounding_mode: Optional[str] = None, out: Any = None
) -> Any:
    """``input / other``, as ``torch.div``: a sparse dividend divided by a number or a
    0-d tensor maps its stored values (module note); a dense call is torch's."""

    if _torch_serves(input, other):
        if out is None:
            return torch.div(input, other, rounding_mode=rounding_mode)
        return torch.div(input, other, rounding_mode=rounding_mode, out=out)
    if out is None and rounding_mode is None and type(other) in _PLAIN_NUMBERS:
        mapped = _blocked_value_map(input, other, _blocked.DIVIDED)
        if mapped is not None:
            return mapped
    return _divided("div", input, other, rounding_mode, out)


divide = div


def true_divide(input: Any, other: Any, *, out: Any = None) -> Any:
    """``input / other``, as ``torch.true_divide``."""

    if _torch_serves(input, other):
        if out is None:
            return torch.true_divide(input, other)
        return torch.true_divide(input, other, out=out)
    if out is None and type(other) in _PLAIN_NUMBERS:
        mapped = _blocked_value_map(input, other, _blocked.DIVIDED)
        if mapped is not None:
            return mapped
    return _divided("true_divide", input, other, None, out)


def floor_divide(input: Any, other: Any, *, out: Any = None) -> Any:
    """``input // other``, as ``torch.floor_divide``."""

    if _torch_serves(input, other):
        if out is None:
            return torch.floor_divide(input, other)
        return torch.floor_divide(input, other, out=out)
    return _divided("floor_divide", input, other, "floor", out)


def neg(input: Any, *, out: Any = None) -> Any:
    """``-input``, as ``torch.neg``: a sparse tensor's stored values negated."""

    if not isinstance(input, STensor) and (
        not _is_sparse(input)
        or input.device.type != "cpu"
        or torch.overrides.has_torch_function((input,))
    ):
        if out is None:
            return torch.neg(input)
        return torch.neg(input, out=out)
    if out is not None:
        raise ElementwiseOutError(
            "neg(): out= is not taken when Scorch computes the call; use the returned "
            "tensor"
        )
    mapped = _blocked_value_map(input, None, _blocked.NEGATED)
    if mapped is not None:
        return mapped
    return _mapped(_Operand(input, "neg"), torch.neg)


negative = neg


def _value_map_operand(input: Any, entry: str) -> _Operand:
    if not isinstance(input, STensor):
        raise ElementwiseOperandTypeError(
            f"{entry}() takes an STensor, got {type(input).__name__}"
        )
    return _Operand(input, entry)


def conj_physical(input: STensor) -> STensor:
    """``input`` with its stored values conjugated, as ``torch.conj_physical``: a new
    tensor of the same values for a real dtype."""

    return _mapped(_value_map_operand(input, "conj_physical"), torch.conj_physical)


def conj(input: STensor) -> STensor:
    """``input`` with its stored values conjugated, as ``torch.conj``: ``input`` itself
    for a real dtype, as torch returns a real tensor itself. An STensor's values are
    stored as they are read, so a complex one's conjugate is computed rather than kept as
    torch's lazy conjugate bit."""

    if not input.dtype.is_complex:
        return input
    return conj_physical(input)


def absolute(input: STensor) -> STensor:
    """``input`` with the magnitude of each stored value, as ``torch.abs``: of the
    component dtype for a complex ``input`` (float32 for complex64)."""

    return _mapped(_value_map_operand(input, "abs"), torch.abs)


def real(input: STensor) -> STensor:
    """The real part of each stored value, as ``Tensor.real``: ``input`` itself for a
    real dtype."""

    if not input.dtype.is_complex:
        return input
    return _mapped(_value_map_operand(input, "real"), torch.real)


def imag(input: STensor) -> STensor:
    """The imaginary part of each stored value, as ``Tensor.imag``, which torch refuses
    for a real dtype."""

    if not input.dtype.is_complex:
        raise ImaginaryPartOfRealError(
            f"imag is not defined for an STensor of real dtype {input.dtype}"
        )
    return _mapped(_value_map_operand(input, "imag"), torch.imag)


def to_dtype(input: STensor, dtype: torch.dtype, copy: bool = False) -> STensor:
    """``input`` with its stored values converted to ``dtype``, as ``Tensor.to(dtype)``
    converts them (a complex value to a real dtype keeps its real part, as torch does):
    ``input`` itself when it has that dtype already and ``copy`` is false. A dtype Scorch
    does not store is refused (``dtype_unsupported``)."""

    if input.dtype == dtype and not copy:
        return input
    return _mapped(_value_map_operand(input, "to"), lambda values: values.to(dtype))


# --------------------------------------------------------------------------- #
# Shapes: squeeze, unsqueeze, broadcast_to, broadcast_tensors
# --------------------------------------------------------------------------- #


def _ours(input: Any) -> bool:
    """Whether a shape function computes ``input`` here: an STensor, or a torch sparse
    tensor on the CPU that the override protocol does not hold."""

    if isinstance(input, STensor):
        return True
    return (
        _is_sparse(input)
        and input.device.type == "cpu"
        and not torch.overrides.has_torch_function((input,))
    )


def _dim(dim: Any, span: int, entry: str) -> int:
    """``dim`` as an index into ``span`` positions, a negative one counted from the end;
    refused as torch refuses it outside ``[-span, span - 1]``."""

    if isinstance(dim, bool) or not isinstance(dim, int):
        raise DimensionTypeError(
            f"{entry}(): a dimension must be an integer, not {type(dim).__name__}"
        )
    if not -span <= dim < span:
        raise DimensionOutOfRangeError(
            f"{entry}(): Dimension out of range (expected to be in range of "
            f"[{-span}, {span - 1}], but got {dim})"
        )
    return dim % span


def _logical_shape_of(input: Any) -> Tuple[int, ...]:
    if isinstance(input, STensor):
        return tuple(int(n) for n in input.logical_shape)
    return tuple(int(n) for n in input.shape)


def squeeze(input: Any, dim: Any = None) -> Any:
    """``input`` without its modes of extent 1, as ``torch.squeeze``: every such mode, or
    those ``dim`` names (an integer or a sequence of them), a named mode of another extent
    being kept.  An STensor, and a torch COO tensor or CSR or CSC matrix, lose them by
    ``broadcasting.squeeze``, which moves no value and keeps the values' history; with no
    mode to remove, ``input`` itself is returned (torch returns a view of it).  Any
    other tensor is torch's own call."""

    entry = "squeeze"
    if not _ours(input) or (
        isinstance(input, torch.Tensor)
        and input.layout in _COMPRESSED_LAYOUTS
        and input.dim() != 2
    ):
        return torch.squeeze(input) if dim is None else torch.squeeze(input, dim)
    shape = _logical_shape_of(input)
    if dim is None:
        modes = [mode for mode, extent in enumerate(shape) if extent == 1]
    else:
        named = list(dim) if isinstance(dim, (tuple, list)) else [dim]
        span = max(len(shape), 1)
        indices = [_dim(d, span, entry) for d in named]
        if len(set(indices)) != len(indices):
            raise DimensionRepeatedError(
                f"{entry}(): a dimension appears more than once in {tuple(named)}"
            )
        modes = sorted(mode for mode in indices if shape and shape[mode] == 1)
    if not modes:
        return input
    return _broadcasting.squeeze(input, modes)


def unsqueeze(input: Any, dim: int) -> Any:
    """``input`` with a mode of extent 1 at ``dim`` (``-rank - 1`` to ``rank``), as
    ``torch.unsqueeze``.  An STensor gains a level that moves no value
    (``broadcasting.unsqueeze``) and keeps its values' history.  A torch CSR or CSC matrix
    becomes a COO tensor of rank 3 (the layout torch keeps for a rank-3 sparse tensor
    that is not batched); any other tensor is torch's own call."""

    entry = "unsqueeze"
    if isinstance(input, STensor):
        mode = _dim(dim, input.dim() + 1, entry)
        return _broadcasting.unsqueeze(input, mode)
    if _ours(input) and input.layout in _COMPRESSED_LAYOUTS and input.dim() == 2:
        return torch.unsqueeze(input.to_sparse_coo(), dim)
    return torch.unsqueeze(input, dim)


def _expanded_shape(
    shape: Tuple[int, ...], sizes: Sequence[Any], entry: str
) -> Tuple[int, ...]:
    """The shape a tensor of ``shape`` is expanded to by ``sizes``, by torch's rule for
    ``expand``: aligned at the right, each size equal to the extent, or ``-1`` for it, or
    any size where the extent is 1; leading sizes add modes."""

    for size in sizes:
        if isinstance(size, bool) or not isinstance(size, int):
            raise DimensionTypeError(
                f"{entry}(): a size must be an integer, not {type(size).__name__}"
            )
    if len(sizes) < len(shape):
        raise ExpandSizeError(
            f"{entry}(): the number of sizes provided ({len(sizes)}) must be greater or "
            f"equal to the number of dimensions in the tensor ({len(shape)})"
        )
    lead = len(sizes) - len(shape)
    expanded: List[int] = []
    for at, size in enumerate(sizes):
        if at < lead:
            if size < 0:
                raise ExpandSizeError(
                    f"{entry}(): the expanded size of the tensor ({size}) isn't allowed "
                    f"in a leading, non-existing dimension {at}"
                )
            expanded.append(size)
            continue
        extent = shape[at - lead]
        if size == -1 or size == extent:
            expanded.append(extent)
        elif size < 0:
            raise ExpandSizeError(f"{entry}(): a size of {size} is negative")
        elif extent == 1:
            expanded.append(size)
        else:
            raise BroadcastShapeError(
                f"{entry}(): the expanded size of the tensor ({size}) must match the "
                f"existing size ({extent}) at non-singleton dimension {at}.  Target "
                f"sizes: {list(sizes)}.  Tensor sizes: {list(shape)}"
            )
    return tuple(expanded)


def broadcast_to(input: Any, size: Any, **kwargs: Any) -> Any:
    """``input`` broadcast to ``size``, as ``torch.broadcast_to`` (and ``expand``):
    aligned at the right, each mode of extent 1 repeated to the size asked, leading sizes
    adding modes, ``-1`` keeping an extent.

    A torch strided tensor is torch's view.  An STensor or a torch sparse tensor is a new
    tensor that stores each of its entries once per coordinate it is broadcast along,
    since no sparse format repeats an entry without storing it: the sum kernel with one
    addend (module note), whose derivative sums the gradient over the broadcast modes.  The
    result is an STensor for an STensor, or when ``format=`` or ``output_mode_order=`` is
    given, stored as the module note says (the operand's format, with leading levels for
    new modes); for a torch sparse tensor it is a torch tensor of its layout when that can
    hold the result, else COO.  With the shape unchanged and no keyword, ``input`` itself
    is returned."""

    entry = "broadcast_to"
    if not kwargs and not _ours(input):
        return torch.broadcast_to(input, size)
    if kwargs:
        _ops._entry_keywords(kwargs, _KEYWORDS, entry)
    if _ops._blocked_stensor(input) or (kwargs and _ops._blocked_request(kwargs)):
        # Through the operand's unblocked counterpart (ops._blocked_entry).
        return _ops._blocked_entry(
            lambda x, **keywords: broadcast_to(x, size, **keywords),
            (input,),
            kwargs,
            lambda result: _ops._aligned_sources((input,), len(result.shape)),
            "sum",
        )
    operand = _Operand(input, entry)
    if operand.kind == _NUMBER:
        raise ElementwiseOperandTypeError(
            f"{entry}(): the input must be a tensor, not {type(input).__name__}"
        )
    _on_cpu([operand], entry)
    sizes = list(size) if isinstance(size, (tuple, list, torch.Size)) else [size]
    shape = _expanded_shape(operand.shape, sizes, entry)
    if shape == operand.shape and not kwargs:
        return input
    dtype = cast(torch.dtype, operand.dtype)
    if not shape:
        return _scalar_sum([operand], [1], dtype, True)
    stensor_result = operand.kind == _STENSOR or bool(kwargs)
    layout = None if stensor_result else _torch_layout([operand], len(shape), True)
    return _summed(entry, [operand], [1], shape, dtype, kwargs, layout)


def broadcast_tensors(*tensors: Any) -> Tuple[Any, ...]:
    """The tensors broadcast to their common shape, as ``torch.broadcast_tensors``:
    torch's own call when no tensor is an STensor or a torch sparse tensor; otherwise
    each by :func:`broadcast_to` -- a torch strided tensor a view, any other a new
    tensor."""

    if not any(_ours(tensor) for tensor in tensors):
        return tuple(torch.broadcast_tensors(*tensors))
    entry = "broadcast_tensors"
    operands = [_Operand(tensor, entry) for tensor in tensors]
    for operand in operands:
        if operand.kind == _NUMBER:
            raise ElementwiseOperandTypeError(
                f"{entry}(): every input must be a tensor, not "
                f"{type(operand.given).__name__}"
            )
    _on_cpu(operands, entry)
    shape = _broadcast_shape(operands, entry)
    return tuple(broadcast_to(tensor, shape) for tensor in tensors)


# --------------------------------------------------------------------------- #
# In place
# --------------------------------------------------------------------------- #


def in_place(
    tensor: STensor,
    compute: Callable[..., Any],
    other: Any,
    kwargs: Dict[str, Any],
    maps_values: bool,
) -> STensor:
    """``tensor`` with its storage and values replaced by ``compute(tensor, other,
    **kwargs)``: what ``add_``, ``sub_``, ``mul_`` and ``div_`` do.  ``maps_values``
    says the call maps ``tensor``'s stored values (a number or 0-d factor or divisor),
    so the result has its structure; any other result is computed in ``tensor``'s format
    and mode order.

    As torch: refused for values that are a leaf requiring grad in grad mode
    (``InplaceLeafError``), for an ``other`` whose shape would broadcast ``tensor`` to a
    larger one (``BroadcastShapeError``), and for a result dtype that cannot be cast to
    ``tensor``'s (``InplaceDtypeError``).  A result that stores ``tensor``'s coordinates in its order,
    outside grad mode, is written into ``tensor``'s own values, so a leaf stays the leaf
    it was (an optimizer step under ``no_grad``), and values with history keep it, as a
    torch tensor written under ``no_grad`` does.  Any other result replaces the storage,
    and its history becomes the tensor's.  Outside grad mode the result has none: a leaf
    that requires grad then becomes a new leaf over the new values, without a gradient,
    since its gradient was laid out over the old structure, and values that had a
    history and are not a leaf keep none, since it computed the old structure's values.
    """

    history = _history(tensor)
    leaf = history is not None and _is_leaf(tensor)
    if leaf and torch.is_grad_enabled():
        raise InplaceLeafError(
            "a leaf STensor whose values require grad is used in an in-place "
            "operation; run it under torch.no_grad(), or on a copy"
        )
    # As torch: ``other`` broadcasts to ``tensor``'s shape, which an in-place result
    # cannot change.
    entry = f"{getattr(compute, '__name__', 'in_place')}_"
    shape = tuple(int(n) for n in tensor.logical_shape)
    target = _broadcast_shape([_Operand(tensor, entry), _Operand(other, entry)], entry)
    if target != shape:
        raise BroadcastShapeError(
            f"{entry}(): output with shape {list(shape)} doesn't match the broadcast "
            f"shape {list(target)}"
        )
    keywords = dict(kwargs)
    if not maps_values:
        keywords.setdefault("format", tensor.format)
        keywords.setdefault("output_mode_order", list(tensor.mode_order))
    result = compute(tensor, other, **keywords)
    if not isinstance(result, STensor):
        result = STensor.from_torch(result)
    if result.dtype != tensor.dtype:
        if not torch.can_cast(result.dtype, tensor.dtype):
            raise InplaceDtypeError(
                f"the result type {result.dtype} cannot be cast to the desired output "
                f"type {tensor.dtype}"
            )
        values = _values_of(result)
        result = result._over_structure(values.to(tensor.dtype))
    tracked = _history(result)
    if tracked is None:
        found, at = _positions(_Structure.of(result), _Structure.of(tensor))
        if found is None and at is None:
            with torch.no_grad():
                tensor._storage._value.copy_(result._storage._value)
            return tensor
    storage = result._storage
    # The tensor keeps its own name; the flag is written below, with the history.
    metadata = TensorMetadata._from_owned_layout(
        tensor._metadata.name,
        storage._value.dtype,
        storage._value.device,
        storage.layout,
        False,
    )
    tensor._set_state(metadata, storage, fresh_storage=True)
    _drop(tensor)
    if tracked is not None:
        attach(tensor, tracked)
    elif leaf:
        make_leaf(tensor)
    return tensor
