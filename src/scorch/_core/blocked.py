"""Blocked tensors: their stored entries, conversions between formats, and PyTorch's
block layouts.

A blocked format's levels store digits of the dimensions (``level_map.LevelMap``), so
its storage is the storage of a tensor with one mode per level: the level-space tensor.
Everything here reads a blocked storage through that view: the level coordinates of
every stored position come from the ordinary level walk (``storage.stored_coordinates``),
the map turns them into coordinates of the tensor, and the positions of the last blocks
that lie past the shape (padding) are set apart. A conversion then assembles the entries
in the target's levels (``storage.assemble_levels``).

These conversions run in PyTorch, one vectorized pass over the stored positions. They
are the reference against which generated conversion kernels are checked.
"""

from __future__ import annotations

import functools
import math
from types import ModuleType
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    cast,
)

import scorch_ops as _scorch_ops_import  # type: ignore[import-not-found,import-untyped]
import torch
from torch.utils.weak import WeakIdKeyDictionary

from ..exceptions import TensorLayoutError
from .format import LevelFormat, LevelType, TensorFormat
from .layout import TensorLayout
from .level_map import LevelMap
from .storage import IndexModes, assemble_levels, stored_coordinates

_BLOCK_LAYOUTS = (torch.sparse_bsr, torch.sparse_bsc)


# ------------------------------------------------------------------ stored entries
def stored_entries(
    layout: TensorLayout, mode_indices: IndexModes, count: int
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The coordinates (``count x rank``, int64, in the tensor's own dimension order) of
    every stored position, in storage order, and which of them lie inside the shape.

    The second result is ``None`` when every stored position does: always for an
    unblocked layout, and for a blocked one whose blocks fit the shape exactly.
    """
    rank = len(layout.logical_shape)
    per_level = stored_coordinates(layout, mode_indices, count)
    level_map = layout.format.level_map
    if level_map is None:
        coordinates = torch.zeros((count, rank), dtype=torch.int64)
        for level, coordinate in enumerate(per_level):
            coordinates[:, layout.permutation[level]] = coordinate
        return coordinates, None
    if per_level:
        stacked = torch.stack(per_level, dim=1)
    else:
        stacked = torch.zeros((count, 0), dtype=torch.int64)
    coordinates = level_map.dimension_coordinates(stacked)
    if not level_map.has_padding(layout.logical_shape):
        return coordinates, None
    shape = torch.tensor(layout.logical_shape, dtype=torch.int64)
    return coordinates, (coordinates < shape).all(dim=1)


def padding_mask(
    layout: TensorLayout, mode_indices: IndexModes, count: int
) -> Optional[torch.Tensor]:
    """Which stored positions are padding (past the shape), or ``None`` when none is."""
    level_map = layout.format.level_map
    if level_map is None or not level_map.has_padding(layout.logical_shape):
        return None
    _, inside = stored_entries(layout, mode_indices, count)
    return None if inside is None else ~inside


def linear_keys(
    layout: TensorLayout, mode_indices: IndexModes, count: int
) -> torch.Tensor:
    """Each stored position's row-major linear index in the logical shape.

    A padding position has no index in the shape: it gets ``-1 - p`` for its storage
    position ``p``, so keys stay distinct and match no position of the shape.
    """
    coordinates, inside = stored_entries(layout, mode_indices, count)
    key = torch.zeros(count, dtype=torch.int64)
    for mode, extent in enumerate(layout.logical_shape):
        key = key * extent + coordinates[:, mode]
    if inside is not None:
        key = torch.where(inside, key, -1 - torch.arange(count, dtype=torch.int64))
    return key


# --------------------------------------------------------------------- conversion
def level_coordinates(
    layout: TensorLayout, coordinates: torch.Tensor
) -> List[torch.Tensor]:
    """The coordinate at every level of ``layout`` of entries given as ``n x rank``."""
    level_map = layout.format.level_map
    if level_map is None:
        return [coordinates[:, mode].contiguous() for mode in layout.permutation]
    stacked = level_map.level_coordinates(coordinates)
    return [stacked[:, level].contiguous() for level in range(stacked.shape[1])]


def assemble(
    layout: TensorLayout, coordinates: torch.Tensor, values: torch.Tensor
) -> Tuple[IndexModes, torch.Tensor]:
    """Index arrays and values in ``layout`` for distinct entries given by their
    coordinates (``n x rank``) and values. Positions of the target that no entry
    reaches (the rest of a block, a dense level) hold zero."""
    count = int(coordinates.shape[0])
    per_level = level_coordinates(layout, coordinates)
    arrays, stored, destination = assemble_levels(
        layout.format.level_types,
        layout.level_extents,
        per_level,
        count,
        layout.index_dtype,
    )
    assembled = torch.zeros(stored, dtype=values.dtype)
    if destination is not None:
        assembled[destination] = values
    return arrays, assembled


def converted_storage(
    layout: TensorLayout,
    mode_indices: IndexModes,
    values: torch.Tensor,
    target: TensorLayout,
    *,
    keep_zeros: bool,
) -> Tuple[IndexModes, torch.Tensor]:
    """The arrays and values of a storage, converted to the layout ``target`` of the same
    shape. Padding is never an entry. ``keep_zeros`` keeps the explicitly stored zeros
    as entries (as PyTorch's BSR to COO conversion does); otherwise only nonzeros are
    entries, as ``STensor.to_sparse`` stores them."""
    if tuple(target.logical_shape) != tuple(layout.logical_shape):
        raise TensorLayoutError(
            f"cannot convert shape {tuple(layout.logical_shape)} to "
            f"{tuple(target.logical_shape)}",
            code="conversion_shape_mismatch",
        )
    coordinates, inside = stored_entries(layout, mode_indices, values.numel())
    kept = inside
    if not keep_zeros:
        nonzero = values != 0
        kept = nonzero if kept is None else kept & nonzero
    if kept is not None:
        coordinates = coordinates[kept]
        values = values[kept]
    return assemble(target, coordinates, values)


def unblocked_format(
    tensor_format: TensorFormat,
) -> Tuple[TensorFormat, Tuple[int, ...]]:
    """The unblocked format, and mode order, closest to a blocked format.

    The dimensions keep the order of their outermost digits. A dimension is dense when
    every level that stores one of its digits is dense, and compressed otherwise; a
    format whose first level is a coordinate level becomes COO. BSR becomes CSR, BSC
    becomes CSC, doubly compressed blocks DCSR, and a COO list of blocks COO.
    """
    level_map = tensor_format.level_map
    if level_map is None or not level_map.is_blocked:
        raise TensorLayoutError(
            "only a blocked format has an unblocked counterpart",
            code="format_not_blocked",
        )
    types = tensor_format.level_types
    order: List[int] = []
    for dimension, divisor, modulus in level_map.digits:
        if modulus == 0:
            order.append(dimension)
    if types and types[0] == LevelType.COORDINATE:
        letters = [LevelType.COORDINATE] * len(order)
    else:
        letters = []
        for dimension in order:
            dense = all(
                kind == LevelType.DENSE
                for kind, digit in zip(types, level_map.digits)
                if digit[0] == dimension
            )
            letters.append(LevelType.DENSE if dense else LevelType.COMPRESSED)
    return TensorFormat([LevelFormat(kind) for kind in letters]), tuple(order)


def with_block_order(
    tensor_format: TensorFormat, mode_order: Sequence[int]
) -> TensorFormat:
    """A blocked format whose outermost digits, at the levels that hold them, belong to
    the dimensions in ``mode_order``; every other level is kept."""
    level_map = tensor_format.level_map
    if level_map is None:
        raise TensorLayoutError(
            "only a format with a level map has a block order",
            code="format_not_blocked",
        )
    digits = list(level_map.digits)
    outer = [level for level, digit in enumerate(digits) if digit[2] == 0]
    for level, dimension in zip(outer, mode_order):
        digits[level] = (dimension, level_map.outer_stride(dimension), 0)
    return TensorFormat(
        tensor_format.get_level_formats(), LevelMap(level_map.dimension_count, digits)
    )


def with_leading_dimension(
    tensor_format: TensorFormat, mode: int
) -> Tuple[TensorFormat, bool]:
    """A blocked format with a new dimension of extent 1 at ``mode``, stored whole by a
    new first level, and whether that level is a coordinate level (it joins a leading
    coordinate run, whose arrays then need one more) rather than a dense one (which
    changes no array)."""
    level_map = tensor_format.level_map
    if level_map is None:
        raise TensorLayoutError(
            "only a format with a level map is renumbered here",
            code="format_not_blocked",
        )
    digits = [(mode, 1, 0)] + [
        (d + 1 if d >= mode else d, divisor, modulus)
        for d, divisor, modulus in level_map.digits
    ]
    coordinate = tensor_format.level_types[0] == LevelType.COORDINATE
    first = LevelFormat(LevelType.COORDINATE if coordinate else LevelType.DENSE)
    return (
        TensorFormat(
            [first] + list(tensor_format.get_level_formats()),
            LevelMap(level_map.dimension_count + 1, digits),
        ),
        coordinate,
    )


def without_whole_levels(
    tensor_format: TensorFormat, modes: Sequence[int]
) -> Optional[Tuple[TensorFormat, List[int]]]:
    """A blocked format without the dimensions ``modes`` (each of extent 1), and the
    levels removed, when each of them is stored whole by one dense level: those levels
    hold one position each, so removing them changes no array. ``None`` otherwise."""
    level_map = tensor_format.level_map
    if level_map is None:
        return None
    removed = set(modes)
    levels: List[int] = []
    for level, (dimension, divisor, modulus) in enumerate(level_map.digits):
        if dimension in removed:
            if (
                divisor != 1
                or modulus
                or tensor_format.level_types[level] != LevelType.DENSE
            ):
                return None
            levels.append(level)
    kept = [
        (d - sum(1 for gone in removed if gone < d), divisor, modulus)
        for d, divisor, modulus in level_map.digits
        if d not in removed
    ]
    level_formats = [
        level_format
        for level, level_format in enumerate(tensor_format.get_level_formats())
        if level not in levels
    ]
    remaining = level_map.dimension_count - len(removed)
    if not kept:
        return None
    return TensorFormat(level_formats, LevelMap(remaining, kept)), levels


# ------------------------------------------------------------------ PyTorch layouts
def torch_block_format(
    layout: torch.layout,
    blocksize: Sequence[int],
    *,
    batch_dim: int = 0,
    dense_dim: int = 0,
    inner: str = "row",
) -> TensorFormat:
    """The format of a PyTorch BSR or BSC tensor: ``batch_dim`` dense levels, the block
    coordinates (dense then compressed, over block rows for BSR and block columns for
    BSC), the positions inside a block (row-major, or ``inner="column"``), and
    ``dense_dim`` dense levels."""
    if layout not in _BLOCK_LAYOUTS:
        raise TensorLayoutError(
            f"{layout} is not a block layout", code="torch_layout_unsupported"
        )
    sizes = [int(size) for size in blocksize]
    if len(sizes) != 2 or any(size < 1 for size in sizes):
        raise TensorLayoutError(
            f"blocksize must be two positive integers, got {tuple(blocksize)}",
            code="block_size_invalid",
        )
    if inner not in ("row", "column"):
        raise TensorLayoutError(
            f"inner must be 'row' or 'column', got {inner!r}",
            code="level_map_order_invalid",
        )
    rows, cols = sizes
    i, j = batch_dim, batch_dim + 1
    digits: List[Tuple[int, int, int]] = [(b, 1, 0) for b in range(batch_dim)]
    if layout == torch.sparse_bsr:
        digits += [(i, rows, 0), (j, cols, 0)]
    else:
        digits += [(j, cols, 0), (i, rows, 0)]
    inside = [(i, 1, rows), (j, 1, cols)]
    if inner == "column":
        inside.reverse()
    digits += [digit for digit in inside if digit[2] > 1]
    digits += [(e, 1, 0) for e in range(j + 1, j + 1 + dense_dim)]
    kinds = [LevelType.DENSE] * len(digits)
    kinds[batch_dim + 1] = LevelType.COMPRESSED
    return TensorFormat(
        [LevelFormat(kind) for kind in kinds],
        LevelMap(batch_dim + 2 + dense_dim, digits),
    )


def bsr(
    blocksize: Sequence[int],
    *,
    batch_dim: int = 0,
    dense_dim: int = 0,
    inner: str = "row",
) -> TensorFormat:
    """PyTorch's BSR layout as a Scorch format: blocks of ``blocksize``, block rows
    dense, the blocks of each block row compressed, each block dense in row-major order
    (``inner="column"`` for column-major), with ``batch_dim`` leading dense dimensions
    and ``dense_dim`` trailing ones.

    Examples
    --------
    >>> import scorch
    >>> print(scorch.bsr((2, 2)))
    (d0, d1) -> (d0 // 2 : d, d1 // 2 : s, d0 % 2 : d, d1 % 2 : d)
    """
    return torch_block_format(
        torch.sparse_bsr,
        blocksize,
        batch_dim=batch_dim,
        dense_dim=dense_dim,
        inner=inner,
    )


def bsc(
    blocksize: Sequence[int],
    *,
    batch_dim: int = 0,
    dense_dim: int = 0,
    inner: str = "row",
) -> TensorFormat:
    """PyTorch's BSC layout as a Scorch format: block columns dense, the blocks of each
    block column compressed, each block dense (see :func:`bsr`).

    Examples
    --------
    >>> import scorch
    >>> print(scorch.bsc((2, 3)))
    (d0, d1) -> (d1 // 3 : d, d0 // 2 : s, d0 % 2 : d, d1 % 3 : d)
    """
    return torch_block_format(
        torch.sparse_bsc,
        blocksize,
        batch_dim=batch_dim,
        dense_dim=dense_dim,
        inner=inner,
    )


def torch_block_parts(
    tensor: torch.Tensor,
    index_members: Callable[[torch.Tensor], Tuple[torch.Tensor, ...]],
) -> Tuple[TensorFormat, List[List[torch.Tensor]], torch.Tensor]:
    """A PyTorch BSR or BSC tensor's format, level arrays and flat values.

    The arrays are the tensor's own: ``crow_indices`` and ``col_indices`` (BSR) or
    ``ccol_indices`` and ``row_indices`` (BSC) are the compressed level's, and the
    values are read in their memory order, which fixes the order of the positions
    inside a block: row-major for contiguous values, column-major for the values of
    ``S.t()``. Values in any other order are copied, row-major. A tensor with batch
    dimensions stores one ``crow_indices`` per batch, each starting at 0; the
    compressed level's ``pos`` runs over every batch, so it is rebuilt (one integer per
    block row), and the other arrays are shared.
    """
    batch_dim = tensor.dim() - tensor.sparse_dim() - tensor.dense_dim()
    dense_dim = tensor.dense_dim()
    # The caller's own arrays, as for CSR (``stensor._torch_index_members``).
    positions, coordinates = index_members(tensor)
    values = tensor.values().resolve_conj().resolve_neg()
    rows, cols = (int(extent) for extent in values.shape[batch_dim + 1 : batch_dim + 3])
    inner = "row"
    if not values.is_contiguous():
        swapped = values.transpose(batch_dim + 1, batch_dim + 2)
        if (rows > 1 and cols > 1) and swapped.is_contiguous():
            inner = "column"
            values = swapped
        else:
            values = values.contiguous()
    flat = values.reshape(-1)
    if batch_dim:
        batches = math.prod(int(extent) for extent in positions.shape[:batch_dim])
        per_batch = int(coordinates.shape[-1])
        local = positions.reshape(batches, -1)
        offsets = torch.arange(batches, dtype=local.dtype).unsqueeze(1) * per_batch
        positions = torch.cat(
            [
                (local[:, :-1] + offsets).reshape(-1),
                torch.tensor([batches * per_batch], dtype=local.dtype),
            ]
        )
        coordinates = coordinates.reshape(-1)
    tensor_format = torch_block_format(
        tensor.layout,
        (rows, cols),
        batch_dim=batch_dim,
        dense_dim=dense_dim,
        inner=inner,
    )
    mode_indices: List[List[torch.Tensor]] = [
        [] for _ in range(tensor_format.get_order())
    ]
    mode_indices[batch_dim + 1] = [positions, coordinates]
    return tensor_format, mode_indices, flat


def torch_block_form(
    tensor_format: TensorFormat, shape: Sequence[int]
) -> Optional[Tuple[torch.layout, Tuple[int, int], int, int, str]]:
    """The PyTorch layout, block size, batch and dense dimension counts, and order inside
    a block, of a format that is one of PyTorch's block layouts for ``shape``; ``None``
    when it is not one of them. Formats are immutable, so the answer is kept per
    (format, shape): it costs a dictionary lookup, against about 7 us for the
    comparison with the four candidate formats."""
    return _torch_block_form(tensor_format, tuple(int(size) for size in shape))


@functools.lru_cache(maxsize=256)
def _torch_block_form(
    tensor_format: TensorFormat, shape: Tuple[int, ...]
) -> Optional[Tuple[torch.layout, Tuple[int, int], int, int, str]]:
    level_map = tensor_format.level_map
    if level_map is None or not level_map.is_blocked:
        return None
    rank = level_map.dimension_count
    kinds = tensor_format.level_types
    compressed = [k for k, kind in enumerate(kinds) if kind == LevelType.COMPRESSED]
    if len(compressed) != 1 or any(
        kind not in (LevelType.DENSE, LevelType.COMPRESSED) for kind in kinds
    ):
        return None
    batch_dim = compressed[0] - 1
    if batch_dim < 0 or rank - batch_dim - 2 < 0:
        return None
    dense_dim = rank - batch_dim - 2
    i, j = batch_dim, batch_dim + 1
    rows, cols = level_map.outer_stride(i), level_map.outer_stride(j)
    for layout in _BLOCK_LAYOUTS:
        for inner in ("row", "column"):
            candidate = torch_block_format(
                layout,
                (rows, cols),
                batch_dim=batch_dim,
                dense_dim=dense_dim,
                inner=inner,
            )
            if candidate == tensor_format:
                if shape[i] % rows or shape[j] % cols:
                    return None
                return layout, (rows, cols), batch_dim, dense_dim, inner
    return None


def torch_block_arrays(layout: TensorLayout, mode_indices: IndexModes) -> Optional[
    Tuple[
        Tuple[torch.layout, Tuple[int, int], int, int, str],
        torch.Tensor,
        torch.Tensor,
        int,
    ]
]:
    """The PyTorch block layout of a blocked storage (``torch_block_form``) with the
    compressed level's arrays as PyTorch stores them, or ``None`` when PyTorch cannot
    hold the storage: its format is not one of PyTorch's block layouts for its shape,
    or it is batched and stores a different number of blocks in some batch (PyTorch's
    batched block layouts store the same number in every batch)."""
    shape = tuple(layout.logical_shape)
    form = torch_block_form(layout.format, shape)
    if form is None:
        return None
    batch_dim = form[2]
    positions, coordinates = mode_indices[batch_dim + 1]
    count = int(coordinates.numel())
    if not batch_dim:
        return form, positions, coordinates, count
    batch_shape = shape[:batch_dim]
    batches = math.prod(batch_shape)
    if batches and count % batches:
        return None
    per_batch = count // batches if batches else 0
    local = positions[:-1].reshape(batches, -1)
    offsets = torch.arange(batches, dtype=local.dtype).unsqueeze(1) * per_batch
    local = torch.cat(
        [local - offsets, torch.full((batches, 1), per_batch, dtype=local.dtype)],
        dim=1,
    )
    if bool((local[:, 1:] < local[:, :-1]).any().item()):
        return None
    return (
        form,
        local.reshape(*batch_shape, -1),
        coordinates.reshape(*batch_shape, per_batch),
        per_batch,
    )


def torch_block_layout(
    layout: TensorLayout, mode_indices: IndexModes
) -> Optional[torch.layout]:
    """``torch.sparse_bsr`` or ``torch.sparse_bsc`` when :func:`to_torch_block` returns
    this storage as that layout, ``None`` when PyTorch cannot hold it."""
    arrays = torch_block_arrays(layout, mode_indices)
    return None if arrays is None else arrays[0][0]


def to_torch_block(
    layout: TensorLayout, mode_indices: IndexModes, values: torch.Tensor
) -> torch.Tensor:
    """A PyTorch BSR or BSC tensor over a blocked storage that PyTorch can hold
    (:func:`torch_block_layout`), sharing its arrays. Raises
    ``torch_block_layout_unrepresentable`` for every other storage."""
    shape = tuple(layout.logical_shape)
    arrays = torch_block_arrays(layout, mode_indices)
    if arrays is None:
        raise TensorLayoutError(
            f"format {layout.format} of shape {shape} is not a PyTorch block layout: "
            "PyTorch stores BSR and BSC with dense block rows (or columns), a "
            "compressed level of blocks, dense blocks in row- or column-major order, "
            "a shape that is a multiple of the block size, and, when batched, the "
            "same number of blocks in every batch. Convert to one of those formats, "
            "or to CSR or COO, first",
            code="torch_block_layout_unrepresentable",
        )
    (torch_layout, (rows, cols), batch_dim, _, inner), positions, coordinates, count = (
        arrays
    )
    batch_shape = shape[:batch_dim]
    dense_shape = shape[batch_dim + 2 :]
    if inner == "row":
        blocks = values.reshape(*batch_shape, count, rows, cols, *dense_shape)
    else:
        blocks = values.reshape(*batch_shape, count, cols, rows, *dense_shape)
        blocks = blocks.transpose(batch_dim + 1, batch_dim + 2)
    if torch_layout == torch.sparse_bsr:
        return torch.sparse_bsr_tensor(
            positions, coordinates, blocks, shape, check_invariants=False
        )
    return torch.sparse_bsc_tensor(
        positions, coordinates, blocks, shape, check_invariants=False
    )


# The value dtypes scorch_blocked's kernels compute in.
KERNEL_DTYPES = (torch.float32, torch.float64)

# The compiled scorch_ops. A type checker sees only the Python file that loads it
# (src/scorch_ops.py), so it is typed as a module, whose attributes read as Any.
_scorch_ops: ModuleType = _scorch_ops_import

# The scorch_blocked module and scorch_ops's thread_ceiling, once a kernel has loaded
# them.
_module: Optional[Any] = None
_thread_ceiling: Optional[Callable[[], int]] = None


def _kernels() -> Tuple[Any, Callable[[], int]]:
    global _module, _thread_ceiling
    if _module is None or _thread_ceiling is None:
        from . import _native

        module = _native.load_blocked()
        scorch_ops = _scorch_ops
        # scorch.matmul's C entry point (planned_matmul.h) makes the products this module
        # makes for blocked operands, by this module's own function, from what
        # kernel_arrays keeps on a storage. A module loaded from SCORCH_BLOCKED_LIBRARY
        # that predates it leaves them to the Python function.
        install = getattr(scorch_ops, "set_planned_matmul_blocked", None)
        products = getattr(module, "products", None)
        if install is not None and products is not None:
            install(products, _KERNEL_ARRAYS, TORCH_BLOCK_ORDERS)
        _module = module
        _thread_ceiling = scorch_ops.thread_ceiling
    return _module, _thread_ceiling


class KernelArrays(NamedTuple):
    """A blocked matrix as scorch_blocked's kernels read it: the compressed level's
    arrays as PyTorch stores them, the values as (count, br, bc) blocks (a view: row-major
    blocks, or the transpose of (count, bc, br) for column-major ones), the logical shape,
    and whether it is BSC (``by_columns``) rather than BSR. ``kept_order`` is a
    one-element list, shared by every storage over the same two index arrays, that holds
    their block-row order once a product has made it (:func:`kernel_order`), else None.
    """

    compressed: torch.Tensor
    indices: torch.Tensor
    blocks: torch.Tensor
    shape: Tuple[int, int]
    by_columns: bool
    column_inner: bool
    kept_order: List[Any]


# The storage attribute kernel_arrays keeps its reading in. scorch.matmul's C entry point
# (planned_matmul.h) reads it too, so its form is fixed: (layout, mode_indices, values, form,
# kept_order), with form None or (positions, coordinates, count, br, bc, column_inner,
# (rows, cols), by_columns).
_KERNEL_ARRAYS = "_scorch_kernel_block_arrays"


def kernel_arrays(storage: Any) -> Optional[KernelArrays]:
    """The kernels' reading of a blocked storage stored in one of PyTorch's block layouts
    with no batch or dense dimensions, of a dtype they compute in; None for any other.

    What the arrays come from -- the storage's layout, level arrays and values -- is read
    once per storage and kept on it, with those three objects: a later call that finds
    the same three reuses it, at three identity tests, in place of about 1.4 us. The
    blocks view is made on every call, so it always reads the values tensor's current
    memory."""
    kept = storage.__dict__.get(_KERNEL_ARRAYS)
    layout, mode_indices, values = storage.layout, storage._mode_indices, storage._value
    if (
        kept is None
        or kept[0] is not layout
        or kept[1] is not mode_indices
        or kept[2] is not values
    ):
        form = _kernel_form(layout, mode_indices, values)
        # The order slot of an earlier reading of the same arrays carries over: a new
        # values tensor changes no order.
        kept_order = (
            kept[4]
            if kept is not None and kept[0] is layout and kept[1] is mode_indices
            else [None]
        )
        kept = (layout, mode_indices, values, form, kept_order)
        storage.__dict__[_KERNEL_ARRAYS] = kept
    form = kept[3]
    if form is None:
        return None
    positions, coordinates, count, br, bc, column_inner, shape, by_columns = form
    if column_inner:
        blocks = values.view(count, bc, br).transpose(1, 2)
    else:
        blocks = values.view(count, br, bc)
    return KernelArrays(
        positions, coordinates, blocks, shape, by_columns, column_inner, kept[4]
    )


def carry_kernel_arrays(source: Any, result: Any) -> None:
    """Give the storage ``result`` -- a kernel's result over ``source``'s layout, with values
    of its own and of ``source``'s dtype, over ``source``'s index arrays or over a compressed
    level a kernel made (level 1 of its mode_indices; the other levels ``source``'s) -- the
    kernels' reading of it, when ``source`` has one: ``source``'s with ``result``'s values
    and, for arrays of its own, those arrays, their count of blocks and no kept order. It is
    the reading :func:`kernel_arrays` would make of ``result``, without the reading: the
    form depends on the layout, the compressed level's arrays and the dtype alone.
    scorch.matmul's C entry point and STensor's operators in C then serve ``result``'s next
    call, with ``source``'s kept order when the arrays are ``source``'s."""
    kept = source.__dict__.get(_KERNEL_ARRAYS)
    if kept is None or kept[0] is not result._layout or kept[3] is None:
        return
    modes = result._mode_indices
    if kept[1] is modes:
        result.__dict__[_KERNEL_ARRAYS] = (
            kept[0],
            modes,
            result._value,
            kept[3],
            kept[4],
        )
        return
    positions, coordinates = modes[1]
    form = (positions, coordinates, int(coordinates.numel())) + kept[3][3:]
    result.__dict__[_KERNEL_ARRAYS] = (kept[0], modes, result._value, form, [None])


def _kernel_form(
    layout: TensorLayout, mode_indices: IndexModes, values: torch.Tensor
) -> Optional[
    Tuple[torch.Tensor, torch.Tensor, int, int, int, bool, Tuple[int, int], bool]
]:
    """(compressed, indices, count, br, bc, column_inner, shape, by_columns) of a storage
    :func:`kernel_arrays` reads; None for any other."""
    arrays = torch_block_arrays(layout, mode_indices)
    if arrays is None:
        return None
    (
        (torch_layout, (br, bc), batch_dim, dense_dim, inner),
        positions,
        coordinates,
        count,
    ) = arrays
    if batch_dim or dense_dim or values.dtype not in KERNEL_DTYPES:
        return None
    rows, cols = (int(n) for n in layout.logical_shape)
    return (
        positions,
        coordinates,
        count,
        br,
        bc,
        inner == "column",
        (rows, cols),
        torch_layout is torch.sparse_bsc,
    )


# kernel_order's orders: a compressed array -> (the indices array, the order), dropped
# with the compressed array.
_KERNEL_ORDERS = WeakIdKeyDictionary()

# The key under which the structure of a torch BSR or BSC tensor -- scorch_ops's entry for its
# index arrays (torch_structures.h), shared by every tensor over the same arrays, cleared when
# they have been written since, and dropped with them -- keeps kernel_order's orders: a dict
# from the number of blocks along the dimension the indices name to the order.
# scorch.matmul's C entry point reads it too (planned_matmul.h).
TORCH_BLOCK_ORDERS = "_scorch_block_orders"


def kernel_order(
    compressed: torch.Tensor,
    indices: torch.Tensor,
    shape: Tuple[int, int],
    block: Tuple[int, int],
    by_columns: bool,
    owner: Optional[torch.Tensor] = None,
    kept: Optional[List[Any]] = None,
) -> Tuple[torch.Tensor, ...]:
    """The block-row order (crow, col, perm) of a pattern read by columns
    (scorch_blocked's block_order), for the arrays ``compressed`` and ``indices`` of a
    BSR or BSC (``by_columns``) matrix of ``shape`` and ``block``. The order depends on
    the two arrays alone, so it is kept with them: every matrix that holds the same two
    array objects -- the operand, and the results of value maps and other operations
    that keep its pattern -- uses one order, and a product that gathers a by-columns
    read (BSC times dense, dense times BSR, a BSR matrix's transpose in a gradient)
    sorts once per pattern instead of on every call. Like :func:`kernel_arrays`, this
    takes a storage's arrays as unchanged while the objects are the same.

    ``owner`` is a torch BSR or BSC tensor the arrays were read from. Torch gives its
    arrays as new objects on every read, so the order is kept in the structure scorch_ops
    keeps for the arrays themselves (``TORCH_BLOCK_ORDERS``): every tensor over them
    finds it, and a write to them through any tensor or alias clears it. Asking records
    ``owner`` as a write witness of the arrays. An inference tensor counts no versions,
    and its order is made on every call.

    ``kept`` is the order slot of a storage's kernel reading (``KernelArrays.kept_order``)
    for these arrays: the order is read from it first and put in it, where
    scorch.matmul's C entry point reads it."""
    rows, cols = shape
    br, bc = block
    other_blocks = rows // br if by_columns else cols // bc
    state: Optional[Dict[Any, Any]] = None
    if owner is None:
        if kept is not None and kept[0] is not None:
            return cast(Tuple[torch.Tensor, ...], kept[0])
        found = _KERNEL_ORDERS.get(compressed)
        if found is not None and found[0] is indices:
            if kept is not None:
                kept[0] = found[1]
            return cast(Tuple[torch.Tensor, ...], found[1])
    elif not owner.is_inference():
        state = _scorch_ops.torch_structure_state(owner, True)
        orders = None if state is None else state.get(TORCH_BLOCK_ORDERS)
        if orders is not None:
            known = orders.get(other_blocks)
            if known is not None:
                return cast(Tuple[torch.Tensor, ...], known)
    unified_compressed, unified_indices = compressed, indices
    if compressed.dtype != indices.dtype:
        unified_compressed, unified_indices = compressed.long(), indices.long()
    module, thread_ceiling = _kernels()
    order = tuple(
        module.block_order(
            unified_compressed, unified_indices, other_blocks, thread_ceiling()
        )
    )
    if owner is None:
        _KERNEL_ORDERS[compressed] = (indices, order)
        if kept is not None:
            kept[0] = order
    elif state is not None:
        state.setdefault(TORCH_BLOCK_ORDERS, {})[other_blocks] = order
    return order


def gathered_order(
    compressed: torch.Tensor,
    indices: torch.Tensor,
    shape: Tuple[int, int],
    block: Tuple[int, int],
    by_columns: bool,
    read_by_columns: bool,
    dense: torch.Tensor,
    owner: Optional[torch.Tensor] = None,
    kept: Optional[List[Any]] = None,
) -> Tuple[torch.Tensor, ...]:
    """:func:`kernel_order` for a product that reads the pattern by columns
    (``read_by_columns``: a BSC matrix as it is stored, or a BSR one as its transpose)
    with a dense matrix, which gathers; an empty tuple otherwise, including a vector
    product, which reads a by-columns pattern in stored order and sorts nothing.
    ``owner`` and ``kept`` are :func:`kernel_order`'s."""
    if not read_by_columns or dense.dim() != 2:
        return ()
    return kernel_order(compressed, indices, shape, block, by_columns, owner, kept)


def block_product(
    compressed: torch.Tensor,
    indices: torch.Tensor,
    blocks: torch.Tensor,
    shape: Tuple[int, int],
    by_columns: bool,
    dense: torch.Tensor,
    method: int = 0,
    order: Tuple[torch.Tensor, ...] = (),
) -> torch.Tensor:
    """``A @ dense`` for a BSR matrix A (``by_columns=False``: ``compressed`` holds the
    block rows' positions, ``indices`` each block's block column) or a BSC one
    (``by_columns=True``: block columns' positions and block rows), with ``blocks`` its
    values as a ``(blocks, br, bc)`` tensor, row- or column-major within a block. Computed
    by scorch_blocked's kernel (bsr.h), reading the arrays where they are; ``dense`` is a
    strided vector or matrix of A's dtype (KERNEL_DTYPES) with ``shape[1]`` rows.
    ``method`` is how a BSC operand is read: 0 chooses, 1 sorts its blocks into block-row
    order (gather), 2 reads them in stored order (scatter). ``order`` is the gather's
    block-row order when the caller keeps one (:func:`gathered_order`). Returns a new
    strided tensor."""
    module, thread_ceiling = _kernels()
    if compressed.dtype != indices.dtype:
        compressed, indices = compressed.long(), indices.long()
    return module.block_matmul(
        compressed,
        indices,
        blocks,
        int(shape[0]),
        int(shape[1]),
        by_columns,
        dense,
        thread_ceiling(),
        method,
        list(order),
    )


def dense_block_product(
    dense: torch.Tensor,
    compressed: torch.Tensor,
    indices: torch.Tensor,
    blocks: torch.Tensor,
    shape: Tuple[int, int],
    by_columns: bool,
    method: int = 0,
    order: Tuple[torch.Tensor, ...] = (),
) -> torch.Tensor:
    """``dense @ A`` for A as :func:`block_product` takes it and a strided vector or
    matrix ``dense`` of A's dtype with ``shape[0]`` entries in its last dimension.
    Computed by scorch_blocked as ``(A^T @ dense^T)^T`` from A's own arrays; ``method``
    is how a BSR operand, read as its transpose, is read (as :func:`block_product`'s), and
    ``order`` its gather's kept block-row order. Returns a new strided tensor."""
    module, thread_ceiling = _kernels()
    if compressed.dtype != indices.dtype:
        compressed, indices = compressed.long(), indices.long()
    return module.dense_block_matmul(
        dense,
        compressed,
        indices,
        blocks,
        int(shape[0]),
        int(shape[1]),
        by_columns,
        thread_ceiling(),
        method,
        list(order),
    )


def block_sum(
    first: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    second: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    alpha: float,
    beta: float,
    extent: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """``alpha * A + beta * B`` for two block matrices of one shape, block size and
    storage (both BSR or both BSC), each given as (compressed, indices, blocks) as
    :func:`block_product` takes them, by scorch_blocked: the (compressed, indices,
    blocks) of the sum, whose blocks are the union of A's and B's, in A's order inside
    the blocks; A's own index arrays when A and B store the same blocks. ``extent`` is the
    number of block columns (BSR) or block rows (BSC). ``None`` when an index array is
    not ascending and distinct within a block row (block column), which the kernel
    needs."""
    module, thread_ceiling = _kernels()
    summed = module.block_sum(*first, *second, alpha, beta, extent, thread_ceiling())
    if not len(summed):
        return None
    compressed, indices, blocks = summed
    return compressed, indices, blocks


# scaled_values's operations.
SCALED, DIVIDED, NEGATED = 0, 1, 2


def scaled_values(values: torch.Tensor, number: float, operation: int) -> torch.Tensor:
    """A block matrix's flat values times ``number`` (``SCALED``), divided by it
    (``DIVIDED``) or negated (``NEGATED``) by scorch_blocked: new values, each the one
    torch computes (``number`` cast to the values' dtype, the quotient divided)."""
    module, thread_ceiling = _kernels()
    return module.scaled_values(values, number, operation, thread_ceiling())


def block_elementwise_product(
    first: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    second: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    extent: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """``A * B`` elementwise for two block matrices of one shape, block size and storage,
    given as :func:`block_sum` takes them, by scorch_blocked: the (compressed, indices,
    blocks) of the product, whose blocks are those both store, in A's order inside the
    blocks; A's own index arrays when A and B store the same blocks. ``None`` when an
    index array is not ascending and distinct within a block row (block column)."""
    module, thread_ceiling = _kernels()
    product = module.block_elementwise_product(
        *first, *second, extent, thread_ceiling()
    )
    if not len(product):
        return None
    compressed, indices, blocks = product
    return compressed, indices, blocks


def block_sample(arrays: KernelArrays, dense: torch.Tensor) -> torch.Tensor:
    """``A * dense`` elementwise on A's blocks, for a block matrix the kernels read and a
    strided matrix of A's shape and dtype (any strides: a broadcast dimension has stride
    0), by scorch_blocked: the (count, br, bc) blocks of the product, in A's order inside
    the blocks, over A's pattern."""
    module, thread_ceiling = _kernels()
    compressed, indices = arrays.compressed, arrays.indices
    if compressed.dtype != indices.dtype:
        compressed, indices = compressed.long(), indices.long()
    rows, cols = arrays.shape
    return module.block_sample(
        compressed,
        indices,
        arrays.blocks,
        rows,
        cols,
        arrays.by_columns,
        dense,
        thread_ceiling(),
    )


def block_to_dense(arrays: KernelArrays) -> torch.Tensor:
    """The dense matrix (a new row-major tensor) of a block matrix the kernels read, by
    scorch_blocked: one pass that writes each entry once."""
    module, thread_ceiling = _kernels()
    compressed, indices = arrays.compressed, arrays.indices
    if compressed.dtype != indices.dtype:
        compressed, indices = compressed.long(), indices.long()
    rows, cols = arrays.shape
    return module.block_to_dense(
        compressed,
        indices,
        arrays.blocks,
        rows,
        cols,
        arrays.by_columns,
        thread_ceiling(),
    )


def block_sddmm(
    compressed: torch.Tensor,
    indices: torch.Tensor,
    count: int,
    block: Tuple[int, int],
    column_inner: bool,
    by_columns: bool,
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """``x[i, :] . y[j, :]`` at each stored entry ``(i, j)`` of a BSR (or, ``by_columns``,
    BSC) matrix with ``count`` blocks of ``block``, given by its compressed and index
    arrays, by scorch_blocked: ``count * br * bc`` values in storage order, each block
    row-major or (``column_inner``) column-major. ``x`` has the matrix's rows, ``y`` its
    columns; both vectors, or both matrices of one width."""
    module, thread_ceiling = _kernels()
    if compressed.dtype != indices.dtype:
        compressed, indices = compressed.long(), indices.long()
    return module.block_sddmm(
        compressed,
        indices,
        int(count),
        int(block[0]),
        int(block[1]),
        column_inner,
        by_columns,
        x,
        y,
        thread_ceiling(),
    )


def _torch_block_arrays_of(
    x: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, bool]]:
    """(compressed, indices, by_columns) of a torch BSR or BSC matrix with no batch or
    dense dimensions on the CPU, of a dtype the kernels compute in; None otherwise."""
    layout = x.layout
    if layout is torch.sparse_bsr:
        arrays = (x.crow_indices(), x.col_indices(), False)
    elif layout is torch.sparse_bsc:
        arrays = (x.ccol_indices(), x.row_indices(), True)
    else:
        return None
    if (
        x.dim() != 2
        or x.dense_dim() != 0
        or x.dtype not in KERNEL_DTYPES
        or x.device.type != "cpu"
    ):
        return None
    return arrays


def torch_block_product(a: torch.Tensor, b: torch.Tensor) -> Optional[torch.Tensor]:
    """``a @ b`` for a torch BSR or BSC matrix (no batch or dense dimensions) and a
    strided vector or matrix of its dtype, in either order, by :func:`block_product` or
    :func:`dense_block_product`; ``None`` when the kernels do not take the call (another
    layout, dtype or device, a shape torch refuses, or a gradient to record), for the
    caller's other routes to answer. A product that gathers a by-columns read (a BSC
    matrix times a dense matrix, a dense matrix times a BSR one) keeps its block-row
    order with the torch tensor (:func:`kernel_order`'s ``owner``)."""
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return None
    if b.layout is torch.strided and b.dim() in (1, 2):
        arrays = _torch_block_arrays_of(a)
        if arrays is None or a.dtype is not b.dtype or b.shape[0] != a.shape[1]:
            return None
        if b.device.type != "cpu":
            return None
        compressed, indices, by_columns = arrays
        values = a.values()
        shape = (a.shape[0], a.shape[1])
        order = gathered_order(
            compressed,
            indices,
            shape,
            (values.shape[1], values.shape[2]),
            by_columns,
            by_columns,
            b,
            owner=a,
        )
        return block_product(
            compressed, indices, values, shape, by_columns, b, order=order
        )
    if a.layout is torch.strided and a.dim() in (1, 2):
        arrays = _torch_block_arrays_of(b)
        if arrays is None or a.dtype is not b.dtype or a.shape[-1] != b.shape[0]:
            return None
        if a.device.type != "cpu":
            return None
        compressed, indices, by_columns = arrays
        values = b.values()
        shape = (b.shape[0], b.shape[1])
        # dense @ B reads B^T: by columns when B is BSR.
        order = gathered_order(
            compressed,
            indices,
            shape,
            (values.shape[1], values.shape[2]),
            by_columns,
            not by_columns,
            a,
            owner=b,
        )
        return dense_block_product(
            a, compressed, indices, values, shape, by_columns, order=order
        )
    return None
