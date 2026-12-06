"""Broadcasting: torch's rules for operands whose shapes differ, in scorch's compiler.

``scorch.einsum`` hands an einsum with a sparse operand or a sparse result to the
compiler, which takes one form of expression: explicit (``"->"``), one ASCII letter per
mode, and every label with one extent in every operand that carries it.
``torch.einsum`` accepts more, and this module writes each of its forms as that one:

- whitespace anywhere, which it drops;
- the sublist form ``einsum(a, [0, 1], b, [1, 2], [0, 2])``, whose integers ``0..51``
  are the subscripts ``A..Z`` then ``a..z`` (torch's order) and whose ``Ellipsis`` is
  ``"..."``;
- an implicit result (no ``"->"``): the ellipsis modes, then the labels that appear
  exactly once, in increasing subscript order (``A..Z`` before ``a..z``);
- an ellipsis ``"..."`` in a term, standing for the operand's modes its labels do not
  name.  The ellipsis modes of all operands are aligned at the right and broadcast, as
  torch broadcasts shapes; a result that names no ``"..."`` sums them.  Each ellipsis
  mode gets a label of its own, one no term uses;
- broadcasting: a label whose extent is 1 in some operands and ``n`` in the others has
  extent ``n``, and each operand of extent 1 is read at its one coordinate along every
  ``n`` (torch's rule for every pair of sizes: equal, or one of them is 1).

A label that broadcasts becomes one the compiler computes without broadcasting: each
operand that holds it with extent 1 against ``n`` is squeezed, that is, it is the same
values without that mode, and its term loses the label.  This is the index-notation
meaning of broadcasting (an operand constant along an index is one that does not carry
it), and the kernel it gives has no loop for the mode.  Squeezing never moves a value:
a strided torch tensor squeezes to a view, a torch COO tensor drops an index row, a torch
CSR or CSC matrix becomes the one-dimensional COO tensor over its values, and an STensor
or ``TensorSpec`` loses the mode's level as described above :func:`squeeze`, which at
a compressed level composes position arrays.  (An earlier form
gave a compressed mode a label of its own, private to the operand, so the product summed
over its one coordinate; it measured 2-5x slower with a sparse result on an M5,
``~/.cache/scorch-codex/broadcasting/probes/probe_private_label.out``.)

The derivative needs nothing more: a squeezed torch tensor carries torch's history (a
view, or ``_SqueezedCOO`` and ``_SqueezedCompressed`` below, whose gradient is the
operand's own gradient with the mode put back), a squeezed STensor its values' history
unchanged (the values keep their order), and
``einsum_grad`` differentiates the rewritten program as written.

The rewrite runs for the calls that need it and costs nothing for the others:
``ops._einsum_compiled`` hands a call to :func:`normalized_call` only when the checks
that read an expression in the compiler's form refuse it (the same checks, unchanged,
then refuse what torch refuses too), and its derivative path asks first.
"""

from __future__ import annotations

import string
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from . import blocked as _blocked
from . import stensor_grad as _grad
from ..exceptions import (
    EinsumEllipsisError,
    EinsumExpressionError,
    EinsumLabelSpaceError,
    EinsumOperandCountError,
    EinsumSublistError,
    OperandRankMismatchError,
)
from .format import LevelFormat, LevelType, TensorFormat
from .layout import TensorLayout, TensorMetadata, TensorSpec
from .stensor import STensor
from .storage import SparseStorage, stored_coordinates

#: torch.einsum's subscripts in its order: a sublist's integer ``s`` is
#: ``SUBSCRIPTS[s]``, and an implicit result lists its labels in this order.
SUBSCRIPTS = string.ascii_uppercase + string.ascii_lowercase
_ELLIPSIS = "..."


# -- the forms of a call -----------------------------------------------------------------


def string_form(
    expression: Any, tensors: Tuple[Any, ...]
) -> Tuple[str, Tuple[Any, ...]]:
    """An einsum call's expression as a string, and its operands, in any form
    ``torch.einsum`` takes: ``("ij,jk->ik", a, b)``, ``("ij,jk->ik", [a, b])``, or the
    sublist form ``(a, [0, 1], b, [1, 2], [0, 2])``."""

    if isinstance(expression, str):
        if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
            return expression, tuple(tensors[0])
        return expression, tuple(tensors)
    arguments = (expression,) + tuple(tensors)
    pairs = len(arguments) // 2
    operands = arguments[0 : 2 * pairs : 2]
    terms = [
        _sublist_term(sublist, f"operand {k}'s sublist")
        for k, sublist in enumerate(arguments[1 : 2 * pairs : 2])
    ]
    expression_text = ",".join(terms)
    if len(arguments) % 2:
        expression_text += "->" + _sublist_term(arguments[-1], "the result's sublist")
    return expression_text, tuple(operands)


def _sublist_term(sublist: Any, what: str) -> str:
    """A sublist as the term torch reads it as: each integer ``s`` the subscript
    ``SUBSCRIPTS[s]``, ``Ellipsis`` as ``"..."``."""

    if not isinstance(sublist, (list, tuple)):
        raise EinsumSublistError(
            f"einsum: {what} must be a list of integers in [0, 52) and Ellipsis, "
            f"not {type(sublist).__name__}",
        )
    term = []
    for item in sublist:
        if item is Ellipsis:
            term.append(_ELLIPSIS)
        elif isinstance(item, int) and not isinstance(item, bool) and 0 <= item < 52:
            term.append(SUBSCRIPTS[item])
        else:
            raise EinsumSublistError(
                f"einsum: {what} holds {item!r}; a subscript is an integer in "
                "[0, 52) or Ellipsis",
            )
    return "".join(term)


def _split_ellipsis(term: str, what: str) -> Tuple[str, str, bool]:
    """``term``'s labels before and after its ellipsis, and whether it has one.  A
    ``"."`` that is not part of exactly one ``"..."`` is refused, as torch refuses it.
    """

    count = term.count(_ELLIPSIS)
    if (
        count > 1
        or term.replace(_ELLIPSIS, "", 1).count(".")
        or (count == 0 and "." in term)
    ):
        raise EinsumEllipsisError(
            f"einsum: {what} {term!r} has a '.' that is not one ellipsis '...'",
        )
    if count == 0:
        return term, "", False
    before, after = term.split(_ELLIPSIS)
    return before, after, True


def explicit_expression(expression: str, ranks: Sequence[int]) -> str:
    """``expression`` for operands of these ranks, written explicitly: no whitespace,
    each ellipsis replaced by labels no term uses, and a result written out.

    An expression with none of the three is returned as it is.  The checks the compiler
    path makes on labels (letters only, unique per term, every result label in an input)
    are left to it; this refuses what only these forms can get wrong.
    """

    text = "".join(expression.split())
    if text.count("->") > 1:
        raise EinsumExpressionError(
            f"einsum: {expression!r} has more than one '->'",
        )
    has_result = "->" in text
    inputs_text, result = text.split("->") if has_result else (text, "")
    terms = inputs_text.split(",")
    if len(terms) != len(ranks):
        raise EinsumOperandCountError(
            f"einsum expression expects {len(terms)} operands, got {len(ranks)}"
        )
    if text == expression and has_result and "." not in text:
        return expression
    parts = [
        _split_ellipsis(term, f"operand {k}'s term") for k, term in enumerate(terms)
    ]
    ellipsis_ranks: List[int] = []
    for k, ((before, after, has), rank) in enumerate(zip(parts, ranks)):
        labelled = len(before) + len(after)
        if has and labelled > rank:
            raise OperandRankMismatchError(
                f"einsum operand {k} has {labelled} labels besides its ellipsis but "
                f"tensor rank {rank}"
            )
        ellipsis_ranks.append(rank - labelled if has else 0)
    width = max(ellipsis_ranks, default=0)
    fresh = _fresh_labels(text, width)
    ellipsis_labels = "".join(next(fresh) for _ in range(width))
    written = [
        before + (ellipsis_labels[width - n :] if n else "") + after
        for (before, after, _), n in zip(parts, ellipsis_ranks)
    ]
    if has_result:
        before, after, has = _split_ellipsis(result, "the result's term")
        result = before + (ellipsis_labels if has else "") + after
    else:
        counts: Dict[str, int] = {}
        for before, after, _ in parts:
            for label in before + after:
                counts[label] = counts.get(label, 0) + 1
        once = sorted(
            (label for label, count in counts.items() if count == 1),
            key=_subscript_order,
        )
        result = ellipsis_labels + "".join(once)
    return ",".join(written) + "->" + result


def _subscript_order(label: str) -> int:
    """A label's place in torch's subscript order; anything else after every letter,
    for the label check to refuse."""

    index = SUBSCRIPTS.find(label)
    return index if index >= 0 else len(SUBSCRIPTS) + ord(label)


def _fresh_labels(used: str, needed: int) -> Iterator[str]:
    """``needed`` letters, in subscript order, that ``used`` does not hold."""

    free = [label for label in SUBSCRIPTS if label not in used]
    if needed > len(free):
        raise EinsumLabelSpaceError(
            f"einsum: the expression needs {needed} more labels than the "
            f"{len(free)} ASCII letters it leaves unused"
        )
    return iter(free)


# -- broadcasting ------------------------------------------------------------------------


def _logical_shape(operand: Any) -> Optional[Tuple[int, ...]]:
    """An operand's extents in logical mode order, or None for an operand that is not a
    tensor (the compiler path refuses it with its own code)."""

    if isinstance(operand, STensor):
        return tuple(operand.logical_shape)
    if isinstance(operand, TensorSpec):
        return tuple(operand.metadata.layout.logical_shape)
    if isinstance(operand, torch.Tensor):
        return tuple(operand.shape)
    return None


def _squeezable(operand: Any) -> bool:
    """Whether :func:`squeeze` takes ``operand``'s modes of extent 1: every operand the
    compiler path reads (a strided or COO torch tensor, a two-dimensional CSR or CSC
    one, an STensor, a ``TensorSpec``).  Another torch layout (BSR, BSC, a batched
    compressed tensor) is left as it is, for that path to refuse with its own code."""

    if isinstance(operand, torch.Tensor):
        if operand.layout in (torch.strided, torch.sparse_coo):
            return True
        return (
            operand.layout in (torch.sparse_csr, torch.sparse_csc)
            and operand.dim() == 2
        )
    return isinstance(operand, (STensor, TensorSpec))


def broadcast(
    expression: str, operands: Tuple[Any, ...]
) -> Tuple[str, Tuple[Any, ...]]:
    """An explicit expression whose labels broadcast, rewritten so that none does, and
    its operands (some squeezed), by the rules in the module docstring.

    An expression none of whose labels broadcasts is returned as it is, and so is one
    the compiler path refuses anyway (an operand that is not a tensor, a term whose
    length is not the operand's rank, two extents that do not broadcast), for that
    path's checks to refuse with their codes.
    """

    inputs_text, result = expression.split("->")
    terms = inputs_text.split(",")
    read = [_logical_shape(operand) for operand in operands]
    shapes: List[Tuple[int, ...]] = [shape for shape in read if shape is not None]
    if (
        len(terms) != len(operands)
        or len(shapes) != len(read)
        or any(len(shape) != len(term) for shape, term in zip(shapes, terms))
    ):
        return expression, operands
    extents: Dict[str, int] = {}
    for term, shape in zip(terms, shapes):
        for label, extent in zip(term, shape):
            seen = extents.get(label)
            if seen is None or seen == 1:
                extents[label] = extent
            elif extent != 1 and extent != seen:
                return expression, operands
    new_terms: List[str] = []
    new_operands: List[Any] = []
    for operand, term, shape in zip(operands, terms, shapes):
        broadcast_modes = [
            mode
            for mode, (label, extent) in enumerate(zip(term, shape))
            if extent == 1 and extents[label] != 1
        ]
        if not broadcast_modes:
            new_terms.append(term)
            new_operands.append(operand)
            continue
        if not _squeezable(operand):
            return expression, operands
        new_terms.append(
            "".join(
                label for mode, label in enumerate(term) if mode not in broadcast_modes
            )
        )
        new_operands.append(squeeze(operand, broadcast_modes))
    if all(a is b for a, b in zip(new_operands, operands)):
        return expression, operands
    return ",".join(new_terms) + "->" + result, tuple(new_operands)


def normalized_call(
    expression: Any, tensors: Tuple[Any, ...]
) -> Optional[Tuple[str, Tuple[Any, ...]]]:
    """An einsum call in the compiler's form: an explicit expression of letters whose
    labels do not broadcast, and its operands; or None when the call is in that form
    already (or is one this cannot read, which the compiler path refuses with its own
    code)."""

    text, operands = string_form(expression, tensors)
    shapes = [_logical_shape(operand) for operand in operands]
    if any(shape is None for shape in shapes):
        return None
    explicit = explicit_expression(
        text, [len(shape) for shape in shapes if shape is not None]
    )
    rewritten, new_operands = broadcast(explicit, operands)
    if (
        isinstance(expression, str)
        and rewritten == expression
        and not (len(tensors) == 1 and isinstance(tensors[0], (list, tuple)))
        and all(a is b for a, b in zip(new_operands, tensors))
    ):
        return None
    return rewritten, new_operands


# -- squeezing a mode of extent 1 --------------------------------------------------------
#
# Removing a mode of extent 1 never moves a value: the values keep their order, and only
# the index arrays change.  At a dense or singleton level, or at a coordinate level of a
# leading run of two or more, no array changes either (a dense level of extent 1 places
# each child at its parent's position; a singleton or coordinate level holds one
# coordinate, 0, per position).  At a compressed level, each parent holds at most one
# entry, so the level is a subset of its parent's positions, and removing it composes
# position arrays:
#
# - with a level below it, that level is re-indexed by the parent's positions: a
#   compressed child's positions become ``pos_child[pos]``; a singleton child becomes a
#   compressed level with positions ``pos``; a dense child of extent ``m`` becomes a
#   compressed level with positions ``pos * m`` and coordinates ``0 .. m - 1`` per entry;
# - as the last level, its parent level takes the sparsity: a dense parent of extent
#   ``n`` becomes compressed, with positions ``pos[::n]`` and each entry's coordinate
#   ``owner % n``; a compressed parent keeps the entries that have a child, positions
#   ``pos[pos_parent]`` and coordinates ``crd_parent[owner]``; a singleton parent becomes
#   compressed with positions ``pos``; the coordinate levels of a leading run above it
#   keep one coordinate per entry, ``crd[owner]``.  ``owner`` is each entry's parent
#   position.
#
# A hierarchy none of these covers, and a tensor with an extent of 0, is squeezed by
# its stored coordinates instead (``stored_coordinates``) into coordinate levels: still
# no value moves, and the coordinates stay sorted and distinct.


def squeeze(operand: Any, modes: Sequence[int]) -> Any:
    """``operand`` without its logical ``modes``, each of extent 1, over the same values
    in the same order; ``operand`` is one :func:`_squeezable` takes.

    A torch operand stays a torch tensor and carries its history: a strided tensor is a
    view, a COO tensor drops index rows (``_SqueezedCOO``), and a CSR or CSC matrix
    becomes the one-dimensional COO tensor over its values, or, of shape ``(1, 1)``, the
    dense scalar (``_SqueezedCompressed``).  The gradient of each is the operand's own,
    with the modes put back.  An STensor's values keep their history, unchanged."""

    if not modes:
        return operand
    removed = tuple(sorted(modes))
    if isinstance(operand, torch.Tensor):
        recorded = operand.requires_grad and torch.is_grad_enabled()
        if operand.layout == torch.strided:
            return operand.squeeze(removed)
        if operand.layout == torch.sparse_coo:
            if recorded:
                return _SqueezedCOO.apply(operand, removed)
            return _squeezed_coo(operand, removed)
        if recorded:
            return _SqueezedCompressed.apply(operand, removed)
        return _squeezed_compressed(operand, removed)
    if isinstance(operand, TensorSpec):
        return _squeezed_spec(operand, removed)
    if operand.format.is_blocked and (
        _blocked.without_whole_levels(operand.format, removed) is None
    ):
        # A removed dimension split into blocks, or stored by a sparse level: squeezed
        # from the unblocked counterpart, which stores the same entries.
        plain, order = _blocked.unblocked_format(operand.format)
        operand = operand._converted_to(plain, order, keep_zeros=True)
    if _grad.history(operand) is not None:
        # The values keep their order, so their derivative is the identity -- unless the
        # result is a scalar made from a tensor that stores nothing, whose one value is
        # a new zero.
        identity = not (
            len(removed) == operand.dim() and operand._storage._value.numel() == 0
        )
        return _grad.converted(
            operand, _squeezed_stensor, (removed,), {}, identity=identity
        )
    return _squeezed_stensor(operand, removed)


def _coordinate_run(kinds: Sequence[LevelType]) -> int:
    """The number of leading coordinate levels."""

    run = 0
    while run < len(kinds) and kinds[run] == LevelType.COORDINATE:
        run += 1
    return run


_Arrays = Optional[List[List[torch.Tensor]]]


def _drop_level(
    kinds: List[LevelType],
    extents: List[int],
    arrays: _Arrays,
    level: int,
    index_dtype: torch.dtype,
) -> Optional[Tuple[List[LevelType], List[int], _Arrays]]:
    """The level types, extents and index arrays (None for a spec, which has none)
    without storage ``level``, of extent 1, as the note above describes; None for a
    hierarchy the note does not cover, and for the last level of a rank-one tensor."""

    kinds, extents = list(kinds), list(extents)
    arrays = None if arrays is None else [list(level_arrays) for level_arrays in arrays]
    kind = kinds[level]
    run = _coordinate_run(kinds)

    def without() -> Tuple[List[LevelType], List[int], _Arrays]:
        del kinds[level], extents[level]
        if arrays is not None:
            del arrays[level]
        return kinds, extents, arrays

    if kind in (LevelType.DENSE, LevelType.SINGLETON):
        return without()
    positions: Optional[torch.Tensor] = None
    if kind == LevelType.COORDINATE:
        if level >= run:
            return None
        if run >= 2:
            return without()
        # The only coordinate level of the run, over the one root position: distinct
        # coordinates of extent 1, so at most one entry -- a compressed level whose
        # positions are [0, entries].
        if arrays is not None:
            positions = torch.tensor([0, arrays[level][0].numel()], dtype=index_dtype)
    elif kind == LevelType.COMPRESSED:
        if arrays is not None:
            positions = arrays[level][0]
    else:
        return None
    if level + 1 < len(kinds):
        child = kinds[level + 1]
        if child == LevelType.COMPRESSED:
            if arrays is not None and positions is not None:
                arrays[level + 1][0] = arrays[level + 1][0][positions.long()]
        elif child == LevelType.SINGLETON:
            kinds[level + 1] = LevelType.COMPRESSED
            if arrays is not None and positions is not None:
                arrays[level + 1] = [positions, arrays[level + 1][0]]
        elif child == LevelType.DENSE:
            kinds[level + 1] = LevelType.COMPRESSED
            if arrays is not None and positions is not None:
                width = extents[level + 1]
                stored = int(positions[-1])
                arrays[level + 1] = [
                    (positions.long() * width).to(index_dtype),
                    torch.arange(width, dtype=index_dtype).repeat(stored),
                ]
        else:
            return None
        return without()
    if level == 0:
        return None
    parent = kinds[level - 1]
    owner: Optional[torch.Tensor] = None
    if arrays is not None and positions is not None:
        counts = (positions[1:] - positions[:-1]).long()
        owner = torch.repeat_interleave(torch.arange(counts.numel()), counts)
    if parent == LevelType.DENSE:
        kinds[level - 1] = LevelType.COMPRESSED
        if arrays is not None and positions is not None and owner is not None:
            width = extents[level - 1]
            arrays[level - 1] = [
                positions[::width].contiguous(),
                (owner % width).to(index_dtype),
            ]
    elif parent == LevelType.COMPRESSED:
        if arrays is not None and positions is not None and owner is not None:
            parent_positions, parent_coordinates = arrays[level - 1][:2]
            arrays[level - 1] = [
                positions[parent_positions.long()],
                parent_coordinates[owner],
            ]
    elif parent == LevelType.SINGLETON:
        kinds[level - 1] = LevelType.COMPRESSED
        if arrays is not None and positions is not None and owner is not None:
            arrays[level - 1] = [positions, arrays[level - 1][0][owner]]
    elif parent == LevelType.COORDINATE:
        # The run ends just above: every level above is one of its coordinate levels,
        # each holding one coordinate per entry of the run.
        if arrays is not None and owner is not None:
            for above in range(level):
                arrays[above] = [arrays[above][0][owner]]
    else:
        return None
    return without()


def _squeezed_levels(
    layout: TensorLayout, arrays: _Arrays, modes: Sequence[int]
) -> Optional[Tuple[TensorFormat, List[int], List[int], _Arrays]]:
    """The format, the physical extents, the mode order and the index arrays of
    ``layout`` (and of ``arrays`` when given) without the logical ``modes``, level by
    level (:func:`_drop_level`); None when that does not cover the hierarchy, or the
    result has rank 0, or an extent is 0."""

    if len(modes) == len(layout.permutation) or 0 in layout.physical_shape:
        return None
    kinds = list(layout.format.level_types)
    extents = [int(extent) for extent in layout.physical_shape]
    permutation = list(layout.permutation)
    level_formats = list(layout.format.get_level_formats())
    for level in sorted((permutation.index(mode) for mode in modes), reverse=True):
        dropped = _drop_level(kinds, extents, arrays, level, layout.index_dtype)
        if dropped is None:
            return None
        before = kinds
        kinds, extents, arrays = dropped
        del level_formats[level], permutation[level]
        for at, (old, new) in enumerate(
            zip(before[:level] + before[level + 1 :], kinds)
        ):
            if old != new:
                level_formats[at] = LevelFormat(new)
    removed = sorted(modes)
    order = [mode - sum(1 for gone in removed if gone < mode) for mode in permutation]
    return TensorFormat(level_formats), extents, order, arrays


def _squeezed_layout(layout: TensorLayout, modes: Sequence[int]) -> TensorLayout:
    """``layout`` without the logical ``modes``: :func:`_squeezed_levels`', or coordinate
    levels (the squeeze by stored coordinates), or rank 0."""

    removed = set(modes)
    logical = [
        extent
        for mode, extent in enumerate(layout.logical_shape)
        if mode not in removed
    ]
    merged = _squeezed_levels(layout, None, modes)
    if merged is not None:
        tensor_format, _, order, _ = merged
    else:
        order = [
            mode - sum(1 for gone in removed if gone < mode)
            for mode in layout.permutation
            if mode not in removed
        ]
        tensor_format = TensorFormat([LevelFormat(LevelType.COORDINATE)] * len(order))
    return TensorLayout.from_logical_shape(
        logical, tensor_format, order, layout.index_dtype
    )


def _over_arrays(
    operand: STensor,
    layout: TensorLayout,
    arrays: List[List[torch.Tensor]],
    values: torch.Tensor,
) -> STensor:
    """An STensor of ``layout`` over ``arrays`` and ``values`` as they are, named as
    ``operand``: for a change of layout that moves no array."""
    mode_indices = tuple(
        tuple(array.contiguous() for array in level_arrays) for level_arrays in arrays
    )
    built = SparseStorage(
        layout,
        values,
        _trusted_index=True,
        _audited_index=(
            layout.format,
            mode_indices,
            layout.permutation,
            layout.index_dtype,
        ),
    )
    metadata = TensorMetadata._from_owned_layout(
        operand._metadata.name, built._value.dtype, built._value.device, layout, False
    )
    return STensor._from_validated(metadata, built)


def _squeezed_stensor(operand: STensor, modes: Tuple[int, ...]) -> STensor:
    """An STensor without ``modes``, over the same values in the same order: level by
    level (:func:`_squeezed_levels`), or by its stored coordinates, or, at rank 0, its
    one value."""

    storage = operand._storage
    layout = storage.layout
    values = storage._value
    arrays: _Arrays = [list(level_arrays) for level_arrays in storage._mode_indices]
    removed = set(modes)
    whole = _blocked.without_whole_levels(layout.format, modes)
    if whole is not None:
        # Dense levels of extent 1, dropped with no array changed.
        squeezed_format, dropped = whole
        kept_arrays = [
            list(level_arrays)
            for at, level_arrays in enumerate(storage._mode_indices)
            if at not in dropped
        ]
        logical_shape = [
            extent
            for mode, extent in enumerate(layout.logical_shape)
            if mode not in removed
        ]
        return _over_arrays(
            operand,
            TensorLayout.from_logical_shape(
                logical_shape, squeezed_format, None, layout.index_dtype
            ),
            kept_arrays,
            values,
        )
    merged = _squeezed_levels(layout, arrays, modes)
    if merged is not None:
        tensor_format, _, order, arrays = merged
    elif len(modes) == operand.dim():
        # Rank 0: a tensor of extent 1 in every mode stores at most one value.
        tensor_format, order, arrays = TensorFormat([]), [], []
        if values.numel() != 1:
            values = values.new_zeros(1)
    else:
        coordinates = stored_coordinates(layout, storage._mode_indices, values.numel())
        kept = [
            level
            for level, mode in enumerate(layout.permutation)
            if mode not in removed
        ]
        order = [
            mode - sum(1 for gone in removed if gone < mode)
            for mode in layout.permutation
            if mode not in removed
        ]
        tensor_format = TensorFormat([LevelFormat(LevelType.COORDINATE)] * len(kept))
        arrays = [[coordinates[level].to(layout.index_dtype)] for level in kept]
    logical = [
        extent
        for mode, extent in enumerate(layout.logical_shape)
        if mode not in removed
    ]
    squeezed_layout = TensorLayout.from_logical_shape(
        logical, tensor_format, order, layout.index_dtype
    )
    mode_indices = tuple(
        tuple(array.contiguous() for array in level_arrays)
        for level_arrays in (arrays or [])
    )
    built = SparseStorage(
        squeezed_layout,
        values,
        _trusted_index=True,
        _audited_index=(
            squeezed_layout.format,
            mode_indices,
            squeezed_layout.permutation,
            squeezed_layout.index_dtype,
        ),
    )
    metadata = TensorMetadata._from_owned_layout(
        operand._metadata.name,
        built._value.dtype,
        built._value.device,
        squeezed_layout,
        False,
    )
    return STensor._from_validated(metadata, built)


def _squeezed_spec(spec: TensorSpec, modes: Sequence[int]) -> TensorSpec:
    """A compile-only description of :func:`_squeezed_stensor`'s result."""

    layout = _squeezed_layout(spec.metadata.layout, modes)
    return TensorSpec(
        layout.format,
        layout.logical_shape,
        dtype=spec.metadata.dtype,
        device=spec.metadata.device,
        mode_order=list(layout.permutation),
        index_dtype=layout.index_dtype,
        name=spec.metadata.name,
    )


# -- inserting a mode of extent 1 --------------------------------------------------------
#
# The inverse of the squeeze, and it moves no value either.  The new mode takes a storage
# level of its own, placed after the levels of the modes before it, so a tensor stored in
# its modes' order stays in that order.  A dense level of extent 1 changes no array: the
# level below is indexed by its parent's positions, which it repeats.  Inside a coordinate
# run, or at either end of one, it is a coordinate level whose coordinates are all 0, one
# per entry of the run, which keeps the run's coordinates sorted and distinct.  Next to a
# singleton level, a tensor is rebuilt over its stored coordinates as coordinate levels,
# as the squeeze does for a hierarchy :func:`_drop_level` does not cover.


def unsqueeze(operand: Any, mode: int) -> Any:
    """``operand`` with a mode of extent 1 at logical position ``mode`` (``0`` to its
    rank), over the same values in the same order.  A torch tensor is torch's own
    ``unsqueeze``; an STensor's values keep their history, unchanged; a ``TensorSpec``
    becomes the spec of the STensor result."""

    if isinstance(operand, torch.Tensor):
        return operand.unsqueeze(mode)
    if isinstance(operand, TensorSpec):
        layout = _unsqueezed_layout(operand.metadata.layout, None, mode)[0]
        return TensorSpec(
            layout.format,
            layout.logical_shape,
            dtype=operand.metadata.dtype,
            device=operand.metadata.device,
            mode_order=list(layout.permutation),
            index_dtype=layout.index_dtype,
            name=operand.metadata.name,
        )
    if _grad.history(operand) is not None:
        return _grad.converted(operand, _unsqueezed_stensor, (mode,), {}, identity=True)
    return _unsqueezed_stensor(operand, mode)


def _unsqueezed_layout(
    layout: TensorLayout, arrays: _Arrays, mode: int
) -> Tuple[TensorLayout, _Arrays]:
    """``layout`` with a mode of extent 1 at logical position ``mode``, and its index
    arrays (None for a spec): the new level placed and typed as the note above says, or,
    next to a singleton level or a coordinate level outside the leading run, every level
    a coordinate level (the arrays are then rebuilt by the caller from the stored
    coordinates, and come back as None)."""

    if layout.format.level_map is not None:
        # A blocked layout: the new dimension is stored whole by a new first level of
        # extent 1, which changes no position below it.
        tensor_format, coordinate = _blocked.with_leading_dimension(layout.format, mode)
        if arrays is not None:
            arrays = list(arrays)
            if coordinate:
                count = arrays[0][0].numel()
                arrays.insert(0, [torch.zeros(count, dtype=layout.index_dtype)])
            else:
                arrays.insert(0, [])
        logical = list(layout.logical_shape)
        logical.insert(mode, 1)
        return (
            TensorLayout.from_logical_shape(
                logical, tensor_format, None, layout.index_dtype
            ),
            arrays,
        )
    kinds = list(layout.format.level_types)
    permutation = list(layout.permutation)
    level = sum(1 for old in permutation if old < mode)
    above = kinds[level - 1] if level > 0 else None
    below = kinds[level] if level < len(kinds) else None
    order = [old + 1 if old >= mode else old for old in permutation]
    order.insert(level, mode)
    logical = list(layout.logical_shape)
    logical.insert(mode, 1)
    run = _coordinate_run(kinds)
    in_run = run > 0 and level <= run
    if LevelType.SINGLETON in (above, below) or (
        LevelType.COORDINATE in (above, below) and not in_run
    ):
        tensor_format = TensorFormat([LevelFormat(LevelType.COORDINATE)] * len(order))
        rebuilt = TensorLayout.from_logical_shape(
            logical, tensor_format, order, layout.index_dtype
        )
        return rebuilt, None
    level_formats = list(layout.format.get_level_formats())
    if in_run:
        level_formats.insert(level, LevelFormat(LevelType.COORDINATE))
        if arrays is not None:
            beside = level if below == LevelType.COORDINATE else level - 1
            count = arrays[beside][0].numel()
            arrays = list(arrays)
            arrays.insert(level, [torch.zeros(count, dtype=layout.index_dtype)])
    else:
        level_formats.insert(level, LevelFormat(LevelType.DENSE))
        if arrays is not None:
            arrays = list(arrays)
            arrays.insert(level, [])
    inserted = TensorLayout.from_logical_shape(
        logical, TensorFormat(level_formats), order, layout.index_dtype
    )
    return inserted, arrays


def _unsqueezed_stensor(operand: STensor, mode: int) -> STensor:
    """An STensor with a mode of extent 1 at ``mode``, over the same values in the same
    order (:func:`_unsqueezed_layout`)."""

    storage = operand._storage
    layout = storage.layout
    values = storage._value
    arrays: _Arrays = [list(level_arrays) for level_arrays in storage._mode_indices]
    inserted, arrays = _unsqueezed_layout(layout, arrays, mode)
    if arrays is None:
        coordinates = stored_coordinates(layout, storage._mode_indices, values.numel())
        by_mode = {old: coordinates[at] for at, old in enumerate(layout.permutation)}
        zeros = torch.zeros(values.numel(), dtype=layout.index_dtype)
        arrays = [
            [
                (
                    zeros
                    if new == mode
                    else by_mode[new - 1 if new > mode else new].to(layout.index_dtype)
                )
            ]
            for new in inserted.permutation
        ]
    mode_indices = tuple(
        tuple(array.contiguous() for array in level_arrays) for level_arrays in arrays
    )
    built = SparseStorage(
        inserted,
        values,
        _trusted_index=True,
        _audited_index=(
            inserted.format,
            mode_indices,
            inserted.permutation,
            inserted.index_dtype,
        ),
    )
    metadata = TensorMetadata._from_owned_layout(
        operand._metadata.name,
        built._value.dtype,
        built._value.device,
        inserted,
        False,
    )
    return STensor._from_validated(metadata, built)


def _squeezed_coo(operand: torch.Tensor, modes: Tuple[int, ...]) -> torch.Tensor:
    """A torch COO tensor without ``modes``: a sparse mode's index row dropped, a dense
    mode's axis of the values removed.  The values are the operand's own."""

    sparse_dim = operand.sparse_dim()
    indices = operand._indices()
    values = operand._values()
    sparse_kept = [d for d in range(sparse_dim) if d not in modes]
    dense_removed = tuple(1 + d - sparse_dim for d in modes if d >= sparse_dim)
    if dense_removed:
        values = values.squeeze(dense_removed)
    shape = [extent for d, extent in enumerate(operand.shape) if d not in modes]
    if len(sparse_kept) != sparse_dim:
        indices = indices[sparse_kept]
    return torch.sparse_coo_tensor(
        indices,
        values,
        shape,
        dtype=operand.dtype,
        device=operand.device,
        is_coalesced=operand.is_coalesced(),
    )


class _SqueezedCOO(torch.autograd.Function):
    """:func:`_squeezed_coo` recorded: the gradient of the operand is the gradient of
    the squeezed tensor with the modes put back, in whatever layout it arrives (dense,
    or sparse COO), so the operand gets the gradient it gets without broadcasting."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, operand: torch.Tensor, modes: Tuple[int, ...]
    ) -> torch.Tensor:
        ctx.modes = modes
        return _squeezed_coo(operand.detach(), modes)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> Tuple[Any, ...]:  # type: ignore[override]
        for mode in sorted(ctx.modes):
            grad = grad.unsqueeze(mode)
        return grad, None


def _squeezed_compressed(operand: torch.Tensor, modes: Tuple[int, ...]) -> torch.Tensor:
    """A two-dimensional torch CSR or CSC matrix without its ``modes`` (each of extent
    1), over its values in their order: without one mode, the one-dimensional torch COO
    tensor whose coordinates are those of its one compressed segment when the mode is the
    outer one, else each entry's segment; without both, the dense scalar its at most one
    value is (summed, since torch does not require a segment's coordinates distinct)."""

    values = operand.values()
    if len(modes) == 2:
        return values.sum().reshape(())
    mode = modes[0]
    rows, columns = operand.shape
    if operand.layout == torch.sparse_csr:
        segments, inner, outer_mode = operand.crow_indices(), operand.col_indices(), 0
    else:
        segments, inner, outer_mode = operand.ccol_indices(), operand.row_indices(), 1
    if mode == outer_mode:
        coordinates = inner.long()
    else:
        counts = (segments[1:] - segments[:-1]).long()
        coordinates = torch.repeat_interleave(
            torch.arange(counts.numel(), device=segments.device), counts
        )
    # torch does not require a compressed segment's coordinates sorted and distinct.
    coalesced = coordinates.numel() < 2 or bool(
        (coordinates[1:] > coordinates[:-1]).all()
    )
    return torch.sparse_coo_tensor(
        coordinates.unsqueeze(0),
        values,
        (columns,) if mode == 0 else (rows,),
        dtype=operand.dtype,
        device=operand.device,
        is_coalesced=coalesced,
    )


class _SqueezedCompressed(torch.autograd.Function):
    """:func:`_squeezed_compressed` recorded: the operand's gradient is the squeezed
    tensor's with the modes put back, in the operand's layout for CSR, and dense for
    CSC, since torch's autograd engine accepts no CSC gradient for a CSC leaf
    (``einsum_grad``'s module note); a dense gradient stays dense."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, operand: torch.Tensor, modes: Tuple[int, ...]
    ) -> torch.Tensor:
        ctx.modes = modes
        ctx.operand_layout = operand.layout
        return _squeezed_compressed(operand.detach(), modes)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> Tuple[Any, ...]:  # type: ignore[override]
        if len(ctx.modes) == 2:
            grad = grad.reshape(1, 1)
            if ctx.operand_layout == torch.sparse_csr:
                grad = grad.to_sparse_csr()
            return grad, None
        grad = grad.unsqueeze(ctx.modes[0])
        if grad.layout != torch.strided:
            if ctx.operand_layout == torch.sparse_csr:
                grad = grad.to_sparse_csr()
            else:
                grad = grad.to_dense()
        return grad, None
