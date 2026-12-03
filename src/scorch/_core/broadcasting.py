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

A label that broadcasts becomes one the compiler computes without broadcasting.  Where
an operand holds it with extent 1 against ``n``, the operand stops carrying it, in one
of two ways:

- **The mode is squeezed**: the operand is the same values without that mode, and its
  term loses the label.  This is the index-notation meaning of broadcasting (an operand
  constant along an index is one that does not carry it), and the kernel it gives has
  no loop for the mode.  It is used where removing the mode moves no value: a strided
  torch tensor (a view), a torch COO tensor (its index row is dropped, its values kept),
  an STensor or ``TensorSpec`` mode stored at a dense level, or at a coordinate level of
  the leading run of coordinate levels (COO) when another level of that run is kept.
- **The mode takes a label of its own**: a letter no term uses, in that operand alone,
  so the product sums over the mode's one coordinate, which is the broadcast exactly,
  with no copy of the operand.  It is ``scorch.matmul``'s rule for batch modes
  (``matmul_rules``), and the derivative of a label private to one operand is the
  broadcast's: the gradient summed over the mode.  Every other operand mode takes it: a
  torch CSR or CSC tensor, and an STensor mode stored at a compressed level, where
  removing the mode would move values.  The kernel it gives is correct and loops over
  the mode once; with a sparse result it measured 2-5x slower than the squeezed form on
  an M5 (``~/.cache/scorch-codex/broadcasting/probes/probe_private_label.out``).

The derivative needs nothing more: a squeezed torch tensor carries torch's history (a
view, or ``_SqueezedCOO`` below for a COO tensor, whose gradient is the operand's own
gradient with the mode put back), a squeezed STensor its values' history unchanged, and
``einsum_grad`` differentiates the rewritten program as written.

The rewrite runs for the calls that need it and costs nothing for the others:
``ops._einsum_compiled`` hands a call to :func:`normalized_call` only when the checks
that read an expression in the compiler's form refuse it (the same checks, unchanged,
then refuse what torch refuses too), and its derivative path asks first.
"""

from __future__ import annotations

import string
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import torch

from . import stensor_grad as _grad
from ..exceptions import (
    EinsumEllipsisError,
    EinsumExpressionError,
    EinsumLabelSpaceError,
    EinsumOperandCountError,
    EinsumSublistError,
    OperandRankMismatchError,
)
from .format import LevelType, TensorFormat
from .layout import TensorLayout, TensorMetadata, TensorSpec
from .stensor import STensor
from .storage import SparseStorage

#: torch.einsum's subscripts in its order: a sublist's integer ``s`` is
#: ``SUBSCRIPTS[s]``, and an implicit result lists its labels in this order.
SUBSCRIPTS = string.ascii_uppercase + string.ascii_lowercase
_ELLIPSIS = "..."


# -- the forms of a call -----------------------------------------------------------------


def string_form(expression: Any, tensors: Tuple[Any, ...]) -> Tuple[str, Tuple[Any, ...]]:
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
    ``"."`` that is not part of exactly one ``"..."`` is refused, as torch refuses it."""

    count = term.count(_ELLIPSIS)
    if count > 1 or term.replace(_ELLIPSIS, "", 1).count(".") or (
        count == 0 and "." in term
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
    parts = [_split_ellipsis(term, f"operand {k}'s term") for k, term in enumerate(terms)]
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


def _squeezable_modes(operand: Any, modes: Sequence[int]) -> Set[int]:
    """Which of ``modes`` (each of extent 1) leave ``operand`` without moving a value:
    see the module docstring."""

    if isinstance(operand, torch.Tensor):
        if operand.layout == torch.strided:
            return set(modes)
        if operand.layout == torch.sparse_coo:
            # A sparse mode drops its index row; a dense (hybrid) mode its values'
            # axis.  Either way no value moves.
            return set(modes)
        return set()
    if isinstance(operand, STensor):
        layout = operand._storage.layout
    elif isinstance(operand, TensorSpec):
        layout = operand.metadata.layout
    else:
        return set()
    level_types = layout.format.level_types
    permutation = list(layout.permutation)
    run = 0
    while run < len(level_types) and level_types[run] == LevelType.COORDINATE:
        run += 1
    squeezable: Set[int] = set()
    coordinate_kept = run
    for mode in sorted(modes, key=permutation.index):
        level = permutation.index(mode)
        kind = level_types[level]
        if kind == LevelType.DENSE:
            squeezable.add(mode)
        elif kind == LevelType.COORDINATE and level < run and coordinate_kept > 1:
            squeezable.add(mode)
            coordinate_kept -= 1
    return squeezable


def broadcast(expression: str, operands: Tuple[Any, ...]) -> Tuple[str, Tuple[Any, ...]]:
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
    fresh: Optional[Iterator[str]] = None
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
        squeezed = _squeezable_modes(operand, broadcast_modes)
        letters = list(term)
        for mode in broadcast_modes:
            if mode not in squeezed:
                if fresh is None:
                    fresh = _fresh_labels(expression, 0)
                try:
                    letters[mode] = next(fresh)
                except StopIteration:
                    raise EinsumLabelSpaceError(
                        "einsum: a broadcast mode needs a label of its own, and the "
                        "expression leaves none of the 52 ASCII letters unused"
                    ) from None
        if squeezed:
            operand = squeeze(operand, sorted(squeezed))
            letters = [
                letter for mode, letter in enumerate(letters) if mode not in squeezed
            ]
        new_terms.append("".join(letters))
        new_operands.append(operand)
    if fresh is None and all(a is b for a, b in zip(new_operands, operands)):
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
    explicit = explicit_expression(text, [len(shape) for shape in shapes if shape is not None])
    rewritten, new_operands = broadcast(explicit, operands)
    if (
        isinstance(expression, str)
        and rewritten == expression
        and not (len(tensors) == 1 and isinstance(tensors[0], (list, tuple)))
        and all(a is b for a, b in zip(new_operands, tensors))
    ):
        return None
    return rewritten, new_operands


# -- squeezing a mode that moves no value ------------------------------------------------


def squeeze(operand: Any, modes: Sequence[int]) -> Any:
    """``operand`` without its ``modes`` (logical, each of extent 1, each one
    :func:`_squeezable_modes` admits), over the same values."""

    if not modes:
        return operand
    if isinstance(operand, torch.Tensor):
        if operand.layout == torch.strided:
            return operand.squeeze(tuple(modes))
        if operand.requires_grad and torch.is_grad_enabled():
            return _SqueezedCOO.apply(operand, tuple(modes))
        return _squeezed_coo(operand, tuple(modes))
    if isinstance(operand, TensorSpec):
        return _squeezed_spec(operand, modes)
    if _grad.AUTOGRAD_VALUES in operand.__dict__:
        return _grad.converted(
            operand, _squeezed_stensor, (tuple(modes),), {}, identity=True
        )
    return _squeezed_stensor(operand, tuple(modes))


def _squeezed_layout(layout: TensorLayout, modes: Sequence[int]) -> Tuple[TensorLayout, List[int]]:
    """``layout`` without the logical ``modes``, and the storage levels removed."""

    removed = set(modes)
    permutation = list(layout.permutation)
    levels = [permutation.index(mode) for mode in removed]
    kept_levels = [level for level in range(len(permutation)) if level not in levels]
    logical = [
        extent for mode, extent in enumerate(layout.logical_shape) if mode not in removed
    ]
    new_permutation = [
        permutation[level] - sum(1 for mode in removed if mode < permutation[level])
        for level in kept_levels
    ]
    level_formats = layout.format.get_level_formats()
    tensor_format = TensorFormat([level_formats[level] for level in kept_levels])
    squeezed = TensorLayout.from_logical_shape(
        logical, tensor_format, new_permutation, layout.index_dtype
    )
    return squeezed, sorted(levels)


def _squeezed_stensor(operand: STensor, modes: Tuple[int, ...]) -> STensor:
    """An STensor without ``modes``, over the same index arrays and values: a dense
    level of extent 1 has none, and a coordinate level of a leading run has one array,
    whose every entry is 0, so dropping either moves no value and keeps every other
    level's positions."""

    storage = operand._storage
    layout, removed = _squeezed_layout(storage.layout, modes)
    mode_indices = tuple(
        arrays for level, arrays in enumerate(storage._mode_indices) if level not in removed
    )
    built = SparseStorage(
        layout,
        storage._value,
        _trusted_index=True,
        _audited_index=(
            layout.format,
            mode_indices,
            layout.permutation,
            layout.index_dtype,
        ),
    )
    metadata = TensorMetadata._from_owned_layout(
        operand._metadata.name,
        built._value.dtype,
        built._value.device,
        layout,
        False,
    )
    return STensor._from_validated(metadata, built)


def _squeezed_spec(spec: TensorSpec, modes: Sequence[int]) -> TensorSpec:
    """A compile-only description of :func:`_squeezed_stensor`'s result."""

    layout, _ = _squeezed_layout(spec.metadata.layout, modes)
    return TensorSpec(
        layout.format,
        layout.logical_shape,
        dtype=spec.metadata.dtype,
        device=spec.metadata.device,
        mode_order=list(layout.permutation),
        index_dtype=layout.index_dtype,
        name=spec.metadata.name,
    )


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
