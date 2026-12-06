"""Dimension-to-level maps: which digit of which dimension each storage level stores.

A dimension split into blocks is written in a mixed-radix representation. With block
sizes ``b_1, ..., b_m`` (outermost first) a coordinate ``x`` has the digits

    floor(x / s_0),  floor(x / s_1) mod b_1,  ...,  x mod b_m,      s_q = b_{q+1} ... b_m

and the digits determine ``x = sum_q s_q * digit_q``. A level map assigns every digit of
every dimension to one storage level, and each level stores one digit. BSR with ``r x c``
blocks is the map ``(i, j) -> (i // r, j // c, i % r, j % c)``, stored with the level
types dense, compressed, dense, dense. A map without block sizes is a permutation of the
dimensions: the mode order Scorch has always had.

The tensor in level space has one mode per level. Its extents are ``ceil(n / s_0)`` for
the outermost digit of a dimension of extent ``n`` and ``b_q`` for every other digit, so
when ``n`` is not a multiple of ``s_0`` the last block holds positions past the shape:
padding, which a blocked tensor stores as zero and never treats as an entry.

This is the encoding of MLIR's sparse tensor dialect (``map = (i, j) -> (i floordiv 2 :
dense, ...)``). The text form here uses Python's ``//`` and ``%`` and accepts MLIR's
``floordiv`` and ``mod``.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import torch  # noqa: F401  -- loads libtorch, which scorch_ops links against
import scorch_ops as _native  # type: ignore[import-not-found,import-untyped]

from ..exceptions import (
    ScorchFrozenInstanceError,
    TensorFormatError,
    TensorLayoutError,
    TensorTypeError,
)

#: One digit: (dimension, divisor, modulus). The level stores floor(x / divisor), reduced
#: modulo ``modulus``; a modulus of 0 marks the outermost digit of its dimension, which is
#: not reduced.
Digit = Tuple[int, int, int]

if TYPE_CHECKING:
    _LevelMapFields = object

    def _seal(obj: object, *values: object) -> bool:
        """``scorch_ops._seal``: set every field of ``obj`` once."""
        return False

else:
    _LevelMapFields = _native._sealed_type(
        "LevelMapFields", ("_dimension_count", "_digits")
    )
    _seal = _native._seal
_MAP_DIMENSIONS = _LevelMapFields.__dict__["_dimension_count"]
_MAP_DIGITS = _LevelMapFields.__dict__["_digits"]


def _exact_int(value: object, what: str) -> int:
    if type(value) is int:
        return value
    if type(value) is bool or not issubclass(type(value), int):
        raise TensorTypeError(
            f"{what} must be an integer", code="level_map_type_invalid"
        )
    return int.__int__(value)  # type: ignore[arg-type]


def _check_digits(dimension_count: int, digits: Tuple[Digit, ...]) -> None:
    """Raise unless the digits split every dimension exactly once (a mixed radix)."""
    per_dimension: Dict[int, List[Digit]] = {d: [] for d in range(dimension_count)}
    for level, (dimension, divisor, modulus) in enumerate(digits):
        if not 0 <= dimension < dimension_count:
            raise TensorFormatError(
                f"level {level} stores dimension {dimension}, outside "
                f"range({dimension_count})",
                code="level_map_dimension_out_of_range",
            )
        if divisor < 1:
            raise TensorFormatError(
                f"level {level} divides by {divisor}; a divisor must be at least 1",
                code="level_map_divisor_invalid",
            )
        if modulus == 1:
            raise TensorFormatError(
                f"level {level} has extent 1; leave the level out",
                code="level_map_extent_one",
            )
        if modulus < 0:
            raise TensorFormatError(
                f"level {level} has modulus {modulus}; a modulus must be at least 2",
                code="level_map_divisor_invalid",
            )
        per_dimension[dimension].append((dimension, divisor, modulus))
    for dimension, found in per_dimension.items():
        if not found:
            raise TensorFormatError(
                f"no level stores dimension {dimension}",
                code="level_map_dimension_missing",
            )
        found.sort(key=lambda digit: digit[1])
        if found[0][1] != 1:
            raise TensorFormatError(
                f"no level stores dimension {dimension} modulo {found[0][1]}: the "
                f"positions inside its finest blocks have no level",
                code="level_map_digits_not_a_split",
            )
        for (_, divisor, modulus), (_, next_divisor, _) in zip(found, found[1:]):
            if divisor == next_divisor:
                raise TensorFormatError(
                    f"two levels store the same digit of dimension {dimension}",
                    code="level_map_digit_repeated",
                )
            if modulus == 0:
                raise TensorFormatError(
                    f"dimension {dimension} has two unbounded digits; every digit but "
                    f"the outermost needs a modulus",
                    code="level_map_digits_not_a_split",
                )
            if next_divisor != divisor * modulus:
                raise TensorFormatError(
                    f"the digits of dimension {dimension} do not split it exactly: a "
                    f"digit with divisor {divisor} and modulus {modulus} must be "
                    f"followed by divisor {divisor * modulus}, not {next_divisor}",
                    code="level_map_digits_not_a_split",
                )
        if found[-1][2] != 0:
            raise TensorFormatError(
                f"the outermost digit of dimension {dimension} must not be reduced "
                f"modulo {found[-1][2]}",
                code="level_map_digits_not_a_split",
            )


@dataclass(frozen=True, init=False)
class LevelMap(_LevelMapFields):
    """Which digit of which dimension each storage level stores.

    Parameters
    ----------
    dimension_count : int
        The tensor's order.
    digits : sequence of (dimension, divisor, modulus)
        One triple per level, outermost level first. The level stores
        ``floor(x[dimension] / divisor) % modulus``, or ``floor(x[dimension] / divisor)``
        when ``modulus`` is 0 (the outermost digit of the dimension). The digits of each
        dimension must form an exact split: divisors 1, b_m, b_m b_{m-1}, ... with each
        modulus the ratio to the next divisor.

    Raises
    ------
    TensorFormatError
        If the digits do not split every dimension exactly once.

    Examples
    --------
    >>> from scorch import LevelMap
    >>> bsr = LevelMap(2, [(0, 2, 0), (1, 3, 0), (0, 1, 2), (1, 1, 3)])
    >>> bsr.block_sizes(0), bsr.block_sizes(1)
    ((2,), (3,))
    >>> bsr.level_extents((4, 6))
    (2, 2, 2, 3)
    """

    __slots__ = ()
    _dimension_count: int
    _digits: Tuple[Digit, ...]

    def __init__(self, dimension_count: int, digits: Sequence[Sequence[int]]) -> None:
        count = _exact_int(dimension_count, "dimension_count")
        if count < 0:
            raise TensorFormatError(
                "dimension_count must not be negative", code="level_map_type_invalid"
            )
        if isinstance(digits, (str, bytes)) or not isinstance(digits, Sequence):
            raise TensorTypeError(
                "digits must be a sequence of (dimension, divisor, modulus)",
                code="level_map_type_invalid",
            )
        owned: List[Digit] = []
        for digit in digits:
            if isinstance(digit, (str, bytes)) or not isinstance(digit, Sequence):
                raise TensorTypeError(
                    "each digit must be (dimension, divisor, modulus)",
                    code="level_map_type_invalid",
                )
            if len(digit) != 3:
                raise TensorTypeError(
                    "each digit must be (dimension, divisor, modulus)",
                    code="level_map_type_invalid",
                )
            owned.append(
                (
                    _exact_int(digit[0], "a digit's dimension"),
                    _exact_int(digit[1], "a digit's divisor"),
                    _exact_int(digit[2], "a digit's modulus"),
                )
            )
        frozen = tuple(owned)
        _check_digits(count, frozen)
        if not _seal(self, count, frozen):
            raise ScorchFrozenInstanceError(
                "cannot assign to field '_dimension_count'",
                code="value_object_already_sealed",
            )

    # ----------------------------------------------------------------- construction
    @classmethod
    def identity(cls, dimension_count: int) -> "LevelMap":
        """The map of an unblocked tensor stored in its own mode order."""
        return cls(dimension_count, [(d, 1, 0) for d in range(dimension_count)])

    @classmethod
    def from_permutation(cls, permutation: Sequence[int]) -> "LevelMap":
        """The map whose level ``k`` stores dimension ``permutation[k]`` whole."""
        order = [_exact_int(mode, "a permutation entry") for mode in permutation]
        return cls(len(order), [(d, 1, 0) for d in order])

    @classmethod
    def blocked(
        cls,
        block_shape: Sequence[int],
        *,
        outer_order: Optional[Sequence[int]] = None,
        inner_order: Optional[Sequence[int]] = None,
    ) -> "LevelMap":
        """Blocks of ``block_shape``: the block coordinates first, in ``outer_order``,
        then the positions inside a block, in ``inner_order``.

        Both orders default to the dimensions in order, so the default is a row-major
        order of the blocks and of the positions inside each block. A block size of 1
        splits nothing: that dimension has no level inside the block.
        """
        shape = [_exact_int(size, "a block size") for size in block_shape]
        count = len(shape)
        if any(size < 1 for size in shape):
            raise TensorFormatError(
                f"block sizes must be positive, got {tuple(shape)}",
                code="block_size_invalid",
            )
        outer = list(range(count)) if outer_order is None else list(outer_order)
        inner = list(range(count)) if inner_order is None else list(inner_order)
        for order, what in ((outer, "outer_order"), (inner, "inner_order")):
            if sorted(order) != list(range(count)):
                raise TensorFormatError(
                    f"{what} must be a permutation of range({count}), got {order}",
                    code="level_map_order_invalid",
                )
        digits: List[Digit] = [(d, shape[d], 0) for d in outer]
        digits += [(d, 1, shape[d]) for d in inner if shape[d] > 1]
        return cls(count, digits)

    # -------------------------------------------------------------------- reading
    @property
    def dimension_count(self) -> int:
        """The tensor's order."""
        return self._dimension_count

    @property
    def level_count(self) -> int:
        """The number of storage levels."""
        return len(self._digits)

    @property
    def digits(self) -> Tuple[Digit, ...]:
        """One (dimension, divisor, modulus) per level, outermost level first."""
        return self._digits

    @property
    def is_blocked(self) -> bool:
        """Whether some dimension is split into blocks."""
        return len(self._digits) != self._dimension_count

    @property
    def is_identity(self) -> bool:
        """Whether level ``k`` stores dimension ``k`` whole, for every ``k``."""
        return not self.is_blocked and all(
            digit[0] == level for level, digit in enumerate(self._digits)
        )

    @property
    def permutation(self) -> Tuple[int, ...]:
        """The dimension each level stores, for a map without blocks."""
        if self.is_blocked:
            raise TensorLayoutError(
                "a blocked level map is not a permutation of the dimensions",
                code="level_map_blocked_not_a_permutation",
            )
        return tuple(digit[0] for digit in self._digits)

    def block_sizes(self, dimension: int) -> Tuple[int, ...]:
        """The block sizes of ``dimension``, outermost first; empty when it is whole."""
        moduli = sorted(
            (digit for digit in self._digits if digit[0] == dimension and digit[2]),
            key=lambda digit: -digit[1],
        )
        return tuple(digit[2] for digit in moduli)

    def block_shape(self) -> Tuple[int, ...]:
        """The extent of the outermost block of each dimension (1 when it is whole)."""
        return tuple(self.outer_stride(d) for d in range(self._dimension_count))

    def outer_stride(self, dimension: int) -> int:
        """The divisor of ``dimension``'s outermost digit: the size of its blocks."""
        for digit in self._digits:
            if digit[0] == dimension and digit[2] == 0:
                return digit[1]
        raise TensorLayoutError(
            f"dimension {dimension} is outside the map",
            code="level_map_dimension_out_of_range",
        )

    def level_extents(self, shape: Sequence[int]) -> Tuple[int, ...]:
        """The extent of every level for a tensor of ``shape``."""
        if len(shape) != self._dimension_count:
            raise TensorLayoutError(
                f"shape {tuple(shape)} has {len(shape)} dimensions, the map "
                f"{self._dimension_count}",
                code="format_rank_mismatch",
            )
        return tuple(
            modulus if modulus else -(-int(shape[dimension]) // divisor)
            for dimension, divisor, modulus in self._digits
        )

    def padded_shape(self, shape: Sequence[int]) -> Tuple[int, ...]:
        """``shape`` rounded up to whole blocks."""
        return tuple(
            -(-int(extent) // self.outer_stride(d)) * self.outer_stride(d)
            for d, extent in enumerate(shape)
        )

    def has_padding(self, shape: Sequence[int]) -> bool:
        """Whether the last block of some dimension extends past ``shape``."""
        return self.padded_shape(shape) != tuple(int(extent) for extent in shape)

    def level_coordinates(self, coordinates: torch.Tensor) -> torch.Tensor:
        """The level coordinates (``n x levels``) of coordinates given as ``n x dims``."""
        columns = []
        for dimension, divisor, modulus in self._digits:
            column = coordinates[:, dimension]
            if divisor != 1:
                column = torch.div(column, divisor, rounding_mode="floor")
            if modulus:
                column = torch.remainder(column, modulus)
            columns.append(column)
        if not columns:
            return coordinates.new_zeros((coordinates.shape[0], 0))
        return torch.stack(columns, dim=1)

    def dimension_coordinates(self, level_coordinates: torch.Tensor) -> torch.Tensor:
        """The coordinates (``n x dims``) of level coordinates given as ``n x levels``."""
        result = level_coordinates.new_zeros(
            (level_coordinates.shape[0], self._dimension_count)
        )
        for level, (dimension, divisor, _) in enumerate(self._digits):
            result[:, dimension] += level_coordinates[:, level] * divisor
        return result

    def permute_dimensions(self, permutation: Sequence[int]) -> "LevelMap":
        """The map of the same storage seen through ``tensor.permute(*permutation)``.

        The arrays do not change: new dimension ``k`` is old dimension
        ``permutation[k]``, so each digit is relabeled.
        """
        order = [_exact_int(mode, "a permutation entry") for mode in permutation]
        if sorted(order) != list(range(self._dimension_count)):
            raise TensorLayoutError(
                f"{order} is not a permutation of range({self._dimension_count})",
                code="mode_order_not_permutation",
            )
        new_of_old = [0] * self._dimension_count
        for new, old in enumerate(order):
            new_of_old[old] = new
        return LevelMap(
            self._dimension_count,
            [(new_of_old[d], divisor, modulus) for d, divisor, modulus in self._digits],
        )

    # ---------------------------------------------------------------------- text
    def expression(self, level: int, names: Optional[Sequence[str]] = None) -> str:
        """The text of one level's digit, such as ``d0 // 2`` or ``d1 % 3``."""
        dimension, divisor, modulus = self._digits[level]
        name = names[dimension] if names is not None else f"d{dimension}"
        text = name if divisor == 1 else f"{name} // {divisor}"
        return text if not modulus else f"{text} % {modulus}"

    def text(self, level_texts: Sequence[str]) -> str:
        """The map in text form, with a level type text per level."""
        names = [f"d{d}" for d in range(self._dimension_count)]
        levels = ", ".join(
            f"{self.expression(level, names)} : {kind}"
            for level, kind in enumerate(level_texts)
        )
        return f"({', '.join(names)}) -> ({levels})"

    def __str__(self) -> str:
        names = [f"d{d}" for d in range(self._dimension_count)]
        levels = ", ".join(self.expression(k, names) for k in range(self.level_count))
        return f"({', '.join(names)}) -> ({levels})"

    def __repr__(self) -> str:
        return f"LevelMap({self._dimension_count}, {list(self._digits)})"

    def to_dict(self) -> Dict[str, Any]:
        """A JSON-compatible form; ``from_dict`` reads it back."""
        return {
            "dimensions": self._dimension_count,
            "digits": [list(digit) for digit in self._digits],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "LevelMap":
        try:
            return cls(data["dimensions"], data["digits"])
        except (TensorFormatError, TensorTypeError):
            raise
        except Exception as error:
            raise TensorFormatError(
                "serialized level map is malformed", code="level_map_malformed"
            ) from error

    def __reduce__(self):
        return (LevelMap, (self._dimension_count, self._digits))


def owned_level_map(level_map: object) -> LevelMap:
    """An exact ``LevelMap`` with the fields of ``level_map``, rebuilt from the base's
    own descriptors when it is a subclass, so that no retained map runs caller code."""
    if type(level_map) is LevelMap:
        return level_map  # type: ignore[return-value]
    try:
        is_map = issubclass(type(level_map), LevelMap)
    except TypeError:
        is_map = False
    if not is_map:
        raise TensorTypeError(
            "level_map must be a LevelMap", code="level_map_type_invalid"
        )
    try:
        count = _MAP_DIMENSIONS.__get__(level_map)
        digits = _MAP_DIGITS.__get__(level_map)
    except AttributeError:
        raise TensorFormatError(
            "level map has malformed stored state", code="value_object_state_corrupt"
        ) from None
    return LevelMap(count, digits)


# ---------------------------------------------------------------------------- parsing
_EXPRESSION = re.compile(r"^\(?([A-Za-z_]\w*)(?://(\d+))?\)?(?:%(\d+))?$")
_MAP_TEXT = re.compile(r"^\(([^()]*)\)\s*->\s*\((.*)\)$", re.S)


def is_level_map_text(text: str) -> bool:
    """Whether a format string is written as a level map (it contains ``->``)."""
    return "->" in text


def _split_top(text: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    current = ""
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if char == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += char
    if current.strip():
        parts.append(current)
    return [part.strip() for part in parts]


def parse_level_map_text(text: str) -> Tuple[LevelMap, Tuple[str, ...]]:
    """Parse ``(i, j) -> (i // 2 : dense, ...)`` into a map and the level type names.

    Level expressions are ``v``, ``v // a``, ``v % b`` and ``v // a % b`` (also written
    ``(v // a) % b``, or with MLIR's ``floordiv`` and ``mod``).
    """
    match = _MAP_TEXT.match(" ".join(text.split()))
    if match is None:
        raise TensorFormatError(
            f"cannot read the level map {text!r}: write (i, j) -> (expression : type, ...)",
            code="level_map_syntax_invalid",
        )
    names = [name.strip() for name in match.group(1).split(",") if name.strip()]
    if not names:
        raise TensorFormatError(
            "a level map must name at least one dimension",
            code="level_map_syntax_invalid",
        )
    if len(set(names)) != len(names) or any(
        not re.match(r"^[A-Za-z_]\w*$", name) for name in names
    ):
        raise TensorFormatError(
            f"the dimensions {names} must be distinct names",
            code="level_map_syntax_invalid",
        )
    digits: List[Digit] = []
    kinds: List[str] = []
    for level, part in enumerate(_split_top(match.group(2))):
        colon = part.rfind(":")
        if colon < 0:
            raise TensorFormatError(
                f"level {level} ({part!r}) has no level type: write '{part} : dense'",
                code="level_map_syntax_invalid",
            )
        kinds.append(part[colon + 1 :].strip())
        source = part[:colon]
        compact = re.sub(r"\bfloordiv\b", "//", source)
        compact = re.sub(r"\bmod\b", "%", compact)
        compact = "".join(compact.split())
        found = _EXPRESSION.match(compact)
        if found is None:
            raise TensorFormatError(
                f"cannot read level {level} ({source.strip()!r}): write v, v // a, v % b "
                f"or v // a % b",
                code="level_map_syntax_invalid",
            )
        name, divisor_text, modulus_text = found.groups()
        if name not in names:
            raise TensorFormatError(
                f"level {level} uses {name!r}, which is not one of {names}",
                code="level_map_dimension_unknown",
            )
        if divisor_text is not None and int(divisor_text) == 1:
            raise TensorFormatError(
                f"level {level} divides by 1; write {name}",
                code="level_map_divisor_invalid",
            )
        digits.append(
            (
                names.index(name),
                1 if divisor_text is None else int(divisor_text),
                0 if modulus_text is None else int(modulus_text),
            )
        )
    if not digits:
        raise TensorFormatError(
            "a level map must have at least one level", code="level_map_syntax_invalid"
        )
    return LevelMap(len(names), digits), tuple(kinds)
