from __future__ import annotations

from array import array as _Array
from collections import deque as _Deque
from collections.abc import Mapping as _AbcMapping, Sequence
from dataclasses import dataclass
from enum import Enum
import json

# Mapping/Sequence come from collections.abc, not typing: these are used for
# runtime isinstance checks on a per-call path, and typing's generic aliases
# route isinstance through __subclasscheck__ at 153 ns against 73 ns for the
# abc. `from __future__ import annotations` above means the annotations that
# also use these names are never evaluated at runtime.
from collections.abc import Mapping
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
    ClassVar,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)

import torch  # noqa: F401  -- loads libtorch, which scorch_ops links against
import scorch_ops as _native  # type: ignore[import-not-found]

from ..exceptions import (
    ScorchFrozenInstanceError,
    TensorFormatError,
    TensorTypeError,
)
from .level_map import (
    LevelMap,
    is_level_map_text,
    owned_level_map,
    parse_level_map_text,
)

if TYPE_CHECKING:
    from .compiler import llir


class LevelType(Enum):
    """The level type of one stored mode.

    Scorch describes a tensor's storage as in the TACO compiler: a sequence of
    levels, one per mode in storage order, each with a level type.

    - ``DENSE`` (``"d"``): stores no coordinates. Every coordinate from 0 to the
      extent minus 1 is present, and positions are computed from coordinates.
    - ``COMPRESSED`` (``"s"``): for each position of the parent level, a ``pos``
      array gives the range of its children in a ``crd`` array of coordinates. Only
      stored entries appear. The column level of CSR is compressed.
    - ``COORDINATE`` (``"o"``): stores one coordinate per stored entry, as the
      levels of COO do.
    - ``SINGLETON`` (``"singleton"``): one coordinate per parent position. Parsed,
      but generated kernels do not support it.

    Notes
    -----
    The one-letter names are ``d``, ``s`` and ``o``; ``c`` is accepted as another
    name for compressed, as are ``"compressed"`` and ``"sparse"``. ``SINGLETON`` has
    no one-letter name.

    Examples
    --------
    >>> from scorch import LevelType
    >>> LevelType.DENSE.value
    'd'
    >>> LevelType.COMPRESSED.value
    's'

    See Also
    --------
    LevelFormat : The format of one mode.
    TensorFormat : The formats of all modes of a tensor.
    """

    DENSE = "d"
    COMPRESSED = "s"
    SINGLETON = "singleton"
    COORDINATE = "o"


# Canonical mapping from string aliases to LevelType.
_STR_TO_LEVEL_TYPE = {
    "dense": LevelType.DENSE,
    "d": LevelType.DENSE,
    "compressed": LevelType.COMPRESSED,
    "sparse": LevelType.COMPRESSED,
    "c": LevelType.COMPRESSED,
    "s": LevelType.COMPRESSED,
    "singleton": LevelType.SINGLETON,
    "single": LevelType.SINGLETON,
    "coordinate": LevelType.COORDINATE,
    "coord": LevelType.COORDINATE,
    "o": LevelType.COORDINATE,
}


# The two functions below read only a letter string, one letter per storage
# level ("d" dense, "s" compressed).  Both compilers use them: the release
# einsum's operand relayout (scorch._core.ops._einsum_operand_relayout) and the new
# compiler's operand conversion module, which imports them from here so that a
# release module never has to import that compiler's package.  (The new
# compiler's package is not named here: the neutrality suite searches release
# modules for its name.)


def stores_only_its_entries(format_letters: str) -> bool:
    """Whether a tensor in this layout stores no cell beyond the entries put in it.

    A dense level stores every cell under each stored parent.  Above every
    compressed level that adds parents with nothing under them and no entry;
    below a compressed level it adds entries.
    """

    return "sd" not in format_letters


def conversion_format(format_letters: str) -> str:
    """The layout of an operand of this layout after a conversion.

    Its own layout on the new level order when that stores only the operand's
    entries (CSR becomes CSC), and every level compressed otherwise.
    """

    if stores_only_its_entries(format_letters):
        return format_letters
    return "s" * len(format_letters)


#: The most positions a kernel's 32-bit ``int`` position addresses (csrc/native_abi.h,
#: ``kMaxIndexPosition``).
MAX_INDEX_POSITION = 2**31 - 1


def dense_prefix_unaddressable(
    format_letters: str, level_extents: Sequence[int]
) -> bool:
    """Whether the dense levels a sparse layout starts with pass a kernel's positions.

    A dense level holds one position per cell under each parent position.  So the
    dense levels above a layout's first other level hold the product of their
    extents, and a compressed level (``"s"``) under them has a position array of that
    many entries plus one; a coordinate level (``"o"``) has none.  Kernels address
    positions with a 32-bit ``int`` (csrc/native_abi.h, ``checked_dense_positions``),
    so past ``MAX_INDEX_POSITION`` no kernel reads the layout, and building it
    allocates that position array first.  This is the part of the kernels' bound that
    extents and letters decide; what the levels below store is known only from the
    arrays.  False for an all-dense layout, whose bound is its element count and is
    stated by the kernel that reads it.
    """

    positions = 1
    for letter, extent in zip(format_letters, level_extents):
        if letter != "d":
            entries = positions if letter == "o" else positions + 1
            return entries > MAX_INDEX_POSITION
        positions *= extent
    return False


def _actual_type_name(value: object) -> str:
    """Return the real type name without invoking caller-owned descriptors."""

    name = type.__dict__["__name__"].__get__(type(value), type)
    return str.__str__(name)


# ``collections.abc`` registers several concrete standard-library types
# virtually rather than by inheritance -- ``Mapping not in dict.__mro__`` and
# ``Sequence not in list.__mro__`` -- so an MRO-identity recognizer has to name
# them explicitly.  Keep the complete concrete Sequence set that the old ABC
# check accepted: some of these cannot contain valid level aliases, but
# recognition must not change which boundary reports that content error.
# Anything else must genuinely derive from the ABC; arbitrary third-party
# virtual registrations fail closed exactly like every other foreign
# lookalike here.
_MAPPING_BASES: Tuple[type, ...] = (_AbcMapping, dict, MappingProxyType)
_SEQUENCE_BASES: Tuple[type, ...] = (
    Sequence,
    list,
    tuple,
    range,
    str,
    bytes,
    bytearray,
    memoryview,
    _Deque,
    _Array,
)


def _derives_from(value_type: type, *bases: type) -> bool:
    """Whether ``value_type``'s real MRO contains any of ``bases``.

    This exists instead of ``issubclass``/``isinstance`` against the
    ``collections.abc`` ABCs.  ``ABCMeta``'s subclass check inserts the
    candidate into its positive and negative ``WeakSet`` caches, and those
    inserts call the candidate metaclass's ``__hash__`` and ``__eq__``.  A
    caller-owned metaclass therefore observed public format validation, and
    a raising one escaped it as a bare ``RuntimeError`` — including on the
    success path for a genuine ``Sequence`` subclass.

    Identity membership in the MRO, read through the base ``type``
    descriptor, answers the same question for every genuine subclass while
    running no caller-owned code.  Virtual (``register``-ed) subclasses are
    not recognized and therefore fail closed, which is exactly how this
    boundary already treats every other foreign lookalike.
    """

    try:
        mro = type.__dict__["__mro__"].__get__(value_type, type)
    except Exception:
        return False
    if type(mro) is not tuple:
        return False
    for entry in mro:
        for base in bases:
            if entry is base:
                return True
    return False


def _parse_level_type(s: str) -> LevelType:
    """Convert one canonicalized string alias to a :class:`LevelType`."""
    string_type = type(s)
    if string_type is str:
        text = s
        key = s.strip().lower()
    elif issubclass(string_type, str):
        # Bypass every subclass hook while preserving real ``str`` subclasses
        # as accepted aliases.  The base descriptors return exact strings, so
        # both lookup and any failure rendering below are callback-free.
        text = str.__str__(s)
        key = str.lower(str.strip(text))
    else:
        raise TensorTypeError(
            f"level format must be a string or LevelType, got {_actual_type_name(s)}",
            code="level_format_type_invalid",
        )
    try:
        return _STR_TO_LEVEL_TYPE[key]
    except KeyError as error:
        aliases = ", ".join(sorted(_STR_TO_LEVEL_TYPE))
        raise TensorFormatError(
            f"invalid level format {text!r}; expected one of: {aliases}",
            code="level_format_unknown",
        ) from error


# --------------------------------------------------------------------------- #
# Read-only stored state
#
# LevelFormat and TensorFormat here, and TensorLayout and TensorMetadata in layout.py, keep
# their fields in a base made by ``scorch_ops._sealed_type`` (csrc/sealed_values.cpp, which
# says why this has to be C). Each field is read-only -- ``object.__setattr__`` and
# ``object.__delattr__`` refuse it -- and an instance has no ``__dict__`` to take any other
# attribute. The constructor validates its arguments and then sets every field at once with
# ``_seal``, which refuses an object whose fields are already set. So a value object cannot
# change once it is built, and any number of tensors and caches may share one.
#
# The value classes stay dataclasses (init=False, with the base's descriptors as the
# fields), so equality, hashing, repr and ``dataclasses.fields``/``replace`` are generated
# exactly as before. Pickling and copying rebuild through the public constructor.
# --------------------------------------------------------------------------- #
_seal = _native._seal
_sealed_new = _native._sealed_new
_sealed_type = _native._sealed_type


def _field_unset(value: object, descriptor: Any) -> bool:
    """Whether the field ``descriptor`` reads is unset: an object made by ``__new__``
    without its constructor, which only unpickling does on purpose."""
    try:
        descriptor.__get__(value)
    except AttributeError:
        return True
    return False


def _reduce_value(value: object, args: Tuple[Any, ...]) -> Tuple[Any, ...]:
    """``__reduce__`` of a value type: rebuild through the public constructor, which
    validates what the pickle holds again. A subclass's own instance state goes along.
    """
    state = getattr(value, "__dict__", None)
    if state:
        return (type(value), args, dict(state))
    return (type(value), args)


def _same_derived(stored: Any, derived: Any) -> bool:
    """Whether a derived field an older pickle stored equals the one the constructor
    derived. The derived fields are tuples of LevelType members, bools and strs."""
    if type(stored) is not type(derived):
        return False
    if type(derived) is tuple:
        return len(stored) == len(derived) and all(
            a is b for a, b in zip(stored, derived)
        )
    return bool(stored == derived)


def _restore_value(
    value: object,
    state: Any,
    init: Any,
    descriptors: Tuple[Tuple[str, Any], ...],
    error: type,
    derived: Tuple[Tuple[str, Any], ...] = (),
) -> None:
    """``__setstate__`` of a value type. ``state`` is a subclass's instance state, or, in a
    pickle written before the fields were read-only, the fields themselves: those go
    through the base class's constructor (``descriptors`` names its arguments). Trees
    before that also memoized derived fields in the instance state; ``derived`` names
    them, and each one the pickle holds must equal what the constructor derived, so a
    pickle of a value whose memo had gone stale fails closed. The fields of an existing
    value are never changed, so a field in the state of an object already built is
    refused."""
    if state is None:
        return
    if type(state) is not dict:
        raise error("pickled value has malformed state")
    names = tuple(name for name, _ in descriptors)
    derived_names = tuple(name for name, _ in derived)
    if _field_unset(value, descriptors[0][1]):
        try:
            arguments = [state[name] for name in names]
        except KeyError as missing:
            raise error(f"pickled value is missing {missing.args[0]!r}") from None
        init(value, *arguments)
        for name, descriptor in derived:
            if name in state and not _same_derived(
                state[name], descriptor.__get__(value)
            ):
                raise error(f"pickled value's {name!r} disagrees with its other fields")
        state = {
            key: item
            for key, item in state.items()
            if key not in names and key not in derived_names
        }
    if not state:
        return
    instance_state = getattr(value, "__dict__", None)
    if type(instance_state) is not dict or any(
        name in state for name in names + derived_names
    ):
        raise error("pickled value holds state its type does not")
    instance_state.update(state)


if TYPE_CHECKING:
    # The bases are made at import time, so a type checker sees stand-ins: these name
    # the fields the base holds beyond the declared ones, which must not be annotated
    # on the dataclass itself (they would become dataclass fields).
    _LevelFormatFields = object

    class _TensorFormatFields:
        _level_map: Optional[LevelMap]
        _level_types: Tuple[LevelType, ...]
        _is_dense: bool
        _str: str
        _canonical: bool

else:
    _LevelFormatFields = _sealed_type("LevelFormatFields", ("_mode", "_bit_width"))
    _TensorFormatFields = _sealed_type(
        "TensorFormatFields",
        (
            "_level_formats",
            "_level_map",
            "_level_types",
            "_is_dense",
            "_str",
            "_canonical",
        ),
    )
_LEVEL_MODE = _LevelFormatFields.__dict__["_mode"]
_LEVEL_BIT_WIDTH = _LevelFormatFields.__dict__["_bit_width"]


# torch.fx and formats
# --------------------
# A traced call can take a format or a level format as an argument, as in
# ``scorch.matmul(a, b, format=TensorFormat("ds"))``. torch.fx records a dataclass
# argument as a call of its class with its fields as keywords, which these classes do not
# take (their constructors read level strings and level types), so the graph failed when
# it ran. ``__fx_create_arg__``, which torch.fx asks before anything else, records instead
# one call of the constructor with the arguments that rebuild the value: the format's text,
# or its levels when they carry bit widths. ``scorch.fuse`` evaluates those calls to read
# the format (trace.py, ``_folded``).
#
# Not PyTorch's opaque value types (``register_opaque_type(cls, typ="value")``), which
# would put the value itself in the graph: TorchDynamo makes any attribute read on such an
# object a hard error unless the attribute is declared, and it traces into Scorch's own
# Python code, which reads the formats' fields on every call.


@dataclass(frozen=True, init=False)
class LevelFormat(_LevelFormatFields):
    """The format of one mode: a level type and an optional index bit width.

    A :class:`TensorFormat` is an ordered list of ``LevelFormat`` objects, one per
    stored mode.

    Parameters
    ----------
    mode : str or LevelType
        The level type, or one of its names: ``"dense"`` or ``"d"``;
        ``"compressed"``, ``"sparse"``, ``"c"`` or ``"s"``; ``"coordinate"``,
        ``"coord"`` or ``"o"``; ``"singleton"`` or ``"single"``.
    bit_width : int, optional
        Bit width of the level's index arrays. Stored and included in
        ``TensorFormat.serialize()``; code generation does not read it.

    Raises
    ------
    TensorFormatError
        If ``mode`` is not a recognized name. It is a ``ValueError``.

    Notes
    -----
    ``str(LevelFormat("d"))`` is ``"d"``, the level type's value.

    Examples
    --------
    >>> from scorch import LevelFormat, LevelType
    >>> LevelFormat("s").get_level_type() is LevelType.COMPRESSED
    True
    >>> str(LevelFormat(LevelType.DENSE))
    'd'

    See Also
    --------
    LevelType : The level types.
    TensorFormat : The formats of all modes of a tensor.
    """

    # Read-only fields held by LevelFormatFields: see "Read-only stored state" above.
    __slots__ = ()

    _mode: LevelType
    _bit_width: Optional[int]

    def __init__(
        self,
        mode: Union[str, LevelType],
        bit_width: Optional[int] = None,
    ):
        mode_type = type(mode)
        parsed_mode: LevelType
        if mode_type is str:
            parsed_mode = _parse_level_type(cast(str, mode))
        elif mode_type is LevelType:
            parsed_mode = cast(LevelType, mode)
        elif issubclass(mode_type, str):
            parsed_mode = _parse_level_type(cast(str, mode))
        else:
            raise TensorTypeError(
                "level format mode must be a string alias or LevelType, "
                f"got {_actual_type_name(mode)}",
                code="level_format_type_invalid",
            )
        if bit_width is not None:
            bit_width_type = type(bit_width)
            if bit_width_type is int:
                canonical_bit_width = bit_width
            elif bit_width_type is bool or not issubclass(bit_width_type, int):
                raise TensorTypeError(
                    "level format bit_width must be an integer",
                    code="level_format_bit_width_invalid",
                )
            else:
                # Validate the underlying integer without trusting subclass
                # comparison or conversion hooks.  Retain the caller's value
                # here for constructor compatibility; retaining boundaries
                # canonicalize it to the exact integer proven by this check.
                canonical_bit_width = int.__int__(bit_width)
            if canonical_bit_width <= 0:
                raise TensorFormatError(
                    "level format bit_width must be positive",
                    code="level_format_bit_width_invalid",
                )
        if not _seal(self, parsed_mode, bit_width):
            raise ScorchFrozenInstanceError(
                "cannot assign to field '_mode'", code="value_object_already_sealed"
            )

    def get_level_type(self) -> LevelType:
        """Return the level type.

        Returns
        -------
        LevelType
            The level type of this mode.
        """
        return self._mode

    @property
    def bit_width(self) -> Optional[int]:
        """Optional storage-width hint for this level."""
        return self._bit_width

    def to_dict(self) -> Mapping[str, Any]:
        """Return a JSON-compatible canonical representation."""
        return {"type": self._mode.name.lower(), "bit_width": self._bit_width}

    def __str__(self):
        # return f'"{self._mode.value}"'
        return str(self._mode.value)

    def __repr__(self):
        return str(self)

    def __reduce__(self):
        return _reduce_value(self, (self._mode, self._bit_width))

    def _fx_arguments(self) -> Tuple[Any, ...]:
        """The constructor arguments that rebuild this level as an exact LevelFormat,
        read through the base's descriptors, so a subclass's accessors are not run."""
        mode = _LEVEL_MODE.__get__(self)
        bit_width = _LEVEL_BIT_WIDTH.__get__(self)
        if bit_width is None:
            return (mode,)
        return (mode, int.__int__(bit_width))

    def __fx_create_arg__(self, tracer: Any) -> Any:
        """The graph node of this level as a traced call's argument: a call of
        LevelFormat that rebuilds it (see "torch.fx and formats")."""
        return tracer.create_node(
            "call_function", LevelFormat, self._fx_arguments(), {}
        )

    def __setstate__(self, state):
        _restore_value(
            self,
            state,
            LevelFormat.__init__,
            (("_mode", _LEVEL_MODE), ("_bit_width", _LEVEL_BIT_WIDTH)),
            TensorFormatError,
        )


class LevelPack:
    def __init__(self, level_type: LevelType, tensor: llir.Expr, mode: int, level: int):
        self.level_type = level_type
        self.tensor = tensor
        self.mode = mode
        self.level = level
        self.arrays = self.get_arrays(level_type, tensor, mode, level)

    @staticmethod
    def get_arrays(
        level_type: LevelType, tensor: llir.Expr, mode: int, level: int
    ) -> List[llir.Expr]:
        # TODO: implement this
        raise NotImplementedError


_FORMAT_LEVELS = _TensorFormatFields.__dict__["_level_formats"]
_FORMAT_MAP = _TensorFormatFields.__dict__["_level_map"]
# The derived fields that trees before the read-only fields memoized in a format's
# instance state on first use, and so wrote into its pickles (some did; later ones kept
# them out).
_FORMAT_MEMOS = tuple(
    (name, _TensorFormatFields.__dict__[name])
    for name in ("_level_types", "_is_dense", "_str")
)

# str(LevelFormat(t)) for each level type, so a format derives its string without a call
# per level.
_LEVEL_TEXT = {level_type: str(level_type.value) for level_type in LevelType}


def _format_fields(
    levels: Tuple[LevelFormat, ...], level_map: Optional[LevelMap] = None
) -> Tuple[Any, ...]:
    """A format's stored state: its levels, its level map (``None`` for a format whose
    level ``k`` stores mode ``k`` of the layout's mode order), and what the op layer asks
    of them on every call (the level types, whether the format is dense, the string
    form), derived once here because nothing can change them afterwards. The last field
    says whether the format is already what ``owned_format`` would make of it: exact
    LevelFormat levels with exact-int (or no) bit widths.

    A format is dense when every level is dense and no dimension is split into blocks:
    a blocked format with dense levels only stores its values in level order, with
    padding, which is not the row-major array every dense path reads."""
    canonical = True
    level_types = []
    texts = []
    for level in levels:
        if type(level) is LevelFormat:
            mode = level._mode
            level_types.append(mode)
            texts.append(_LEVEL_TEXT[mode])
            bit_width = level._bit_width
            if bit_width is not None and type(bit_width) is not int:
                canonical = False
        else:
            # A subclass answers for itself, as it did when these were derived lazily.
            level_types.append(level.get_level_type())
            texts.append(str(level))
            canonical = False
    derived = tuple(level_types)
    if level_map is not None and level_map.level_count != len(levels):
        raise TensorFormatError(
            f"the level map has {level_map.level_count} levels and the format "
            f"{len(levels)}",
            code="level_map_level_count_mismatch",
        )
    if level_map is not None and level_map.is_identity:
        level_map = None
    return (
        levels,
        level_map,
        derived,
        all(level_type == LevelType.DENSE for level_type in derived)
        and (level_map is None or not level_map.is_blocked),
        ",".join(texts) if level_map is None else level_map.text(texts),
        canonical,
    )


# Formats parsed from text, keyed by the exact string: the fields the constructor derives,
# and the instance parse_format hands out. Nothing in a format can change once it is built
# (see "Read-only stored state"), so every format made from one string may hold the same
# levels, and every caller naming the string may hold the same format. Deriving the fields
# at construction made TensorFormat("ds") cost 2.10 us against 1.53 us when they were
# derived lazily (on an AMD EPYC 9334); a hit here skips the parse and the derivation.
# Bounded like the layout cache (layout.py): a program names a handful of format strings,
# and one that names more is served the ordinary way.
_TEXT_FIELDS: Dict[str, Tuple[Any, ...]] = {}
_TEXT_FORMATS: Dict[str, "TensorFormat"] = {}
_TEXT_CACHE_MAX = 1024


@dataclass(frozen=True, init=False)
class TensorFormat(_TensorFormatFields):
    """The storage format of a tensor: one level format per stored mode.

    A ``TensorFormat`` is an ordered list of :class:`LevelFormat` objects, outermost
    first. Code generation reads it to decide how each loop iterates over each
    operand. The common matrix formats are ``"ds"`` (CSR: dense rows, compressed
    columns), ``"ss"`` (DCSR: compressed rows and columns), ``"oo"`` (COO) and
    ``"dd"`` (dense).

    Parameters
    ----------
    level_formats : str, LevelFormat, LevelType or list, optional
        The level formats, in one of these forms:

        - a string with one letter per mode, such as ``"ds"``;
        - a comma-separated string, such as ``"d,s"`` (the form ``str`` returns);
        - a single level name, such as ``"dense"``, for a one-mode format;
        - a list of level names, letters, ``LevelType`` or ``LevelFormat`` values,
          such as ``["dense", "compressed"]``;
        - a single ``LevelFormat`` or ``LevelType``, for a one-mode format;
        - ``None``, for a format with no modes.

    Raises
    ------
    TensorFormatError
        If a level name is not recognized.

    Notes
    -----
    ``s`` and ``c`` both mean compressed. ``singleton`` is accepted but generated
    kernels do not support it; they support dense, compressed and coordinate levels.

    ``str(TensorFormat("ds"))`` is ``"d,s"``, and that string parses back to the same
    format. The fill value, the value of every entry that is not stored, is 0.

    Examples
    --------
    >>> from scorch import TensorFormat, LevelType
    >>> csr = TensorFormat("ds")
    >>> csr == TensorFormat(["dense", "compressed"])
    True
    >>> str(csr)
    'd,s'
    >>> csr.get_order()
    2
    >>> csr.get_level_types() == [LevelType.DENSE, LevelType.COMPRESSED]
    True
    >>> csr.is_dense()
    False

    See Also
    --------
    LevelType : The level types.
    LevelFormat : The format of one mode.
    """

    # Read-only fields held by TensorFormatFields: see "Read-only stored state" above. The
    # declared fields, and so the only ones equality and hashing see, are _level_formats
    # and _level_map (None unless the format splits a dimension into blocks or states the
    # order of the dimensions); the others are derived from them at construction
    # (_format_fields).
    __slots__ = ()

    _level_formats: Tuple[LevelFormat, ...]
    _level_map: Optional[LevelMap]

    # Fill value default to 0.0
    # TODO: extend to support other fill values
    _fill_value: ClassVar[Optional[float]] = 0.0

    def __init__(
        self,
        level_formats: Optional[
            Union[
                LevelFormat,
                LevelType,
                Sequence[Union[LevelFormat, LevelType, str]],
                str,
            ]
        ] = None,
        level_map: Optional[LevelMap] = None,
    ):
        # Only an exact str is looked up: a str subclass could answer __hash__ and __eq__.
        text = (
            level_formats if type(level_formats) is str and level_map is None else None
        )
        fields = None if text is None else _TEXT_FIELDS.get(text)
        if fields is None:
            owned_map = None if level_map is None else owned_level_map(level_map)
            try:
                map_text = (
                    str.__str__(level_formats)  # type: ignore[arg-type]
                    if issubclass(type(level_formats), str)
                    and is_level_map_text(str.__str__(level_formats))  # type: ignore[arg-type]
                    else None
                )
                if map_text is not None:
                    if owned_map is not None:
                        raise TensorFormatError(
                            "a format written as a level map takes no level_map argument",
                            code="level_map_given_twice",
                        )
                    owned_map, kinds = parse_level_map_text(map_text)
                    normalized = tuple(LevelFormat(kind) for kind in kinds)
                else:
                    normalized = _normalize_level_formats(level_formats)
            except (TensorFormatError, TensorTypeError):
                raise
            except Exception as error:
                # A genuine user-defined Sequence has to be consumed to obtain
                # its levels.  Its iteration/indexing hooks are outside the
                # callback-free *recognition* contract, but their exceptions must
                # not escape this public constructor as arbitrary builtins.
                raise TensorFormatError(
                    "tensor format sequence is malformed",
                    code="tensor_format_malformed",
                ) from error
            try:
                fields = _format_fields(normalized, owned_map)
            except TensorFormatError:
                raise
            except Exception as error:
                # Only a LevelFormat subclass's own accessors run here.
                raise TensorFormatError(
                    "tensor format levels are malformed", code="tensor_format_malformed"
                ) from error
            if text is not None and len(_TEXT_FIELDS) < _TEXT_CACHE_MAX:
                _TEXT_FIELDS[text] = fields
        if not _seal(self, *fields):
            raise ScorchFrozenInstanceError(
                "cannot assign to field '_level_formats'",
                code="value_object_already_sealed",
            )

    def get_level_formats(self) -> Tuple[LevelFormat, ...]:
        """Return the level formats, in storage order.

        Returns
        -------
        tuple of LevelFormat
            One entry per mode.
        """
        return self._level_formats

    def get_level_types(self) -> List[LevelType]:
        """Return the level type of each mode, in storage order.

        Returns
        -------
        list of LevelType
            For example ``[LevelType.DENSE, LevelType.COMPRESSED]`` for CSR.
        """
        return list(self.level_types)

    @property
    def level_types(self) -> Tuple[LevelType, ...]:
        """The per-mode level types as a tuple, derived at construction.

        For the construction paths, which ask for them several times per tensor;
        ``get_level_types`` returns a fresh list for callers that may modify it.
        """
        return self._level_types

    @property
    def level_map(self) -> Optional[LevelMap]:
        """Which digit of which dimension each level stores, or ``None``.

        ``None`` when level ``k`` stores mode ``k`` of the layout's mode order whole, as
        every format did before blocks. A blocked format, such as BSR, has a map with
        more levels than dimensions.
        """
        return self._level_map

    @property
    def is_blocked(self) -> bool:
        """Whether some dimension is split into blocks across levels."""
        return self._level_map is not None and self._level_map.is_blocked

    @property
    def dimension_count(self) -> int:
        """The order of a tensor in this format: the number of levels unless the
        format's level map splits dimensions into blocks."""
        if self._level_map is None:
            return len(self._level_formats)
        return self._level_map.dimension_count

    @classmethod
    def blocked(
        cls,
        level_formats: Union[str, Sequence[Union[LevelFormat, LevelType, str]]],
        block_shape: Sequence[int],
        inner: Union[str, Sequence[int]] = "row",
    ) -> "TensorFormat":
        """A format of blocks: ``level_formats`` for the block coordinates, then a
        dense level for each dimension split into blocks.

        Parameters
        ----------
        level_formats : str or sequence
            One level type per dimension, for the levels of the block coordinates, as
            for an unblocked format: ``"ds"`` gives BSR, ``"ss"`` doubly compressed
            blocks, ``"oo"`` a COO list of blocks.
        block_shape : sequence of int
            The extent of a block in each dimension. 1 leaves the dimension whole.
        inner : "row", "column" or sequence of int
            The order of the positions inside a block: row-major (the last dimension
            varies fastest), column-major, or the dimensions in the order given.

        Examples
        --------
        >>> from scorch import TensorFormat
        >>> print(TensorFormat.blocked("ds", (2, 3)))
        (d0, d1) -> (d0 // 2 : d, d1 // 3 : s, d0 % 2 : d, d1 % 3 : d)
        >>> TensorFormat.blocked("ds", (1, 1)) == TensorFormat("ds")
        True
        """
        outer = _normalize_level_formats(level_formats)
        shape = tuple(block_shape)
        if len(outer) != len(shape):
            raise TensorFormatError(
                f"{len(outer)} level types for a block shape of {len(shape)} dimensions",
                code="block_shape_rank_mismatch",
            )
        count = len(shape)
        if isinstance(inner, str):
            if inner == "row":
                inner_order: List[int] = list(range(count))
            elif inner == "column":
                inner_order = list(reversed(range(count)))
            else:
                raise TensorFormatError(
                    f"inner must be 'row', 'column' or a sequence of dimensions, got {inner!r}",
                    code="level_map_order_invalid",
                )
        else:
            inner_order = list(inner)
        level_map = LevelMap.blocked(shape, inner_order=inner_order)
        levels = tuple(outer) + tuple(
            LevelFormat(LevelType.DENSE) for _ in range(level_map.level_count - count)
        )
        return cls(levels, level_map)

    def get_order(self) -> int:
        """Return the number of modes.

        Returns
        -------
        int
            ``len(self.get_level_formats())``.
        """
        return len(self.get_level_formats())

    def is_dense(self) -> bool:
        """Return whether every mode is dense.

        Returns
        -------
        bool
            ``True`` when every level type is ``LevelType.DENSE``, including for a
            format with no modes.
        """
        # Derived at construction: the op layer asks this three times per matmul. Not a
        # declared field, so it takes no part in __eq__ or __hash__.
        return self._is_dense

    def __str__(self):
        # Derived at construction for the same reason as is_dense: this is on a per-call
        # path (kernel resolution keys on it). A str is also cheaper to hash than the
        # underlying tuple of LevelFormat, since CPython caches string hashes and hashing
        # the tuple recurses through every level.
        return self._str

    def __reduce__(self):
        # A format of exact levels without bit widths is pickled as its text, which parses
        # back to it: loading one then costs a lookup in _TEXT_FIELDS rather than a
        # LevelType, a LevelFormat and a validation per level, and the pickle is smaller.
        # A format with a level map has a text form too, which parses back to it.
        if (
            type(self) is TensorFormat
            and self._canonical
            and all(level._bit_width is None for level in self._level_formats)
        ):
            return (TensorFormat, (self._str,))
        if self._level_map is None:
            return _reduce_value(self, (self._level_formats,))
        return _reduce_value(self, (self._level_formats, self._level_map))

    def __setstate__(self, state):
        _restore_value(
            self,
            state,
            TensorFormat.__init__,
            (("_level_formats", _FORMAT_LEVELS),),
            TensorFormatError,
            _FORMAT_MEMOS,
        )

    def __repr__(self):
        return f"TensorFormat({str(self)!r})"

    def __fx_create_arg__(self, tracer: Any) -> Any:
        """The graph node of this format as a traced call's argument: a call of
        TensorFormat that rebuilds it from its text, as it is pickled, or from its
        levels when they carry bit widths (see "torch.fx and formats"). A subclass is
        rebuilt as the exact format it holds (``owned_format``)."""
        owned = owned_format(self)
        if all(level._bit_width is None for level in owned._level_formats):
            arguments: Tuple[Any, ...] = (owned._str,)
        else:
            arguments = ([tracer.create_arg(level) for level in owned._level_formats],)
        return tracer.create_node("call_function", TensorFormat, arguments, {})

    def to_dict(self) -> Mapping[str, Any]:
        """Return a JSON-compatible canonical representation.

        A format with a level map adds ``"level_map"``; one without has exactly the
        keys it always had, so its serialized form and cache keys are unchanged.
        """
        data: Dict[str, Any] = {
            "levels": [level.to_dict() for level in self._level_formats],
            "fill_value": self._fill_value,
        }
        if self._level_map is not None:
            data["level_map"] = self._level_map.to_dict()
        return data

    def serialize(self) -> str:
        """Serialize deterministically for metadata and compiler cache keys."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TensorFormat":
        """Reconstruct a format from :meth:`to_dict`."""
        # Recognition is by real MRO, never by an ABC check: see
        # ``_derives_from``.  Reading a value once it has been recognized as
        # a genuine mapping/sequence is ordinary consumption and can invoke
        # its protocol hooks.  Translate any exception from that consumption
        # into this public boundary's domain error.
        try:
            if not _derives_from(type(data), *_MAPPING_BASES) or "levels" not in data:
                raise TensorFormatError(
                    "serialized tensor format must contain 'levels'"
                )
            fill_value = data.get("fill_value", 0.0)
            if fill_value != 0.0:
                raise TensorFormatError("only a zero tensor fill value is supported")
            levels = data["levels"]
            levels_type = type(levels)
            if not _derives_from(levels_type, *_SEQUENCE_BASES) or _derives_from(
                levels_type, str, bytes, bytearray
            ):
                raise TensorFormatError(
                    "serialized tensor format levels must be a list"
                )
            parsed = []
            for level in levels:
                if (
                    not _derives_from(type(level), *_MAPPING_BASES)
                    or "type" not in level
                ):
                    raise TensorFormatError(
                        "each serialized tensor level must contain a 'type'"
                    )
                parsed.append(LevelFormat(level["type"], level.get("bit_width")))
            serialized_map = data.get("level_map")
            if serialized_map is None:
                return cls(parsed)
            return cls(parsed, LevelMap.from_dict(serialized_map))
        except (TensorFormatError, TensorTypeError):
            raise
        except Exception as error:
            raise TensorFormatError("serialized tensor format is malformed") from error


FormatInput = Union[
    TensorFormat,
    LevelFormat,
    LevelType,
    Sequence[Union[LevelFormat, LevelType, str]],
    str,
]


def _tokenize_format_string(value: str) -> Tuple[str, ...]:
    value_type = type(value)
    if value_type is str:
        source = value
        text = value.strip().lower()
    elif issubclass(value_type, str):
        source = str.__str__(value)
        text = str.lower(str.strip(source))
    else:
        raise TensorTypeError(
            "tensor format must be a string or sequence of levels",
            code="tensor_format_type_invalid",
        )
    if not text:
        return tuple()
    if text in _STR_TO_LEVEL_TYPE:
        return (text,)
    if "," in text:
        tokens = tuple(token.strip() for token in text.split(","))
        if any(not token for token in tokens):
            raise TensorFormatError(
                f"invalid comma-separated tensor format {source!r}",
                code="tensor_format_malformed",
            )
        return tokens
    return tuple(text)


def _normalize_level_formats(
    value: Optional[
        Union[
            LevelFormat,
            LevelType,
            Sequence[Union[LevelFormat, LevelType, str]],
            str,
        ]
    ],
) -> Tuple[LevelFormat, ...]:
    if value is None:
        return tuple()
    value_type = type(value)
    normalized_value: Sequence[Union[LevelFormat, LevelType, str]]
    if value_type is LevelFormat:
        return (cast(LevelFormat, value),)
    if value_type is LevelType:
        return (LevelFormat(cast(LevelType, value)),)
    if value_type is str:
        normalized_value = _tokenize_format_string(cast(str, value))
    elif value_type is list or value_type is tuple:
        normalized_value = cast(Sequence[Union[LevelFormat, LevelType, str]], value)
    elif issubclass(value_type, LevelFormat):
        return (cast(LevelFormat, value),)
    elif issubclass(value_type, str):
        normalized_value = _tokenize_format_string(cast(str, value))
    else:
        if _derives_from(value_type, bytes, bytearray) or not _derives_from(
            value_type, *_SEQUENCE_BASES
        ):
            raise TensorTypeError(
                "tensor format must be a string, level, or sequence of levels",
                code="tensor_format_type_invalid",
            )
        normalized_value = cast(Sequence[Union[LevelFormat, LevelType, str]], value)
    result: List[LevelFormat] = []
    for level in normalized_value:
        level_type = type(level)
        if level_type is LevelFormat:
            result.append(cast(LevelFormat, level))
        elif level_type is LevelType:
            result.append(LevelFormat(cast(LevelType, level)))
        elif level_type is str:
            result.append(LevelFormat(cast(str, level)))
        elif issubclass(level_type, LevelFormat):
            result.append(cast(LevelFormat, level))
        elif issubclass(level_type, str):
            result.append(LevelFormat(cast(str, level)))
        else:
            raise TensorTypeError(
                "tensor format levels must be LevelFormat, LevelType, or string; "
                f"got {_actual_type_name(level)}",
                code="level_format_type_invalid",
            )
    return tuple(result)


# parse_format shares one format per string (_TEXT_FORMATS above). The performance line
# had such a memo, because "`matmul` alone parses a format three times per call, always on
# the same constant strings". On this tree a warm `matmul` constructs no formats either
# way (the plan path and the compile-options policy hold parsed formats upstream); the
# memo serves tensor construction, where `from_torch(...).to_sparse("ds")` parses about
# five times. The refactor had removed it because a retained format could be rewritten
# through `object.__setattr__`, and `TensorVar` retains what `parse_format` returns, so
# one corrupted format became every later caller's (1300 test failures when the two sides
# were first combined). A format's fields are read-only now, so that cannot happen.


def parse_format(fmt: FormatInput) -> TensorFormat:
    """Canonical parser used by every public format-taking API."""

    # This is the overwhelmingly common internal call shape.  Keep it as the
    # same single exact-type comparison as the historical implementation;
    # subclass/foreign handling below is deliberately more defensive, but
    # should not tax every ordinary dispatch by running an MRO walk.
    if type(fmt) is TensorFormat:
        return fmt
    text = fmt if type(fmt) is str else None
    if text is not None:
        shared = _TEXT_FORMATS.get(text)
        if shared is not None:
            return shared
    try:
        if issubclass(type(fmt), TensorFormat):
            return cast(TensorFormat, fmt)
        parsed = TensorFormat(cast(Any, fmt))
    except (TensorFormatError, TensorTypeError):
        raise
    except Exception as error:
        raise TensorFormatError(
            "tensor format is malformed", code="tensor_format_malformed"
        ) from error
    if text is not None and len(_TEXT_FORMATS) < _TEXT_CACHE_MAX:
        _TEXT_FORMATS[text] = parsed
    return parsed


def audit_format_state(tensor_format: object) -> Optional[List["LevelFormat"]]:
    """The levels of a format, each an exact ``LevelFormat`` with an exact-int (or no)
    bit width; ``None`` when the argument is not a ``TensorFormat``, or is one that was
    never constructed (made by ``__new__`` alone, so its fields are unset).

    A format's fields are read-only and set only by its constructor, after validation
    (see "Read-only stored state"), so there is no stored state to audit any more: this
    only reads it. It reads through the base's own descriptors, so a subclass's accessors
    are not consulted and none of its code runs. A level that is a ``LevelFormat``
    subclass, or whose bit width is an ``int`` subclass (``LevelFormat`` accepts an
    ``IntEnum`` width), is rebuilt as an exact value; the base ``int`` descriptor yields an
    exact ``int`` without running an overridden ``__int__``.
    """

    if not issubclass(type(tensor_format), TensorFormat):
        return None
    try:
        levels = _FORMAT_LEVELS.__get__(tensor_format)
    except AttributeError:
        return None
    owned_levels: List[LevelFormat] = []
    for level_format in levels:
        try:
            mode = _LEVEL_MODE.__get__(level_format)
            bit_width = _LEVEL_BIT_WIDTH.__get__(level_format)
        except AttributeError:
            return None
        if type(level_format) is LevelFormat and (
            bit_width is None or type(bit_width) is int
        ):
            owned_levels.append(level_format)
        else:
            owned_levels.append(
                LevelFormat(
                    mode,
                    bit_width=None if bit_width is None else int.__int__(bit_width),
                )
            )
    return owned_levels


def owned_format(tensor_format: TensorFormat) -> TensorFormat:
    """The format an object retains when it is handed ``tensor_format``.

    A format cannot change once built (see "Read-only stored state"), so an exact
    ``TensorFormat`` of exact levels is retained as it is, and any number of objects may
    share it. A subclass, or a format with subclass levels or an ``int``-subclass bit
    width, is normalized to an exact value of the base type, so that no retained format
    carries caller-defined behaviour. A format that was never constructed fails closed.
    """

    if type(tensor_format) is TensorFormat:
        try:
            if tensor_format._canonical:
                return tensor_format
        except AttributeError:
            raise TensorFormatError(
                "tensor format has malformed stored state",
                code="value_object_state_corrupt",
            ) from None
    owned_levels = audit_format_state(tensor_format)
    if owned_levels is None:
        raise TensorFormatError(
            "tensor format has malformed stored state",
            code="value_object_state_corrupt",
        )
    try:
        level_map = _FORMAT_MAP.__get__(tensor_format)
    except AttributeError:
        raise TensorFormatError(
            "tensor format has malformed stored state",
            code="value_object_state_corrupt",
        ) from None
    if level_map is None:
        return TensorFormat(owned_levels)
    return TensorFormat(owned_levels, owned_level_map(level_map))
