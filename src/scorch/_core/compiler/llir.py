from __future__ import annotations
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, FrozenSet, List, Optional, Sequence, Tuple, TypeVar, Union, cast

import torch

from .identity import AccessId, IndexId, SymbolId
from ...exceptions import ScorchNotImplementedError, ScorchTypeError

"""
TODO: maybe need this, maybe not
Enum class for different IRNode types.
Literal, Var, Neg, Sqrt,
Add, Sub, Mul, Div, Mod, Rem,
Min, Max,
And, Or, Not,
BitAnd, BitOr,
Eq, Ne, Lt, Le, Gt, Ge,
IfThenElse, For, While, Block,
Function, Call,
VarAssign, VarDecl,
Yield, Comment, BlankLine, Continue, Sort,
Cast, Load, Malloc, Sizeof, Store, Scope
"""

LLIR_STMT = TypeVar("LLIR_STMT", bound="Stmt")

# The scalar spellings a rank-N coordinate workspace is declared over, with the
# part each contributes to its ``DataType`` member's name.  Module level because
# a plain name in an ``Enum`` body becomes a member.
_COO_WORKSPACE_ELEMENT_NAMES = {
    "int": "INT",
    "float": "FLOAT32",
    "double": "FLOAT64",
    "int32_t": "INT32",
    "int64_t": "INT64",
    "int8_t": "INT8",
    "uint8_t": "UINT8",
    "scorch_complex64": "COMPLEX64",
    "scorch_complex128": "COMPLEX128",
}
_COO_WORKSPACE_RANK_N = re.compile(
    "coo_workspace<("
    + "|".join(re.escape(spelling) for spelling in _COO_WORKSPACE_ELEMENT_NAMES)
    + "), ([1-9][0-9]*)>"
)


class Node:
    def accept(self, visitor):
        """Dispatches the visitor to a node."""
        visitor.visit(self)


class Expr(Node):
    """Base class for all expressions."""

    pass


class Stmt(Node):
    """Base class for all statements."""

    pass


class AssignOp(Enum):
    """Assignment operators."""

    ASSIGN = "="
    ADD_ASSIGN = "+="
    SUB_ASSIGN = "-="
    MUL_ASSIGN = "*="
    DIV_ASSIGN = "/="
    MOD_ASSIGN = "%="
    REM_ASSIGN = "%="
    AND_ASSIGN = "&="
    OR_ASSIGN = "|="
    XOR_ASSIGN = "^="
    SHL_ASSIGN = "<<="
    SHR_ASSIGN = ">>="


class DataType(Enum):
    """
    All possible data type of a variable in C++.
    """

    AUTO = "auto"
    INT = "int"
    BOOL = "bool"
    UINT8 = "uint8_t"
    INT8 = "int8_t"
    UINT16 = "uint16_t"
    INT16 = "int16_t"
    UINT32 = "uint32_t"
    INT32 = "int32_t"
    UINT64 = "uint64_t"
    INT64 = "int64_t"
    LONG = "long"
    SIZE_T = "size_t"
    FLOAT32 = "float"
    FLOAT64 = "double"
    # csrc/kernel_support.h: float16 and bfloat16 values as a kernel reads them, 16 bits
    # that convert exactly to float. A kernel computes these dtypes in float.
    FLOAT16_STORAGE = "scorch_float16"
    BFLOAT16_STORAGE = "scorch_bfloat16"
    COMPLEX64 = "scorch_complex64"
    COMPLEX128 = "scorch_complex128"
    VOID = "void"
    STRING = "std::string"
    # csrc/kernel_runtime.h and kernel_abi.h: the call a generated kernel receives, one
    # shape there, and one result array.
    CONST_PTR_SCORCH_KERNEL_CALL = "const ScorchKernelCall*"
    # csrc/kernel_support.h: C++17 has no std::span.
    INT64_SPAN = "scorch_native::span<const int64_t>"
    # Qualified, as the helpers' calls are (torch_cpp_abi.RESULT_SHAPE_HELPER), so that no
    # variable of a kernel hides the type.
    SCORCH_ARRAY = "::scorch_array"
    # One result level's arrays, as scorch_result_assign takes them.
    SCORCH_RESULT_LEVEL = "std::initializer_list<::scorch_array>"
    NO_TYPE = "NO_TYPE"
    COO_WORKSPACE_INT = "coo_workspace<int>"
    COO_WORKSPACE_FLOAT32 = "coo_workspace<float>"
    # "coo_workspace<type, dim_size>"
    COO_WORKSPACE_INT_1 = "coo_workspace<int, 1>"
    COO_WORKSPACE_INT_2 = "coo_workspace<int, 2>"
    COO_WORKSPACE_INT_3 = "coo_workspace<int, 3>"
    COO_WORKSPACE_INT_4 = "coo_workspace<int, 4>"
    COO_WORKSPACE_INT_5 = "coo_workspace<int, 5>"
    COO_WORKSPACE_FLOAT32_1 = "coo_workspace<float, 1>"
    COO_WORKSPACE_FLOAT32_2 = "coo_workspace<float, 2>"
    COO_WORKSPACE_FLOAT32_3 = "coo_workspace<float, 3>"
    COO_WORKSPACE_FLOAT32_4 = "coo_workspace<float, 4>"
    COO_WORKSPACE_FLOAT32_5 = "coo_workspace<float, 5>"
    COO_WORKSPACE_FLOAT64_1 = "coo_workspace<double, 1>"
    COO_WORKSPACE_FLOAT64_2 = "coo_workspace<double, 2>"
    COO_WORKSPACE_FLOAT64_3 = "coo_workspace<double, 3>"
    COO_WORKSPACE_FLOAT64_4 = "coo_workspace<double, 4>"
    COO_WORKSPACE_FLOAT64_5 = "coo_workspace<double, 5>"
    COO_WORKSPACE_INT32_1 = "coo_workspace<int32_t, 1>"
    COO_WORKSPACE_INT32_2 = "coo_workspace<int32_t, 2>"
    COO_WORKSPACE_INT32_3 = "coo_workspace<int32_t, 3>"
    COO_WORKSPACE_INT32_4 = "coo_workspace<int32_t, 4>"
    COO_WORKSPACE_INT32_5 = "coo_workspace<int32_t, 5>"
    COO_WORKSPACE_INT64_1 = "coo_workspace<int64_t, 1>"
    COO_WORKSPACE_INT64_2 = "coo_workspace<int64_t, 2>"
    COO_WORKSPACE_INT64_3 = "coo_workspace<int64_t, 3>"
    COO_WORKSPACE_INT64_4 = "coo_workspace<int64_t, 4>"
    COO_WORKSPACE_INT64_5 = "coo_workspace<int64_t, 5>"
    COO_WORKSPACE_INT8_1 = "coo_workspace<int8_t, 1>"
    COO_WORKSPACE_INT8_2 = "coo_workspace<int8_t, 2>"
    COO_WORKSPACE_INT8_3 = "coo_workspace<int8_t, 3>"
    COO_WORKSPACE_INT8_4 = "coo_workspace<int8_t, 4>"
    COO_WORKSPACE_INT8_5 = "coo_workspace<int8_t, 5>"
    COO_WORKSPACE_UINT8_1 = "coo_workspace<uint8_t, 1>"
    COO_WORKSPACE_UINT8_2 = "coo_workspace<uint8_t, 2>"
    COO_WORKSPACE_UINT8_3 = "coo_workspace<uint8_t, 3>"
    COO_WORKSPACE_UINT8_4 = "coo_workspace<uint8_t, 4>"
    COO_WORKSPACE_UINT8_5 = "coo_workspace<uint8_t, 5>"
    COO_WORKSPACE_COMPLEX64_1 = "coo_workspace<scorch_complex64, 1>"
    COO_WORKSPACE_COMPLEX64_2 = "coo_workspace<scorch_complex64, 2>"
    COO_WORKSPACE_COMPLEX64_3 = "coo_workspace<scorch_complex64, 3>"
    COO_WORKSPACE_COMPLEX64_4 = "coo_workspace<scorch_complex64, 4>"
    COO_WORKSPACE_COMPLEX64_5 = "coo_workspace<scorch_complex64, 5>"
    COO_WORKSPACE_COMPLEX128_1 = "coo_workspace<scorch_complex128, 1>"
    COO_WORKSPACE_COMPLEX128_2 = "coo_workspace<scorch_complex128, 2>"
    COO_WORKSPACE_COMPLEX128_3 = "coo_workspace<scorch_complex128, 3>"
    COO_WORKSPACE_COMPLEX128_4 = "coo_workspace<scorch_complex128, 4>"
    COO_WORKSPACE_COMPLEX128_5 = "coo_workspace<scorch_complex128, 5>"

    STD_VECTOR_INT = "std::vector<int64_t>"
    STD_VECTOR_C_INT = "std::vector<int>"
    STD_VECTOR_INT32 = "std::vector<int32_t>"
    STD_VECTOR_FLOAT32 = "std::vector<float>"
    STD_VECTOR_FLOAT64 = "std::vector<double>"
    STD_VECTOR_INT8 = "std::vector<int8_t>"
    STD_VECTOR_UINT8 = "std::vector<uint8_t>"
    STD_VECTOR_COMPLEX64 = "std::vector<scorch_complex64>"
    STD_VECTOR_COMPLEX128 = "std::vector<scorch_complex128>"
    ARRAY_INT = "int[]"

    # Owned per-worker sparse workspace pools, one member per recognized
    # production scalar spelling of the pooled linked-list workspace.
    STD_VECTOR_LINKED_LIST_WORKSPACE_1D_FLOAT32 = (
        "std::vector<linked_list_workspace_1d<float>>"
    )
    STD_VECTOR_LINKED_LIST_WORKSPACE_1D_FLOAT64 = (
        "std::vector<linked_list_workspace_1d<double>>"
    )
    STD_VECTOR_LINKED_LIST_WORKSPACE_1D_INT = (
        "std::vector<linked_list_workspace_1d<int>>"
    )
    STD_VECTOR_LINKED_LIST_WORKSPACE_1D_INT32 = (
        "std::vector<linked_list_workspace_1d<int32_t>>"
    )
    STD_VECTOR_LINKED_LIST_WORKSPACE_1D_INT64 = (
        "std::vector<linked_list_workspace_1d<int64_t>>"
    )
    STD_VECTOR_LINKED_LIST_WORKSPACE_1D_LONG_LONG = (
        "std::vector<linked_list_workspace_1d<long long>>"
    )
    STD_VECTOR_LINKED_LIST_WORKSPACE_1D_INT8 = (
        "std::vector<linked_list_workspace_1d<int8_t>>"
    )
    STD_VECTOR_LINKED_LIST_WORKSPACE_1D_UINT8 = (
        "std::vector<linked_list_workspace_1d<uint8_t>>"
    )
    STD_VECTOR_LINKED_LIST_WORKSPACE_1D_COMPLEX64 = (
        "std::vector<linked_list_workspace_1d<scorch_complex64>>"
    )
    STD_VECTOR_LINKED_LIST_WORKSPACE_1D_COMPLEX128 = (
        "std::vector<linked_list_workspace_1d<scorch_complex128>>"
    )

    # Owned per-worker coordinate-list workspace pools (one owner per worker,
    # each worker's view taken from it), one member per scalar type a
    # per-worker workspace pool may hold.
    STD_VECTOR_COO_WORKSPACE_OWNER_1D_FLOAT32 = (
        "std::vector<coo_workspace_owner_1d<float>>"
    )
    STD_VECTOR_COO_WORKSPACE_OWNER_1D_FLOAT64 = (
        "std::vector<coo_workspace_owner_1d<double>>"
    )
    STD_VECTOR_COO_WORKSPACE_OWNER_1D_INT32 = (
        "std::vector<coo_workspace_owner_1d<int32_t>>"
    )
    STD_VECTOR_COO_WORKSPACE_OWNER_1D_INT64 = (
        "std::vector<coo_workspace_owner_1d<int64_t>>"
    )
    STD_VECTOR_COO_WORKSPACE_OWNER_1D_INT8 = (
        "std::vector<coo_workspace_owner_1d<int8_t>>"
    )
    STD_VECTOR_COO_WORKSPACE_OWNER_1D_UINT8 = (
        "std::vector<coo_workspace_owner_1d<uint8_t>>"
    )
    STD_VECTOR_COO_WORKSPACE_OWNER_1D_COMPLEX64 = (
        "std::vector<coo_workspace_owner_1d<scorch_complex64>>"
    )
    STD_VECTOR_COO_WORKSPACE_OWNER_1D_COMPLEX128 = (
        "std::vector<coo_workspace_owner_1d<scorch_complex128>>"
    )

    # Pointer types
    PTR_INT = "int*"
    PTR_INT_32 = "int32_t*"
    PTR_INT_64 = "int64_t*"
    PTR_INT8 = "int8_t*"
    PTR_UINT8 = "uint8_t*"
    PTR_FLOAT32 = "float*"
    PTR_FLOAT64 = "double*"
    PTR_FLOAT16_STORAGE = "scorch_float16*"
    PTR_BFLOAT16_STORAGE = "scorch_bfloat16*"
    PTR_COMPLEX64 = "scorch_complex64*"
    PTR_COMPLEX128 = "scorch_complex128*"

    # Const-qualified pointers to the recognized production scalar
    # spellings, for read-only input borrows (the D1 hoisted declarations).
    CONST_PTR_INT = "const int*"
    CONST_PTR_INT32 = "const int32_t*"
    CONST_PTR_INT64 = "const int64_t*"
    CONST_PTR_INT8 = "const int8_t*"
    CONST_PTR_UINT8 = "const uint8_t*"
    CONST_PTR_FLOAT32 = "const float*"
    CONST_PTR_FLOAT64 = "const double*"
    CONST_PTR_FLOAT16_STORAGE = "const scorch_float16*"
    CONST_PTR_BFLOAT16_STORAGE = "const scorch_bfloat16*"
    CONST_PTR_COMPLEX64 = "const scorch_complex64*"
    CONST_PTR_COMPLEX128 = "const scorch_complex128*"
    PTR_VOID = "void*"

    # CONSTEXPR types
    CONSTEXPR_INT = "constexpr int"

    CONST_AUTO_REF = "const auto&"
    # A mutable compiler-deduced borrow. The parallel chunk assembly binds each
    # chunk's private output buffer under the shared vector's own spelling, so
    # the copied loop body needs no rewriting at all.
    AUTO_REF = "auto&"

    @classmethod
    def _missing_(cls, value: object) -> Optional[DataType]:
        """``coo_workspace<T, N>`` for a rank ``N`` the table does not list.

        The C++ ``coo_workspace<T, N>`` is a template over its rank, and a
        workspace is keyed by as many index variables as the program gives it:
        a reduction over a rank-7 operand into a rank-6 compressed result, or
        the reordering of a rank-6 operand's levels, keys one by six.  The table
        above lists ranks 1 to 5, and looking up rank 6 by value raised
        ``ValueError`` out of the lowering.

        A lookup that misses the table lands here.  Exactly the spelling the
        table's own entries have -- one of their seven scalar types, a comma, a
        space, a positive decimal rank with no leading zero -- yields a member;
        anything else still returns ``None`` and the lookup raises, so free-form
        C++ type text cannot become a typed declaration.  The member is made
        once per spelling and kept, so two lookups return one object and ``is``
        comparison holds, as it does for the listed ranks.  It is not added to
        ``__members__``: iterating the enum gives the listed table on every run.
        """

        if type(value) is not str:
            return None
        spelled = _COO_WORKSPACE_RANK_N.fullmatch(value)
        if spelled is None:
            return None
        member = object.__new__(cls)
        member._name_ = (
            f"COO_WORKSPACE_{_COO_WORKSPACE_ELEMENT_NAMES[spelled.group(1)]}"
            f"_{spelled.group(2)}"
        )
        member._value_ = value
        return cast("DataType", cls._value2member_map_.setdefault(value, member))

    @classmethod
    def std_vector_type(cls, dtype: DataType) -> DataType:
        """
        A standard-library vector with the requested C++ element type.
        """
        return DataType(f"std::vector<{dtype.value}>")

    @classmethod
    def coo_workspace_type(cls, dtype: DataType) -> DataType:
        """
        A custom vector type for C++.
        """
        return DataType(f"coo_workspace<{dtype.value}>")

    @classmethod
    def linked_list_workspace_pool_type(cls, element_spelling: str) -> DataType:
        """The owned per-worker linked-list workspace pool for one scalar spelling.

        Enum lookup by value fails closed with :class:`ValueError` for any
        spelling without a dedicated pool member, so free-form legacy C type
        text cannot silently become a typed declaration.
        """
        if type(element_spelling) is not str:
            raise ScorchTypeError(
                "linked-list workspace element spelling must be a string",
                code="internal_argument_type_invalid",
            )
        return DataType(f"std::vector<linked_list_workspace_1d<{element_spelling}>>")

    @classmethod
    def coo_workspace_1d_pool_type(cls, element: DataType) -> DataType:
        """The owned per-worker ``coo_workspace_owner_1d<T>`` pool for one scalar type.

        Enum lookup by value fails closed with :class:`ValueError` for a
        scalar type without a dedicated pool member.
        """
        if type(element) is not DataType:
            raise ScorchTypeError(
                "coo workspace pool element must be a DataType",
                code="internal_argument_type_invalid",
            )
        return DataType(f"std::vector<coo_workspace_owner_1d<{element.value}>>")

    def packaged_header(self) -> Optional[str]:
        """The packaged header under ``scorch/csrc`` that defines this type, if the JIT
        preamble does not.

        Code generation places that header's text in the source of each kernel that names
        the type (``LLIRLowerer.lower_function_definition``), so a kernel that does not
        name it is emitted as it would be without the header.  None for every type the
        preamble defines.
        """
        return _PACKAGED_HEADER_OF_TYPE.get(self)

    @classmethod
    def const_ptr_type(cls, element_spelling: str) -> DataType:
        """The const-qualified pointer for one recognized scalar spelling.

        Enum lookup by value fails closed with :class:`ValueError` for any
        spelling without a dedicated const-pointer member, so free-form
        legacy C type text cannot silently become a typed declaration.
        """
        if type(element_spelling) is not str:
            raise ScorchTypeError(
                "const-pointer element spelling must be a string",
                code="internal_argument_type_invalid",
            )
        return DataType(f"const {element_spelling}*")

    @classmethod
    def coo_workspace_type_with_dim(cls, dtype: DataType, dim: int) -> DataType:
        """
        The coordinate workspace over ``dtype`` keyed by ``dim`` coordinates.

        Any positive ``dim``: ranks 1 to 5 are the listed members, a higher rank
        is the member :meth:`_missing_` makes for it.  A scalar type the table
        has no workspace for, or a ``dim`` that is not a positive integer, raises
        ``ValueError``.
        """
        # if dimension is 0, then simply return the scalar type
        if dim == 0:
            return dtype
        return DataType(f"coo_workspace<{dtype.value}, {dim}>")

    @classmethod
    # pointer type, e.g. int*, float*, etc.
    def ptr_type(cls, dtype: Union[DataType, torch.dtype]) -> DataType:
        if isinstance(dtype, DataType):
            return DataType(f"{dtype.value}*")
        elif isinstance(dtype, torch.dtype):
            data_type = DataType.from_dtype(dtype)
            return DataType(f"{data_type.value}*")

    @classmethod
    def storage_type(cls, dtype: torch.dtype) -> DataType:
        """The type a kernel reads stored values of ``dtype`` through: the 16-bit types
        for float16 and bfloat16, which convert to float where an expression reads them,
        and ``from_dtype``'s type for every other dtype."""
        if dtype == torch.float16:
            return cls.FLOAT16_STORAGE
        if dtype == torch.bfloat16:
            return cls.BFLOAT16_STORAGE
        return cls.from_dtype(dtype)

    @classmethod
    def from_dtype(cls, dtype: torch.dtype):
        if dtype == torch.int:
            return cls.INT
        elif dtype == torch.float32:
            return cls.FLOAT32
        elif dtype == torch.float64:
            return cls.FLOAT64
        elif dtype == torch.int32:
            return cls.INT32
        elif dtype == torch.int64:
            return cls.INT64
        elif dtype == torch.int8:
            return cls.INT8
        elif dtype == torch.uint8:
            return cls.UINT8
        elif dtype in (torch.float16, torch.bfloat16):
            # The type a kernel computes them in (utils.dtype_to_c_datatype); an input's
            # stored values are read through utils.dtype_to_storage_c_datatype's type.
            return cls.FLOAT32
        elif dtype == torch.complex64:
            return cls.COMPLEX64
        elif dtype == torch.complex128:
            return cls.COMPLEX128
        else:
            raise ScorchNotImplementedError(
                f"Unsupported dtype: {dtype}", code="dtype_unsupported"
            )

    @classmethod
    def from_python_type(cls, py_type):
        if py_type == bool:
            return cls.BOOL
        elif py_type == int:
            return cls.INT32
        elif py_type == float:
            return cls.FLOAT32
        elif py_type == str:
            return cls.STRING
        else:
            raise ScorchNotImplementedError(
                f"Unsupported type: {py_type}", code="llir_python_type_unknown"
            )


_DIRECT_INIT_DATA_TYPES = frozenset(
    {
        DataType.STD_VECTOR_INT,
        DataType.STD_VECTOR_C_INT,
        DataType.STD_VECTOR_INT32,
        DataType.STD_VECTOR_FLOAT32,
        DataType.STD_VECTOR_FLOAT64,
        DataType.STD_VECTOR_INT8,
        DataType.STD_VECTOR_UINT8,
        DataType.STD_VECTOR_COMPLEX64,
        DataType.STD_VECTOR_COMPLEX128,
    }
)

# The types the JIT preamble does not define, by the packaged header that does
# (``DataType.packaged_header``).  The per-worker coordinate-list workspace pools are
# used only by a scatter of a sparse workspace into a dense result, which no public
# operation emits, so their definitions stay out of every other kernel's source.
_PACKAGED_HEADER_OF_TYPE = {
    DataType.STD_VECTOR_COO_WORKSPACE_OWNER_1D_FLOAT32: "workspace_pool.h",
    DataType.STD_VECTOR_COO_WORKSPACE_OWNER_1D_FLOAT64: "workspace_pool.h",
    DataType.STD_VECTOR_COO_WORKSPACE_OWNER_1D_INT32: "workspace_pool.h",
    DataType.STD_VECTOR_COO_WORKSPACE_OWNER_1D_INT64: "workspace_pool.h",
    DataType.STD_VECTOR_COO_WORKSPACE_OWNER_1D_INT8: "workspace_pool.h",
    DataType.STD_VECTOR_COO_WORKSPACE_OWNER_1D_UINT8: "workspace_pool.h",
    DataType.STD_VECTOR_COO_WORKSPACE_OWNER_1D_COMPLEX64: "workspace_pool.h",
    DataType.STD_VECTOR_COO_WORKSPACE_OWNER_1D_COMPLEX128: "workspace_pool.h",
}

#: Every packaged header a kernel's source can hold (``DataType.packaged_header``).
PACKAGED_HEADERS: FrozenSet[str] = frozenset(_PACKAGED_HEADER_OF_TYPE.values())

# The C++ keywords and alternative tokens, with those of the language's technical
# specifications (transactional memory, reflection), which a compiler may enable: an
# identifier is never one of them.
CPP_KEYWORDS: FrozenSet[str] = frozenset(
    {
        "alignas",
        "alignof",
        "and",
        "and_eq",
        "asm",
        "atomic_cancel",
        "atomic_commit",
        "atomic_noexcept",
        "auto",
        "bitand",
        "bitor",
        "bool",
        "break",
        "case",
        "catch",
        "char",
        "char16_t",
        "char32_t",
        "char8_t",
        "class",
        "co_await",
        "co_return",
        "co_yield",
        "compl",
        "concept",
        "const",
        "const_cast",
        "consteval",
        "constexpr",
        "constinit",
        "continue",
        "decltype",
        "default",
        "delete",
        "do",
        "double",
        "dynamic_cast",
        "else",
        "enum",
        "explicit",
        "export",
        "extern",
        "false",
        "float",
        "for",
        "friend",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "mutable",
        "namespace",
        "new",
        "noexcept",
        "not",
        "not_eq",
        "nullptr",
        "operator",
        "or",
        "or_eq",
        "private",
        "protected",
        "public",
        "reflexpr",
        "register",
        "reinterpret_cast",
        "requires",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "static_assert",
        "static_cast",
        "struct",
        "switch",
        "synchronized",
        "template",
        "this",
        "thread_local",
        "throw",
        "true",
        "try",
        "typedef",
        "typeid",
        "typename",
        "union",
        "unsigned",
        "using",
        "virtual",
        "void",
        "volatile",
        "wchar_t",
        "while",
        "xor",
        "xor_eq",
    }
)


class TensorAccessRole(Enum):
    """The logical role of a tensor value access emitted from CIN."""

    INPUT_READ = "input_read"
    RESULT_WRITE = "result_write"


@dataclass(frozen=True)
class TensorAccessMetadata:
    """Immutable CIN provenance for a generated tensor value access.

    Stable IDs preserve the logical access independently of generated C++
    spelling.  ``access_id`` records occurrence provenance; transformations that
    select every access to a logical tensor/index tuple match ``tensor_id`` and
    ``index_ids`` instead.
    """

    access_id: AccessId
    tensor_id: SymbolId
    index_ids: Tuple[IndexId, ...]
    role: TensorAccessRole

    def __post_init__(self) -> None:
        if type(self.access_id) is not AccessId:
            raise ScorchTypeError(
                "TensorAccessMetadata.access_id must be an AccessId",
                code="invalid_tensor_access_metadata",
            )
        if type(self.tensor_id) is not SymbolId:
            raise ScorchTypeError(
                "TensorAccessMetadata.tensor_id must be a SymbolId",
                code="invalid_tensor_access_metadata",
            )
        if type(self.index_ids) is not tuple or any(
            type(index_id) is not IndexId for index_id in self.index_ids
        ):
            raise ScorchTypeError(
                "TensorAccessMetadata.index_ids must be a tuple of IndexId values",
                code="invalid_tensor_access_metadata",
            )
        if type(self.role) is not TensorAccessRole:
            raise ScorchTypeError(
                "TensorAccessMetadata.role must be a TensorAccessRole",
                code="invalid_tensor_access_metadata",
            )


class ResultStorageArray(Enum):
    """One of the three storage vectors a compressed result is assembled into.

    Exactly three, and the set is not a choice: it is the array list
    ``result_write_pass._touches_result_storage`` builds and the watched set
    ``result_write_pass._ResultStorageResidueWalker`` checks, so the marker's
    vocabulary and the postcondition's are the same set by construction rather
    than by two lists happening to agree.

    Deliberately NOT members of this enum, each for a reason:

    * ``{R}{L}_pos_index`` is a scalar index into the position array, not the
      array.  The postcondition does not watch it, and a marker naming it would
      claim a statement references result storage when it references a scalar.
    * ``{R}{L}_crd_data``, ``{R}{L}_pos_data`` and ``{R}_values_data`` are the
      two-phase pass's OWN output, the exactly-sized pointers its ``_store``
      builds.  The postcondition's disjointness argument depends on those lying
      outside the watched set.
    * ``p{R}{L}``, the running position cursor, which the postcondition checks
      at deliberately narrower breadth than the arrays because a cursor can be
      legitimately bound by the header of the loop that walks it.
    """

    VALUES = "values"
    POS = "pos"
    CRD = "crd"


class ResultStorageDirection(Enum):
    """Which way one statement's reference to a result storage vector goes.

    This exists because the direction cannot be derived by a consumer.  A dotted
    member name decides it -- ``push_back`` writes, ``size`` reads -- and an
    assignment-target subscript decides it, but a bare vector handed to a free
    function does not: ``scorch_concat_chunks(C_values, _chunk_C_values, n)``
    writes its first argument and nothing in the node shape says so.  So the
    producing lowering declares the direction and the guard reads it.
    """

    READ = "read"
    WRITE = "write"


@dataclass(frozen=True)
class ResultStorageReference:
    """One statement's reference to one of one result's storage vectors.

    ``level`` is the physical result level for a position or coordinate vector
    and ``None`` for the value vector, which has no level.
    """

    array: ResultStorageArray
    level: Optional[int]
    direction: ResultStorageDirection

    def __post_init__(self) -> None:
        if type(self.array) is not ResultStorageArray:
            raise ScorchTypeError(
                "ResultStorageReference.array must be a ResultStorageArray",
                code="invalid_result_storage_metadata",
            )
        if type(self.direction) is not ResultStorageDirection:
            raise ScorchTypeError(
                "ResultStorageReference.direction must be a ResultStorageDirection",
                code="invalid_result_storage_metadata",
            )
        if self.array is ResultStorageArray.VALUES:
            if self.level is not None:
                raise ScorchTypeError(
                    "ResultStorageReference.level must be None for the value vector",
                    code="invalid_result_storage_metadata",
                )
        elif type(self.level) is not int or self.level < 0:
            raise ScorchTypeError(
                "ResultStorageReference.level must be a non-negative exact int "
                "for a position or coordinate vector",
                code="invalid_result_storage_metadata",
            )


@dataclass(frozen=True)
class ResultStorageMetadata:
    """Which of one result's storage vectors a STATEMENT names, and how.

    This is not :class:`TensorAccessMetadata` and deliberately not a widening of
    it.  That type describes an ACCESS -- its docstring says ``access_id``
    records occurrence provenance and that transformations selecting every
    access to a logical tensor/index tuple match ``tensor_id`` and ``index_ids``
    -- and a reference to a whole storage vector is not an access: there is no
    index for ``index_ids`` to hold, and many references to one vector are not
    many accesses.  A statement is not an access either, so a statement marker
    asks neither question.

    ``references`` is a tuple rather than one value because one statement can
    name several vectors: ``{R}1_pos[{R}0_crd.size()] = {R}1_crd.size()`` names
    three.  ``direction`` sits on each reference rather than on the marker
    because that same statement writes one vector while reading two, so a single
    role could not describe it.

    The consumer's question -- does this statement write result storage -- is
    answered by :meth:`writes`.
    """

    tensor_id: SymbolId
    references: Tuple[ResultStorageReference, ...]

    def __post_init__(self) -> None:
        if type(self.tensor_id) is not SymbolId:
            raise ScorchTypeError(
                "ResultStorageMetadata.tensor_id must be a SymbolId",
                code="invalid_result_storage_metadata",
            )
        if type(self.references) is not tuple or not self.references:
            raise ScorchTypeError(
                "ResultStorageMetadata.references must be a non-empty tuple",
                code="invalid_result_storage_metadata",
            )
        if any(
            type(reference) is not ResultStorageReference
            for reference in self.references
        ):
            raise ScorchTypeError(
                "ResultStorageMetadata.references must contain only exact "
                "ResultStorageReference values",
                code="invalid_result_storage_metadata",
            )
        if len(set(self.references)) != len(self.references):
            raise ScorchTypeError(
                "ResultStorageMetadata.references must not repeat a reference",
                code="invalid_result_storage_metadata",
            )

    def writes(self) -> bool:
        """Whether the marked statement writes any of the result's storage."""

        return any(
            reference.direction is ResultStorageDirection.WRITE
            for reference in self.references
        )


def _validated_result_storage(
    metadata: Optional[ResultStorageMetadata], owner: str
) -> Optional[ResultStorageMetadata]:
    """One statement's optional result-storage marker, or ``None``."""

    if metadata is None:
        return None
    if type(metadata) is not ResultStorageMetadata:
        raise ScorchTypeError(
            f"{owner}.result_storage must be ResultStorageMetadata or None",
            code="invalid_result_storage_metadata",
        )
    return metadata


"""
Expression nodes
"""


@dataclass(frozen=False)
class Var(Expr):
    """A variable reference."""

    name: str
    type: DataType
    is_ptr: bool = False
    is_restrict: bool = False
    tensor_access: Optional[TensorAccessMetadata] = field(
        default=None,
        compare=False,
        repr=False,
    )

    def __hash__(self):
        return hash(self.name)


class UnaryOp(Expr):
    """Base class for all unary operations."""

    def __init__(self, op: str, operand: Expr):
        self.op = op
        self.operand = operand


@dataclass(frozen=True, repr=False)
class BinOp(Expr):
    """An immutable binary expression with structural value semantics."""

    op: str
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        if type(self.op) is not str or not self.op:
            raise ScorchTypeError(
                "BinOp.op must be a non-empty string", code="invalid_bin_op_op"
            )
        if not isinstance(self.left, Expr):
            raise ScorchTypeError(
                "BinOp.left must be an LLIR Expr", code="invalid_bin_op_left"
            )
        if not isinstance(self.right, Expr):
            raise ScorchTypeError(
                "BinOp.right must be an LLIR Expr", code="invalid_bin_op_right"
            )


@dataclass(frozen=True, repr=False, init=False)
class Add(BinOp):
    """Addition."""

    def __init__(self, left: Expr, right: Expr):
        super().__init__("+", left, right)


@dataclass(frozen=True, repr=False, init=False)
class Mul(BinOp):
    """Multiplication."""

    def __init__(self, left: Expr, right: Expr):
        super().__init__("*", left, right)


def rebuild_binary_expression(
    expression: BinOp,
    left: Expr,
    right: Expr,
) -> BinOp:
    """Rebuild an exact supported binary node with detached child expressions."""

    if type(expression) is BinOp:
        return BinOp(expression.op, left, right)
    if type(expression) is Add:
        if expression.op != "+":
            raise ScorchTypeError("Add.op must remain '+'", code="invalid_add_op")
        return Add(left, right)
    if type(expression) is Mul:
        if expression.op != "*":
            raise ScorchTypeError("Mul.op must remain '*'", code="invalid_mul_op")
        return Mul(left, right)
    raise ScorchTypeError(
        "binary expression must be an exact BinOp, Add, or Mul instance",
        code="llir_node_invalid",
    )


@dataclass(frozen=True)
class Literal(Expr):
    """An immutable primitive literal with structural value semantics."""

    value: Any
    data_type: Optional[DataType] = None

    def __post_init__(self) -> None:
        if type(self.value) not in (bool, int, float, str):
            raise ScorchTypeError(
                "Literal.value must be a bool, int, float, or string",
                code="invalid_literal_value",
            )
        if self.data_type is None:
            object.__setattr__(
                self,
                "data_type",
                DataType.from_python_type(type(self.value)),
            )
        elif type(self.data_type) is not DataType:
            raise ScorchTypeError(
                "Literal.data_type must be a DataType or None",
                code="invalid_literal_data_type",
            )


@dataclass(frozen=True, repr=False)
class QualifiedName(Expr):
    """An immutable two-component qualified C++ name expression."""

    namespace: str
    name: str
    data_type: DataType

    def __post_init__(self) -> None:
        if type(self.namespace) is not str or not self.namespace.isidentifier():
            raise ScorchTypeError(
                "QualifiedName.namespace must be a non-empty identifier",
                code="invalid_qualified_name_namespace",
            )
        if type(self.name) is not str or not self.name.isidentifier():
            raise ScorchTypeError(
                "QualifiedName.name must be a non-empty identifier",
                code="invalid_qualified_name_name",
            )
        if type(self.data_type) is not DataType:
            raise ScorchTypeError(
                "QualifiedName.data_type must be a DataType",
                code="invalid_qualified_name_data_type",
            )


"""
Statement nodes
"""


@dataclass(frozen=True)
class Increment(Stmt):
    """An immutable post-increment of one exact variable reference."""

    var: Var

    def __post_init__(self) -> None:
        if type(self.var) is not Var:
            raise ScorchTypeError(
                "Increment.var must be an exact LLIR Var", code="invalid_increment_var"
            )


class Return(Stmt):
    """A return statement; ``value`` is None in a function that returns nothing."""

    def __init__(self, value: Optional[Expr] = None):
        self.value = value


@dataclass(frozen=False)
class VarDecl(Stmt):
    """A variable declaration statement."""

    var: Var


@dataclass(frozen=False)
class VarInit(Stmt):
    """A variable initialization statement.
    Declares a variable and assigns a value to it.
    """

    var: Var
    value: Expr
    op: str = "="
    cast: Optional[bool] = False
    result_storage: Optional[ResultStorageMetadata] = field(
        default=None,
        compare=False,
        repr=False,
    )

    def __post_init__(self):
        _validated_result_storage(self.result_storage, "VarInit")
        if self.cast:
            self.value = Cast(self.value, self.var.type)

    def __hash__(self):
        return hash(self.var)


@dataclass(frozen=True, init=False)
class DirectInit(Stmt):
    """A typed C++ direct-initialization declaration.

    ``args`` must be nonempty so this node cannot accidentally emit the C++
    most-vexing-parse form ``T value()``. Use :class:`VarDecl` for an
    uninitialized declaration.
    """

    var: Var
    args: Tuple[Expr, ...]

    def __init__(self, var: Var, args: Sequence[Expr]) -> None:
        if type(var) is not Var:
            raise ScorchTypeError(
                "DirectInit.var must be an exact LLIR Var",
                code="invalid_direct_init_var",
            )
        if type(var.name) is not str or not var.name.isidentifier():
            raise ScorchTypeError(
                "DirectInit.var.name must be a non-empty identifier",
                code="llir_node_invalid",
            )
        if type(var.type) is not DataType or var.type not in _DIRECT_INIT_DATA_TYPES:
            raise ScorchTypeError(
                "DirectInit.var.type must be a supported standard-vector DataType",
                code="llir_node_invalid",
            )
        if var.is_ptr is not False:
            raise ScorchTypeError(
                "DirectInit.var.is_ptr must be False", code="llir_node_invalid"
            )
        if var.is_restrict is not False:
            raise ScorchTypeError(
                "DirectInit.var.is_restrict must be False", code="llir_node_invalid"
            )
        if var.tensor_access is not None:
            raise ScorchTypeError(
                "DirectInit.var.tensor_access must be None", code="llir_node_invalid"
            )
        if type(args) is not list and type(args) is not tuple:
            raise ScorchTypeError(
                "DirectInit.args must be a list or tuple",
                code="invalid_direct_init_args",
            )
        if not args:
            raise ScorchTypeError(
                "DirectInit.args must be non-empty", code="invalid_direct_init_args"
            )
        if any(not isinstance(argument, Expr) for argument in args):
            raise ScorchTypeError(
                "DirectInit.args must contain only LLIR expressions",
                code="invalid_direct_init_args",
            )
        object.__setattr__(self, "var", var)
        object.__setattr__(self, "args", tuple(args))


@dataclass(frozen=False)
class Assign(Stmt):
    """An assignment to a scalar/member variable or structured subscript."""

    var: "AssignmentTarget"
    value: Expr
    op: AssignOp = AssignOp.ASSIGN
    cast: bool = False
    result_storage: Optional[ResultStorageMetadata] = field(
        default=None,
        compare=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        _validated_result_storage(self.result_storage, "Assign")
        _validate_assignment_target(self.var)
        if not isinstance(self.value, Expr):
            raise ScorchTypeError(
                "Assign.value must be an LLIR Expr", code="invalid_assign_value"
            )
        if type(self.op) is not AssignOp:
            raise ScorchTypeError(
                "Assign.op must be an AssignOp", code="invalid_assign_op"
            )
        if type(self.cast) is not bool:
            raise ScorchTypeError(
                "Assign.cast must be a bool", code="invalid_assign_cast"
            )
        if self.cast:
            if type(self.var) is not Var:
                raise ScorchTypeError(
                    "Assign.cast requires an exact Var target", code="llir_node_invalid"
                )
            self.value = Cast(self.value, self.var.type)


class Comment(Stmt):
    """A comment statement."""

    def __init__(self, value: str):
        self.value = value


class BlankLine(Stmt):
    """A blank line statement."""

    def __init__(self):
        pass


@dataclass(frozen=False)
class RawStmt(Stmt):
    """A raw statement emitted verbatim, except that each ``RAW_KERNEL_CALL`` character in
    ``code`` is the kernel's parameter, written as codegen spells it in the function the
    statement is rendered in (``KERNEL_CALL``).

    ``declares`` names every variable ``code`` declares in the block the statement is
    rendered in (not those of blocks inside ``code``). Codegen cannot read declarations
    out of C++ text, and checks these names as it checks the declarations of other
    statements: a variable that hides another of the same name is refused.
    """

    code: str
    add_semicolon: bool = True
    declares: Tuple[str, ...] = ()


class Continue(Stmt):
    """A continue statement."""

    def __init__(self):
        pass


class Break(Stmt):
    """A break statement."""

    def __init__(self):
        pass


@dataclass(frozen=True)
class KernelTensorInterface:
    """One input of a generated kernel, as csrc/kernel_abi.h's
    ``ScorchKernelTensorInterface`` states it: the constants scorch_ops validates the
    input with (``scorch_native::validate_jit_tensor``).

    ``dtype`` is a ``ScorchKernelDtype`` enumerator name; ``level_kinds`` are
    ``scorch_native::LevelKind`` codes; ``shape`` is empty when the extents are not
    compiled in.
    """

    name: str
    dtype: str
    level_kinds: Tuple[int, ...]
    mode_order: Tuple[int, ...]
    shape: Tuple[int, ...]


@dataclass(frozen=True)
class KernelInterface:
    """What a generated kernel library exports beside its function: the table
    scorch_ops reads to validate and call it (csrc/kernel_abi.h,
    ``ScorchKernelInterface``).

    ``result_dtype`` is the ``ScorchKernelDtype`` enumerator name of the result's values
    as the caller receives them (a float16 or bfloat16 result is computed in float and
    rounded after the call).  ``result_level_types`` are ``ScorchKernelLevelType`` codes,
    which fix the result's
    array slots; ``result_level_kinds`` are the validator's codes for the result
    (``DenseBoundedInKernel`` included).  ``extra_dtype`` is a ``ScorchKernelDtype``
    enumerator name, or None without post-op tensors.  ``extent_bindings`` holds the
    index-extent check's ``(index, argument, level)`` triples, flattened; the check is
    absent when it is empty.
    """

    function_name: str
    result_dtype: str
    result_level_types: Tuple[int, ...]
    result_level_kinds: Tuple[int, ...]
    result_shape: Tuple[int, ...]
    inputs: Tuple[KernelTensorInterface, ...]
    extra_names: Tuple[str, ...] = ()
    extra_dtype: Optional[str] = None
    extent_argument_names: Tuple[str, ...] = ()
    extent_index_names: Tuple[str, ...] = ()
    extent_bindings: Tuple[int, ...] = ()


#: The LLIR name of a generated kernel's parameter, the call scorch_ops passes
#: (csrc/kernel_abi.h, ``ScorchKernelCall``), whose type
#: ``DataType.CONST_PTR_SCORCH_KERNEL_CALL`` no other variable has. The name is not a C++
#: identifier, so no tensor, index or workspace name, nor any name lowering derives from
#: one, equals it, and a pass that finds variables by name cannot take the parameter for a
#: program variable. Codegen spells it with an identifier that nothing else in the kernel's
#: function uses (``codegen.LLIRLowerer.lower_function_definition``).
KERNEL_CALL = "@scorch_call"

#: Where a ``RawStmt``'s text uses the kernel's parameter: the NUL character, which no C++
#: source text holds (a string literal spells one as an escape, and codegen refuses it in
#: a literal's value), so no other text of a statement, a quoted string's included, is
#: read as the parameter. A raw statement's text is otherwise emitted as it is.
RAW_KERNEL_CALL = "\x00"


class Function(Stmt):
    """
    A function definition.
    return_type, function name, argument variables

    ``interface`` is set on a generated kernel's function: codegen then emits it as the
    kernel library's body function and exports the interface table and the entry point
    after it (csrc/kernel_abi.h).
    """

    def __init__(
        self,
        return_type: DataType,
        name: str,
        args: Sequence[Expr],
        body: List[Stmt],
        interface: Optional[KernelInterface] = None,
    ):
        self.return_type: DataType = return_type
        self.name = name
        self.args = args
        self.body = body
        self.interface = interface


def _normalized_call_template_args(
    template_args: Optional[Sequence[DataType]],
    *,
    owner: str,
) -> Tuple[DataType, ...]:
    """Validate and freeze one optional call template-argument sequence."""

    if template_args is None:
        return ()
    if type(template_args) is not list and type(template_args) is not tuple:
        raise ScorchTypeError(
            f"{owner}.template_args must be a list or tuple", code="llir_node_invalid"
        )
    if any(type(argument) is not DataType for argument in template_args):
        raise ScorchTypeError(
            f"{owner}.template_args must contain only DataType values",
            code="llir_node_invalid",
        )
    return tuple(template_args)


def _validated_local_callable(
    name: str, local_callable: object, owner: str
) -> Optional[bool]:
    if local_callable is not None and type(local_callable) is not bool:
        raise ScorchTypeError(
            f"{owner}.local_callable must be None, True or False",
            code="invalid_function_call_local_callable",
        )
    if local_callable and not name.isidentifier():
        raise ScorchTypeError(
            f"{owner} of a local callable names it by one identifier; got {name!r}",
            code="invalid_function_call_local_callable",
        )
    return local_callable


@dataclass(frozen=True, init=False, repr=False)
class FunctionCall(Expr):
    """An immutable function call with tuple-owned expression arguments.

    ``template_args`` mirrors :class:`MemberCall` exactly: explicit template
    arguments are typed ``DataType`` values, never spellings embedded in the
    call name.

    ``local_callable`` says what a call by one identifier calls.

    - None, the default: what C++'s lookup gives the call where it is written. Where
      the innermost variable of that name in scope can hold a callable object (its
      type is ``auto`` or unknown: a lambda, an object a factory returned, a raw
      statement's declaration), the call calls that variable and is renamed with it.
      Where no variable of that name is in scope, or the innermost one has a type no
      call can apply to (an arithmetic type, a pointer to data, an array, a workspace),
      it calls the function of that name declared outside the generated function, and
      every variable of that name in scope there is given another name. Codegen
      refuses the call (``ambiguous_function_call``) when the innermost variable cannot
      be called and one further out can: the call means neither in C++.
    - False: the function of that name declared outside the generated function (the C
      library's ``memcpy``, OpenMP's ``omp_get_thread_num``, a helper of the kernel
      runtime, a compiler builtin). Every variable of that name in scope at the call,
      in the call's block or any enclosing one, a lambda's captures included, would
      hide the function from the call in C++, so codegen gives each another name.
    - True: a callable object the generated function declares and that is in scope at
      the call. The call is a use of the innermost variable of that name and is renamed
      with it; codegen refuses the call (``local_callable_not_in_scope``) when no such
      variable is in scope.
    """

    name: str
    template_args: Tuple[DataType, ...]
    args: Tuple[Expr, ...]
    local_callable: Optional[bool] = None

    def __init__(
        self,
        name: str,
        args: Optional[Sequence[Expr]] = None,
        template_args: Optional[Sequence[DataType]] = None,
        local_callable: Optional[bool] = None,
    ) -> None:
        if type(name) is not str or not name.strip():
            raise ScorchTypeError(
                "FunctionCall.name must be a non-empty string",
                code="invalid_function_call_name",
            )
        normalized_template_args = _normalized_call_template_args(
            template_args, owner="FunctionCall"
        )
        if args is None:
            normalized_args: Tuple[Expr, ...] = ()
        else:
            if type(args) is not list and type(args) is not tuple:
                raise ScorchTypeError(
                    "FunctionCall.args must be a list or tuple",
                    code="invalid_function_call_args",
                )
            if any(not isinstance(argument, Expr) for argument in args):
                raise ScorchTypeError(
                    "FunctionCall.args must contain only LLIR expressions",
                    code="invalid_function_call_args",
                )
            normalized_args = tuple(args)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "template_args", normalized_template_args)
        object.__setattr__(self, "args", normalized_args)
        object.__setattr__(
            self,
            "local_callable",
            _validated_local_callable(name, local_callable, "FunctionCall"),
        )


@dataclass(frozen=True, init=False, repr=False)
class FunctionCallStmt(Stmt):
    """An immutable call statement with tuple-owned expression arguments.

    ``local_callable`` says what a call by one identifier calls, as for
    :class:`FunctionCall`.
    """

    name: str
    template_args: Tuple[DataType, ...]
    args: Tuple[Expr, ...]
    local_callable: Optional[bool] = None
    result_storage: Optional[ResultStorageMetadata] = field(
        default=None,
        compare=False,
        repr=False,
    )

    def __init__(
        self,
        name: str,
        args: Optional[Sequence[Expr]] = None,
        template_args: Optional[Sequence[DataType]] = None,
        result_storage: Optional[ResultStorageMetadata] = None,
        local_callable: Optional[bool] = None,
    ) -> None:
        if type(name) is not str or not name.strip():
            raise ScorchTypeError(
                "FunctionCallStmt.name must be a non-empty string",
                code="invalid_function_call_stmt_name",
            )
        normalized_template_args = _normalized_call_template_args(
            template_args, owner="FunctionCallStmt"
        )
        if args is None:
            normalized_args: Tuple[Expr, ...] = ()
        else:
            if type(args) is not list and type(args) is not tuple:
                raise ScorchTypeError(
                    "FunctionCallStmt.args must be a list or tuple",
                    code="invalid_function_call_stmt_args",
                )
            if any(not isinstance(argument, Expr) for argument in args):
                raise ScorchTypeError(
                    "FunctionCallStmt.args must contain only LLIR expressions",
                    code="invalid_function_call_stmt_args",
                )
            normalized_args = tuple(args)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "template_args", normalized_template_args)
        object.__setattr__(self, "args", normalized_args)
        object.__setattr__(
            self,
            "local_callable",
            _validated_local_callable(name, local_callable, "FunctionCallStmt"),
        )
        object.__setattr__(
            self,
            "result_storage",
            _validated_result_storage(result_storage, "FunctionCallStmt"),
        )


@dataclass(frozen=True, init=False, repr=False)
class Array(Expr):
    """An immutable braced initializer-list expression."""

    values: Tuple[Expr, ...]
    data_type: DataType

    def __init__(self, values: Sequence[Expr], data_type: DataType) -> None:
        if type(values) is not list and type(values) is not tuple:
            raise ScorchTypeError(
                "Array.values must be a list or tuple", code="invalid_array_values"
            )
        if any(not isinstance(value, Expr) for value in values):
            raise ScorchTypeError(
                "Array.values must contain only LLIR expressions",
                code="invalid_array_values",
            )
        if type(data_type) is not DataType:
            raise ScorchTypeError(
                "Array.data_type must be a DataType", code="invalid_array_data_type"
            )
        object.__setattr__(self, "values", tuple(values))
        object.__setattr__(self, "data_type", data_type)


_FIXED_STACK_ARRAY_ELEMENT_TYPES = frozenset(
    {
        DataType.FLOAT32,
        DataType.FLOAT64,
        DataType.INT32,
        DataType.INT64,
        DataType.INT8,
        DataType.UINT8,
        DataType.COMPLEX64,
        DataType.COMPLEX128,
    }
)
_FIXED_STACK_ARRAY_LITERAL_EXTENT_TYPES = frozenset(
    {
        DataType.INT,
        DataType.INT32,
        DataType.INT64,
        DataType.UINT32,
        DataType.UINT64,
    }
)


def _is_fixed_stack_array_extent(value: object) -> bool:
    """Whether ``value`` is one exact supported fixed array extent."""

    if type(value) is Var:
        extent = cast(Var, value)
        return bool(
            type(extent.name) is str
            and extent.name.isidentifier()
            and extent.type is DataType.CONSTEXPR_INT
            and extent.is_ptr is False
            and extent.is_restrict is False
            and extent.tensor_access is None
        )
    if type(value) is Literal:
        extent_literal = cast(Literal, value)
        return bool(
            type(extent_literal.value) is int
            and extent_literal.value > 0
            and type(extent_literal.data_type) is DataType
            and extent_literal.data_type in _FIXED_STACK_ARRAY_LITERAL_EXTENT_TYPES
        )
    return False


@dataclass(frozen=True)
class FixedStackArrayDecl(Stmt):
    """One fixed-size, empty-brace-initialized automatic C++ array.

    This deliberately narrow transitional statement keeps declaration/storage
    separate from :class:`ArrayAccess`.  It does not represent dynamic extents,
    heap storage, multidimensional arrays, alignment, or non-empty initializers.
    """

    name: str
    element_type: DataType
    extent: Expr
    initializer: Array

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.isidentifier():
            raise ScorchTypeError(
                "FixedStackArrayDecl.name must be a non-empty identifier",
                code="invalid_fixed_stack_array_decl_name",
            )
        if (
            type(self.element_type) is not DataType
            or self.element_type not in _FIXED_STACK_ARRAY_ELEMENT_TYPES
        ):
            raise ScorchTypeError(
                "FixedStackArrayDecl.element_type must be a supported scalar "
                "DataType",
                code="invalid_fixed_stack_array_decl_element_type",
            )
        if not _is_fixed_stack_array_extent(self.extent):
            raise ScorchTypeError(
                "FixedStackArrayDecl.extent must be an exact metadata-free "
                "constexpr Var or positive integral Literal",
                code="invalid_fixed_stack_array_decl_extent",
            )
        if type(self.initializer) is not Array:
            raise ScorchTypeError(
                "FixedStackArrayDecl.initializer must be an exact Array",
                code="invalid_fixed_stack_array_decl_initializer",
            )
        if type(self.initializer.values) is not tuple:
            raise ScorchTypeError(
                "FixedStackArrayDecl.initializer values must be a tuple",
                code="llir_node_invalid",
            )
        if self.initializer.values:
            raise ScorchTypeError(
                "FixedStackArrayDecl.initializer must be empty",
                code="invalid_fixed_stack_array_decl_initializer",
            )
        if self.initializer.data_type is not self.element_type:
            raise ScorchTypeError(
                "FixedStackArrayDecl.initializer type must match element_type",
                code="llir_node_invalid",
            )


@dataclass(frozen=True)
class MemberAccess(Expr):
    """An immutable typed dot-member access expression."""

    base: Expr
    member: str

    def __post_init__(self) -> None:
        if not isinstance(self.base, Expr):
            raise ScorchTypeError(
                "MemberAccess.base must be an LLIR Expr",
                code="invalid_member_access_base",
            )
        if type(self.member) is not str or not self.member.isidentifier():
            raise ScorchTypeError(
                "MemberAccess.member must be a non-empty identifier",
                code="invalid_member_access_member",
            )


@dataclass(frozen=True, init=False, repr=False)
class MemberCall(Expr):
    """An immutable call to one member of a structured receiver expression."""

    base: Expr
    member: str
    template_args: Tuple[DataType, ...]
    args: Tuple[Expr, ...]

    def __init__(
        self,
        base: Expr,
        member: str,
        template_args: Optional[Sequence[DataType]] = None,
        args: Optional[Sequence[Expr]] = None,
    ) -> None:
        if not isinstance(base, Expr):
            raise ScorchTypeError(
                "MemberCall.base must be an LLIR Expr", code="invalid_member_call_base"
            )
        if type(member) is not str or not member.isidentifier():
            raise ScorchTypeError(
                "MemberCall.member must be a non-empty identifier",
                code="invalid_member_call_member",
            )
        if template_args is None:
            normalized_template_args: Tuple[DataType, ...] = ()
        else:
            if type(template_args) is not list and type(template_args) is not tuple:
                raise ScorchTypeError(
                    "MemberCall.template_args must be a list or tuple",
                    code="invalid_member_call_template_args",
                )
            if any(type(argument) is not DataType for argument in template_args):
                raise ScorchTypeError(
                    "MemberCall.template_args must contain only DataType values",
                    code="invalid_member_call_template_args",
                )
            normalized_template_args = tuple(template_args)
        if args is None:
            normalized_args: Tuple[Expr, ...] = ()
        else:
            if type(args) is not list and type(args) is not tuple:
                raise ScorchTypeError(
                    "MemberCall.args must be a list or tuple",
                    code="invalid_member_call_args",
                )
            if any(not isinstance(argument, Expr) for argument in args):
                raise ScorchTypeError(
                    "MemberCall.args must contain only LLIR expressions",
                    code="invalid_member_call_args",
                )
            normalized_args = tuple(args)
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "member", member)
        object.__setattr__(self, "template_args", normalized_template_args)
        object.__setattr__(self, "args", normalized_args)


@dataclass(frozen=True, init=False, repr=False)
class MemberCallStmt(Stmt):
    """An immutable member-call statement on one structured receiver.

    This mirrors :class:`MemberCall` exactly as :class:`FunctionCallStmt`
    mirrors :class:`FunctionCall`: the receiver is a structured expression
    child, never a dotted spelling embedded in a call name.
    """

    base: Expr
    member: str
    template_args: Tuple[DataType, ...]
    args: Tuple[Expr, ...]
    result_storage: Optional[ResultStorageMetadata] = field(
        default=None,
        compare=False,
        repr=False,
    )

    def __init__(
        self,
        base: Expr,
        member: str,
        template_args: Optional[Sequence[DataType]] = None,
        args: Optional[Sequence[Expr]] = None,
        result_storage: Optional[ResultStorageMetadata] = None,
    ) -> None:
        if not isinstance(base, Expr):
            raise ScorchTypeError(
                "MemberCallStmt.base must be an LLIR Expr",
                code="invalid_member_call_stmt_base",
            )
        if type(member) is not str or not member.isidentifier():
            raise ScorchTypeError(
                "MemberCallStmt.member must be a non-empty identifier",
                code="invalid_member_call_stmt_member",
            )
        if template_args is None:
            normalized_template_args: Tuple[DataType, ...] = ()
        else:
            if type(template_args) is not list and type(template_args) is not tuple:
                raise ScorchTypeError(
                    "MemberCallStmt.template_args must be a list or tuple",
                    code="invalid_member_call_stmt_template_args",
                )
            if any(type(argument) is not DataType for argument in template_args):
                raise ScorchTypeError(
                    "MemberCallStmt.template_args must contain only DataType values",
                    code="invalid_member_call_stmt_template_args",
                )
            normalized_template_args = tuple(template_args)
        if args is None:
            normalized_args: Tuple[Expr, ...] = ()
        else:
            if type(args) is not list and type(args) is not tuple:
                raise ScorchTypeError(
                    "MemberCallStmt.args must be a list or tuple",
                    code="invalid_member_call_stmt_args",
                )
            if any(not isinstance(argument, Expr) for argument in args):
                raise ScorchTypeError(
                    "MemberCallStmt.args must contain only LLIR expressions",
                    code="invalid_member_call_stmt_args",
                )
            normalized_args = tuple(args)
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "member", member)
        object.__setattr__(self, "template_args", normalized_template_args)
        object.__setattr__(self, "args", normalized_args)
        object.__setattr__(
            self,
            "result_storage",
            _validated_result_storage(result_storage, "MemberCallStmt"),
        )


@dataclass(frozen=True)
class ArrayAccess(Expr):
    """An immutable typed array/subscript access expression.

    Structural equality describes emitted expression shape.  Optional logical
    provenance is deliberately excluded, as it is for :class:`Var`; consumers
    that need semantic identity must compare its stable typed IDs explicitly.
    """

    array: Expr
    index: Expr
    tensor_access: Optional[TensorAccessMetadata] = field(
        default=None,
        compare=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.array, Expr):
            raise ScorchTypeError(
                "ArrayAccess.array must be an LLIR Expr",
                code="invalid_array_access_array",
            )
        if not isinstance(self.index, Expr):
            raise ScorchTypeError(
                "ArrayAccess.index must be an LLIR Expr",
                code="invalid_array_access_index",
            )
        if (
            self.tensor_access is not None
            and type(self.tensor_access) is not TensorAccessMetadata
        ):
            raise ScorchTypeError(
                "ArrayAccess.tensor_access must be TensorAccessMetadata or None",
                code="invalid_array_access_tensor_access",
            )


AssignmentTarget = Union[Var, MemberAccess, ArrayAccess]


def _is_assignment_name(name: object, *, allow_member: bool) -> bool:
    """Whether ``name`` is in the narrow identifier/member lvalue grammar."""

    if type(name) is not str or not name:
        return False
    if name.isidentifier():
        return True
    if not allow_member:
        return False
    return all(component.isidentifier() for component in name.split("."))


def _validate_assignment_metadata(
    metadata: object,
    *,
    expected_role: TensorAccessRole,
    owner: str,
) -> None:
    if type(metadata) is not TensorAccessMetadata:
        raise ScorchTypeError(
            f"{owner} metadata must be TensorAccessMetadata",
            code="invalid_tensor_access_metadata",
        )
    missing = _MISSING_ADDRESS_OF_FIELD
    fields = _stored_instance_fields(metadata)
    if fields.get("role", missing) is not expected_role:
        raise ScorchTypeError(
            f"{owner} metadata must have the {expected_role.name} role",
            code="invalid_tensor_access_metadata",
        )
    if type(fields.get("access_id", missing)) is not AccessId:
        raise ScorchTypeError(
            f"{owner} metadata access_id must be an AccessId",
            code="invalid_tensor_access_metadata",
        )
    if type(fields.get("tensor_id", missing)) is not SymbolId:
        raise ScorchTypeError(
            f"{owner} metadata tensor_id must be a SymbolId",
            code="invalid_tensor_access_metadata",
        )
    index_ids = fields.get("index_ids", missing)
    if type(index_ids) is not tuple or any(
        type(index_id) is not IndexId for index_id in index_ids
    ):
        raise ScorchTypeError(
            f"{owner} metadata index_ids must be a tuple of IndexId values",
            code="invalid_tensor_access_metadata",
        )


def _assignment_index_fast_ok(expression: object, budget: int) -> int:
    """Cheaply recognize stored index states the strict validator accepts.

    Returns the remaining depth budget for a provably valid subtree and ``-1``
    for anything uncertain — member-path names, unary/cast/call/sizeof forms,
    metadata-bearing accesses, forged state, or an exhausted budget (which any
    forged cycle produces).  A ``-1`` never rejects: callers rerun the
    authoritative stored-field validator, which accepts the slow-but-valid
    shapes and raises the exact boundary diagnostics for the rest.
    """

    if budget <= 0:
        return -1
    expression_type = type(expression)
    fields = getattr(expression, "__dict__", None)
    if type(fields) is not dict:
        return -1
    if expression_type is Var:
        name = fields.get("name")
        if (
            type(name) is str
            and name.isidentifier()
            and type(fields.get("type")) is DataType
            and type(fields.get("is_ptr")) is bool
            and type(fields.get("is_restrict")) is bool
            and fields.get("tensor_access", False) is None
        ):
            return budget
        return -1
    if expression_type in (BinOp, Add, Mul):
        op = fields.get("op")
        if (
            type(op) is not str
            or op not in ("+", "-", "*", "/", "%")
            or (expression_type is Add and op != "+")
            or (expression_type is Mul and op != "*")
        ):
            return -1
        budget = _assignment_index_fast_ok(fields.get("left"), budget - 1)
        if budget < 0:
            return -1
        return _assignment_index_fast_ok(fields.get("right"), budget - 1)
    if expression_type is Literal:
        if (
            type(fields.get("value")) is int
            and type(fields.get("data_type")) is DataType
        ):
            return budget
        return -1
    if expression_type is ArrayAccess:
        if fields.get("tensor_access", False) is not None:
            return -1
        budget = _assignment_index_fast_ok(fields.get("array"), budget - 1)
        if budget < 0:
            return -1
        return _assignment_index_fast_ok(fields.get("index"), budget - 1)
    return -1


def _validate_assignment_index(expression: object) -> None:
    """Validate the typed expression subset admitted as a subscript index.

    The grammar is the shared stored-field, cycle-hardened index validator;
    only the diagnostic owner prefixes differ from the AddressOf boundary.
    A constructor-hot-path recognizer short-circuits provably valid common
    shapes first.
    """

    if _assignment_index_fast_ok(expression, 64) >= 0:
        return
    _validate_address_of_index(
        expression,
        path=(),
        active=set(),
        owner="assignment index",
        metadata_owner="assignment index ArrayAccess",
    )


def _validate_assignment_target(target: object) -> None:
    """Validate the deliberately small lvalue subset owned by ``Assign``.

    Every field is read from stored instance state and member chains are
    cycle-checked, so forged dataclass state fails with a controlled
    boundary error instead of an attribute fallback, hang, or recursion
    blowup.
    """

    missing = _MISSING_ADDRESS_OF_FIELD
    if type(target) is Var:
        fields = _stored_instance_fields(target)
        if not _is_assignment_name(fields.get("name", missing), allow_member=True):
            raise ScorchTypeError(
                "assignment Var.name must be an identifier or member path",
                code="invalid_assignment_target",
            )
        if type(fields.get("type", missing)) is not DataType:
            raise ScorchTypeError(
                "assignment Var.type must be a DataType",
                code="invalid_assignment_target",
            )
        if type(fields.get("is_ptr", missing)) is not bool:
            raise ScorchTypeError(
                "assignment Var.is_ptr must be a bool", code="invalid_assignment_target"
            )
        if type(fields.get("is_restrict", missing)) is not bool:
            raise ScorchTypeError(
                "assignment Var.is_restrict must be a bool",
                code="invalid_assignment_target",
            )
        if fields.get("tensor_access", missing) is not None:
            raise ScorchTypeError(
                "scalar/member Assign targets cannot carry tensor access metadata",
                code="invalid_assignment_target",
            )
        return
    if type(target) is ArrayAccess:
        # Constructor hot path: provably valid common subscript stores return
        # immediately; anything uncertain falls through to the authoritative
        # stored-field checks below.
        fast_fields = getattr(target, "__dict__", None)
        if type(fast_fields) is dict:
            fast_array = fast_fields.get("array")
            if type(fast_array) is Var:
                array_fast_fields = getattr(fast_array, "__dict__", None)
                if type(array_fast_fields) is not dict:
                    array_fast_fields = _EMPTY_INSTANCE_FIELDS
                fast_name = array_fast_fields.get("name")
                if (
                    type(fast_name) is str
                    and fast_name.isidentifier()
                    and type(array_fast_fields.get("type")) is DataType
                    and type(array_fast_fields.get("is_ptr")) is bool
                    and type(array_fast_fields.get("is_restrict")) is bool
                    and array_fast_fields.get("tensor_access", False) is None
                    and _assignment_index_fast_ok(fast_fields.get("index"), 64) >= 0
                ):
                    fast_metadata = fast_fields.get("tensor_access", False)
                    if fast_metadata is None:
                        return
                    if type(fast_metadata) is TensorAccessMetadata:
                        _validate_assignment_metadata(
                            fast_metadata,
                            expected_role=TensorAccessRole.RESULT_WRITE,
                            owner="assignment ArrayAccess",
                        )
                        return
    if type(target) is MemberAccess:
        visited_members: set[int] = set()
        base: object = target
        while type(base) is MemberAccess:
            member = cast(MemberAccess, base)
            if id(member) in visited_members:
                raise ScorchTypeError(
                    "assignment MemberAccess chain must be acyclic",
                    code="invalid_assignment_target",
                )
            visited_members.add(id(member))
            member_fields = _stored_instance_fields(member)
            member_name = member_fields.get("member", missing)
            if type(member_name) is not str or not member_name.isidentifier():
                raise ScorchTypeError(
                    "assignment MemberAccess members must be identifiers",
                    code="invalid_assignment_target",
                )
            base = member_fields.get("base", missing)
        if type(base) is not Var:
            raise ScorchTypeError(
                "assignment MemberAccess must have an exact Var root through exact "
                "MemberAccess bases",
                code="invalid_assignment_target",
            )
        root_fields = _stored_instance_fields(base)
        if not _is_assignment_name(
            root_fields.get("name", missing), allow_member=False
        ):
            raise ScorchTypeError(
                "assignment MemberAccess root name must be an identifier",
                code="invalid_assignment_target",
            )
        if type(root_fields.get("type", missing)) is not DataType:
            raise ScorchTypeError(
                "assignment MemberAccess root type must be a DataType",
                code="invalid_assignment_target",
            )
        if type(root_fields.get("is_ptr", missing)) is not bool:
            raise ScorchTypeError(
                "assignment MemberAccess root is_ptr must be a bool",
                code="invalid_assignment_target",
            )
        if type(root_fields.get("is_restrict", missing)) is not bool:
            raise ScorchTypeError(
                "assignment MemberAccess root is_restrict must be a bool",
                code="invalid_assignment_target",
            )
        if root_fields.get("tensor_access", missing) is not None:
            raise ScorchTypeError(
                "assignment MemberAccess root cannot carry tensor access metadata",
                code="invalid_assignment_target",
            )
        return
    if type(target) is not ArrayAccess:
        raise ScorchTypeError(
            "Assign.var must be an exact Var, MemberAccess, or ArrayAccess",
            code="invalid_assignment_target",
        )

    access_fields = _stored_instance_fields(target)
    array = access_fields.get("array", missing)
    if type(array) is not Var:
        raise ScorchTypeError(
            "assignment ArrayAccess.array must be an exact Var",
            code="invalid_assignment_target",
        )
    array_fields = _stored_instance_fields(array)
    if not _is_assignment_name(array_fields.get("name", missing), allow_member=True):
        raise ScorchTypeError(
            "assignment ArrayAccess.array name must be an identifier or member path",
            code="invalid_assignment_target",
        )
    if type(array_fields.get("type", missing)) is not DataType:
        raise ScorchTypeError(
            "assignment ArrayAccess.array type must be a DataType",
            code="invalid_assignment_target",
        )
    if type(array_fields.get("is_ptr", missing)) is not bool:
        raise ScorchTypeError(
            "assignment ArrayAccess.array is_ptr must be a bool",
            code="invalid_assignment_target",
        )
    if type(array_fields.get("is_restrict", missing)) is not bool:
        raise ScorchTypeError(
            "assignment ArrayAccess.array is_restrict must be a bool",
            code="invalid_assignment_target",
        )
    if array_fields.get("tensor_access", missing) is not None:
        raise ScorchTypeError(
            "assignment ArrayAccess.array cannot carry tensor access metadata",
            code="invalid_assignment_target",
        )
    _validate_assignment_index(access_fields.get("index", missing))
    metadata = access_fields.get("tensor_access", missing)
    if metadata is not None:
        _validate_assignment_metadata(
            metadata,
            expected_role=TensorAccessRole.RESULT_WRITE,
            owner="assignment ArrayAccess",
        )


class ForLoop(Stmt):
    """A for loop statement in C/C++."""

    def __init__(
        self,
        init: Optional[Union[VarInit, VarDecl]],
        cond: Expr,
        update: Union[Increment, FunctionCall, Assign],
        body: List[Stmt],
        omp_parallel_for: bool = False,
        omp_schedule: Optional[str] = None,
        unroll: bool = False,
        simd: bool = False,
        pre_parallel_body: Optional[List[Stmt]] = None,
        post_parallel_body: Optional[List[Stmt]] = None,
        omp_num_threads: Optional[str] = None,
        omp_chunk_expr: Optional[str] = None,
        before_parallel_body: Optional[List[Stmt]] = None,
    ):
        self.init = init
        self.cond = cond
        self.update = update
        self.body = body
        self.omp_parallel_for = omp_parallel_for
        self.omp_schedule = omp_schedule
        self.unroll = unroll
        self.simd = simd
        # Work-aware parallel policy (compiler/codegen.py emits these).
        # omp_num_threads: C++ expr for num_threads(...) (e.g. scorch_nthreads(work,rows)).
        # omp_chunk_expr:  C++ expr for the dynamic schedule chunk; when set the
        #   schedule becomes "dynamic, <omp_chunk_expr>" overriding omp_schedule's chunk.
        self.omp_num_threads = omp_num_threads
        self.omp_chunk_expr = omp_chunk_expr
        # Stable logical-loop identity used by post-CIN schedule lowering.
        self.scorch_index_var: Optional[str] = None
        # Stmts placed before the OpenMP region, or inside it before/after the
        # work loop. Serial pre-region construction lets RAII allocations throw
        # normally instead of terminating while unwinding across OpenMP.
        self.before_parallel_body = before_parallel_body
        self.pre_parallel_body = pre_parallel_body
        self.post_parallel_body = post_parallel_body


# A for loop styled for (auto XXX : YYY) { ... }
@dataclass(frozen=False)
class ForLoopAuto(Stmt):
    """A for loop statement in C/C++."""

    var: Var
    array: Expr
    body: List[Stmt]


@dataclass(frozen=False)
class LambdaDef(Stmt):
    """``auto NAME = [&](PARAMS) { BODY };`` -- one body, several call sites.

    This exists so a generated kernel can run ONE loop nest under two different
    calling conventions without holding two copies of it. That is not a
    formatting preference: emitting the same nest twice was measured to slow the
    copy that runs by up to 34%, with the second copy never executed, because
    the optimizer's per-function budgets are then spent on both. A
    parallel/serial gate whose two arms share a body therefore has to share it
    structurally.

    Parameters typed ``DataType.AUTO_REF`` make this a C++14 generic lambda.
    When every call site passes the same argument types -- which is the case
    this node is for, a shared body called once per chunk and once for the whole
    range -- that is a single instantiation, so the "one body" property is
    preserved rather than merely intended.
    """

    var: Var
    params: List[Var]
    body: List[Stmt]


class WhileLoop(Stmt):
    """A while loop statement in C/C++."""

    def __init__(self, cond: Expr, body: List[Stmt]):
        self.cond = cond
        self.body = body
        self.scorch_index_var: Optional[str] = None


@dataclass(frozen=False)
class IfThenElse(Stmt):
    """An if-then-else statement in C/C++."""

    cond: Optional[Expr] = None
    then_body: Optional[List[Stmt]] = None
    else_body: Optional[List[Stmt]] = None

    cond_list: Optional[List[Expr]] = None
    then_body_list: Optional[List[List[Stmt]]] = None

    make_last_case_else: bool = False

    result_storage: Optional[ResultStorageMetadata] = field(
        default=None,
        compare=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        _validated_result_storage(self.result_storage, "IfThenElse")


@dataclass(frozen=True)
class Cast(Expr):
    """An immutable typed cast expression."""

    expr: Expr
    data_type: DataType

    def __post_init__(self) -> None:
        if not isinstance(self.expr, Expr):
            raise ScorchTypeError(
                "Cast.expr must be an LLIR Expr", code="invalid_cast_expr"
            )
        if type(self.data_type) is not DataType:
            raise ScorchTypeError(
                "Cast.data_type must be a DataType", code="invalid_cast_data_type"
            )


@dataclass(frozen=True)
class Select(Expr):
    """An immutable C++ conditional selection, spelled ``cond ? a : b``.

    This is the expression-level counterpart of the :class:`IfThenElse`
    statement.  All three children are ordinary expressions; the statement
    form remains the only owner of branch statement lists.
    """

    cond: Expr
    when_true: Expr
    when_false: Expr

    def __post_init__(self) -> None:
        if not isinstance(self.cond, Expr):
            raise ScorchTypeError(
                "Select.cond must be an LLIR Expr", code="invalid_select_cond"
            )
        if not isinstance(self.when_true, Expr):
            raise ScorchTypeError(
                "Select.when_true must be an LLIR Expr", code="invalid_select_when_true"
            )
        if not isinstance(self.when_false, Expr):
            raise ScorchTypeError(
                "Select.when_false must be an LLIR Expr",
                code="invalid_select_when_false",
            )


@dataclass(frozen=True)
class Sizeof(Expr):
    """A sizeof expression."""

    data_type: DataType

    def __post_init__(self) -> None:
        if type(self.data_type) is not DataType:
            raise ScorchTypeError(
                "Sizeof.data_type must be a DataType", code="invalid_sizeof_data_type"
            )


_MISSING_ADDRESS_OF_FIELD = object()

# Keep recursive validation comfortably below Python's interpreter limit so a
# forged, deeply nested tree fails at the typed boundary rather than leaking a
# raw ``RecursionError``.
_MAX_VALIDATED_EXPRESSION_DEPTH = 256

# Shared read-only stand-in for a missing/forged ``__dict__`` so stored-field
# reads can use one dict fetch per node on validation hot paths.
_EMPTY_INSTANCE_FIELDS: dict = {}


class _AddressOfValidationError(TypeError):
    """A typed lvalue-boundary failure with an operand-relative field path."""

    code: Optional[str] = None

    def __init__(
        self,
        message: str,
        field_path: Tuple[str, ...] = (),
        *,
        code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.field_path = field_path
        if code is not None:
            self.code = code


def _address_of_instance_field(owner: object, name: str) -> object:
    """Read one stored field without falling back to dataclass defaults."""

    instance_fields = getattr(owner, "__dict__", None)
    if type(instance_fields) is not dict or name not in instance_fields:
        return _MISSING_ADDRESS_OF_FIELD
    return instance_fields[name]


def _stored_instance_fields(owner: object) -> dict:
    """All stored fields of one node, or the empty stand-in when forged away."""

    instance_fields = getattr(owner, "__dict__", None)
    if type(instance_fields) is not dict:
        return _EMPTY_INSTANCE_FIELDS
    return instance_fields


def _validate_address_of_metadata(
    metadata: object,
    *,
    path: Tuple[str, ...],
    owner: str = "AddressOf.operand ArrayAccess",
) -> None:
    if metadata is None:
        return
    if type(metadata) is not TensorAccessMetadata:
        raise _AddressOfValidationError(
            f"{owner} metadata must be TensorAccessMetadata or None",
            path,
            code="invalid_address_of_operand",
        )
    typed_metadata = cast(TensorAccessMetadata, metadata)
    if type(_address_of_instance_field(typed_metadata, "access_id")) is not AccessId:
        raise _AddressOfValidationError(
            f"{owner} metadata access_id must be an AccessId",
            path + ("access_id",),
            code="invalid_address_of_operand",
        )
    if type(_address_of_instance_field(typed_metadata, "tensor_id")) is not SymbolId:
        raise _AddressOfValidationError(
            f"{owner} metadata tensor_id must be a SymbolId",
            path + ("tensor_id",),
            code="invalid_address_of_operand",
        )
    index_ids = _address_of_instance_field(typed_metadata, "index_ids")
    if type(index_ids) is not tuple or any(
        type(index_id) is not IndexId for index_id in index_ids
    ):
        raise _AddressOfValidationError(
            f"{owner} metadata index_ids must be a tuple of IndexId values",
            path + ("index_ids",),
            code="invalid_address_of_operand",
        )
    if type(_address_of_instance_field(typed_metadata, "role")) is not TensorAccessRole:
        raise _AddressOfValidationError(
            f"{owner} metadata role must be a TensorAccessRole",
            path + ("role",),
            code="invalid_address_of_operand",
        )


def _validate_address_of_root_var(
    value: object,
    *,
    owner: str,
    path: Tuple[str, ...],
) -> None:
    if type(value) is not Var:
        raise _AddressOfValidationError(
            f"AddressOf.operand {owner} must be an exact Var",
            path,
            code="invalid_address_of_operand",
        )
    variable = cast(Var, value)
    name = _address_of_instance_field(variable, "name")
    if type(name) is not str or not name.isidentifier():
        raise _AddressOfValidationError(
            f"AddressOf.operand {owner} name must be a non-empty identifier",
            path + ("name",),
            code="invalid_address_of_operand",
        )
    if type(_address_of_instance_field(variable, "type")) is not DataType:
        raise _AddressOfValidationError(
            f"AddressOf.operand {owner} type must be a DataType",
            path + ("type",),
            code="invalid_address_of_operand",
        )
    if type(_address_of_instance_field(variable, "is_ptr")) is not bool:
        raise _AddressOfValidationError(
            f"AddressOf.operand {owner} is_ptr must be a bool",
            path + ("is_ptr",),
            code="invalid_address_of_operand",
        )
    if type(_address_of_instance_field(variable, "is_restrict")) is not bool:
        raise _AddressOfValidationError(
            f"AddressOf.operand {owner} is_restrict must be a bool",
            path + ("is_restrict",),
            code="invalid_address_of_operand",
        )
    if _address_of_instance_field(variable, "tensor_access") is not None:
        raise _AddressOfValidationError(
            f"AddressOf.operand {owner} cannot carry tensor access metadata",
            path + ("tensor_access",),
            code="invalid_address_of_operand",
        )


def _validate_address_of_index(
    expression: object,
    *,
    path: Tuple[str, ...],
    active: set[int],
    owner: str = "AddressOf.operand ArrayAccess index",
    metadata_owner: str = "AddressOf.operand ArrayAccess",
) -> None:
    """Validate one stored, acyclic assignment-index expression tree.

    ``owner``/``metadata_owner`` only parameterize diagnostic prefixes; the
    defaults keep every historical AddressOf message byte-identical while the
    same grammar backs other narrow index-expression boundaries.  The
    positional implementation fetches stored fields once per node and
    brackets only child recursion with cycle bookkeeping (leaves cannot
    participate in a cycle), keeping the shared validator cheap on the
    Assign construction hot path.
    """

    _validate_address_of_index_impl(expression, path, active, owner, metadata_owner)


def _validate_address_of_index_impl(
    expression: object,
    path: Tuple[str, ...],
    active: set[int],
    owner: str,
    metadata_owner: str,
) -> None:
    expression_type = type(expression)
    missing = _MISSING_ADDRESS_OF_FIELD
    fields = getattr(expression, "__dict__", None)
    if type(fields) is not dict:
        fields = _EMPTY_INSTANCE_FIELDS

    if expression_type is Var:
        if not _is_assignment_name(fields.get("name", missing), allow_member=True):
            raise _AddressOfValidationError(
                f"{owner} Var name must be an identifier or member path",
                path + ("name",),
                code="invalid_address_of_operand",
            )
        if type(fields.get("type", missing)) is not DataType:
            raise _AddressOfValidationError(
                f"{owner} Var type must be a DataType",
                path + ("type",),
                code="invalid_address_of_operand",
            )
        if type(fields.get("is_ptr", missing)) is not bool:
            raise _AddressOfValidationError(
                f"{owner} Var is_ptr must be a bool",
                path + ("is_ptr",),
                code="invalid_address_of_operand",
            )
        if type(fields.get("is_restrict", missing)) is not bool:
            raise _AddressOfValidationError(
                f"{owner} Var is_restrict must be a bool",
                path + ("is_restrict",),
                code="invalid_address_of_operand",
            )
        if fields.get("tensor_access", missing) is not None:
            raise _AddressOfValidationError(
                f"{owner} Var cannot carry tensor access metadata",
                path + ("tensor_access",),
                code="invalid_address_of_operand",
            )
        return

    if expression_type is Literal:
        if type(fields.get("value", missing)) is not int:
            raise _AddressOfValidationError(
                f"{owner} Literal value must be an int",
                path + ("value",),
                code="invalid_address_of_operand",
            )
        if type(fields.get("data_type", missing)) is not DataType:
            raise _AddressOfValidationError(
                f"{owner} Literal data_type must be a DataType",
                path + ("data_type",),
                code="invalid_address_of_operand",
            )
        return

    if expression_type is Sizeof:
        if type(fields.get("data_type", missing)) is not DataType:
            raise _AddressOfValidationError(
                f"{owner} Sizeof data_type must be a DataType",
                path + ("data_type",),
                code="invalid_address_of_operand",
            )
        return

    expression_id = id(expression)
    if expression_id in active:
        raise _AddressOfValidationError(
            f"{owner} must be acyclic",
            path,
            code="invalid_address_of_operand",
        )
    if len(active) >= _MAX_VALIDATED_EXPRESSION_DEPTH:
        raise _AddressOfValidationError(
            f"{owner} exceeds the maximum supported nesting depth",
            path,
            code="invalid_address_of_operand",
        )

    if expression_type in (BinOp, Add, Mul):
        op = fields.get("op", missing)
        if (
            type(op) is not str
            or op not in ("+", "-", "*", "/", "%")
            or (expression_type is Add and op != "+")
            or (expression_type is Mul and op != "*")
        ):
            raise _AddressOfValidationError(
                f"{owner} BinOp op must be a supported arithmetic operator",
                path + ("op",),
                code="invalid_address_of_operand",
            )
        active.add(expression_id)
        try:
            _validate_address_of_index_impl(
                fields.get("left", missing),
                path + ("left",),
                active,
                owner,
                metadata_owner,
            )
            _validate_address_of_index_impl(
                fields.get("right", missing),
                path + ("right",),
                active,
                owner,
                metadata_owner,
            )
        finally:
            active.remove(expression_id)
        return

    if expression_type is UnaryOp:
        op = fields.get("op", missing)
        if type(op) is not str or op not in ("+", "-"):
            raise _AddressOfValidationError(
                f"{owner} UnaryOp op must be '+' or '-'",
                path + ("op",),
                code="invalid_address_of_operand",
            )
        active.add(expression_id)
        try:
            _validate_address_of_index_impl(
                fields.get("operand", missing),
                path + ("operand",),
                active,
                owner,
                metadata_owner,
            )
        finally:
            active.remove(expression_id)
        return

    if expression_type is Cast:
        if type(fields.get("data_type", missing)) is not DataType:
            raise _AddressOfValidationError(
                f"{owner} Cast data_type must be a DataType",
                path + ("data_type",),
                code="invalid_address_of_operand",
            )
        active.add(expression_id)
        try:
            _validate_address_of_index_impl(
                fields.get("expr", missing),
                path + ("expr",),
                active,
                owner,
                metadata_owner,
            )
        finally:
            active.remove(expression_id)
        return

    if expression_type is FunctionCall:
        if not _is_assignment_name(fields.get("name", missing), allow_member=True):
            raise _AddressOfValidationError(
                f"{owner} FunctionCall name must be an identifier or member path",
                path + ("name",),
                code="invalid_address_of_operand",
            )
        template_arguments = fields.get("template_args", missing)
        if type(template_arguments) is not tuple or any(
            type(argument) is not DataType for argument in template_arguments
        ):
            raise _AddressOfValidationError(
                f"{owner} FunctionCall template_args must be a tuple of "
                "DataType values",
                path + ("template_args",),
                code="invalid_address_of_operand",
            )
        arguments = fields.get("args", missing)
        if type(arguments) is not tuple:
            raise _AddressOfValidationError(
                f"{owner} FunctionCall args must be a tuple",
                path + ("args",),
                code="invalid_address_of_operand",
            )
        active.add(expression_id)
        try:
            for argument_index, argument in enumerate(arguments):
                _validate_address_of_index_impl(
                    argument,
                    path + ("args", f"[{argument_index}]"),
                    active,
                    owner,
                    metadata_owner,
                )
        finally:
            active.remove(expression_id)
        return

    if expression_type is ArrayAccess:
        metadata = fields.get("tensor_access", missing)
        if metadata is not None:
            _validate_address_of_metadata(
                metadata,
                path=path + ("tensor_access",),
                owner=metadata_owner,
            )
            if (
                _address_of_instance_field(metadata, "role")
                is not TensorAccessRole.INPUT_READ
            ):
                raise _AddressOfValidationError(
                    f"{owner} metadata must have the INPUT_READ role",
                    path + ("tensor_access", "role"),
                    code="invalid_address_of_operand",
                )
        active.add(expression_id)
        try:
            _validate_address_of_index_impl(
                fields.get("array", missing),
                path + ("array",),
                active,
                owner,
                metadata_owner,
            )
            _validate_address_of_index_impl(
                fields.get("index", missing),
                path + ("index",),
                active,
                owner,
                metadata_owner,
            )
        finally:
            active.remove(expression_id)
        return

    raise _AddressOfValidationError(
        f"{owner} contains an unsupported LLIR expression",
        path,
        code="invalid_address_of_operand",
    )


def _validate_address_of_operand(operand: object) -> None:
    """Validate the exact syntactic lvalue subset admitted after unary ``&``."""

    if type(operand) is Var:
        _validate_address_of_root_var(operand, owner="Var", path=())
        return

    if type(operand) is MemberAccess:
        member_access = cast(MemberAccess, operand)
        member_path: Tuple[str, ...] = ()
        visited_members: set[int] = set()
        while type(member_access) is MemberAccess:
            if id(member_access) in visited_members:
                raise _AddressOfValidationError(
                    "AddressOf.operand MemberAccess chain must be acyclic",
                    member_path,
                    code="invalid_address_of_operand",
                )
            visited_members.add(id(member_access))
            member = _address_of_instance_field(member_access, "member")
            if type(member) is not str or not member.isidentifier():
                raise _AddressOfValidationError(
                    "AddressOf.operand MemberAccess members must be identifiers",
                    member_path + ("member",),
                    code="invalid_address_of_operand",
                )
            base = _address_of_instance_field(member_access, "base")
            if type(base) is MemberAccess:
                member_access = cast(MemberAccess, base)
                member_path += ("base",)
                continue
            _validate_address_of_root_var(
                base,
                owner="MemberAccess root",
                path=member_path + ("base",),
            )
            return

    if type(operand) is ArrayAccess:
        access = cast(ArrayAccess, operand)
        _validate_address_of_root_var(
            _address_of_instance_field(access, "array"),
            owner="ArrayAccess root",
            path=("array",),
        )
        index = _address_of_instance_field(access, "index")
        _validate_address_of_index(index, path=("index",), active=set())
        _validate_address_of_metadata(
            _address_of_instance_field(access, "tensor_access"),
            path=("tensor_access",),
        )
        return

    raise _AddressOfValidationError(
        "AddressOf.operand must be an exact Var, MemberAccess, or ArrayAccess",
        code="invalid_address_of_operand",
    )


@dataclass(frozen=True)
class AddressOf(Expr):
    """An immutable address-of expression, spelled ``&operand``."""

    operand: AssignmentTarget

    def __post_init__(self) -> None:
        _validate_address_of_operand(self.operand)


_GUARDED_CALL_COMPARISON_OPS = frozenset({"<", "<=", ">", ">=", "==", "!="})


class _GuardedCallValidationError(TypeError):
    """A guarded-call boundary failure with a node-relative field path."""

    code: Optional[str] = None

    def __init__(
        self,
        message: str,
        field_path: Tuple[str, ...] = (),
        *,
        code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.field_path = field_path
        if code is not None:
            self.code = code


def _validate_guarded_call_condition(
    value: object,
    *,
    path: Tuple[str, ...],
    active: set[int],
) -> None:
    """Validate one stored, acyclic ``&&``-conjunction of index comparisons."""

    value_id = id(value)
    if value_id in active:
        raise _GuardedCallValidationError(
            "GuardedCallStmt.cond must be acyclic",
            path,
            code="invalid_guarded_call_stmt",
        )
    if len(active) >= _MAX_VALIDATED_EXPRESSION_DEPTH:
        raise _GuardedCallValidationError(
            "GuardedCallStmt.cond exceeds the maximum supported nesting depth",
            path,
            code="invalid_guarded_call_stmt",
        )
    active.add(value_id)
    try:
        if type(value) is not BinOp:
            raise _GuardedCallValidationError(
                "GuardedCallStmt.cond must be an exact comparison or '&&' "
                "conjunction BinOp",
                path,
                code="invalid_guarded_call_stmt",
            )
        op = _address_of_instance_field(value, "op")
        if type(op) is not str:
            raise _GuardedCallValidationError(
                "GuardedCallStmt.cond operator must be an exact string",
                path + ("op",),
                code="invalid_guarded_call_stmt",
            )
        if op == "&&":
            _validate_guarded_call_condition(
                _address_of_instance_field(value, "left"),
                path=path + ("left",),
                active=active,
            )
            _validate_guarded_call_condition(
                _address_of_instance_field(value, "right"),
                path=path + ("right",),
                active=active,
            )
            return
        if op not in _GUARDED_CALL_COMPARISON_OPS:
            raise _GuardedCallValidationError(
                "GuardedCallStmt.cond comparisons must use one supported "
                "comparison operator",
                path + ("op",),
                code="invalid_guarded_call_stmt",
            )
        for side in ("left", "right"):
            try:
                _validate_address_of_index(
                    _address_of_instance_field(value, side),
                    path=path + (side,),
                    active=active,
                    owner="GuardedCallStmt.cond comparison operand",
                    metadata_owner="GuardedCallStmt.cond comparison ArrayAccess",
                )
            except _AddressOfValidationError as error:
                raise _GuardedCallValidationError(
                    str(error),
                    error.field_path,
                    code="invalid_guarded_call_stmt",
                ) from error
    finally:
        active.remove(value_id)


def _validate_guarded_call_callee(call: object, *, path: Tuple[str, ...]) -> None:
    """Validate the stored single call statement guarded by the condition."""

    if type(call) is not FunctionCallStmt:
        raise _GuardedCallValidationError(
            "GuardedCallStmt.call must be an exact FunctionCallStmt",
            path,
            code="invalid_guarded_call_stmt",
        )
    name = _address_of_instance_field(call, "name")
    if not _is_assignment_name(name, allow_member=True):
        raise _GuardedCallValidationError(
            "GuardedCallStmt.call name must be an identifier or member path",
            path + ("name",),
            code="invalid_guarded_call_stmt",
        )
    template_args = _address_of_instance_field(call, "template_args")
    if type(template_args) is not tuple or any(
        type(argument) is not DataType for argument in template_args
    ):
        raise _GuardedCallValidationError(
            "GuardedCallStmt.call template_args must be a tuple of DataType values",
            path + ("template_args",),
            code="invalid_guarded_call_stmt",
        )
    args = _address_of_instance_field(call, "args")
    if type(args) is not tuple:
        raise _GuardedCallValidationError(
            "GuardedCallStmt.call args must be a tuple",
            path + ("args",),
            code="invalid_guarded_call_stmt",
        )
    for index, argument in enumerate(args):
        argument_path = path + ("args", f"[{index}]")
        if type(argument) is AddressOf:
            try:
                _validate_address_of_operand(
                    _address_of_instance_field(argument, "operand")
                )
            except _AddressOfValidationError as error:
                raise _GuardedCallValidationError(
                    str(error),
                    argument_path + ("operand",) + error.field_path,
                    code="invalid_guarded_call_stmt",
                ) from error
            continue
        try:
            _validate_address_of_index(
                argument,
                path=argument_path,
                active=set(),
                owner="GuardedCallStmt.call argument",
                metadata_owner="GuardedCallStmt.call argument ArrayAccess",
            )
        except _AddressOfValidationError as error:
            raise _GuardedCallValidationError(
                str(error),
                error.field_path,
                code="invalid_guarded_call_stmt",
            ) from error


def _validate_guarded_call_fields(node: object) -> None:
    """Revalidate one guarded call from stored fields, never defaults."""

    _validate_guarded_call_condition(
        _address_of_instance_field(node, "cond"),
        path=("cond",),
        active=set(),
    )
    _validate_guarded_call_callee(
        _address_of_instance_field(node, "call"),
        path=("call",),
    )


@dataclass(frozen=True)
class GuardedCallStmt(Stmt):
    """An immutable single-line guarded call, spelled ``if (cond) call;``.

    This deliberately narrow statement owns the legacy inline prefetch-guard
    seams: exactly one call statement guarded by one condition, emitted
    unbraced on a single line.  The condition grammar is restricted to
    ``&&``-conjunctions of comparisons over assignment-index expressions, and
    call arguments are :class:`AddressOf` borrows or the same index grammar.
    :class:`IfThenElse` remains the only owner of general braced conditionals;
    this node does not represent else branches, statement lists, or arbitrary
    guarded statements.
    """

    cond: Expr
    call: FunctionCallStmt

    def __post_init__(self) -> None:
        _validate_guarded_call_fields(self)
