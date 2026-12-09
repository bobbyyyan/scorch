from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TYPE_CHECKING,
    Union,
    List,
)

import torch
import scorch_ops as native_ops

from ..exceptions import (
    ScorchValueError,
    raise_if_native_coded,
)
from .format import TensorFormat
from .utils import parse_format

if TYPE_CHECKING:
    from .stensor import STensor


KernelFn = Callable[..., Any]


# The int64 -> int32 index narrowing this module used to memoize in Python now lives
# where every caller reaches it: native_abi.h's checked_index_tensor. Keeping it here
# only covered the prebuilt kernels, and it handed the native validator a fresh int32
# tensor on every call, which stopped the structural verdict about that tensor from
# being memoized as well. `scorch_ops.abi_memo_clear()` is the replacement for the old
# clear_narrowed_index_cache(), and SCORCH_ABI_VALIDATE_MEMO=0 now disables narrowing
# and structural caching together (SCORCH_NARROW_INDEX_CACHE is gone).


@dataclass(frozen=True)
class PrebuiltMatmulSpec:
    lhs_rank: int
    rhs_rank: int
    lhs_format: str
    rhs_format: str
    output_format: str
    symbol_by_dtype: Mapping[torch.dtype, Sequence[str]]


@dataclass(frozen=True)
class ResolvedPrebuiltKernel:
    fn: KernelFn
    output_format: TensorFormat
    symbol_name: str


_MATMUL_PREBUILT_SPECS: List[PrebuiltMatmulSpec] = [
    PrebuiltMatmulSpec(
        lhs_rank=2,
        rhs_rank=2,
        lhs_format="d,s",
        rhs_format="d,d",
        output_format="dd",
        symbol_by_dtype={
            torch.float32: (
                "spmm_csr_float_v2",
                "prebuilt_spmm_csr_f32",
                "spmm_csr_float",
            ),
            torch.float64: (
                "spmm_csr_double_v2",
                "prebuilt_spmm_csr_f64",
                "spmm_csr_double",
            ),
            torch.int32: ("prebuilt_spmm_csr_i32",),
            torch.int64: ("prebuilt_spmm_csr_i64",),
        },
    ),
    PrebuiltMatmulSpec(
        lhs_rank=2,
        rhs_rank=2,
        lhs_format="d,s",
        rhs_format="d,s",
        output_format="ds",
        symbol_by_dtype={
            torch.float32: ("prebuilt_spmspm_csr_f32", "spmspm_csr_float"),
            torch.float64: ("prebuilt_spmspm_csr_f64",),
            torch.int32: ("prebuilt_spmspm_csr_i32",),
            torch.int64: ("prebuilt_spmspm_csr_i64",),
        },
    ),
    PrebuiltMatmulSpec(
        lhs_rank=2,
        rhs_rank=2,
        lhs_format="o,o",
        rhs_format="o,o",
        output_format="oo",
        symbol_by_dtype={torch.float32: ("spmspm_coo_float",)},
    ),
    PrebuiltMatmulSpec(
        lhs_rank=2,
        rhs_rank=2,
        lhs_format="o,o",
        rhs_format="d,d",
        output_format="dd",
        symbol_by_dtype={torch.float32: ("spmm_coo_float",)},
    ),
    PrebuiltMatmulSpec(
        lhs_rank=2,
        rhs_rank=1,
        lhs_format="d,s",
        rhs_format="d",
        output_format="d",
        symbol_by_dtype={
            torch.float32: ("prebuilt_spmv_csr_f32",),
            torch.float64: ("prebuilt_spmv_csr_f64",),
            torch.int32: ("prebuilt_spmv_csr_i32",),
            torch.int64: ("prebuilt_spmv_csr_i64",),
        },
    ),
]


def _resolve_symbol(
    candidates: Sequence[str],
) -> Tuple[Optional[KernelFn], Optional[str]]:
    for symbol_name in candidates:
        fn = getattr(native_ops, symbol_name, None)
        if fn is not None:
            return fn, symbol_name
    return None, None


# Resolution depends only on (ranks, format strings, requested output format,
# dtypes) — all static for a given kernel shape — so memoize it. On a warm call
# this collapses the whole spec scan + repeated parse_format() calls into a
# single dict lookup, eliminating a large slice of the per-call Python overhead
# that dominates SpMM latency on small matrices. The key space is tiny and
# bounded (a handful of formats/ranks/dtypes), so no eviction is needed.
def _matrix_product_symbol(
    lhs_format: str, rhs_format: str, dtype: torch.dtype
) -> Optional[str]:
    """The symbol a 2-D x 2-D product of these operand formats and this dtype resolves to in
    this build, or None: what ``resolve_prebuilt_matmul`` picks for it, read from the same
    table."""
    for spec in _MATMUL_PREBUILT_SPECS:
        if (spec.lhs_rank, spec.rhs_rank, spec.lhs_format, spec.rhs_format) == (
            2,
            2,
            lhs_format,
            rhs_format,
        ):
            symbols = spec.symbol_by_dtype.get(dtype)
            return None if symbols is None else _resolve_symbol(symbols)[1]
    return None


def csr_dense_symbol(dtype: torch.dtype) -> Optional[str]:
    """The symbol a CSR x dense -> dense product of this dtype resolves to in this build, or
    None. ops.py asks, to tell the C entry point which products it may make itself."""
    return _matrix_product_symbol("d,s", "d,d", dtype)


def csr_csr_symbol(dtype: torch.dtype) -> Optional[str]:
    """The symbol a CSR x CSR -> CSR product of this dtype resolves to in this build, or None.
    ops.py asks, to know where two torch CSR operands' product is the prebuilt kernel's.
    """
    return _matrix_product_symbol("d,s", "d,s", dtype)


_RESOLVE_MISS = object()
_resolve_matmul_cache: dict = {}


def resolve_prebuilt_matmul(
    a: "STensor",
    b: "STensor",
    output_format: Optional[Union[TensorFormat, str, List[str]]] = None,
) -> Optional[ResolvedPrebuiltKernel]:
    of_key = tuple(output_format) if isinstance(output_format, list) else output_format
    if of_key is not None and not isinstance(of_key, (str, tuple)):
        of_key = str(of_key)
    # Keyed on str(format) rather than the TensorFormat object: str is memoized on the
    # format now, so reading it is an attribute lookup, and CPython caches a string's
    # hash -- whereas hashing the format itself recurses through its tuple of
    # LevelFormat on every lookup, which measured no better than rebuilding the string.
    cache_key = (
        a.dim(),
        b.dim(),
        str(a.format),
        str(b.format),
        of_key,
        a.dtype,
        b.dtype,
    )
    cached = _resolve_matmul_cache.get(cache_key, _RESOLVE_MISS)
    if cached is not _RESOLVE_MISS:
        return cached
    resolved = _resolve_prebuilt_matmul_uncached(a, b, output_format)
    _resolve_matmul_cache[cache_key] = resolved
    return resolved


def _resolve_prebuilt_matmul_uncached(
    a: "STensor",
    b: "STensor",
    output_format: Optional[Union[TensorFormat, str, List[str]]] = None,
) -> Optional[ResolvedPrebuiltKernel]:
    if a.dtype != b.dtype:
        return None

    requested_format = (
        str(parse_format(output_format)) if output_format is not None else None
    )
    a_format = str(a.format)
    b_format = str(b.format)
    a_rank = a.dim()
    b_rank = b.dim()

    for spec in _MATMUL_PREBUILT_SPECS:
        if a_rank != spec.lhs_rank or b_rank != spec.rhs_rank:
            continue
        if a_format != spec.lhs_format or b_format != spec.rhs_format:
            continue
        if requested_format is not None and requested_format != str(
            parse_format(spec.output_format)
        ):
            continue
        symbols = spec.symbol_by_dtype.get(a.dtype)
        if symbols is None:
            continue
        fn, symbol_name = _resolve_symbol(symbols)
        if fn is None or symbol_name is None:
            continue
        return ResolvedPrebuiltKernel(
            fn=fn,
            output_format=parse_format(spec.output_format),
            symbol_name=symbol_name,
        )

    return None


# ---------------------------------------------------------------------------
# Fused prebuilt kernel specs (SpMM + postops)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrebuiltFusedSpec:
    lhs_format: str
    rhs_format: str
    post_op_kinds: Tuple[str, ...]
    symbol_by_dtype: Mapping[torch.dtype, Sequence[str]]


@dataclass(frozen=True)
class ResolvedPrebuiltFusedKernel:
    fn: KernelFn
    symbol_name: str


_FUSED_PREBUILT_SPECS: List[PrebuiltFusedSpec] = [
    # CSR x dense + bias + relu
    PrebuiltFusedSpec(
        lhs_format="d,s",
        rhs_format="d,d",
        post_op_kinds=("add", "relu"),
        symbol_by_dtype={torch.float32: ("spmm_csr_bias_relu_float",)},
    ),
    # CSR x dense + bias only
    PrebuiltFusedSpec(
        lhs_format="d,s",
        rhs_format="d,d",
        post_op_kinds=("add",),
        symbol_by_dtype={torch.float32: ("spmm_csr_bias_float",)},
    ),
]


def resolve_prebuilt_fused(
    a_format: str,
    b_format: str,
    post_op_kinds: Tuple[str, ...],
    dtype: torch.dtype,
) -> Optional[ResolvedPrebuiltFusedKernel]:
    """Match against prebuilt fused kernels. Returns kernel or None."""
    for spec in _FUSED_PREBUILT_SPECS:
        if a_format != spec.lhs_format or b_format != spec.rhs_format:
            continue
        if post_op_kinds != spec.post_op_kinds:
            continue
        symbols = spec.symbol_by_dtype.get(dtype)
        if symbols is None:
            continue
        fn, symbol_name = _resolve_symbol(symbols)
        if fn is None or symbol_name is None:
            continue
        return ResolvedPrebuiltFusedKernel(fn=fn, symbol_name=symbol_name)
    return None


# The prebuilt kernels that read each CSR row's entries in any order (they sum a row's entries
# wherever they sit) and take a row that holds each column once, which their bindings check
# (csrc/native_abi.h, the BinaryContract values that end in AnyOrder): the drop-in SpMM, and
# the typed SpMMs and SpMVs.
ANY_ORDER_KERNELS = frozenset(
    {"spmm_csr_float_v2", "spmm_csr_double_v2"}
    | {f"prebuilt_spmm_csr_{t}" for t in ("f32", "f64", "i32", "i64")}
    | {f"prebuilt_spmv_csr_{t}" for t in ("f32", "f64", "i32", "i64")}
)


def execute_prebuilt_binary_kernel(
    kernel_fn: KernelFn,
    a: "STensor",
    b: "STensor",
    nthreads: Optional[int] = None,
    atparallel: bool = False,
    any_order: bool = False,
) -> Tuple[Any, Tuple[int, ...]]:
    """``kernel_fn``'s product of ``a`` and ``b``. ``any_order`` for a kernel in
    ``ANY_ORDER_KERNELS``: ``a``'s rows are then passed as the caller gave them when they are
    not ordered (``SparseStorage._any_order``), with no sorted copy."""
    if b.dim() == 2:
        result_shape: Tuple[int, ...] = (a.shape[0], b.shape[1])
    elif b.dim() == 1:
        result_shape = (a.shape[0],)
    else:
        raise ScorchValueError(
            f"Unsupported RHS rank for prebuilt matmul kernel: {b.dim()}",
            code="prebuilt_kernel_operand_rank_mismatch",
        )

    args = [result_shape]
    for tensor in (a, b):
        args.append(tensor.shape)  # type: ignore[arg-type]
        if any_order and tensor is a and a.storage.unordered_levels:
            modes, value = a.storage._any_order()
            args.append([list(arrays) for arrays in modes])  # type: ignore[arg-type]
            args.append(value)  # type: ignore[arg-type]
            continue
        args.append(tensor._native_mode_indices())  # type: ignore[arg-type]
        args.append(tensor._raw_values)  # type: ignore[arg-type]

    # nthreads/atparallel are only supplied for the drop-in SpMM -- spmm_csr_float_v2
    # and spmm_csr_double_v2, the two instantiations of the one kernel that accepts
    # nthreads_override/atparallel; the caller gates on symbol_name. atparallel launches the SpMM on torch's intra-op pool so it
    # shares one warm team with the pipeline's torch epilogue.
    #
    # The native checks refuse a repeated COO coordinate, an index past the 32-bit
    # position bound and operands that give one index two extents as coded text; each
    # leaves here as its structured error (exceptions.raise_if_native_coded).
    try:
        if nthreads is not None:
            return (
                kernel_fn(*args, nthreads_override=nthreads, atparallel=atparallel),
                result_shape,
            )
        return kernel_fn(*args), result_shape
    except RuntimeError as error:
        raise_if_native_coded(error)
        raise
