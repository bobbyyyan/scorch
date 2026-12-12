from __future__ import annotations
import math
import os
import weakref
from collections.abc import Sequence
from copy import deepcopy
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)

import torch

from .compiler.cin import (
    IndexStmt,
    TensorVar,
    ForAll,
    IndexVar,
    Workspace,
    Where,
    TensorAssign,
)
from .compiler.cin_lowerer import CINLowerer
from .compiler.cin_analysis import normalize_cin
from .compiler.compile_options import CompileOptions
from .compiler.codegen import LLIRLowerer
from .compiler.compilation_context import CompilerStageId, CompilationContext
from ..exceptions import (
    GeneratedKernelCacheError,
    IndexCapacityError,
    ScorchAssertionError,
    ScorchNotImplementedError,
    ScorchRuntimeError,
    ScorchTypeError,
    TensorFormatError,
    TensorIndexError,
    TensorLayoutError,
    TensorStorageError,
    TensorTypeError,
    TensorValidationError,
    raise_if_native_coded,
)
from .format import (
    MAX_INDEX_POSITION,
    TensorFormat,
    LevelFormat,
    LevelType,
    audit_format_state,
    dense_prefix_unaddressable,
    owned_format,
)
from .layout import (
    TensorLayout,
    TensorMetadata,
    _normalize_shape,
)

# Names only -- plan.py imports torch and the native extension, nothing from this
# module, so there is no cycle. Imported as constants because _set_state runs on
# every STensor construction and must not pay a function call for this.
from .plan import (
    PLANS_ATTR as _PLANS_ATTR,
    SEEN_ATTR as _PLAN_SEEN_ATTR,
    DECLINES_ATTR as _PLAN_DECLINES_ATTR,
    GRAD_ATTR as _PLAN_GRAD_ATTR,
    PINNED_ATTR as _PLAN_PINNED_ATTR,
)
from .storage import (
    AuditedIndex,
    IndexModes,
    SparseStorage,
    TensorIndex,
    repeated_coordinate_in,
    stored_coordinates,
    tensor_version,
    _canonical_storage,
    _index_components,
    _owned_sparse_storage,
    _owned_tensor_index_components,
    _validate_index_storage,
)
from . import result_bound

# Autograd for the stored values. It imports storage, layout and exceptions only, so
# there is no cycle.
from . import stensor_grad as _grad
from . import blocked as _blocked
from .stensor_grad import AUTOGRAD_VALUES as _AUTOGRAD_VALUES
from .result_bound import EntryBound, entry_bound
from .utils import (
    parse_format,
    _kernel_name,
    _load_validated_prepared_kernel,
    _prepare_jit_build,
)

if TYPE_CHECKING:
    # Annotations only: ``ops`` imports this module, so the classes are read from it
    # at call time (``_call_options``).
    from .ops import _DeferredCompilation, _DeferredOptions

# Whether `_wrap_generated_result` may take a kernel's index arrays instead of copying
# them; see that function for what makes it safe and for the one call site that opts
# out. `SCORCH_ADOPT_KERNEL_INDICES=0` turns it off, so the two states can be compared
# in one binary.
_ADOPT_KERNEL_INDICES = os.environ.get("SCORCH_ADOPT_KERNEL_INDICES", "1") not in (
    "0",
    "false",
    "False",
)

# The same value in a mutable cell. `_wrap_generated_result` reads the cell rather than
# taking the flag as a default argument, because a default argument is bound once when
# the function is defined -- which would confine any measurement of what adoption is
# worth to a comparison between two processes. Timing both states in one process is
# strictly better evidence, and this is what makes it possible.
_ADOPT_CELL = [_ADOPT_KERNEL_INDICES]


def _compilation_context_at_boundary(
    compilation_context: Optional[CompilationContext],
    compile_options: CompileOptions,
) -> CompilationContext:
    """Create or validate the one timing owner paired with the one snapshot."""

    if compilation_context is not None:
        if type(compilation_context) is not CompilationContext:
            raise ScorchTypeError(
                "_compilation_context must be a CompilationContext instance",
                code="compilation_context_type_invalid",
            )
        if compilation_context.compile_options is not compile_options:
            raise ScorchTypeError(
                "_compilation_context must retain this compilation's exact "
                "CompileOptions snapshot",
                code="compilation_context_type_invalid",
            )
        return compilation_context
    return CompilationContext(compile_options=compile_options)


def _refuse_oversized_result_arrays(
    mode_indices: Sequence[Sequence[torch.Tensor]], value: torch.Tensor
) -> None:
    """Refuse a sparse kernel result with more entries than a 32-bit position addresses.

    A kernel keeps a result level's positions in ``int``.  The kernels that append one
    entry at a time refuse the entry that would pass ``2**31 - 1`` themselves
    (``scorch_vector_set``, csrc/header.h).  The two-pass kernels count a level's
    entries in 64 bits, allocate that many, and narrow the counts when they store them
    as positions, in their own text and with no check.  So a level past the bound comes
    back with arrays of the true lengths and wrapped positions inside them.  The lengths
    are exact in every assembly form, which makes this test exact as well, at one
    ``numel`` per array, and it is here because the sparse results of both compilers'
    kernels and of the prebuilt kernels are wrapped here.  An all-dense result does not come this
    way: it has no positions, and its bound is its kernel's (``_dense_result_parts``).
    """
    for level, arrays in enumerate(mode_indices):
        for array in arrays:
            if array.numel() > MAX_INDEX_POSITION:
                raise IndexCapacityError(
                    f"a kernel returned {array.numel()} index entries at level "
                    f"{level} of its result; a 32-bit position addresses at most "
                    f"{MAX_INDEX_POSITION}"
                )
    if value.numel() > MAX_INDEX_POSITION:
        raise IndexCapacityError(
            f"a kernel returned {value.numel()} values in a sparse result; a 32-bit "
            f"position addresses at most {MAX_INDEX_POSITION}"
        )


def _finalize_generated_mode_indices(
    tensor_format: TensorFormat,
    mode_indices: Sequence[Sequence[torch.Tensor]],
) -> List[List[torch.Tensor]]:
    """Finish zero-initialized trailing compressed positions from JIT output."""
    finalized = [list(arrays) for arrays in mode_indices]
    for level, level_format in enumerate(tensor_format.get_level_formats()):
        if level_format.get_level_type() != LevelType.COMPRESSED:
            continue
        positions = finalized[level][0]
        if positions.numel() == 0 or positions[-1].item() != 0:
            continue
        nonzero = torch.nonzero(positions, as_tuple=False).flatten()
        if nonzero.numel() == 0:
            continue
        last_written = int(nonzero[-1].item())
        repaired = positions.clone()
        repaired[last_written + 1 :] = repaired[last_written]
        finalized[level][0] = repaired
    return finalized


# --------------------------------------------------------------------------- #
# Generated dense results
#
# A generated kernel's *dense* result is described completely by (physical shape, format,
# mode order, name, dtype, device): the index -- every level dense, so every per-mode
# array tuple is empty -- the layout, and the metadata. Only the values tensor differs
# between calls, and rebuilding the rest was 7.3 us of the 19.4 us a warm 64x64
# `einsum("ik,kj->ij", ..., format="dd")` spent in Python.
#
# This is the same trade as `_DENSE_PARTS_CACHE` above, made sound the same way. The
# layout and the metadata cannot change once built (format.py, "Read-only stored
# state"), so every result may hold the same ones. So may every result hold the same
# index arrays: a dense index has none, its per-mode array tuples are empty, and there
# is nothing shared that a holder could write through.
#
# A *sparse* result keeps the ordinary path. Its index arrays are different arrays on
# every call, so the index cannot be shared, and what is left to hold is the layout,
# which `TensorLayout.from_physical_shape` already caches.
#
# Set the bound to 0 for a same-binary control arm: installation stops and every call
# takes the ordinary path, which is what happened before this existed.
# --------------------------------------------------------------------------- #
_RESULT_PARTS_CACHE: dict = {}
_RESULT_PARTS_CACHE_MAX = 512


def _dense_result_parts(
    shape: Tuple[int, ...],
    tensor_format: TensorFormat,
    mode_indices: Sequence[Sequence[torch.Tensor]],
    mode_order: Optional[Sequence[int]],
    name: Optional[str],
    value: torch.Tensor,
    adopt: bool,
) -> Optional[Tuple[AuditedIndex, TensorLayout, TensorMetadata]]:
    """The constant parts of a dense generated result, or None to take the long way.

    Declines unless the format is all-dense *and* the kernel handed back no index
    arrays. The second condition is not redundant: an all-dense format requires zero
    arrays per level, and it is `_normalize_mode_indices` inside the ordinary path that
    enforces it, so a shortcut that assumed it would turn a fail-closed check into a
    silent one.
    """
    if not tensor_format.is_dense():
        return None
    if any(arrays for arrays in mode_indices):
        return None
    # `adopt` is deliberately absent: it decides whether the index arrays are copied, and
    # an all-dense index has none, so the two settings build the same parts.
    key = (
        tuple(shape),
        tensor_format,
        None if mode_order is None else tuple(mode_order),
        name,
        value.dtype,
        value.device,
    )
    cached = _RESULT_PARTS_CACHE.get(key)
    if cached is not None:
        return cached
    # Build the parts with the checks the ordinary path below makes, so what is cached
    # is what that path produces rather than a second implementation of it.
    audited = _index_components(
        tensor_format,
        _finalize_generated_mode_indices(tensor_format, mode_indices),
        mode_order,
        None,
        not adopt,
    )
    index_format, _, order, index_dtype = audited
    layout = TensorLayout.from_physical_shape(shape, index_format, order, index_dtype)
    # `_from_owned_layout` and not the public constructor: a runtime tensor's
    # metadata and storage share one layout object, which `_set_state` checks by
    # identity. The public constructor detaches the layout it is handed, which
    # would make the two differ.
    metadata = TensorMetadata._from_owned_layout(
        "tensor" if name is None else name,
        value.dtype,
        value.device,
        layout,
        False,
    )
    parts = (audited, layout, metadata)
    if len(_RESULT_PARTS_CACHE) < _RESULT_PARTS_CACHE_MAX:
        _RESULT_PARTS_CACHE[key] = parts
    return parts


def _wrap_generated_result(
    shape: Tuple[int, ...],
    tensor_format: Any,
    result_cpp: Any,
    mode_order: Optional[Sequence[int]] = None,
    name: Optional[str] = None,
    adopt: Optional[bool] = None,
) -> "STensor":
    """Turn a kernel's result into an STensor.

    Every dispatch path that runs a kernel -- prebuilt or generated -- ends with the
    same four steps: finish the zero-initialized trailing positions, describe the
    arrays, build the storage, name the tensor. This was written out at nine call sites --
    eight in ops.py and one in `STensor.to_sparse` -- which is nine chances to forget the
    first step; it is one function now.

    The result's index is declared *trusted*, so the O(nnz) structural walk is skipped
    unless `storage._VALIDATE_KERNEL_RESULTS` is on (`tests/conftest.py` turns it on, so
    every test still walks every generated result). The cheap per-array checks -- dtype,
    rank, contiguity, device, arity -- run either way. See that flag for why this follows
    `torch.sparse.check_sparse_tensor_invariants` rather than inventing a policy.

    An **all-dense** result takes a shortcut: its index, layout and metadata are
    constants of (shape, format, mode order, name, dtype, device), so they are built once
    per key and shared. Only the values tensor differs between calls. See
    `_dense_result_parts` for what it declines and why the "no index arrays" half of that
    test is not redundant. A sparse result takes the ordinary path below.

    ``adopt`` takes the kernel's index arrays as they are rather than copying them;
    ``None`` means "whatever the process is configured for" (``_ADOPT_CELL``), and an
    explicit ``False`` opts a single call site out for good.
    The copy exists so that a *caller* cannot invalidate a validated tensor by mutating
    what it passed in, which does not apply to a buffer a kernel allocated for its own
    output microseconds ago -- and Scorch already treats the result's *values* exactly
    that way, sharing them through ``detach`` rather than cloning. Adopting and skipping
    the walk are together worth 1.04-1.15x of a whole sparse-result ``einsum`` on both
    hosts (measured with the two arms and an A/A copy interleaved in one process).

    Adopting is only sound where the kernel's output index arrays do not alias an
    *input's*. Sharing index buffers between a result and its operand would be safe only
    while nothing ever writes through an STensor's index arrays in place, which is not a
    property this code establishes anywhere, so the rule is per call site and not a
    global bet:

    * **Generated kernels allocate their output arrays.** Every sparse output level in
      the emitted C++ comes from a `torch::empty` sized from the counted extent
      (`compiler/cin_lowerer.py`, the output-buffer block), so no generated result can
      alias an operand. This is structural, not sampled.
    * **Prebuilt kernels with a sparse result allocate too** -- `kernels.h` builds fresh
      `C0_crd_torch` / `C1_pos_torch` tensors -- and the dense-output ones have no index
      arrays at all.
    * **SDDMM is the exception, and it is a real one.** `sddmm_coo_float_prebuilt`
      assigns `D.storage.index.mode_indices = S_mode_indices` (`csrc/kernels.h`): its
      result keeps the sparsity pattern of its operand and returns that operand's own
      arrays. The copy is what makes that safe today, so `ops.einsum` passes
      ``adopt=False`` at the SDDMM site. `test_sddmm_result_does_not_alias_its_operand`
      fails if that opt-out is ever removed.
    """
    if adopt is None:
        adopt = _ADOPT_CELL[0]
    # Accept either spelling of a format: callers pass a TensorFormat in most places
    # and a string in one, and `_finalize_generated_mode_indices` needs the parsed form.
    tensor_format = parse_format(tensor_format)
    # One `.storage` hop rather than two: these are pybind property reads, and the pair
    # of them was 0.6 us of a 7.3 us wrap.
    result_storage = result_cpp.storage
    kernel_mode_indices = result_storage.index.mode_indices
    value = result_storage.value
    parts = _dense_result_parts(
        shape, tensor_format, kernel_mode_indices, mode_order, name, value, adopt
    )
    if parts is not None:
        cached_audited, cached_layout, cached_metadata = parts
        # `_from_validated` skips the shape-against-storage check that `STensor.__init__`
        # does; the layout was built from this same `shape` and the cache key contains it,
        # so that check could only ever pass. `_set_state` still compares the metadata's
        # layout, dtype and device against the storage's.
        return STensor._from_validated(
            cached_metadata,
            SparseStorage(
                cached_layout,
                value,
                _audited_index=cached_audited,
                _trusted_index=True,
            ),
        )
    _refuse_oversized_result_arrays(kernel_mode_indices, value)
    # The cheap per-array checks, once, on the arrays the kernel returned: type, dtype,
    # rank, contiguity, device, one array per level. `not adopt` copies them first.
    audited = _index_components(
        tensor_format,
        _finalize_generated_mode_indices(tensor_format, kernel_mode_indices),
        mode_order,
        None,
        not adopt,
    )
    index_format, _, order, index_dtype = audited
    # Build the storage here rather than letting STensor do it, because this is the one
    # construction site that may declare the index trusted: these arrays came out of our
    # own codegen microseconds ago. `SparseStorage` then skips the O(nnz) structural walk
    # unless `storage._VALIDATE_KERNEL_RESULTS` is on, which the test suite turns on.
    # Keeping the decision here means STensor's public signature does not grow a way for
    # a caller to declare their own arrays trusted.
    layout = TensorLayout.from_physical_shape(shape, index_format, order, index_dtype)
    storage = SparseStorage(layout, value, _audited_index=audited, _trusted_index=True)
    # `_from_validated`, not `STensor(storage=...)`: the public path re-owns the storage
    # it is handed, which rebuilds through `mode_indices=` and so clones every index
    # array and walks it again -- discarding both the adoption and the trust granted one
    # line above, on every generated kernel result. The re-own is right for a caller's
    # storage and wrong for our own. This mirrors the cached branch above: the shape
    # check `__init__` performs could only ever pass here, because `layout` was built
    # from this same `shape`, and `_set_state` still checks the metadata's layout, dtype
    # and device against the storage's.
    metadata = TensorMetadata._from_owned_layout(
        "tensor" if name is None else name,
        value.dtype,
        value.device,
        layout,
        False,
    )
    return STensor._from_validated(metadata, storage)


_MAX_FORMAT_BIT_WIDTH = (1 << 63) - 1

# One message for a runtime construction that lacks a part, from the public constructor
# and from `STensor._from_parts`.
_MISSING_PARTS = (
    "runtime STensor construction requires shape, index, and value; "
    "missing {}. Use TensorSpec for compile-only tensors."
)


def _owned_sparse_format(tensor_format: TensorFormat) -> TensorFormat:
    """The format a ``to_sparse`` result holds, from one parsed public format.

    A format's fields are read-only and were validated when it was built (format.py,
    "Read-only stored state"), so nothing a caller does later can change the result's
    declared layout. What is left to check here is what this entry point allows beyond
    the constructor: an exact ``TensorFormat``, and bit widths that fit a signed int64.
    The levels are those ``audit_format_state`` reads, so an ``int``-subclass width is an
    exact ``int`` before it is compared.
    """

    if type(tensor_format) is not TensorFormat:
        raise TensorTypeError(
            "to_sparse format must be an exact TensorFormat",
            code="tensor_format_type_invalid",
        )
    levels = audit_format_state(tensor_format)
    if levels is None:
        raise TensorFormatError(
            "to_sparse format has malformed stored state",
            code="value_object_state_corrupt",
        )
    for level in levels:
        if level.bit_width is not None and level.bit_width > _MAX_FORMAT_BIT_WIDTH:
            raise TensorFormatError(
                "to_sparse format level bit_width must be a positive "
                "signed-int64 exact int or None",
                code="level_format_bit_width_invalid",
            )
    return owned_format(tensor_format)


class Window(object):
    """A tensor window object that describes the slice into a physical storage (TensorStorage)
    or another logical tensor (Tensor)
    Contains:
        - an offset for the starting coordinate of the window
        - a shape tuple for the shape of the window
        - a step tuple for the step of the window
    """

    def __init__(self, offset: Tuple[int], shape: Tuple[int], step: Tuple[int]):
        self.offset = offset
        self.shape = shape
        self.step = step

    def __str__(self):
        return f"Window(offset={self.offset}, shape={self.shape}, step={self.step})"

    def __repr__(self):
        return f"Window(offset={self.offset}, shape={self.shape}, step={self.step})"

    def __copy__(self):
        return Window(deepcopy(self.offset), deepcopy(self.shape), deepcopy(self.step))


# --------------------------------------------------------------------------- #
# Dense from_torch
#
# Everything about a dense operand except its values is a function of
# (shape, dtype, device, name, mode_order) alone: the format, the per-mode index arrays
# (all empty), the layout, and the metadata. Rebuilding them on every call is the single
# largest cost in a small matmul -- wrapping the dense right-hand operand was ~51% of
# `scorch.matmul` on a 64x64 SpMM, all of it discarded when the call returned.
#
# So build them once per key with `STensor._from_parts`, the constructor every
# construction inside this module uses, and reuse them. The cached parts are whatever
# that path produced, not a reimplementation of it, and a test asserts the fast and
# ordinary paths agree field by field.
#
# Sharing is safe because TensorLayout, TensorMetadata and TensorFormat cannot change
# once built (format.py, "Read-only stored state"), and a dense tensor's mode-index
# arrays are empty tuples.
# --------------------------------------------------------------------------- #
_DENSE_PARTS_CACHE: dict = {}
_DENSE_PARTS_CACHE_MAX = 512


# --------------------------------------------------------------------------- #
# The copy a non-contiguous dense operand needs
#
# `SparseStorage` holds a flat contiguous values array, so a dense operand that is a
# transposed view -- `W.T`, `x.permute(1, 0)`, a strided slice -- must be materialized.
# For a contiguous operand `.reshape(-1)` is a view and the STensor shares the caller's
# buffer, which is what it has always done; for a non-contiguous one it is a full copy,
# paid again on every call even when the operand has not changed since the last one.
#
# So remember it. The entry is keyed on the identity of the *base* tensor rather than the
# view, because the view is a fresh object per call (`W.T` inside a loop) while its base is
# the parameter that persists. Three things must hold for a hit, and the first is why a
# reused allocator address cannot fool it:
#
#   * the weak reference still resolves to the same base object,
#   * the base's version counter is unchanged -- torch shares one counter between a tensor
#     and every view of it, so any in-place torch write through any of them is a miss,
#   * the copy's own counter is unchanged, because the copy is handed out as the STensor's
#     values and a write through those would otherwise be served to the next caller.
#
# Two STensors built from the same unmodified operand therefore share one values buffer,
# where before they held separate copies. That is not a new kind of sharing: an STensor over
# a *contiguous* operand has always shared the caller's buffer, and the result of a kernel
# shares its values through `detach`. It does mean a write through one sibling's `.values`
# is visible in the other until the next lookup notices the version move.
#
# What none of that sees is a write through a raw pointer or a numpy view, which bumps no
# counter. Nothing in Scorch sees those -- index validation has the same blind spot, and so
# does autograd -- but here the consequence is a stale *value* rather than a skipped check,
# so it is said plainly: an operand mutated behind torch's back and then multiplied again
# reads as unchanged. `SCORCH_MEMO_OPERAND_COPY=0` turns this off in the same binary, which
# is also how it is measured.
#
# The retained copies are the other cost. Peak memory during a call does not change -- the
# copy was always being made -- but steady state grows by one copy per live memoized
# operand. Hence a small bound, and a sweep of entries whose base has died, so the bound
# counts copies that are still reachable rather than corpses.
#
# A memo that cannot hit is a tax on every call, and `plan.py` met this exact problem
# first: "a plan that declines costs the call it declined ... which is above the noise
# floor and therefore a regression on any call site that repeats a product a plan cannot
# serve." Measured here, an operand refilled in place every call -- a dataloader's buffer --
# paid 1.11x on the smallest cell for a lookup that could never pay. So the same answer:
# after enough consecutive misses with nothing served, stop consulting, which returns such a
# call site to exactly what it cost before this existed.
#
# What is counted is the *stale* miss -- the key was present and the version had moved --
# and not the cold miss, where the key was simply new. That distinction is the whole signal.
# A changing operand produces a stale miss on every call; a program with more distinct
# stable operands than the bound, or a deep model on its first forward, produces cold
# misses and then hits. Counting all misses alike would withdraw the memo from the second
# case, which is the case it exists for.
# --------------------------------------------------------------------------- #
_MEMO_OPERAND_COPY = [
    os.environ.get("SCORCH_MEMO_OPERAND_COPY", "1") not in ("0", "false", "False")
]
_OPERAND_COPY_CACHE: dict = {}
_OPERAND_COPY_CACHE_MAX = 16
# Eight is enough because the streak resets on any hit, so this only fires when eight
# stale misses arrive with nothing served in between. `plan.py` relies on the same
# property: "a plan that helps most calls and declines the odd one is never touched." A
# weight updated once per step and multiplied ten times within it never withdraws. The
# trade is that the withdrawal is permanent and process-wide, so a program whose first
# eight stale misses all precede its first hit loses the memo for good -- which costs it
# the gain, not correctness, and is the direction to err in.
_OPERAND_COPY_GIVE_UP = 8
# [consecutive stale misses, insert attempts left before the next sweep]
_OPERAND_COPY_STATE = [0, _OPERAND_COPY_CACHE_MAX]


# Resolved once. An editable install whose extension has not been rebuilt will not have
# the entry point and must keep building tensors, so its absence is a missing optimization
# rather than an error -- the same arrangement as storage.py's validation screens.
try:  # pragma: no cover - exercised by whichever branch this import takes
    import scorch_ops as _native_ops

    _NATIVE_TRANSPOSE = getattr(_native_ops, "scorch_transpose_2d_float", None)
    _NATIVE_INDEX_MEMBERS = getattr(_native_ops, "torch_sparse_index_members", None)
    # True when COO coordinates may not ascend strictly, lexicographically (to_torch).
    _NATIVE_SCREEN_LEX = getattr(_native_ops, "abi_screen_lex_levels", None)
except Exception:
    _NATIVE_TRANSPOSE = None
    _NATIVE_INDEX_MEMBERS = None
    _NATIVE_SCREEN_LEX = None


# The torch layouts from_torch adopts. A module-level tuple in this order, so a dense,
# COO or CSR tensor matches at the position it did in the tuple this replaces, which
# from_torch built on every call. ops.matmul hands torch every pair of torch tensors with
# no COO or CSR operand (its tier 1), so of matmul's torch pairs only those with a COO or
# CSR operand reach from_torch. The block layouts are stored in blocked formats
# (``blocked.torch_block_parts``).
TORCH_ADOPTED_LAYOUTS = (
    torch.strided,
    torch.sparse_coo,
    torch.sparse_csr,
    torch.sparse_csc,
    torch.sparse_bsr,
    torch.sparse_bsc,
)

# The sparse torch layouts to_torch returns, and the format whose arrays a torch CSR or
# CSC tensor stores as they are: a dense level over a compressed one, in mode order
# (0, 1) for CSR and (1, 0) for CSC.
_TORCH_EXIT_SPARSE_LAYOUTS = (torch.sparse_coo, torch.sparse_csr, torch.sparse_csc)
_TORCH_BLOCK_LAYOUTS = (torch.sparse_bsr, torch.sparse_bsc)
_CSR_LEVELS = (LevelType.DENSE, LevelType.COMPRESSED)
_TORCH_COMPRESSED_LAYOUT: Dict[Tuple[int, ...], torch.layout] = {
    (0, 1): torch.sparse_csr,
    (1, 0): torch.sparse_csc,
}

# The adopted layouts from_torch stores through routines of their own: CSC and the block
# layouts. One set lookup answers for a dense, COO or CSR tensor, where one comparison
# with torch.sparse_csc did before the block layouts.
_ROUTED_TORCH_LAYOUTS = frozenset(
    (torch.sparse_csc, torch.sparse_bsr, torch.sparse_bsc)
)


def _torch_index_members(tensor: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """A torch sparse tensor's index arrays as every cache must key them: (crow, col) for CSR
    and BSR, (ccol, row) for CSC and BSC, (indices,) for COO.

    Not ``crow_indices()``/``col_indices()``/``indices()``: torch gives those aliases the sparse
    tensor's own version counter, so caches keyed on them never saw a write through the caller's
    arrays, and a product after ``col.copy_(...)`` was computed from the old columns. These are
    the caller's arrays themselves (detached views sharing their counter), and the sparse tensor
    is recorded as a witness of their storages, so a write through its accessors is seen too
    (csrc/native_abi.h, Write witnesses). Without the native entry point -- an extension not yet
    rebuilt -- the accessors, as before.
    """
    if _NATIVE_INDEX_MEMBERS is not None:
        return tuple(_NATIVE_INDEX_MEMBERS(tensor))
    if tensor.layout in (torch.sparse_csr, torch.sparse_bsr):
        return tensor.crow_indices(), tensor.col_indices()
    if tensor.layout in (torch.sparse_csc, torch.sparse_bsc):
        return tensor.ccol_indices(), tensor.row_indices()
    return (tensor.indices(),)


def _contiguous_copy(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor.contiguous()``, using the cache-blocked kernel when that is what it is.

    A transposed 2-D float32 operand is column-major, and `.contiguous()` on one runs
    torch's element-scatter, which is several times below memory bandwidth. Scorch already
    ships a cache-blocked transpose for exactly that shape (AVX2 8x8 / NEON 4x4, also
    reachable as `scorch.fast_transpose`), and transposing the row-major view of a
    column-major matrix *is* its contiguous copy -- the same floats in the same order, bit
    for bit. Every other layout, dtype and rank still takes `.contiguous()`.

    **Serial deliberately**, by passing the kernel's "no thread override". Not because a
    threaded transpose is slow -- on a 2000x256 operand on a 32-core x86 it takes 19 us
    against 73 us serial and 188 us for `.contiguous()` -- but because of what it does to
    the kernel that runs next. Measured on that host, materializing this operand and then
    running scorch's SpMM on it costs 321 us with torch's copy, 182 us with the serial
    kernel, and **2681 us with the threaded one**, where the two pieces alone are 19 + 47.
    Two threaded transposes back to back cost 66 us, and a threaded transpose followed by
    `torch.sparse.mm` costs 423 against 361 for the pieces, so it is not the transpose and
    it is not threading as such: it is an ATen parallel region opening immediately before
    scorch's own team. This is the same neighbour effect the validation screens ran into
    (see `csrc/native_abi.h`), an order of magnitude larger.

    The serial path has no region to leave behind, and it still beats `.contiguous()` on
    39 of the 40 shapes in the measured grid -- 2.0-7.8x on the small ones, and never worse
    than 0.95x. What it gives up is the threaded win on very large operands (up to 2-3x of
    the copy itself at 15M elements), where the neighbour cost is a smaller share of a much
    bigger copy and threading might well pay. That crossover is not chased here: it would
    mean picking a second threshold against an interaction that is measured but not
    explained.
    """
    if (
        _NATIVE_TRANSPOSE is not None
        and tensor.dim() == 2
        and tensor.dtype == torch.float32
        and tensor.t().is_contiguous()
    ):
        return _NATIVE_TRANSPOSE(tensor.t(), -1)
    return tensor.contiguous()


def _remember_operand_copy(key, base: torch.Tensor, copy: torch.Tensor) -> None:
    """Install an entry, dropping dead ones so the bound counts live copies.

    The sweep runs on a countdown rather than on every full-cache insert: walking sixteen
    weak references per call is itself the tax this is trying to avoid, and a copy whose
    base died a few calls ago costs nothing but the memory it is about to release.
    """
    if len(_OPERAND_COPY_CACHE) >= _OPERAND_COPY_CACHE_MAX:
        _OPERAND_COPY_STATE[1] -= 1
        if _OPERAND_COPY_STATE[1] > 0:
            return
        _OPERAND_COPY_STATE[1] = _OPERAND_COPY_CACHE_MAX
        for dead in [k for k, e in _OPERAND_COPY_CACHE.items() if e[0]() is None]:
            del _OPERAND_COPY_CACHE[dead]
        if len(_OPERAND_COPY_CACHE) >= _OPERAND_COPY_CACHE_MAX:
            return
    try:
        held = weakref.ref(base)
    except TypeError:  # not weak-referenceable, so there is nothing to hold on to
        return
    _OPERAND_COPY_CACHE[key] = (held, tensor_version(base), copy, tensor_version(copy))


def _flat_contiguous_values(tensor: torch.Tensor) -> torch.Tensor:
    """The flat contiguous values array for a dense operand, copying only when needed.

    Never with autograd history.  The result is stored as an STensor's values and a copy
    is remembered in ``_OPERAND_COPY_CACHE``; a copy made from ``tensor`` itself in grad
    mode would carry the caller's graph into the cache and keep it alive as long as the
    entry lives.  History is the caller's to attach (``_dense_from_torch`` does, through
    ``stensor_grad.link_dense_copy``).  ``detach`` shares storage and the version counter,
    so the hit test below sees the same writes; the key and the weak reference stay on
    ``tensor``'s own base, because a detached alias has no ``_base`` and is a new object
    on every call.
    """
    values = tensor.detach() if tensor.requires_grad else tensor
    if values.is_conj() or values.is_neg():
        # Resolving produces a tensor whose relation to the caller's base is no longer the
        # one the key describes, so this rare shape is left alone.
        return values.resolve_conj().resolve_neg().contiguous().reshape(-1)
    if values.is_contiguous():
        return values.reshape(-1)
    if not _MEMO_OPERAND_COPY[0] or _OPERAND_COPY_STATE[0] >= _OPERAND_COPY_GIVE_UP:
        return _contiguous_copy(values).reshape(-1)
    base = tensor._base if tensor._base is not None else tensor
    key = (
        id(base),
        tensor.shape,
        tensor.stride(),
        tensor.storage_offset(),
        tensor.dtype,
    )
    entry = _OPERAND_COPY_CACHE.get(key)
    if entry is not None:
        held, base_version, remembered, copy_version = entry
        if (
            held() is base
            and tensor_version(base) == base_version
            and tensor_version(remembered) == copy_version
        ):
            _OPERAND_COPY_STATE[0] = 0
            return remembered
        # The key was here and no longer answers: this operand is being changed under us.
        _OPERAND_COPY_STATE[0] += 1
        if _OPERAND_COPY_STATE[0] >= _OPERAND_COPY_GIVE_UP:
            # Withdrawing and still holding the copies is the worst of both: retained
            # blocks keep torch's caching allocator from handing the same warm one back
            # for the copy about to be made, which measured as a further 1.6-5% on the
            # small cells. Release them, and do not install this call's copy either --
            # every later call takes the early return above.
            _OPERAND_COPY_CACHE.clear()
            return _contiguous_copy(values).reshape(-1)
    copy = _contiguous_copy(values).reshape(-1)
    _remember_operand_copy(key, base, copy)
    return copy


def _linked(
    result: "STensor",
    given: torch.Tensor,
    mode_indices: Sequence[Sequence[torch.Tensor]],
) -> "STensor":
    """``result``, built from the values ``given`` and the index arrays ``mode_indices``,
    with the history of its values when ``given`` requires grad in grad mode: torch's
    own sparse constructors are differentiable in their values, and an STensor built
    from them must not lose the gradient."""

    if given.requires_grad and torch.is_grad_enabled():
        _grad.link_constructed(
            result, given, _grad.given_structure(result, mode_indices, given.numel())
        )
    return result


def _csc_from_torch(
    tensor: torch.Tensor,
    name: Optional[str],
    mode_order: List[int],
    natural_order: bool,
) -> "STensor":
    """A torch CSC matrix as an STensor, its arrays adopted (``from_torch``).

    A logical M x N CSC matrix's (ccol_indices, row_indices, values) are exactly the CSR
    arrays of its N x M transpose, so it is stored as that: "ds" over the storage order
    [1, 0] (columns, then rows), sharing the caller's arrays, as CSR's are shared. That
    is its natural order, taken when no mode_order is given or [1, 0] is. An explicit
    identity order asks for row-major storage, a different arrangement of the entries:
    torch converts it (a copy), and the CSR is adopted. A CSC tensor with batch or dense
    dimensions is refused, as ``from_csr`` refuses a CSR one of another rank. The values
    keep their history (``_linked``), as a CSR or COO operand's do: the stored order of a
    CSC's entries is its own, so the STensor's values are the caller's, one for one."""

    if tensor.dim() != 2:
        raise TensorStorageError(
            "CSC tensors are only supported at rank 2, with no batch or dense "
            f"dimensions (got rank {tensor.dim()})",
            code="csc_rank_invalid",
        )
    if not natural_order and mode_order == [0, 1]:
        return STensor.from_torch(tensor.to_sparse_csr(), name)
    ccol_indices, row_indices = _torch_index_members(tensor)
    rows, cols = tensor.shape
    csc_values = tensor.values().resolve_conj().resolve_neg()
    csc_indices: List[List[torch.Tensor]] = [[], [ccol_indices, row_indices]]
    built = STensor._from_parts(
        name,
        (cols, rows),
        "ds",
        csc_indices,
        csc_values,
        mode_order=[1, 0],
        adopt=True,  # shared with `tensor`, as torch shares them
    )
    return _linked(built, csc_values, csc_indices)


def _blocked_request_of(fmt: Any) -> Optional[TensorFormat]:
    """The format ``fmt`` names when it has a level map (blocks, or an order of the
    dimensions written in the map), else ``None``. A format that cannot be read is
    ``None`` here: the conversion that reads it refuses it with its own code, as it did
    before level maps."""

    if fmt is None or (type(fmt) is str and "->" not in fmt):
        return None
    try:
        requested = owned_format(parse_format(fmt))
    except Exception:
        return None
    return requested if requested._level_map is not None else None


def _block_from_torch(
    tensor: torch.Tensor, name: Optional[str], natural_order: bool, identity: bool
) -> "STensor":
    """A torch BSR or BSC tensor as a blocked STensor, its arrays adopted
    (``from_torch``; ``blocked.torch_block_parts`` gives the format). The order of the
    levels is the format's, so the only mode order taken is the identity, as for CSR."""

    if not (natural_order or identity):
        raise TensorStorageError(
            f"{tensor.layout} tensors only support the identity mode_order: the order "
            "of their levels is part of the format. Permute the result instead",
            code="blocked_mode_order_unsupported",
        )
    tensor_format, mode_indices, values = _blocked.torch_block_parts(
        tensor, _torch_index_members
    )
    # The storage's own layout: a map that only orders dimensions (1 x 1 blocks of BSC)
    # is stored as plain levels over a mode order, as CSC stores a matrix's columns
    # first, so the format, shape and mode order given are the layout's.
    layout = TensorLayout.from_logical_shape(
        tuple(tensor.shape),
        tensor_format,
        None,
        (
            tensor.crow_indices()
            if tensor.layout is torch.sparse_bsr
            else tensor.ccol_indices()
        ).dtype,
    )
    built = STensor._from_parts(
        name,
        tuple(layout.physical_shape),
        layout.format,
        mode_indices,
        values,
        mode_order=layout.permutation,
        adopt=True,  # shared with `tensor`, as torch shares them
    )
    return _linked(built, values, mode_indices)


def _dense_by_kernel(storage: Any, target: TensorLayout) -> Optional[torch.Tensor]:
    """The values of ``storage`` stored as the dense matrix ``target`` (row-major,
    unblocked), by scorch_blocked's dense export, when the kernels read the storage
    (``blocked.kernel_arrays``); None otherwise, for the reference conversion."""
    target_format = target.format
    if (
        target_format._level_map is not None
        or len(target_format.level_types) != 2
        or any(kind != LevelType.DENSE for kind in target_format.level_types)
        or tuple(target.permutation) != (0, 1)
    ):
        return None
    arrays = _blocked.kernel_arrays(storage)
    if arrays is None:
        return None
    return _blocked.block_to_dense(arrays).reshape(-1)


def _dense_from_torch(
    tensor: torch.Tensor,
    name: Optional[str],
    mode_order: List[int],
    rank: int,
) -> "STensor":
    """Dense ``STensor`` over ``tensor``; the tail of :meth:`STensor.from_torch`.

    The caller has already checked that ``tensor`` is a strided CPU tensor and applied
    any permutation, so the value below is contiguous, flat, 1-D and free of lazy view
    bits by construction -- which is why the assembly skips re-checking those.  A
    ``tensor`` that requires grad in grad mode gives the result the history of its
    values, after the parts are cached, so the cache holds only unflagged metadata.
    """
    built = _dense_from_torch_parts(tensor, name, mode_order, rank)
    if tensor.requires_grad and torch.is_grad_enabled():
        _grad.link_dense_copy(built, tensor)
    return built


def _dense_from_torch_parts(
    tensor: torch.Tensor,
    name: Optional[str],
    mode_order: List[int],
    rank: int,
) -> "STensor":
    key = (tuple(tensor.shape), tensor.dtype, tensor.device, name, tuple(mode_order))
    parts = _DENSE_PARTS_CACHE.get(key)
    value = _flat_contiguous_values(tensor)
    if parts is None:
        built = STensor._from_parts(
            name,
            tuple(tensor.shape),
            "d" * rank,
            [[] for _ in range(rank)],
            value,
            mode_order=mode_order,
        )
        if len(_DENSE_PARTS_CACHE) < _DENSE_PARTS_CACHE_MAX:
            storage = built._storage
            _DENSE_PARTS_CACHE[key] = (
                storage.layout,
                storage._mode_indices,
                built._metadata,
            )
        return built

    # Assembled without re-validating, because validation is a function of the key that
    # was already validated when this entry was built. `_set_state` compares
    # metadata.layout against storage.layout (the same object here), metadata.dtype and
    # .device against the value's (both in the key), and `storage.validate()` checks the
    # value length against the layout -- and the length is product(shape), also in the
    # key. Nothing left to check that could differ between two tensors sharing a key.
    layout, mode_indices, metadata = parts
    storage = object.__new__(SparseStorage)
    object.__setattr__(storage, "_layout", layout)
    object.__setattr__(storage, "_mode_indices", mode_indices)
    object.__setattr__(storage, "_value", value.detach())
    built = object.__new__(STensor)
    built._metadata = metadata
    built._storage = storage
    return built


def _is_directly_materialized_format(output_format: TensorFormat) -> bool:
    """A ``d``/``s`` layout the per-entry filter kernel cannot assemble.

    The legacy filter kernel sizes each compressed level's position array
    from its immediately enclosing level alone, so it assembles exactly the
    layouts whose compressed levels form one contiguous run under at most
    one leading dense level -- ``ds``, ``ss``, ``dss``, ``sss``, ``dsss``,
    ``ssss``, and so on.  Every other ``d``/``s`` layout is materialized
    directly instead:

    - a dense value-bearing suffix (``sd``, ``ssd``, ``dssd``, ...), whose
      values would otherwise be stored without parent coordinates;
    - a dense level above a compressed level that is not that single
      leading prefix (``dds``, ``sds``, ``ddss``, ``sdss``, ...), whose
      position array would otherwise be sized by one dense extent instead
      of the product of every dense parent.

    Both are materialized by the same rule: one complete dense block per
    stored prefix path, a prefix path stored exactly when its block holds
    a nonzero, and a stored block keeping its interior zeros.
    """

    kinds = output_format.get_level_types()
    if len(kinds) < 2 or not all(
        kind in (LevelType.DENSE, LevelType.COMPRESSED) for kind in kinds
    ):
        return False
    if not any(kind is LevelType.COMPRESSED for kind in kinds):
        return False
    # ``d?s+`` -- the exact family the per-entry filter kernel assembles.
    body = kinds[1:] if kinds[0] is LevelType.DENSE else kinds
    return not all(kind is LevelType.COMPRESSED for kind in body)


# --------------------------------------------------------------------------- #
# The generated kernels of ``to_dense``, ``to_sparse``, ``change_mode_order``,
# ``__add__``, ``ops.spmv`` and ``ops.lower_and_exec_cin``, by everything their
# lowering reads.
#
# Each of these used to build its CIN, lower it, emit the C++, hash the preamble and the
# source and prepare a build request on every call, and only then find the module in the
# build cache.  A warm ``to_torch`` of a 1024 x 1024 CSR matrix made about 12,000 Python
# calls and took 12-14 ms on an Intel Xeon E5-2640 v4, against about 1,900 calls and
# 5-8 ms in an earlier version, with the same native time.  ``einsum`` keeps a dispatch
# cache in front of its lowering for that reason (``ops._einsum_dispatch_cache``).  This
# is the same cache for these entries, with the same store and hit rules:
#
# - the key is every input the entry's lowering reads, plus the call's options key
#   (``ops._DeferredOptions.reuse_key``), which names the options without making them;
# - a hit makes no options snapshot and no compilation context, and records no stage.  A
#   context the caller handed in sees its frontend stage begun and cancelled, as with
#   ``einsum``, which leaves no record;
# - an entry is kept only when the options the kernel was built under still have that
#   key (``still_reusable``), and a call that raises keeps nothing.
#
# An entry is the module alone, except a direct CIN call's (``_DirectCINKernel``), which
# also keeps the lowering's outputs its call reads: its result declaration and its
# alignment plan.  Each entry point makes its own ``evaluate`` call and builds its own
# result on a hit as on a miss, so the two paths cannot pass different arguments, and
# nothing of an earlier call's operands is kept.  ``lower_and_exec_cin`` keeps its
# entries through these rules but not through ``_generated_kernel``: its compile records
# its normalization stage before its frontend stage, which that driver begins first.  Like ``einsum``'s cache it
# has no bound: an entry is a key and a module the build cache holds anyway.
_GENERATED_KERNELS: Dict[tuple, Any] = {}

# The result bound of each addition and conversion key (its layout fixes the result's
# shape), ``None`` when no sparse level can pass the 32-bit position bound.  A call
# looks here only when its result's logical cells reach the bound
# (``math.prod(shape) >= result_bound.MAX_INDEX_POSITION``, no Python call): every
# prefix of levels holds at most those cells and every level's limit is at least
# ``MAX_INDEX_POSITION - 1``, so a smaller result cannot pass at any level and pays only
# that product.  These kernels assemble their result one entry at a time, so no level is
# left to a total the kernel checks itself.
_RESULT_BOUNDS: Dict[tuple, Optional[EntryBound]] = {}


def _bound_of_result(
    key: tuple,
    what: str,
    shape: Tuple[int, ...],
    result_format: TensorFormat,
    operands: int,
) -> Optional[EntryBound]:
    """The bound of a result every operand of which carries every index: an addition of
    ``operands`` terms, or a conversion (one).  Built once per key."""

    if key in _RESULT_BOUNDS:
        return _RESULT_BOUNDS[key]
    names = [f"l{level}" for level in range(len(shape))]
    bound = entry_bound(
        what,
        names,
        shape,
        result_format.level_types,
        [[(k, names)] for k in range(operands)],
    )
    _RESULT_BOUNDS[key] = bound
    return bound


# Test mode: every hit also builds its kernel the full way and raises
# ``GeneratedKernelCacheError`` when the kernel names differ, which would mean the key
# left out an input of the lowering.  ``SCORCH_CHECK_KERNEL_CACHE_HITS=1`` sets it at
# import, so a whole suite can run under it; a mutable cell, so one test can flip it.  A
# hit then makes an options snapshot, so the tests that count snapshots turn it off.
_CHECK_GENERATED_KERNEL_HITS = [
    os.environ.get("SCORCH_CHECK_KERNEL_CACHE_HITS", "0") not in ("0", "false", "False")
]


# ``scorch._core.elementwise`` once imported: an import statement per operator call costs
# more than the call's shape and type checks.
_ELEMENTWISE_MODULE: List[Any] = []


def _to_arguments(
    tensor: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
) -> Tuple[Optional[torch.dtype], Any, bool]:
    """``(dtype, device, copy)`` of a call ``tensor.to(*args, **kwargs)``, in the forms
    ``Tensor.to`` takes."""

    unknown = set(kwargs) - {"dtype", "device", "copy", "non_blocking", "memory_format"}
    if unknown:
        raise TensorTypeError(
            f"to() got unexpected keyword arguments {sorted(unknown)}",
            code="to_keyword_unknown",
        )
    dtype = kwargs.get("dtype")
    device = kwargs.get("device")
    positional = list(args)
    if positional and isinstance(positional[0], (STensor, torch.Tensor)):
        other = positional.pop(0)
        dtype, device = other.dtype, other.device
    elif positional and not isinstance(positional[0], torch.dtype):
        device = positional.pop(0)
    if positional and isinstance(positional[0], torch.dtype):
        dtype = positional.pop(0)
    # non_blocking and copy may follow positionally, as Tensor.to takes them.
    flags = positional
    if len(flags) > 2 or not all(isinstance(flag, bool) for flag in flags):
        raise TensorTypeError(
            f"to() received an invalid combination of arguments {args}",
            code="to_arguments_invalid",
        )
    copy = bool(kwargs.get("copy", flags[1] if len(flags) > 1 else False))
    if dtype is not None and not isinstance(dtype, torch.dtype):
        raise TensorTypeError(
            f"to(): dtype must be a torch.dtype, got {dtype!r}",
            code="to_dtype_type_invalid",
        )
    return dtype, device, copy


def _elementwise() -> Any:
    """``scorch._core.elementwise``, read at call time: it imports this module."""

    if _ELEMENTWISE_MODULE:
        return _ELEMENTWISE_MODULE[0]
    from . import elementwise

    _ELEMENTWISE_MODULE.append(elementwise)
    return elementwise


def _maps_values(other: Any) -> bool:
    """Whether ``self * other`` maps ``self``'s stored values: ``other`` a number or a
    tensor of rank 0."""

    if isinstance(other, (bool, int, float)):
        return True
    if isinstance(other, STensor):
        return other.dim() == 0
    return isinstance(other, torch.Tensor) and other.dim() == 0


def _ops_module() -> Any:
    """``scorch._core.ops``, read back at call time.

    ``ops`` imports this module before it defines anything, so this module cannot import
    it at the top.  ``import scorch`` imports ``ops``, so by the time any tensor exists it
    is loaded and this only reads it from ``sys.modules``.
    """

    from . import ops

    return ops


def _call_options(
    compile_options: Optional[CompileOptions],
    compilation_context: Optional[CompilationContext],
    deferred_options: Optional["_DeferredOptions"],
) -> "_DeferredOptions":
    """The options of one conversion or addition call, made when the call needs them.

    ``deferred_options`` is the holder of a compile call this call runs inside, so the two
    make at most one snapshot between them.  It never carries a requested schedule: a
    conversion inside a scheduled call is handed schedule-free options instead
    (``ops._conversion_compile_inputs``).  Without it the call gets its own holder from
    its two keyword arguments, exactly as a public ``einsum`` call does, which refuses a
    ``_compile_options`` that is not a ``CompileOptions`` as these entries always did.
    """

    if deferred_options is not None:
        if compile_options is not None:
            raise ScorchTypeError(
                "pass _compile_options or _deferred_options, not both",
                code="compile_options_conflict",
            )
        if deferred_options.requested_schedule is not None:
            raise ScorchTypeError(
                "_deferred_options must not carry a requested schedule",
                code="deferred_options_schedule_invalid",
            )
        return deferred_options
    return _ops_module()._DeferredOptions(
        {
            "_compile_options": compile_options,
            "_compilation_context": compilation_context,
        }
    )


def _call_compilation(
    options: "_DeferredOptions",
    compilation_context: Optional[CompilationContext],
) -> "_DeferredCompilation":
    """The compilation context of one such call, made only when it compiles.

    A context handed in is checked against the call's options here, and its frontend
    stage begins now, as the entries always did.
    """

    return _ops_module()._DeferredCompilation(
        {"_compilation_context": compilation_context}, options
    )


def _nested_conversion_options(
    options: "_DeferredOptions",
    compilation_context: Optional[CompilationContext],
) -> Dict[str, Any]:
    """The keyword arguments that hand a conversion inside this call its options.

    The call's holder, so the two share one snapshot.  Under a requested schedule, the
    snapshot itself, as before: these entries hand a nested conversion their own options
    unchanged, and the conversion's lowering refuses the schedule.
    """

    if options.requested_schedule is None:
        return {
            "_deferred_options": options,
            "_compilation_context": compilation_context,
        }
    return {
        "_compile_options": options.options(),
        "_compilation_context": compilation_context,
    }


def _compile_generated_cin(
    cin_stmt: IndexStmt,
    compile_options: CompileOptions,
    compilation_context: CompilationContext,
    filter_zeros: Optional[bool],
) -> Any:
    """Normalize, lower, emit, name and load the kernel of a built CIN statement.

    The steps each of these entries ran after its frontend stage, each in its own stage.
    ``filter_zeros`` None keeps the lowerer's default, as ``__add__`` always has.
    """

    cin_stmt = normalize_cin(
        cin_stmt,
        compile_options=compile_options,
        compilation_context=compilation_context,
    )
    lowerer = (
        CINLowerer(
            compile_options=compile_options,
            compilation_context=compilation_context,
        )
        if filter_zeros is None
        else CINLowerer(
            filter_zeros=filter_zeros,
            compile_options=compile_options,
            compilation_context=compilation_context,
        )
    )
    lowered_llir = lowerer._lower_owned_IndexStmt(cin_stmt)
    llir_lowerer = LLIRLowerer(compile_options=compile_options)
    cpp_token = compilation_context.begin_stage(
        CompilerStageId.LLIR_TO_CPP_GENERATION,
        compile_options=compile_options,
    )
    try:
        generated = llir_lowerer.lower_generated_source(lowered_llir)
    except Exception:
        compilation_context.fail_stage(cpp_token)
        raise
    compilation_context.complete_stage(cpp_token)

    header_cpp_code = compile_options.build.preamble_source

    kernel_name_token = compilation_context.begin_stage(
        CompilerStageId.KERNEL_NAME_AND_BUILD_REQUEST_ASSEMBLY,
        compile_options=compile_options,
    )
    try:
        kernel_name = _kernel_name(
            header_cpp_code,
            generated.text,
            compile_options=compile_options,
        )
        prepared_build = _prepare_jit_build(
            name=kernel_name,
            cpp_sources=[header_cpp_code, generated.text],
            functions=["evaluate"],
            extra_cflags=list(compile_options.build.extra_cflags),
            extra_ldflags=list(compile_options.build.extra_ldflags),
            compile_options=compile_options,
            packaged_header_lines=((), generated.packaged_header_lines),
        )
    except Exception:
        compilation_context.fail_stage(kernel_name_token)
        raise
    compilation_context.complete_stage(kernel_name_token)
    return _load_validated_prepared_kernel(prepared_build)


def _compile_filtering_zeros(
    cin_stmt: IndexStmt,
    compile_options: CompileOptions,
    compilation_context: CompilationContext,
) -> Any:
    return _compile_generated_cin(cin_stmt, compile_options, compilation_context, True)


def _compile_keeping_zeros(
    cin_stmt: IndexStmt,
    compile_options: CompileOptions,
    compilation_context: CompilationContext,
) -> Any:
    return _compile_generated_cin(cin_stmt, compile_options, compilation_context, False)


def _compile_with_default_filter(
    cin_stmt: IndexStmt,
    compile_options: CompileOptions,
    compilation_context: CompilationContext,
) -> Any:
    return _compile_generated_cin(cin_stmt, compile_options, compilation_context, None)


def _generated_kernel(
    key: Optional[tuple],
    options: "_DeferredOptions",
    compilation: "_DeferredCompilation",
    build_cin: Callable[[], IndexStmt],
    compile_cin: Callable[[IndexStmt, CompileOptions, CompilationContext], Any],
) -> Any:
    """The kernel of one call of these entries: the kept one, or one built and kept.

    ``build_cin`` builds the call's CIN, inside its frontend stage, and ``compile_cin``
    takes it to a loaded module.  ``key`` is None when an input could not be read for a
    key (a format the parse refuses): the call then builds, and its frontend stage raises
    what it always raised.
    """

    try:
        if key is not None:
            module = _kept_generated_kernel(key)
            if module is not None:
                compilation.cancel_frontend()
                if _checking_generated_kernel_hits():
                    _check_generated_kernel_hit(
                        key, module, options, build_cin, compile_cin
                    )
                return module
        compilation_context, frontend_token = compilation.frontend()
    except Exception:
        # A context handed in began its frontend stage when the call began.
        compilation.fail_frontend_if_active()
        raise
    try:
        cin_stmt = build_cin()
    except Exception:
        compilation_context.fail_stage(frontend_token)
        raise
    compilation_context.complete_stage(frontend_token)
    module = compile_cin(cin_stmt, options.options(), compilation_context)
    if key is not None:
        _keep_generated_kernel(key, module, options)
    return module


# The store's three operations, for every entry point that keeps a kernel in it.  They
# read the module's names when they run, so a test that replaces the store or the
# check cell reaches every entry point, ``ops.lower_and_exec_cin`` included.


def _kept_generated_kernel(key: tuple) -> Any:
    """The entry kept under ``key``, or None."""

    return _GENERATED_KERNELS.get(key)


def _keep_generated_kernel(key: tuple, entry: Any, options: "_DeferredOptions") -> None:
    """Keep ``entry`` under ``key`` when the options it was built under still have the
    key's options part (``still_reusable``)."""

    if options.still_reusable():
        _GENERATED_KERNELS[key] = entry


def _checking_generated_kernel_hits() -> bool:
    """Whether every hit also builds its kernel the full way and compares the two."""

    return bool(_CHECK_GENERATED_KERNEL_HITS[0])


def _check_generated_kernel_hit(
    key: tuple,
    module: Any,
    options: "_DeferredOptions",
    build_cin: Callable[[], IndexStmt],
    compile_cin: Callable[[IndexStmt, CompileOptions, CompilationContext], Any],
) -> None:
    """Build a hit's kernel the full way, under a context of its own, and compare them.

    The same kernel object, or one loaded from a library of the same name and path: the
    name is the digest of the preamble, the source and the torch version, and the path's
    directory is the digest of the build options, so together they name one kernel built
    one way.  The path matters because two option sets can emit the same source and
    build it differently.  It is compared, not the object alone, because a process that
    clears the build cache (``utils._so_cache``) loads the same file as a new object.
    """

    compile_options = options.options()
    compilation_context = CompilationContext(compile_options=compile_options)
    frontend_token = compilation_context.begin_stage(
        CompilerStageId.FRONTEND_VALIDATED_OPERATION_CONSTRUCTION,
        compile_options=compile_options,
    )
    try:
        cin_stmt = build_cin()
    except Exception:
        # The call's own refusal, raised as the full path raises it.
        compilation_context.fail_stage(frontend_token)
        raise
    compilation_context.complete_stage(frontend_token)
    built = compile_cin(cin_stmt, compile_options, compilation_context)
    _refuse_unlike_kept(key, module, built)


class _DirectCINKernel(NamedTuple):
    """The entry ``scorch._core.ops.lower_and_exec_cin`` keeps: its module and what else its
    call reads from the lowering.

    The other entries of the store are a module alone, because their result format is
    one of their key's inputs.  A direct CIN call's result format and mode order are
    the lowering's result declaration, and its operands' relayouts follow the alignment
    plan made from the statement, so a hit takes those from here.  ``verify_cin`` is the
    verification policy the kernel was built under, which the options key covers: a hit
    under a policy that verifies runs the verification its miss ran.
    """

    module: Any
    result_format: TensorFormat
    result_mode_order: Optional[Tuple[int, ...]]
    alignment_plan: Tuple[
        Tuple[Optional[Tuple[int, ...]], ...], Optional[Tuple[int, ...]]
    ]
    verify_cin: bool


def _kept_kernel_identity(kept: Any) -> tuple:
    """What a kept entry and the entry its call builds must share.

    The kernel's name and library path (see ``_check_generated_kernel_hit``); for a
    direct CIN entry, its kernel's and then every lowering output it keeps.  A kernel is
    a ``scorch_ops.GeneratedKernel``, loaded from ``<build directory>/<name>.so``
    (``utils._load_kernel_library``), so its name is the library's file name without the
    suffix.  An object with no library path has neither, and is refused as unnamed.
    """

    module = kept.module if type(kept) is _DirectCINKernel else kept
    path = getattr(module, "path", None)
    identity: tuple = (
        None if path is None else os.path.splitext(os.path.basename(path))[0],
        path,
    )
    if type(kept) is _DirectCINKernel:
        identity += (
            kept.result_format,
            kept.result_mode_order,
            kept.alignment_plan,
            kept.verify_cin,
        )
    return identity


def _refuse_unlike_kept(key: tuple, kept: Any, built: Any) -> None:
    """Raise ``GeneratedKernelCacheError`` unless ``built`` is the entry kept under
    ``key``: the same object, or one with the same identity and a named kernel."""

    if built is kept:
        return
    kept_identity = _kept_kernel_identity(kept)
    rebuilt_identity = _kept_kernel_identity(built)
    if kept_identity != rebuilt_identity or None in kept_identity[:2]:
        raise GeneratedKernelCacheError(
            f"the kernel kept under {key!r} is {kept_identity!r}, but its call builds "
            f"{rebuilt_identity!r}"
        )


class STensor:
    """A tensor stored in a per-mode format: Scorch's sparse tensor type.

    An ``STensor`` holds a name, a dtype, a shape, a :class:`TensorFormat` with one
    level type per stored mode (dense, compressed or coordinate), the index arrays of
    each level, and a flat tensor of stored values. Build one from a PyTorch tensor
    with :meth:`from_torch`, :meth:`from_csr` or :meth:`from_coo`, or from explicit
    index arrays with :meth:`from_components`. The four are also available as
    ``scorch.from_torch``, ``scorch.from_csr``, ``scorch.from_coo`` and
    ``scorch.from_components``. :meth:`to_torch` returns a dense ``torch.Tensor``.

    ``STensor`` defines no ``@`` operator: call ``scorch.matmul(a, b)`` or
    ``scorch.einsum``. ``a + b`` adds two tensors of the same shape elementwise;
    ``a * b`` raises ``NotImplementedError``.

    Notes
    -----
    The values can take part in autograd. ``A.requires_grad_()`` makes them a leaf,
    and after ``backward`` the gradient ``A.grad`` is an ``STensor`` with ``A``'s
    index arrays. Gradients flow through :func:`matmul` for sparse x dense products.

    ``repr`` and ``str`` print ``Tensor``. Inspect a tensor through :attr:`shape`,
    :attr:`format`, :attr:`values` and ``index.mode_indices``.

    **Index arrays must not change after construction.** Given a torch sparse
    tensor, :meth:`from_torch`, :meth:`from_csr` and :meth:`from_coo` keep that
    tensor's index arrays without copying them, as
    ``torch.sparse_csr_tensor(crow, col, values)`` keeps ``crow`` and ``col``.
    :meth:`from_components`, and :meth:`from_coo` given raw arrays, copy them; a
    torch COO tensor marked coalesced whose coordinates are out of order is sorted
    into new arrays.

    Scorch detects a write that changes PyTorch's version counter
    (``tensor._version``): an in-place torch operation on an index array, on a view
    of it, or through the accessors of the torch sparse tensor the ``STensor`` was
    built from. The next call checks the indices again, and a call plan cached before
    the write is not used. Scorch does not detect a write that changes no version
    counter it holds:

    - a write inside ``torch.inference_mode()``, whose tensors have no version
      counter;
    - a write through another tensor that shares the array's memory and has its own
      counter: one made with ``.data`` or ``set_()``, through a NumPy array
      (``.numpy()``, ``torch.from_numpy``), or through a raw pointer;
    - a write through the accessors (``crow_indices()``, ``col_indices()``,
      ``indices()``) of a different torch sparse tensor built on the same arrays.

    After such a write a result can be wrong. Kernels read int32 index arrays in
    place, so an invalid int32 index written this way can make a kernel read out of
    bounds; int64 index arrays are read through a checked int32 copy that Scorch
    owns, so the result is stale instead. To change the structure, build a new
    tensor.

    Examples
    --------
    >>> import torch
    >>> import scorch
    >>> t = torch.tensor([[1., 0., 2.], [0., 3., 0.]])
    >>> a = scorch.from_torch(t, "A").to_sparse("ds")   # CSR
    >>> print(a.format)
    d,s
    >>> a.shape
    (2, 3)
    >>> a.values
    tensor([1., 2., 3.])
    >>> torch.equal(a.to_torch().to_dense(), t)
    True

    See Also
    --------
    from_torch : Build an ``STensor`` from a dense, COO, CSR or CSC tensor.
    to_torch : Convert to the ``torch.Tensor`` in the format's torch layout.
    """

    _metadata: TensorMetadata
    _storage: SparseStorage

    def __init__(
        self,
        name: Optional[str] = None,
        shape: Optional[Tuple[int, ...]] = None,
        storage: Optional[SparseStorage] = None,
        index: Optional[TensorIndex] = None,
        value: Optional[torch.Tensor] = None,
        requires_grad: Optional[bool] = False,
    ) -> None:
        tensor_name = "tensor" if name is None else name
        if type(requires_grad) is not bool:
            raise TensorTypeError(
                "requires_grad must be a bool", code="requires_grad_type_invalid"
            )
        if storage is not None:
            if index is not None or value is not None:
                raise TensorStorageError(
                    "storage cannot be combined with separate index or value arguments",
                    code="stensor_arguments_conflict",
                )
            runtime_storage = _owned_sparse_storage(storage)
            if shape is not None:
                declared_shape = _normalize_shape(shape, "shape")
                if declared_shape != runtime_storage.layout.physical_shape:
                    raise TensorLayoutError(
                        f"shape {declared_shape} does not match storage physical "
                        f"shape {runtime_storage.layout.physical_shape}",
                        code="physical_shape_mismatch",
                    )
            fresh_storage = False
        else:
            missing = [
                field
                for field, item in (
                    ("shape", shape),
                    ("index", index),
                    ("value", value),
                )
                if item is None
            ]
            if missing:
                raise TensorValidationError(
                    _MISSING_PARTS.format(", ".join(missing)),
                    code="stensor_arguments_missing",
                )
            if not isinstance(value, torch.Tensor):
                raise TensorTypeError(
                    "value must be a torch.Tensor", code="values_type_invalid"
                )
            if shape is None:
                raise TensorLayoutError(
                    "shape is required for runtime storage", code="shape_missing"
                )
            index_format, _, index_order, index_dtype = _owned_tensor_index_components(
                index, own_arrays=False
            )
            layout = TensorLayout.from_physical_shape(
                shape, index_format, index_order, index_dtype
            )
            runtime_storage = SparseStorage(layout, value, index=index)
            fresh_storage = True
        metadata = TensorMetadata._from_owned_layout(
            tensor_name,
            runtime_storage.value.dtype,
            runtime_storage.value.device,
            runtime_storage.layout,
            requires_grad,
        )
        self._set_state(metadata, runtime_storage, fresh_storage=fresh_storage)
        if value is not None and index is not None:
            _linked(self, value, index.mode_indices)
        if requires_grad and _AUTOGRAD_VALUES not in self.__dict__:
            _grad.make_leaf(self)

    @classmethod
    def _from_validated(
        cls, metadata: TensorMetadata, storage: SparseStorage
    ) -> "STensor":
        """Internal constructor for already assembled value objects."""
        tensor = object.__new__(cls)
        tensor._set_state(metadata, storage)
        return tensor

    def _over_structure(self, values: torch.Tensor) -> "STensor":
        """An STensor over this tensor's layout and index arrays -- shared, as they
        are, with no audit or walk: they passed both when this tensor was built --
        whose stored values are ``values``, one per stored entry, in storage order.

        ``values`` that require grad are attached as the tensor autograd tracks for the
        new tensor's values (``stensor_grad``), so the result carries their history;
        ones that are not contiguous are copied first, which that history records.
        It is how a gradient (``grad``, the derivative of the compiler's einsum) and a
        structure's pattern of ones are built over a structure that exists already.
        """

        storage = self._storage
        layout = storage.layout
        if values.dim() != 1 or values.numel() != storage._value.numel():
            raise TensorValidationError(
                f"values for a structure of {storage._value.numel()} stored entries "
                f"must be one-dimensional with that many, got shape "
                f"{tuple(values.shape)}",
                code="structure_values_shape_invalid",
            )
        values = values.contiguous()
        built = SparseStorage(
            layout,
            values,
            _trusted_index=True,
            _audited_index=(
                layout.format,
                storage._mode_indices,
                layout.permutation,
                layout.index_dtype,
            ),
        )
        # Metadata is replaced, never changed in place, so this tensor's serves when it
        # names what the result's would: its layout, dtype and device, and no flag.
        metadata = self._metadata
        if (
            metadata.requires_grad
            or metadata.dtype != built._value.dtype
            or metadata.device != built._value.device
        ):
            metadata = TensorMetadata._from_owned_layout(
                metadata.name,
                built._value.dtype,
                built._value.device,
                layout,
                False,
            )
        result = object.__new__(STensor)
        result._set_state(metadata, built, fresh_storage=True)
        if values.requires_grad:
            _grad.attach(result, values)
        return result

    def _kernel_result(
        self, mode_indices: IndexModes, values: torch.Tensor
    ) -> "STensor":
        """An STensor of this tensor's layout over ``mode_indices`` and ``values``, as a
        scorch kernel returned them for an operation on this tensor
        (``SparseStorage._kernel_result`` states what they must be). Like
        :meth:`_over_structure`, it keeps this tensor's metadata when that names what
        the result's would: the layout, the dtype and the device, and no grad flag.
        Unlike it, it makes none of the checks that such values pass by construction,
        and attaches no history."""

        storage = SparseStorage._kernel_result(self._storage, mode_indices, values)
        metadata = self._metadata
        if metadata.requires_grad or metadata.dtype is not values.dtype:
            metadata = TensorMetadata._from_owned_layout(
                metadata.name, values.dtype, values.device, storage.layout, False
            )
        result = object.__new__(STensor)
        # What _set_state sets on a new tensor: these two, and no plan to drop.
        state = result.__dict__
        state["_metadata"] = metadata
        state["_storage"] = storage
        return result

    @classmethod
    def _from_parts(
        cls,
        name: Optional[str],
        shape: Sequence[int],
        tensor_format: Union[TensorFormat, str, List[str]],
        mode_indices: Sequence[Sequence[torch.Tensor]],
        value: Optional[torch.Tensor],
        *,
        mode_order: Optional[Sequence[int]] = None,
        index_dtype: Optional[torch.dtype] = None,
        adopt: bool = False,
        requires_grad: Optional[bool] = False,
        repair_coo: bool = False,
    ) -> "STensor":
        """Internal constructor from a format, its index arrays and the values.

        Builds what ``STensor(name, shape, index=TensorIndex(tensor_format,
        mode_indices, mode_order, index_dtype, _adopt=adopt), value=value)`` builds,
        with the same checks, raised in the same order, and the same result: the index
        arrays are audited, copied unless ``adopt``, and walked in full, exactly as a
        caller's are. What it leaves out is the index object in the middle. A storage
        handed an index has to audit it again, because it cannot tell an index made in
        the calling expression from one a user kept and changed, and it copies again
        the arrays of an index that did not adopt them (``storage._index_components``
        has the measurement). Every construction inside Scorch that starts from arrays
        goes through here; the public constructor keeps the full audit for an index
        object a caller brings.

        ``repair_coo`` is for a torch COO tensor's arrays: coordinates out of order or
        repeated are then sorted and summed into a private copy, as torch defines them,
        instead of refused (``SparseStorage``'s ``_repair_coo``).
        """
        audited = _index_components(
            tensor_format, mode_indices, mode_order, index_dtype, not adopt
        )
        index_format, _, order, index_dtype = audited
        if type(requires_grad) is not bool:
            raise TensorTypeError(
                "requires_grad must be a bool", code="requires_grad_type_invalid"
            )
        if value is None:
            raise TensorValidationError(
                _MISSING_PARTS.format("value"), code="stensor_arguments_missing"
            )
        if not isinstance(value, torch.Tensor):
            raise TensorTypeError(
                "value must be a torch.Tensor", code="values_type_invalid"
            )
        layout = TensorLayout.from_physical_shape(
            shape, index_format, order, index_dtype
        )
        storage = SparseStorage(
            layout, value, _audited_index=audited, _repair_coo=repair_coo
        )
        # The values' dtype and device, read off the storage: the `value` property hands
        # out a new detached tensor per read, and two reads were 2 of this path's calls;
        # and a storage holding rows as the caller gave them (storage._given) would build
        # its canonical form for them.
        metadata = TensorMetadata._from_owned_layout(
            "tensor" if name is None else name,
            storage.value_dtype,
            storage.value_device,
            layout,
            requires_grad,
        )
        tensor = object.__new__(cls)
        tensor._set_state(metadata, storage, fresh_storage=True)
        if requires_grad:
            _grad.make_leaf(tensor)
        return tensor

    def _set_state(
        self,
        metadata: TensorMetadata,
        storage: SparseStorage,
        *,
        recheck_storage: bool = False,
        fresh_storage: bool = False,
    ) -> None:
        """Adopt ``metadata``/``storage`` after checking they agree and are sound.

        ``recheck_storage`` forces the O(nnz) structural walk even when the storage
        already carries a passing verdict for these exact arrays. Only the public
        :meth:`validate` sets it: every other caller is handing over a storage that
        ``SparseStorage.__init__`` validated moments earlier, and walking it again is
        pure duplicated work (see ``validate_unless_already_checked``).

        ``fresh_storage`` says the caller built ``storage`` itself a moment ago, so the
        verdict it carries is about the arrays as they are: comparing stamps could
        only confirm it, and computing one is 0.6 us of a 12 us conversion.
        """
        if not isinstance(metadata, TensorMetadata):
            raise TensorTypeError(
                "metadata must be TensorMetadata", code="stensor_state_inconsistent"
            )
        if not isinstance(storage, SparseStorage):
            raise TensorTypeError(
                "storage must be SparseStorage", code="stensor_state_inconsistent"
            )
        if metadata.layout is not storage.layout:
            raise TensorLayoutError(
                "metadata and storage must reference the same layout",
                code="stensor_state_inconsistent",
            )
        if metadata.dtype != storage.value_dtype:
            raise TensorStorageError(
                f"metadata dtype {metadata.dtype} does not match values dtype "
                f"{storage.value_dtype}",
                code="stensor_state_inconsistent",
            )
        if metadata.device != storage.value_device:
            raise TensorStorageError(
                f"metadata device {metadata.device} does not match values device "
                f"{storage.value_device}",
                code="stensor_state_inconsistent",
            )
        if recheck_storage:
            storage.validate()
        elif not fresh_storage:
            storage.validate_unless_already_checked()
        self._metadata = metadata
        self._storage = storage
        # Every in-place structural change funnels through here (insert,
        # change_mode_order, to_sparse, ...), so this is the one place a cached
        # call plan describing the old structure has to be dropped. See plan.py;
        # a plan would also decline on its own, having recorded the index arrays'
        # identity and version, but dropping it releases the narrowed copy too.
        state = self.__dict__
        if _PLANS_ATTR in state or _PLAN_SEEN_ATTR in state:
            state.pop(_PLANS_ATTR, None)
            state.pop(_PLAN_SEEN_ATTR, None)
            state.pop(_PLAN_DECLINES_ATTR, None)
            state.pop(_PLAN_PINNED_ATTR, None)
        state.pop(_PLAN_GRAD_ATTR, None)

    def __getstate__(self) -> dict:
        """The state to copy or serialize: everything except the plan cache.

        A cached call plan lives in the native extension and cannot be pickled, so
        without this an operand that had been multiplied twice could no longer be
        deep-copied or pickled -- both work on an operand that has not. Dropping the
        cache is also the right answer independent of that: a plan is memoized work,
        not state, and the copy will build its own on its second use.

        Python routes ``pickle``, ``copy.deepcopy`` and ``copy.copy`` through
        ``__reduce_ex__``, which consults this, so one method covers all three.
        """
        state = dict(self.__dict__)
        state.pop(_PLANS_ATTR, None)
        state.pop(_PLAN_SEEN_ATTR, None)
        state.pop(_PLAN_DECLINES_ATTR, None)
        state.pop(_PLAN_PINNED_ATTR, None)
        # autograd.py's structure for this operand: memoized work like a plan, and it
        # holds a lock, which cannot be pickled.
        state.pop(_PLAN_GRAD_ATTR, None)
        # Autograd's history is not state either. The metadata keeps the flag, and
        # ``__setstate__`` gives a tensor that requires grad a new leaf: what torch.save
        # and pickle give a tensor that requires grad.
        state.pop(_AUTOGRAD_VALUES, None)
        state.pop(_grad.AUTOGRAD_ROOT, None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if self._metadata.requires_grad:
            _grad.make_leaf(self)

    def __deepcopy__(self, memo: dict) -> "STensor":
        """A deep copy, as ``copy.deepcopy`` makes one of a torch tensor: a leaf that
        requires grad is copied as a new leaf, and an STensor whose values are the
        output of a recorded operation is refused, as torch refuses one."""

        if not _grad.is_leaf(self):
            raise ScorchRuntimeError(
                "Only STensors created explicitly by the user (graph leaves) support "
                "the deepcopy protocol, as for torch tensors",
                code="stensor_deepcopy_non_leaf",
            )
        # Annotated, so that ``copied.__setstate__`` resolves to STensor's (or a
        # subclass's) for the refusal-code inventory rather than to every package
        # class's ``__setstate__``.
        copied: STensor = object.__new__(type(self))
        memo[id(self)] = copied
        copied.__setstate__(deepcopy(self.__getstate__(), memo))
        return copied

    def insert(self, indices, values):
        """Insert values into the tensor (not implemented).

        Parameters
        ----------
        indices : array-like
            Coordinates at which to insert.
        values : array-like
            Values to insert at ``indices``.

        Raises
        ------
        NotImplementedError
            Always. Build a new tensor with :meth:`from_components` or another
            constructor instead.
        """
        raise ScorchNotImplementedError(
            "STensor insertion is not implemented", code="stensor_insert_unsupported"
        )

    def _nnz(self):
        """Get the number of non-zero elements in the tensor."""
        return self._raw_values.numel()

    @property
    def has_index(self) -> bool:
        """Whether the storage holds an index (format and index arrays).

        Returns
        -------
        bool
            ``self.storage.has_index``: ``True`` when the storage has a
            ``TensorIndex``, ``False`` when it holds values only.
        """
        return self.storage.has_index

    @property
    def name(self) -> str:
        """The tensor's name.

        Returns
        -------
        str
            A non-empty name. The constructors use ``"tensor"`` when none is given.
        """
        return self._metadata.name

    @name.setter
    def name(self, name: str) -> None:
        self._metadata = TensorMetadata._from_owned_layout(
            name=name,
            dtype=self._metadata.dtype,
            device=self._metadata.device,
            layout=self._storage.layout,
            requires_grad=self._metadata.requires_grad,
        )

    @property
    def values(self) -> torch.Tensor:
        """The stored values, as a 1-D tensor in storage order.

        Returns
        -------
        torch.Tensor
            Every stored value: the row-major flattening for a dense tensor, the ``nnz``
            stored values for CSR or COO. When the values require grad this is the
            tensor autograd tracks, as torch's ``values()`` is, so computations on it
            are recorded. Otherwise it is ``self.storage.value``, which has no history.
        """
        values = self.__dict__.get(_AUTOGRAD_VALUES)
        if values is not None:
            return values
        return self.storage.value

    @values.setter
    def values(self, value: torch.Tensor) -> None:
        """Only for ``A.values -= x`` and the like: Python runs an augmented
        assignment to an attribute as an in-place operation on the tensor ``values``
        returned, followed by assigning that same tensor back. Assigning it is
        therefore a no-op; assigning any other tensor is refused, since the values
        are written in place."""

        current = self.__dict__.get(_AUTOGRAD_VALUES)
        if value is not current and (
            current is not None
            or not isinstance(value, torch.Tensor)
            or value.data_ptr() != self._storage._value.data_ptr()
            or value.shape != self._storage._value.shape
        ):
            raise ScorchTypeError(
                "an STensor's values cannot be replaced; write them in place "
                "(A.values.copy_(new), A.values -= x)",
                code="stensor_values_assignment",
            )

    @property
    def _raw_values(self) -> torch.Tensor:
        """The stored value tensor, skipping the defensive copy :attr:`values` makes.

        ``values`` goes through ``storage.value``, which returns ``self._value.detach()``
        -- but ``_value`` was already detached when the storage was built, so that
        detach only allocates a second Python tensor object with identical contents and
        the same ``requires_grad=False``. Internal callers that read a dtype or hand the
        buffer to a native kernel therefore use this instead; a matmul was paying four
        of those allocations per call.
        """
        return self._storage._value

    @property
    def index(self) -> TensorIndex:
        """The index of the tensor: format, index arrays and mode order.

        Returns
        -------
        TensorIndex
            Holds the :class:`TensorFormat`, the ``mode_indices`` (for example CSR
            ``[[], [crow, col]]``, COO ``[[row], [col]]``) and the ``mode_order``.
            Equal to ``self.storage.index``.
        """
        return self.storage.index

    def _native_mode_indices(self) -> List[List[torch.Tensor]]:
        """Return trusted internal index handles for native kernel calls."""
        return self.storage._native_mode_indices()

    def _native_operand(
        self, any_order: bool = False
    ) -> Tuple[List[List[torch.Tensor]], torch.Tensor]:
        """The index arrays and values a native kernel takes for this tensor.

        ``any_order`` for a kernel that reads each row's entries in any order and needs
        each coordinate at most once in a row (its binding's contract ends in AnyOrder,
        csrc/native_abi.h): rows held as the caller gave them, unique and not ordered,
        are passed as they are (``SparseStorage._any_order``), with no sorted copy.
        Otherwise the canonical arrays, as ``_native_mode_indices`` gives them, and the
        stored values, never the tensor autograd tracks (stensor_grad)."""
        if any_order and self._storage.unordered_levels:
            modes, values = self._storage._any_order()
            return [list(arrays) for arrays in modes], values
        return self._native_mode_indices(), self._raw_values

    def _values_as_read(self, any_order: bool = False) -> torch.Tensor:
        """The tensor autograd tracks for the values where it has one, as ``values``
        gives it; else the values a native kernel reads (``_native_operand``). For a
        question about the values a kernel will be given (a lazy negation or
        conjugation, a forward-mode tangent) that must not put rows held as the caller
        gave them in canonical form, which ``values`` would."""
        values = self.__dict__.get(_AUTOGRAD_VALUES)
        if values is not None:
            return values
        return self._native_operand(any_order)[1]

    @property
    def format(self) -> TensorFormat:
        """The storage format.

        Returns
        -------
        TensorFormat
            One level type per stored mode. ``str`` of it joins the levels with commas:
            ``"d,d"`` (dense), ``"d,s"`` (CSR), ``"s,s"`` (DCSR), ``"o,o"`` (COO).
        """
        return self.layout.format

    @property
    def storage(self) -> SparseStorage:
        """The storage object that holds the values and index arrays.

        Returns
        -------
        SparseStorage
            The immutable storage: flat values, index arrays and layout.
        """
        return self._storage

    @property
    def dtype(self):
        """Dtype of the stored values.

        Returns
        -------
        torch.dtype
            The dtype recorded in the tensor's metadata, checked against the values
            tensor.
        """
        return self._metadata.dtype

    @property
    def device(self) -> torch.device:
        """The authoritative runtime device."""
        return self._metadata.device

    @property
    def layout(self) -> TensorLayout:
        """The immutable logical-to-physical layout."""
        return self._metadata.layout

    @property
    def metadata(self) -> TensorMetadata:
        """The immutable runtime metadata value."""
        return self._metadata

    @property
    def logical_shape(self) -> Tuple[int, ...]:
        return self.layout.logical_shape

    @property
    def physical_shape(self) -> Tuple[int, ...]:
        return self.layout.physical_shape

    @property
    def index_dtype(self) -> torch.dtype:
        return self.layout.index_dtype

    @property
    def mode_order(self) -> Tuple[int, ...]:
        return self.layout.permutation

    @property
    def requires_grad(self) -> bool:
        """Whether autograd records operations on the stored values.

        True exactly when the STensor carries ``_autograd_values``, the tensor autograd
        tracks for its values: a leaf the user asked for, or the output of a recorded
        operation.
        """
        return self._metadata.requires_grad

    @requires_grad.setter
    def requires_grad(self, value: bool) -> None:
        """Torch's rules: True makes the values a leaf (nothing changes if they already
        require grad); False is allowed on a leaf only."""

        if type(value) is not bool:
            raise TensorTypeError(
                "requires_grad must be a bool", code="requires_grad_type_invalid"
            )
        if value:
            if _AUTOGRAD_VALUES not in self.__dict__:
                _grad.make_leaf(self)
            return
        if not _grad.is_leaf(self):
            raise ScorchRuntimeError(
                "you can only change requires_grad flags of leaf variables, as for "
                "torch tensors; use detach() for values without history",
                code="stensor_requires_grad_non_leaf",
            )
        _grad.drop(self)

    def _write_requires_grad(self, value: bool) -> None:
        """The one writer of the metadata flag, kept equal to whether the STensor has
        ``_autograd_values``; whatever reads the flag (the plan installer, the C entry's
        gradient test, ``autograd.wanted``) reads the metadata."""

        self._metadata = TensorMetadata._from_owned_layout(
            name=self._metadata.name,
            dtype=self._metadata.dtype,
            device=self._metadata.device,
            layout=self._storage.layout,
            requires_grad=value,
        )

    def requires_grad_(self, requires_grad: bool = True) -> "STensor":
        """Set :attr:`requires_grad` and return the tensor, as torch's method does."""
        self.requires_grad = requires_grad
        return self

    def detach(self) -> "STensor":
        """The same index arrays and values memory, with no history, as torch's
        ``detach``: a write through either is seen by the other."""

        metadata = self._metadata
        if metadata.requires_grad:
            metadata = TensorMetadata._from_owned_layout(
                name=metadata.name,
                dtype=metadata.dtype,
                device=metadata.device,
                layout=self._storage.layout,
                requires_grad=False,
            )
        return STensor._from_validated(metadata, self._storage)

    @property
    def is_leaf(self) -> bool:
        """True for values that do not require grad and for a leaf the user made, as
        torch's attribute; an in-place conversion keeps a leaf a leaf."""
        return _grad.is_leaf(self)

    @property
    def grad_fn(self) -> Any:
        """The node that recorded the values, or None for a leaf or no history."""
        if _grad.is_leaf(self):
            return None
        values = self.__dict__.get(_AUTOGRAD_VALUES)
        return None if values is None else values.grad_fn

    @property
    def grad(self) -> Optional["STensor"]:
        """The gradient of a leaf: an STensor over this tensor's index arrays whose
        values are the gradient of each stored value, or None (as a torch sparse
        leaf's gradient has the leaf's layout)."""

        gradient = _grad.grad_of(self)
        if gradient is None:
            return None
        return self._over_structure(gradient)

    @grad.setter
    def grad(self, value: Optional[Union["STensor", torch.Tensor]]) -> None:
        """``A.grad = None`` clears a leaf's gradient; an STensor over this tensor's
        structure, or a 1-D tensor of its stored values, sets it."""

        if isinstance(value, STensor):
            value = value.values
        _grad.set_grad(self, value)

    @property
    def shape(self) -> Tuple[int, ...]:
        """Extents of the stored modes, in storage order.

        Returns
        -------
        tuple of int
            The stored shape. After :meth:`change_mode_order` it differs from the
            logical shape, which :attr:`logical_shape` returns.
        """
        # Compatibility: historically ``shape`` is the current physical shape.  Read
        # from the metadata the ``layout`` property returns, without calling it: every
        # public call reads ``shape`` and ``dim()`` several times, and each property
        # call is a Python frame.
        return self._metadata.layout.physical_shape

    def __str__(self):
        """Get a string representation of the tensor."""
        # return f"TacoTensor_{self._name}({self._storage})"
        return "Tensor"

    def __repr__(self):
        """Get a string representation of the tensor."""
        return self.__str__()

    def validate(self) -> None:
        """Check that the tensor's metadata and index arrays are consistent.

        Runs every structural check again, including those already recorded as passed
        when the tensor was built.

        Returns
        -------
        None

        Raises
        ------
        TensorValidationError
            If a check fails (a subclass of this error names the problem).
        """
        self._set_state(self._metadata, self._storage, recheck_storage=True)

    def to(self, *args, **kwargs):
        """The tensor with its stored values converted to a dtype, as ``Tensor.to``.

        Takes torch's forms: ``to(dtype)``, ``to(device, dtype)``, ``to(other)`` (its
        dtype and device), and the keywords ``dtype``, ``device``, ``copy`` and
        ``non_blocking``. The structure is kept; the values are converted as torch
        converts them, and their history is recorded. Returns ``self`` when nothing
        changes and ``copy`` is false.

        Raises
        ------
        NotImplementedError
            For a device other than the CPU: Scorch is a CPU-only library and has no
            device transfer.
        TensorValidationError
            For a dtype Scorch does not store (``dtype_unsupported``).
        """
        dtype, device, copy = _to_arguments(self, args, kwargs)
        if device is not None and torch.device(device).type != "cpu":
            raise ScorchNotImplementedError(
                "STensor is CPU-only and does not support transfer",
                code="device_not_cpu_unsupported",
            )
        return _elementwise().to_dtype(
            self, self.dtype if dtype is None else dtype, copy=copy
        )

    def half(self) -> STensor:
        """``self.to(torch.float16)``."""
        return self.to(torch.float16)

    def bfloat16(self) -> STensor:
        """``self.to(torch.bfloat16)``."""
        return self.to(torch.bfloat16)

    def float(self) -> STensor:
        """``self.to(torch.float32)``."""
        return self.to(torch.float32)

    def double(self) -> STensor:
        """``self.to(torch.float64)``."""
        return self.to(torch.float64)

    def cfloat(self) -> STensor:
        """``self.to(torch.complex64)``."""
        return self.to(torch.complex64)

    def cdouble(self) -> STensor:
        """``self.to(torch.complex128)``."""
        return self.to(torch.complex128)

    def conj(self) -> STensor:
        """The stored values conjugated, as ``Tensor.conj``: ``self`` for a real dtype."""
        return _elementwise().conj(self)

    def conj_physical(self) -> STensor:
        """The stored values conjugated, as ``Tensor.conj_physical``."""
        return _elementwise().conj_physical(self)

    def abs(self) -> STensor:
        """The magnitude of each stored value, as ``Tensor.abs``."""
        return _elementwise().absolute(self)

    @property
    def real(self) -> STensor:
        """The real part of each stored value, as ``Tensor.real``."""
        return _elementwise().real(self)

    @property
    def imag(self) -> STensor:
        """The imaginary part of each stored value, as ``Tensor.imag``."""
        return _elementwise().imag(self)

    def cuda(self):
        """Move the tensor to the GPU.

        Raises
        ------
        NotImplementedError
            Always — this delegates to :meth:`to`, which is unimplemented.
            Scorch is CPU-only.
        """
        return self.to(torch.cuda.current_device())

    def clone(self):
        """Clone the tensor.

        Returns
        -------
        STensor
            An independent validated copy.

        See Also
        --------
        copy : The supported way to duplicate an ``STensor``.
        """
        return self.copy()

    def dim(self):
        """Number of modes (the tensor's order).

        Returns
        -------
        int
            ``len(self.shape)``.

        Notes
        -----
        ``STensor`` has no ``ndim`` attribute.
        """
        # ``len(self.shape)``, read as ``shape`` reads it, so one frame and not three.
        return len(self._metadata.layout.physical_shape)

    # -- element-wise arithmetic (scorch._core.elementwise) -----------------------------
    #
    # Each operator is the scorch function of its name, with torch's broadcasting, dtype
    # promotion and result types (``elementwise``'s module note).  ``other`` is an
    # STensor, a torch tensor (strided, COO, CSR or CSC) or a Python number; anything
    # else is refused with ``elementwise_operand_type_invalid``.

    def __add__(self, other) -> STensor:
        """``self + other``, as ``torch.add``: element-wise, with broadcasting.

        For two STensors of one shape the result is stored in ``self``'s format and mode
        order (``other`` is read in that mode order, relaid out when it is stored in
        another), by one generated kernel that stores the union of the two structures.
        Operands of different shapes broadcast as torch's do, a number or 0-d tensor is
        added at every coordinate, and the value dtype is torch's promotion.  The first
        call of a kind compiles a C++ kernel; compiled kernels are cached.

        Examples
        --------
        >>> import torch
        >>> import scorch
        >>> A = scorch.from_torch(torch.rand(4, 4), "A")
        >>> B = scorch.from_torch(torch.rand(4, 4), "B")
        >>> C = A + B
        >>> torch.allclose(C.to_torch(), A.to_torch() + B.to_torch(), atol=1e-3)
        True
        """
        return _elementwise().add(self, other)

    def __radd__(self, other) -> STensor:
        """``other + self``, as ``torch.add``."""
        return _elementwise().add(other, self)

    def __sub__(self, other) -> STensor:
        """``self - other``, as ``torch.sub``."""
        return _elementwise().sub(self, other)

    def __rsub__(self, other) -> STensor:
        """``other - self``, as ``torch.sub``."""
        return _elementwise().sub(other, self)

    def __mul__(self, other) -> STensor:
        """``self * other``, as ``torch.mul``: element-wise, with broadcasting; the
        result stores the intersection of the structures, and a number or 0-d factor
        scales the stored values."""
        return _elementwise().mul(self, other)

    def __rmul__(self, other) -> STensor:
        """``other * self``, as ``torch.mul``."""
        return _elementwise().mul(other, self)

    def __truediv__(self, other) -> STensor:
        """``self / other``, as ``torch.div``: by a number or a 0-d tensor."""
        return _elementwise().div(self, other)

    def __rtruediv__(self, other) -> STensor:
        """``other / self``, as ``torch.div``, which refuses a sparse divisor."""
        return _elementwise().div(other, self)

    def __floordiv__(self, other) -> STensor:
        """``self // other``, as ``torch.floor_divide``."""
        return _elementwise().floor_divide(self, other)

    def __rfloordiv__(self, other) -> STensor:
        """``other // self``, as ``torch.floor_divide``."""
        return _elementwise().floor_divide(other, self)

    def __neg__(self) -> STensor:
        """``-self``: the stored values negated, the structure kept."""
        return _elementwise().neg(self)

    def __pos__(self) -> STensor:
        """``+self``: ``self``, as torch's unary plus returns its operand."""
        return self

    def add(self, other, *, alpha=1, **kwargs) -> STensor:
        """``self + alpha * other``, as ``torch.add``."""
        return _elementwise().add(self, other, alpha=alpha, **kwargs)

    def sub(self, other, *, alpha=1, **kwargs) -> STensor:
        """``self - alpha * other``, as ``torch.sub``."""
        return _elementwise().sub(self, other, alpha=alpha, **kwargs)

    subtract = sub

    def mul(self, other, **kwargs) -> STensor:
        """``self * other``, as ``torch.mul``."""
        return _elementwise().mul(self, other, **kwargs)

    multiply = mul

    def div(self, other, *, rounding_mode=None) -> STensor:
        """``self / other``, as ``torch.div``."""
        return _elementwise().div(self, other, rounding_mode=rounding_mode)

    divide = div

    def add_(self, other, *, alpha=1) -> STensor:
        """``self + alpha * other`` written into ``self``, stored in its own format and
        mode order (``elementwise.in_place``)."""
        module = _elementwise()
        return module.in_place(self, module.add, other, {"alpha": alpha}, False)

    def sub_(self, other, *, alpha=1) -> STensor:
        """``self - alpha * other`` written into ``self`` (``elementwise.in_place``)."""
        module = _elementwise()
        return module.in_place(self, module.sub, other, {"alpha": alpha}, False)

    def mul_(self, other) -> STensor:
        """``self * other`` written into ``self`` (``elementwise.in_place``)."""
        module = _elementwise()
        return module.in_place(self, module.mul, other, {}, _maps_values(other))

    def div_(self, other, *, rounding_mode=None) -> STensor:
        """``self / other`` written into ``self``: by a number or a 0-d tensor."""
        module = _elementwise()
        return module.in_place(
            self, module.div, other, {"rounding_mode": rounding_mode}, True
        )

    # -- shapes (scorch._core.elementwise, scorch._core.broadcasting) -------------------------------

    def squeeze(self, dim=None) -> STensor:
        """``self`` without its modes of extent 1 (every one, or those ``dim`` names), as
        ``torch.squeeze``: no value moves, and the values keep their history."""
        return _elementwise().squeeze(self, dim)

    def unsqueeze(self, dim: int) -> STensor:
        """``self`` with a mode of extent 1 at ``dim``, as ``torch.unsqueeze``: no
        value moves, and the values keep their history."""
        return _elementwise().unsqueeze(self, dim)

    def broadcast_to(self, size, **kwargs) -> STensor:
        """``self`` broadcast to ``size``, as ``torch.broadcast_to``: a new STensor
        that stores each entry once per coordinate it is broadcast along."""
        return _elementwise().broadcast_to(self, size, **kwargs)

    def permute(self, *dims) -> STensor:
        """The same tensor with its dimensions in the order ``dims``, as torch's
        ``permute``: dimension ``k`` of the result is dimension ``dims[k]`` of this one.

        Moves no value and copies no array: the result shares this tensor's arrays,
        with a layout that reads them in the new order. An unblocked format records
        the order of its levels as a mode order, and a blocked one in its level map,
        which is relabeled (so the transpose of BSR is BSC with column-major blocks).
        The values keep their history.

        Examples
        --------
        >>> import torch
        >>> import scorch
        >>> a = scorch.from_torch(torch.eye(4)).to_sparse_bsr((2, 2))
        >>> print(a.t().format)
        (d0, d1) -> (d1 // 2 : d, d0 // 2 : s, d1 % 2 : d, d0 % 2 : d)
        """
        if len(dims) == 1 and isinstance(dims[0], (tuple, list, torch.Size)):
            dims = tuple(dims[0])
        rank = len(self.shape)
        order = []
        for dim in dims:
            if isinstance(dim, bool) or not isinstance(dim, int):
                raise TensorTypeError(
                    "permute takes integer dimensions", code="mode_order_type_invalid"
                )
            if not -rank <= dim < max(rank, 1):
                raise TensorLayoutError(
                    f"dimension {dim} is out of range for a tensor of rank {rank}",
                    code="mode_out_of_range",
                )
            order.append(dim % rank if rank else 0)
        if sorted(order) != list(range(rank)):
            raise TensorLayoutError(
                f"permute needs a permutation of range({rank}), got {list(dims)}",
                code="mode_order_not_permutation",
            )
        if order == list(range(rank)):
            return self
        if _AUTOGRAD_VALUES in self.__dict__:
            return _grad.converted(
                self, STensor._permuted, (tuple(order),), {}, identity=True
            )
        return self._permuted(tuple(order))

    def _permuted(self, order: Tuple[int, ...]) -> STensor:
        """:meth:`permute` without its checks: a new STensor over this one's arrays and
        values, in a layout whose dimension ``k`` is this one's ``order[k]``."""
        storage = self._storage
        layout = storage.layout
        logical = tuple(layout.logical_shape[d] for d in order)
        level_map = layout.format.level_map
        if level_map is not None:
            permuted = TensorLayout.from_logical_shape(
                logical,
                TensorFormat(
                    layout.format.get_level_formats(),
                    level_map.permute_dimensions(order),
                ),
                None,
                layout.index_dtype,
            )
        else:
            new_of_old = [0] * len(order)
            for new, old in enumerate(order):
                new_of_old[old] = new
            permuted = TensorLayout.from_logical_shape(
                logical,
                layout.format,
                [new_of_old[old] for old in layout.permutation],
                layout.index_dtype,
            )
        built = SparseStorage(
            permuted,
            storage._value,
            _trusted_index=True,
            _audited_index=(
                permuted.format,
                storage._mode_indices,
                permuted.permutation,
                permuted.index_dtype,
            ),
        )
        metadata = TensorMetadata._from_owned_layout(
            self._metadata.name,
            built._value.dtype,
            built._value.device,
            permuted,
            False,
        )
        return STensor._from_validated(metadata, built)

    def transpose(self, dim0: int, dim1: int) -> STensor:
        """The same tensor with dimensions ``dim0`` and ``dim1`` swapped, as torch's
        ``transpose``; see :meth:`permute`, which it calls."""
        rank = len(self.shape)
        order = list(range(rank))
        for dim in (dim0, dim1):
            if isinstance(dim, bool) or not isinstance(dim, int):
                raise TensorTypeError(
                    "transpose takes integer dimensions", code="mode_order_type_invalid"
                )
            if not -rank <= dim < max(rank, 1):
                raise TensorLayoutError(
                    f"dimension {dim} is out of range for a tensor of rank {rank}",
                    code="mode_out_of_range",
                )
        if rank:
            first, second = dim0 % rank, dim1 % rank
            order[first], order[second] = order[second], order[first]
        return self.permute(*order)

    def t(self) -> STensor:
        """The transpose of a tensor of rank 2 or less, as torch's ``t``; see
        :meth:`permute`."""
        if len(self.shape) > 2:
            raise TensorLayoutError(
                f"t() expects a tensor with at most 2 dimensions, got {len(self.shape)}",
                code="transpose_rank_invalid",
            )
        if len(self.shape) < 2:
            return self
        return self.permute(1, 0)

    def expand(self, *sizes) -> STensor:
        """``self`` broadcast to ``sizes`` (integers, or one sequence of them; ``-1``
        keeps an extent), as torch's ``expand``: :meth:`broadcast_to`, which computes a
        new tensor, since no sparse format repeats an entry without storing it."""
        if len(sizes) == 1 and isinstance(sizes[0], (tuple, list, torch.Size)):
            sizes = tuple(sizes[0])
        return _elementwise().broadcast_to(self, sizes)

    def expand_as(self, other) -> STensor:
        """``self`` broadcast to ``other``'s shape, as torch's ``expand_as``."""
        if isinstance(other, STensor):
            return _elementwise().broadcast_to(self, tuple(other.logical_shape))
        return _elementwise().broadcast_to(self, tuple(other.shape))

    def copy(self) -> STensor:
        """Return a copy that shares no arrays with this tensor.

        The values and every index array are cloned; the name, format and shape are
        kept. :meth:`clone` does the same.

        Returns
        -------
        STensor
            The copy.

        Notes
        -----
        Values that require grad are copied as ``torch.Tensor.clone`` copies them: in
        grad mode the copy's values are recorded as a function of these.
        """
        if _AUTOGRAD_VALUES in self.__dict__:
            return _grad.converted(self, STensor.copy, (), {}, identity=True)
        storage = self.storage.copy()
        metadata = TensorMetadata._from_owned_layout(
            name=self.metadata.name,
            dtype=self.metadata.dtype,
            device=self.metadata.device,
            layout=storage.layout,
            requires_grad=self.metadata.requires_grad,
        )
        return STensor._from_validated(metadata, storage)

    def coalesce(self) -> STensor:
        """This tensor with every coordinate stored once and in order, as torch's
        ``coalesce``: entries at one coordinate are summed, an explicitly stored zero is
        kept, and ``self`` is returned when there is nothing to do.

        Scorch never builds a COO tensor that stores a coordinate twice: one built from
        raw arrays is refused with :class:`~scorch.exceptions.RepeatedCoordinateError`,
        and a torch COO tensor's repeats are summed on import, as torch defines them. A
        kernel's index check refuses a repeat written into the index arrays in place
        afterwards, with the same error. This is the repair that error asks for. It
        applies to a COO tensor and to one whose levels are all dense or compressed; any
        other defect in the index arrays still raises.

        Returns
        -------
        STensor
            ``self`` when every coordinate is stored once and in order, else a new
            tensor whose storage shares nothing with this one.
        """
        if _AUTOGRAD_VALUES in self.__dict__:
            return _grad.converted(self, STensor.coalesce, (), {})
        storage = self._storage
        layout = storage.layout
        if not _validate_index_storage(
            layout,
            storage._mode_indices,
            storage._value,
            allow_unordered=True,
            repair_coo=True,
        ):
            return self
        mode_indices, values = _canonical_storage(
            layout, storage._mode_indices, storage._value
        )
        canonical = SparseStorage(layout, values, mode_indices=mode_indices)
        metadata = TensorMetadata._from_owned_layout(
            name=self.metadata.name,
            dtype=self.metadata.dtype,
            device=self.metadata.device,
            layout=canonical.layout,
            requires_grad=self.metadata.requires_grad,
        )
        return STensor._from_validated(metadata, canonical)

    @classmethod
    def from_components(
        cls,
        shape: Sequence[int],
        tensor_format: Union[TensorFormat, str, List[str]],
        mode_indices: Sequence[Sequence[torch.Tensor]],
        values: torch.Tensor,
        *,
        name: Optional[str] = None,
        mode_order: Optional[Sequence[int]] = None,
        index_dtype: Optional[torch.dtype] = None,
        requires_grad: bool = False,
    ) -> STensor:
        """Build an ``STensor`` from a format, index arrays and values.

        The arrays are checked against the format and shape before the tensor is
        returned: the offsets of each compressed level, the range of every coordinate,
        and the number of values.

        Parameters
        ----------
        shape : sequence of int
            Extents of the stored modes, in storage order.
        tensor_format : TensorFormat, str or list of str
            One level type per stored mode, for example ``"ds"``.
        mode_indices : sequence of sequence of torch.Tensor
            The index arrays of each level, outermost first: ``[]`` for a dense level,
            ``[pos, crd]`` for a compressed level, ``[crd]`` for a coordinate level.
            CSR is ``[[], [crow, col]]`` and COO is ``[[row], [col]]``.
        values : torch.Tensor
            The stored values, in storage order.
        name : str, optional
            Name of the tensor. Defaults to ``"tensor"``.
        mode_order : sequence of int, optional
            Which logical mode each stored mode holds. Defaults to the identity.
        index_dtype : torch.dtype, optional
            Dtype of the stored index arrays.
        requires_grad : bool, default False
            Make the values an autograd leaf.

        Returns
        -------
        STensor
            The tensor. Its index arrays are copies of ``mode_indices``.

        Raises
        ------
        TensorValidationError
            If the arrays do not form a valid tensor of the given format and shape (a
            subclass of this error names the problem).

        Examples
        --------
        >>> import torch
        >>> import scorch
        >>> crow = torch.tensor([0, 2, 2, 3])
        >>> col = torch.tensor([0, 2, 1])
        >>> val = torch.tensor([1., 2., 3.])
        >>> A = scorch.from_components((3, 3), "ds", [[], [crow, col]], val, name="A")
        >>> A.to_torch(layout=torch.strided)
        tensor([[1., 0., 2.],
                [0., 0., 0.],
                [0., 3., 0.]])
        """
        if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
            raise TensorTypeError(
                "shape must be a sequence of integers", code="shape_type_invalid"
            )
        built = cls._from_parts(
            name,
            tuple(shape),
            tensor_format,
            mode_indices,
            values,
            mode_order=mode_order,
            index_dtype=index_dtype,
            requires_grad=requires_grad,
        )
        if isinstance(values, torch.Tensor):
            _linked(built, values, mode_indices)
        return built

    @staticmethod
    def from_csr(
        csr_matrix: torch.Tensor,
        name: Optional[str] = None,
    ) -> STensor:
        """Build a CSR ``STensor`` from a PyTorch CSR matrix.

        The result has format ``"d,s"`` (dense rows, compressed columns), index
        arrays ``index.mode_indices == [[], [crow_indices, col_indices]]`` and the CSR
        values as its stored values. The index arrays and the values are the input's
        own, not copies, as torch's sparse constructors share the arrays they are
        given: a later write to the input's arrays is a write to this tensor's. No
        dtype is converted.

        Parameters
        ----------
        csr_matrix : torch.Tensor
            A 2-D CSR tensor on the CPU.
        name : str, optional
            Name of the tensor. Defaults to ``"tensor"``.

        Returns
        -------
        STensor
            A tensor in CSR format.

        Raises
        ------
        TensorValidationError
            If ``csr_matrix`` is not a valid 2-D CSR tensor on the CPU (a subclass of
            this error names the problem).

        Examples
        --------
        >>> import torch
        >>> import scorch
        >>> dense = torch.tensor([[0., 2., 0.], [1., 0., 3.]])
        >>> a = scorch.from_csr(dense.to_sparse_csr(), "W")
        >>> print(a.format)
        d,s
        >>> torch.equal(a.to_torch().to_dense(), dense)
        True

        See Also
        --------
        from_torch : Build from a dense, COO, CSR or CSC tensor.
        from_coo : Build a COO tensor of any rank.
        """
        if not isinstance(csr_matrix, torch.Tensor):
            raise TensorTypeError(
                "from_csr expects a torch.Tensor", code="torch_tensor_type_invalid"
            )
        if csr_matrix.layout != torch.sparse_csr:
            raise TensorStorageError(
                "from_csr expects a sparse CSR tensor", code="from_csr_layout_invalid"
            )
        if csr_matrix.device.type != "cpu":
            raise TensorStorageError(
                "Scorch only supports CPU CSR tensors",
                code="device_not_cpu_unsupported",
            )

        # The index arrays as caches must key them (see _torch_index_members), and the values
        crow_indices, col_indices = _torch_index_members(csr_matrix)
        values = csr_matrix.values().resolve_conj().resolve_neg()
        shape = csr_matrix.size()

        if len(shape) != 2:
            raise TensorLayoutError(
                "CSR format is only valid for rank-2 tensors", code="csr_rank_invalid"
            )

        mode_indices = [[], [crow_indices, col_indices]]
        built = STensor._from_parts(
            name,
            tuple(shape),
            "ds",
            mode_indices,
            values,
            adopt=True,  # shared with `csr_matrix`, as torch shares them
        )
        return _linked(built, values, mode_indices)

    @staticmethod
    def from_coo(
        coo_matrix: Optional[torch.Tensor] = None,
        indices: Optional[torch.Tensor] = None,
        values: Optional[torch.Tensor] = None,
        shape: Optional[Tuple[int, ...]] = None,
        name: Optional[str] = None,
    ) -> STensor:
        """Build a COO ``STensor`` of any rank.

        Takes either a torch COO tensor, ``coo_matrix``, or the three arrays
        ``indices``, ``values`` and ``shape``. Every mode is stored as a coordinate
        level (format ``"o,o,..."``), with ``index.mode_indices[i] == [indices[i]]``.

        Parameters
        ----------
        coo_matrix : torch.Tensor, optional
            A sparse COO tensor. It is coalesced, and its indices, values and shape are
            read from it. Cannot be combined with ``indices``, ``values`` or ``shape``.
        indices : torch.Tensor, optional
            Coordinates, of shape ``(ndim, nnz)``.
        values : torch.Tensor, optional
            The ``nnz`` stored values.
        shape : tuple of int, optional
            The tensor's shape. Required with ``indices`` and ``values``.
        name : str, optional
            Name of the tensor. Defaults to ``"tensor"``.

        Returns
        -------
        STensor
            A tensor in COO format.

        Raises
        ------
        RepeatedCoordinateError
            If raw ``indices`` store one coordinate twice. A torch COO tensor's
            repeated coordinates are summed, as torch defines them.

        Notes
        -----
        The caller's arrays are not modified. Raw coordinates are copied, sorted, and
        stored as int64.

        Examples
        --------
        >>> import torch
        >>> import scorch
        >>> i = torch.tensor([[0, 1, 1], [2, 0, 2]])
        >>> v = torch.tensor([3., 4., 5.])
        >>> coo = torch.sparse_coo_tensor(i, v, (2, 3)).coalesce()
        >>> a = scorch.from_coo(coo, name="S")
        >>> b = scorch.from_coo(indices=i, values=v, shape=(2, 3), name="S")
        >>> print(a.format)
        o,o
        >>> torch.equal(a.to_torch().to_dense(), coo.to_dense())
        True
        >>> torch.equal(b.to_torch().to_dense(), coo.to_dense())
        True
        """
        if coo_matrix is not None:
            if any(item is not None for item in (indices, values, shape)):
                raise TensorStorageError(
                    "coo_matrix cannot be combined with indices, values, or shape",
                    code="from_coo_arguments_conflict",
                )
            if not isinstance(coo_matrix, torch.Tensor):
                raise TensorTypeError(
                    "coo_matrix must be a torch.Tensor",
                    code="from_coo_argument_type_invalid",
                )
            if coo_matrix.layout != torch.sparse_coo:
                raise TensorStorageError(
                    "from_coo expects a sparse COO tensor",
                    code="from_coo_layout_invalid",
                )
            if coo_matrix.device.type != "cpu":
                raise TensorStorageError(
                    "Scorch only supports CPU COO tensors",
                    code="device_not_cpu_unsupported",
                )
            if coo_matrix.dense_dim() != 0:
                raise TensorStorageError(
                    "hybrid COO tensors with dense value dimensions are unsupported",
                    code="hybrid_coo_unsupported",
                )
            # coalesce() does nothing to a tensor torch flags coalesced, and torch keeps
            # that flag through a permute that leaves dimension 0 first but reorders the
            # coordinates, so its arrays are repaired at construction (`repair_coo`), not
            # trusted.
            coo_matrix = coo_matrix.coalesce()
            (indices,) = _torch_index_members(coo_matrix)
            values = coo_matrix.values().resolve_conj().resolve_neg()
            shape = tuple(coo_matrix.shape)
        else:
            missing = [
                field
                for field, item in (
                    ("indices", indices),
                    ("values", values),
                    ("shape", shape),
                )
                if item is None
            ]
            if missing:
                raise TensorStorageError(
                    "raw COO construction requires indices, values, and shape; "
                    f"missing {', '.join(missing)}",
                    code="from_coo_arguments_missing",
                )
            if not isinstance(indices, torch.Tensor) or not isinstance(
                values, torch.Tensor
            ):
                raise TensorTypeError(
                    "COO indices and values must be torch tensors",
                    code="from_coo_argument_type_invalid",
                )
            if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
                raise TensorTypeError(
                    "COO shape must be a sequence of integers",
                    code="shape_type_invalid",
                )
            shape = tuple(shape)
            # Normalize every extent before handing it to PyTorch so malformed
            # shapes are reported as Scorch domain exceptions.
            shape_layout = TensorLayout.from_physical_shape(
                shape,
                "o" * len(shape),
                index_dtype=torch.int64,
            )
            shape = shape_layout.physical_shape
            if indices.device.type != "cpu" or values.device.type != "cpu":
                raise TensorStorageError(
                    "Scorch only supports CPU COO tensors",
                    code="device_not_cpu_unsupported",
                )
            if indices.dtype not in (torch.int32, torch.int64):
                raise TensorIndexError(
                    "COO indices must use int32 or int64", code="index_dtype_invalid"
                )
            if indices.dim() != 2:
                raise TensorIndexError(
                    "COO indices must have shape [rank, nnz]",
                    code="coo_indices_shape_invalid",
                )
            if values.dim() != 1:
                raise TensorStorageError(
                    "COO values must be one-dimensional",
                    code="coo_values_shape_invalid",
                )
            if indices.shape[0] != len(shape):
                raise TensorIndexError(
                    "COO index rank does not match shape rank",
                    code="coo_index_rank_mismatch",
                )
            if indices.shape[1] != values.numel():
                raise TensorStorageError(
                    "COO coordinate and value counts must match",
                    code="coo_count_mismatch",
                )
            # Sort without ever modifying the caller's tensors. PyTorch's COO builder
            # canonicalizes coordinates to int64, which is recorded in the resulting
            # layout rather than silently narrowed to int32.
            try:
                given = torch.sparse_coo_tensor(
                    indices.to(torch.int64),
                    values.resolve_conj().resolve_neg(),
                    tuple(shape),
                    check_invariants=True,
                )
                canonical = given.coalesce()
            except (RuntimeError, TypeError, ValueError, OverflowError) as error:
                raise TensorIndexError(
                    f"invalid COO coordinates: {error}", code="coo_coordinates_invalid"
                ) from error
            # Raw arrays that store a coordinate twice are refused, where a torch COO
            # tensor's repeats are summed above (torch defines them as a sum).
            # coalesce() has already run, so a repeat is exactly a drop in the entry
            # count and costs nothing to detect.
            if canonical._nnz() != given._nnz():
                raise repeated_coordinate_in(
                    given._indices(),
                    "COO indices",
                    "for instance STensor.from_torch(torch.sparse_coo_tensor(indices, "
                    "values, shape)), which sums them as torch does",
                )
            (indices,) = _torch_index_members(canonical)
            values = canonical.values()
            shape = tuple(canonical.shape)

        if indices is None or values is None or shape is None:
            raise TensorStorageError(
                "COO components were not initialized", code="coo_components_missing"
            )
        mode_indices = [[indices[mode]] for mode in range(len(shape))]
        built = STensor._from_parts(
            name,
            tuple(shape),
            "o" * len(shape),
            mode_indices,
            values,
            adopt=True,  # the coalesced tensor's own, as torch shares them
            # A caller's torch tensor only: raw arrays were sorted by torch above.
            repair_coo=coo_matrix is not None,
        )
        return _linked(built, values, mode_indices)

    @staticmethod
    def from_torch(
        tensor: torch.Tensor,
        name: Optional[str] = None,
        mode_order: Optional[List[int]] = None,
    ) -> STensor:
        """Build an ``STensor`` from a ``torch.Tensor`` in a format set by its layout.

        The format follows the input's layout:

        - dense: every mode dense (``"d,d,..."``); the values are the row-major
          flattening.
        - ``torch.sparse_coo``: coalesced; every mode coordinate (``"o,o,..."``).
        - ``torch.sparse_csr`` (2-D): CSR, format ``"d,s"``.
        - ``torch.sparse_csc`` (2-D): format ``"d,s"`` in mode order ``[1, 0]``, that
          is, the CSC arrays read as the CSR arrays of the transpose, shared without a
          copy. An explicit ``mode_order=[0, 1]`` converts it to CSR (a copy).
        - ``torch.sparse_bsr`` and ``torch.sparse_bsc``, with any batch and dense
          dimensions: a blocked format whose compressed level holds torch's row (or
          column) offsets and block indices, followed by dense levels inside each
          block, in the order of the values in memory (row-major, or column-major for a
          view made by ``t()``). The arrays are shared; a batched tensor's offsets are
          rebuilt to run over every batch. Only the identity ``mode_order`` is taken.

        Parameters
        ----------
        tensor : torch.Tensor
            The source tensor: dense, COO, CSR, CSC, BSR or BSC.
        name : str, optional
            Name of the tensor. Defaults to ``"tensor"``.
        mode_order : list of int, optional
            A permutation of the modes. The input is first permuted with
            ``tensor.permute(*mode_order)`` and the permutation is recorded, so
            :meth:`to_torch` returns the tensor in its original order. Defaults to the
            identity.

        Returns
        -------
        STensor
            A tensor whose format matches the input's layout.

        Notes
        -----
        A sparse input's index arrays are shared, not copied: the CSR (or CSC) row or
        column offsets and indices, or the COO ``indices``. For COO input these are the
        caller's arrays when the input is coalesced with its coordinates in order, and
        the arrays of the coalesced tensor torch makes otherwise. A ``mode_order`` other
        than the identity reads torch's permuted tensor, whose indices are new arrays.
        The arrays must not change afterwards except through in-place torch operations,
        which Scorch detects; :class:`STensor` describes the writes it cannot detect.

        Examples
        --------
        >>> import torch
        >>> import scorch
        >>> t = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        >>> a = scorch.from_torch(t, "A")
        >>> print(a.format)
        d,d
        >>> c = scorch.from_torch(t.to_sparse_csr(), "C")
        >>> print(c.format)
        d,s
        >>> c.to_torch().layout
        torch.sparse_csr
        >>> torch.equal(c.to_torch().to_dense(), t)
        True

        See Also
        --------
        from_csr : Build from a CSR matrix.
        from_coo : Build from a COO tensor or from coordinate arrays.
        """
        if not isinstance(tensor, torch.Tensor):
            raise TensorTypeError(
                "from_torch expects a torch.Tensor", code="torch_tensor_type_invalid"
            )
        if tensor.device.type != "cpu":
            raise TensorStorageError(
                "Scorch only supports CPU tensors", code="device_not_cpu_unsupported"
            )
        # Read once: the tests below would otherwise each ask torch for it, and
        # every operand of every scorch call comes through here.
        layout = tensor.layout
        if layout not in TORCH_ADOPTED_LAYOUTS:
            raise TensorStorageError(
                f"unsupported torch tensor layout {layout}",
                code="torch_layout_unsupported",
            )
        rank = tensor.dim()
        identity_order = list(range(rank))
        natural_order = mode_order is None
        if mode_order is None:
            mode_order = identity_order
        else:
            if isinstance(mode_order, (str, bytes)) or not isinstance(
                mode_order, Sequence
            ):
                raise TensorLayoutError(
                    "mode_order must be a sequence of integers",
                    code="mode_order_type_invalid",
                )
            if any(
                isinstance(mode, bool) or not isinstance(mode, int)
                for mode in mode_order
            ):
                raise TensorLayoutError(
                    "mode_order entries must be integers",
                    code="mode_order_type_invalid",
                )
            if len(mode_order) != rank or sorted(mode_order) != identity_order:
                raise TensorLayoutError(
                    f"mode_order must be a permutation of range({rank})",
                    code="mode_order_not_permutation",
                )
        mode_order = list(mode_order)
        if layout in _ROUTED_TORCH_LAYOUTS:
            if layout is torch.sparse_csc:
                return _csc_from_torch(tensor, name, mode_order, natural_order)
            return _block_from_torch(
                tensor, name, natural_order, mode_order == identity_order
            )
        if layout == torch.sparse_csr and mode_order != identity_order:
            raise TensorLayoutError(
                "CSR tensors only support the identity mode_order; convert to COO "
                "before applying a permutation",
                code="csr_mode_order_unsupported",
            )
        if layout == torch.sparse_coo and tensor.dense_dim() != 0:
            raise TensorStorageError(
                "hybrid COO tensors with dense value dimensions are unsupported",
                code="hybrid_coo_unsupported",
            )
        if mode_order != identity_order:
            tensor = tensor.permute(*mode_order)

        if tensor.is_sparse or tensor.is_sparse_csr:
            if tensor.layout == torch.sparse_coo:
                mode_indices = []
                # coalesce() does nothing to a tensor torch flags coalesced, and torch
                # (2.13) keeps that flag through a permute that leaves dimension 0 first
                # but reorders the coordinates -- the permute above, for a mode_order
                # [0, 2, 1], and one a caller made. The arrays are therefore repaired at
                # construction (`repair_coo`), not trusted: the order screen that
                # validates every COO tensor's arrays finds the disorder, and only then
                # are they sorted, into a private copy.
                tensor = tensor.coalesce()
                (tensor_indices,) = _torch_index_members(tensor)
                for i in range(tensor.dim()):
                    mode_indices.append([tensor_indices[i]])

                coo_values = tensor.values().resolve_conj().resolve_neg()
                built = STensor._from_parts(
                    name,
                    tuple(tensor.shape),
                    "o" * rank,
                    mode_indices,
                    coo_values,
                    mode_order=mode_order,
                    adopt=True,  # shared with `tensor`, as torch shares them
                    repair_coo=True,
                )
                return _linked(built, coo_values, mode_indices)

            elif tensor.layout == torch.sparse_csr:
                crow_indices, col_indices = _torch_index_members(tensor)
                csr_values = tensor.values().resolve_conj().resolve_neg()
                shape = tensor.size()
                csr_indices = [[], [crow_indices, col_indices]]
                built = STensor._from_parts(
                    name,
                    shape,
                    "ds",
                    csr_indices,
                    csr_values,
                    mode_order=mode_order,
                    adopt=True,  # shared with `tensor`, as torch shares them
                )
                return _linked(built, csr_values, csr_indices)
            raise TensorStorageError(
                f"unsupported sparse layout {tensor.layout}",
                code="torch_layout_unsupported",
            )

        return _dense_from_torch(tensor, name, mode_order, rank)

    def to_torch(
        self, in_place: bool = False, *, layout: Optional[torch.layout] = None
    ) -> torch.Tensor:
        """Exit to PyTorch: the ``torch.Tensor`` in the layout of this tensor's format.

        The inverse of :meth:`from_torch`. Each format maps to the torch layout that
        stores the same arrays:

        - every mode ``DENSE`` -> a strided tensor;
        - CSR (``"d,s"`` in mode order ``[0, 1]``) -> ``torch.sparse_csr``;
        - CSC (``"d,s"`` in mode order ``[1, 0]``) -> ``torch.sparse_csc``;
        - every other sparse format -> ``torch.sparse_coo``. This covers COO
          (``"o,o"``) and the formats torch has no layout for, such as DCSR
          (``"s,s"``), CSF (``"s,s,s"``) and any format in a permuted mode order. COO
          holds a tensor of any rank exactly, so the result stays sparse. Every stored
          entry becomes one COO entry, explicitly stored zeros included;
        - a blocked format (a format with a level map) that is one of PyTorch's block
          layouts for the shape (:func:`scorch.bsr`, :func:`scorch.bsc`, with their
          batch and dense dimensions) -> ``torch.sparse_bsr`` or ``torch.sparse_bsc``;
          a batched one only when every batch stores the same number of blocks, as
          PyTorch's batched layouts require;
        - every other blocked format -> a strided tensor, since PyTorch has no layout
          that holds it.

        The result is in the logical axis order: a permuted ``mode_order`` is undone.
        The values are cast to the logical :attr:`dtype`. A dense, CSR, CSC, BSR or BSC
        result, and the values of a COO result, share memory with this tensor's
        storage, as
        :meth:`from_torch` shares a torch tensor's arrays in the other direction.
        Writing into the result therefore writes into this tensor. When the values
        require grad, the result is built from the tensor autograd tracks for them, so
        torch records the conversion.

        This tensor is left as it is, unless ``layout=torch.strided`` densifies a
        sparse tensor with ``in_place=True``.

        Parameters
        ----------
        in_place : bool, default False
            Only for ``layout=torch.strided`` on a sparse tensor. When ``True``, the
            densified storage also replaces this tensor's own, as
            :meth:`to_dense` with ``in_place=True`` does. Ignored otherwise.
        layout : torch.layout, optional
            The layout to return instead of the format's own: ``torch.strided``
            densifies (with a generated kernel for a sparse format), and
            ``torch.sparse_coo``, ``torch.sparse_csr`` or ``torch.sparse_csc`` (the
            last two for matrices only) hold every stored entry, a dense format's
            zeros included (a blocked format's padding past the shape is not an
            entry). ``torch.sparse_bsr`` and ``torch.sparse_bsc`` are returned only by
            the blocked format that stores them. Other layouts are refused with
            ``torch_layout_unsupported``.

        Returns
        -------
        torch.Tensor
            A tensor equal to this one, in the format's torch layout or in
            ``layout``.

        Examples
        --------
        >>> import torch
        >>> import scorch
        >>> t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        >>> a = scorch.from_torch(t.to_sparse_csr(), "A")
        >>> a.to_torch().layout
        torch.sparse_csr
        >>> torch.equal(a.to_torch().to_dense(), t)
        True
        >>> torch.equal(a.to_torch(layout=torch.strided), t)
        True
        """
        natural = self._torch_layout()
        if layout is None:
            layout = natural
        elif not isinstance(layout, torch.layout):
            raise TensorLayoutError(
                f"to_torch(): layout must be a torch.layout, got {type(layout).__name__}",
                code="torch_layout_type_invalid",
            )
        if layout is torch.strided:
            return self._to_torch_strided(in_place)
        if layout is natural and layout in _TORCH_BLOCK_LAYOUTS:
            return _blocked.to_torch_block(
                self.layout, self._storage._mode_indices, self._torch_values()
            )
        if layout not in _TORCH_EXIT_SPARSE_LAYOUTS:
            raise TensorLayoutError(
                f"to_torch(): layout {layout} is not supported for format "
                f"{self.format}: torch.sparse_bsr and torch.sparse_bsc are returned "
                "only for a blocked format that is PyTorch's block layout (convert "
                "with to_sparse(scorch.bsr(blocksize)) or scorch.bsc first)",
                code="torch_layout_unsupported",
            )
        if layout is not torch.sparse_coo and self.dim() != 2:
            raise TensorLayoutError(
                f"to_torch(): {layout} holds matrices only; this tensor has rank "
                f"{self.dim()}",
                code="torch_layout_rank_unsupported",
            )
        if layout is natural:
            if layout is torch.sparse_coo:
                return self._to_torch_coo()
            return self._to_torch_compressed()
        # A layout the format does not store: the stored entries, listed as COO and
        # converted by torch, which keeps every entry. A dense format's zeros are
        # stored entries too. Torch's own conversion of a strided tensor would drop
        # them, and with them the gradient of every stored value that is zero.
        listed = self._to_torch_coo()
        if layout is torch.sparse_coo:
            return listed
        return listed.to_sparse(layout=layout)

    def _torch_layout(self) -> torch.layout:
        """The torch layout that stores what this tensor's format stores (see
        :meth:`to_torch`)."""

        tensor_format = self.format
        levels = tensor_format.level_types
        if tensor_format._level_map is not None:
            # A blocked format: PyTorch's BSR or BSC when PyTorch can hold the storage,
            # otherwise a dense tensor.
            held = _blocked.torch_block_layout(self.layout, self._storage._mode_indices)
            return torch.strided if held is None else held
        if all(level is LevelType.DENSE for level in levels):
            return torch.strided
        if levels == _CSR_LEVELS:
            return _TORCH_COMPRESSED_LAYOUT.get(
                tuple(self.mode_order), torch.sparse_coo
            )
        return torch.sparse_coo

    def _torch_values(self) -> torch.Tensor:
        """The stored values as a torch result takes them: the tensor autograd tracks for
        them when they require grad (so torch records what is built from them), cast to
        the logical dtype."""

        values = self.__dict__.get(_AUTOGRAD_VALUES)
        if values is None:
            values = self._storage._value
        if values.dtype != self.dtype:
            values = values.to(self.dtype)
        return values

    def _to_torch_strided(self, in_place: bool) -> torch.Tensor:
        """The dense torch tensor: a view of the values of a dense tensor; for a sparse
        one, the values of the tensor :meth:`to_dense` builds (in place when asked)."""

        dense_tensor = (
            self if self.format.is_dense() else self.to_dense(in_place=in_place)
        )
        # The values' history when they require grad (to_dense recorded it for a sparse
        # tensor), so the cast, reshape and permute below are recorded by torch too.
        torch_tensor = dense_tensor._torch_values().reshape(dense_tensor.shape)
        # Undo a permuted storage order: physical axis i holds logical mode order[i].
        order = self.storage.index.mode_order
        if order and list(order) != list(range(self.dim())):
            inverse = [0] * len(order)
            for i, mode in enumerate(order):
                inverse[mode] = i
            torch_tensor = torch_tensor.permute(*inverse)
        return torch_tensor

    def _to_torch_compressed(
        self, index_dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        """A CSR matrix (``"d,s"``) stored in mode order ``[0, 1]`` as a torch sparse CSR
        tensor, or stored in ``[1, 0]`` as a torch sparse CSC tensor, over its own arrays.

        The CSC case needs no copy: a ``"d,s"`` matrix stored in mode order ``[1, 0]``
        holds the CSR arrays of the transpose, which are the CSC arrays of the matrix.
        The index arrays keep their type unless ``index_dtype`` names another, or the two
        differ (torch takes one type for both), in which case both are widened to int64.
        """

        positions, coordinates = self._native_mode_indices()[1]
        stored = int(positions[-1].item())
        if index_dtype is None and positions.dtype != coordinates.dtype:
            index_dtype = torch.int64
        if index_dtype is not None:
            positions = positions.to(index_dtype)
            coordinates = coordinates.to(index_dtype)
        construct = (
            torch.sparse_csr_tensor
            if tuple(self.mode_order) == (0, 1)
            else torch.sparse_csc_tensor
        )
        # The storage checked these arrays when it was built, so torch's own check
        # is not repeated (and torch does not warn that it was left out).
        return construct(
            positions,
            coordinates[:stored],
            self._torch_values()[:stored],
            size=tuple(self.logical_shape),
            check_invariants=False,
        )

    def _to_torch_coo(self) -> torch.Tensor:
        """Every stored entry as one entry of a torch sparse COO tensor, in logical axis
        order, coalesced.

        The coordinates come from the index arrays (``stored_coordinates``), so any
        sparse format converts, and a format whose levels do not say which parent each
        entry belongs to is refused there by code. Entries of a tensor stored in the
        identity mode order are in lexicographic order with no repeats, which the
        storage checks at construction; the native screen confirms it before the
        result is flagged coalesced. Otherwise torch coalesces the result, which sorts
        it. Each entry is stored once, so coalescing changes no value.
        """

        values = self._torch_values()
        count = values.numel()
        if self.format._level_map is not None:
            # A blocked format: each stored entry's coordinates in the tensor's own
            # dimensions; the padding past the shape (zeros) is not an entry.
            coordinates, inside = _blocked.stored_entries(
                self.layout, self._storage._mode_indices, count
            )
            if inside is not None:
                coordinates, values = coordinates[inside], values[inside]
            return torch.sparse_coo_tensor(
                coordinates.t(),
                values,
                tuple(self.logical_shape),
                check_invariants=False,
            ).coalesce()
        per_level = stored_coordinates(self.layout, self._storage._mode_indices, count)
        order = list(self.mode_order)
        logical: List[torch.Tensor] = list(per_level)
        for level, mode in enumerate(order):
            logical[mode] = per_level[level]
        indices = torch.stack(logical)
        coalesced = (
            order == list(range(len(order)))
            and _NATIVE_SCREEN_LEX is not None
            and not _NATIVE_SCREEN_LEX(per_level, count)
        )
        built = torch.sparse_coo_tensor(
            indices,
            values,
            tuple(self.logical_shape),
            is_coalesced=coalesced,
            check_invariants=False,
        )
        return built if coalesced else built.coalesce()

    def to_dense(
        self,
        fmt: Optional[Union[TensorFormat, str, List[str]]] = None,
        in_place: bool = False,
        *,
        _compile_options: Optional[CompileOptions] = None,
        _compilation_context: Optional[CompilationContext] = None,
        _deferred_options: Optional["_DeferredOptions"] = None,
    ) -> STensor:
        """Convert to a dense ``STensor``.

        Returns an ``STensor`` whose levels are all dense. A tensor that is already
        dense is returned as it is (``in_place=True``) or copied. Otherwise a kernel
        that scatters the stored values into a dense array is compiled on the first
        call for the format and cached.

        Parameters
        ----------
        fmt : TensorFormat, str or list of str, optional
            Format of the result, for example ``"dd"``. Defaults to all dense.
        in_place : bool, default False
            When ``True``, the dense storage replaces this tensor's storage and the
            tensor itself is returned. Otherwise a new ``STensor`` is returned.

        Returns
        -------
        STensor
            A dense tensor.

        See Also
        --------
        to_sparse : Convert to a sparse format.
        to_torch : Convert to a ``torch.Tensor``; ``layout=torch.strided`` densifies.

        Examples
        --------
        >>> import torch
        >>> import scorch
        >>> t = torch.tensor([[0., 5.], [6., 0.]])
        >>> a = scorch.from_torch(t, "A").to_sparse("ds")
        >>> d = a.to_dense()
        >>> print(d.format)
        d,d
        >>> d.values
        tensor([0., 5., 6., 0.])
        """

        if _AUTOGRAD_VALUES in self.__dict__:
            return _grad.converted(
                self,
                STensor.to_dense,
                (fmt, in_place),
                {
                    "_compile_options": _compile_options,
                    "_compilation_context": _compilation_context,
                    "_deferred_options": _deferred_options,
                },
            )
        requested_dense = _blocked_request_of(fmt)
        if self.format.is_blocked or requested_dense is not None:
            # A blocked source or target: read through the level map. The target's
            # levels must all be dense; a blocked one stores its blocks in level order.
            if requested_dense is None:
                requested_dense = (
                    TensorFormat(["d"] * len(self.shape))
                    if fmt is None
                    else owned_format(parse_format(fmt))
                )
            if any(kind != LevelType.DENSE for kind in requested_dense.level_types):
                raise TensorFormatError(
                    f"to_dense needs a format whose levels are all dense, not "
                    f"{requested_dense}",
                    code="to_dense_format_not_dense",
                )
            return self._converted_to(
                requested_dense, None, keep_zeros=True, in_place=in_place
            )
        # If self is already dense at every level, return self
        if self.format.is_dense():
            if in_place:
                return self
            else:
                return self.copy()

        options = _call_options(
            _compile_options, _compilation_context, _deferred_options
        )
        compilation = _call_compilation(options, _compilation_context)

        def requested_format() -> TensorFormat:
            # TODO: infer output format from input format
            if fmt is None:
                return TensorFormat(
                    level_formats=[
                        LevelFormat(mode=LevelType.DENSE)
                        for _ in range(len(self.shape))
                    ]
                )
            return parse_format(fmt)

        output_format: Optional[TensorFormat]
        try:
            output_format = requested_format()
        except Exception:
            # Parsed again in the frontend stage, which raises it as it always did.
            output_format = None
        # What the lowering reads: the layout (format, mode order, extents), whether the
        # storage has an index, the value dtype and the requested format.
        key = (
            None
            if output_format is None
            else (
                "to_dense",
                self.layout,
                self.has_index,
                self.dtype,
                self.device,
                output_format,
                options.reuse_key,
            )
        )

        def build_cin() -> IndexStmt:
            nonlocal output_format
            default_index_vars = [
                IndexVar(name) for name in ["i", "j", "k", "l", "m", "n"]
            ]

            if len(self.shape) > len(default_index_vars):
                index_vars = [IndexVar(f"i{i}") for i in range(len(self.shape))]
            else:
                index_vars = default_index_vars[: len(self.shape)]

            # Permute index_vars by mode_order so ForAll nesting matches
            # the physical level order. Don't pass mode_order to TensorVars
            # because the permuted index_vars already reflect physical order;
            # get_sorted_index_vars() with identity mode_order will then
            # correctly map subscript position k to physical level k.
            if self.storage.index.mode_order:
                index_vars = [index_vars[i] for i in self.storage.index.mode_order]

            if self.has_index:
                B = TensorVar(
                    name="B",
                    fmt=self.format,
                    shape=self.shape,
                    dtype=self.dtype,
                )
            else:
                B = TensorVar(
                    name="B",
                    fmt=TensorFormat(
                        level_formats=[
                            LevelFormat(mode=LevelType.DENSE)
                            for _ in range(len(self.shape))
                        ]
                    ),
                    shape=self.shape,
                    dtype=self.dtype,
                )

            if output_format is None:
                output_format = requested_format()

            A = TensorVar(
                name="A",
                fmt=output_format,
                shape=self.shape,
                dtype=self.dtype,
            )

            access_key = index_vars[0] if len(index_vars) == 1 else tuple(index_vars)
            rhs_access = B[access_key]
            lhs_access = A[access_key]
            cin_stmt: IndexStmt = TensorAssign(lhs_access, rhs_access)
            for index_var in reversed(index_vars):
                cin_stmt = ForAll(index_var, cin_stmt)
            return cin_stmt

        module = _generated_kernel(
            key, options, compilation, build_cin, _compile_filtering_zeros
        )
        # set above or by build_cin
        if output_format is None:
            raise ScorchAssertionError(
                "output_format is not None", code="generated_kernel_format_missing"
            )

        try:
            result_cpp = module.evaluate(
                self.shape,
                self.shape,
                self._native_mode_indices(),
                self.storage.value,
            )
        except RuntimeError as error:
            raise_if_native_coded(error)
            raise

        new_tensor = STensor._from_parts(
            self.name,
            self.shape,
            output_format,
            _finalize_generated_mode_indices(
                output_format, result_cpp.storage.index.mode_indices
            ),
            result_cpp.storage.value,
            mode_order=self.storage.index.mode_order,
        )

        if in_place:
            self._set_state(new_tensor.metadata, new_tensor.storage)
            return self

        return new_tensor

    def _converted_to(
        self,
        target_format: TensorFormat,
        mode_order: Optional[Sequence[int]],
        *,
        keep_zeros: bool,
        in_place: bool = False,
    ) -> STensor:
        """This tensor in ``target_format`` (and ``mode_order``, for an unblocked
        target), by the reference conversion over stored coordinates
        (``blocked.converted_storage``); every conversion that involves a blocked
        format comes here. ``keep_zeros`` keeps explicitly stored zeros as entries.
        The values keep their history (``stensor_grad.converted``)."""

        if _AUTOGRAD_VALUES in self.__dict__:
            return _grad.converted(
                self,
                STensor._converted_to,
                (target_format, mode_order),
                {"keep_zeros": keep_zeros, "in_place": in_place},
            )
        storage = self._storage
        layout = storage.layout
        target = TensorLayout.from_logical_shape(
            layout.logical_shape, target_format, mode_order, layout.index_dtype
        )
        dense = _dense_by_kernel(storage, target)
        arrays: Tuple[Tuple[torch.Tensor, ...], ...]
        if dense is not None:
            # A dense target's levels store no arrays.
            arrays, values = tuple(() for _ in target.format.level_types), dense
        else:
            arrays, values = _blocked.converted_storage(
                layout,
                storage._mode_indices,
                storage._value,
                target,
                keep_zeros=keep_zeros,
            )
        converted = STensor._from_parts(
            self.name,
            target.physical_shape,
            target.format,
            [list(level) for level in arrays],
            values,
            mode_order=target.permutation,
            index_dtype=target.index_dtype,
            adopt=True,  # new arrays, made for this tensor
        )
        if in_place:
            self._set_state(converted.metadata, converted.storage)
            return self
        return converted

    def to_sparse_bsr(
        self, blocksize: Sequence[int], dense_dim: Optional[int] = None
    ) -> STensor:
        """A new tensor in PyTorch's BSR layout with blocks of ``blocksize``.

        As ``torch.Tensor.to_sparse_bsr``: the last ``dense_dim`` dimensions are dense
        and the dimensions before the two sparse ones are batch dimensions. Every block
        that holds a nonzero is stored, zeros included. Unlike PyTorch, a shape that is
        not a multiple of the block size is taken: the last blocks are padded with
        zeros, which are not entries. Out of place, as PyTorch's method is.

        Examples
        --------
        >>> import torch
        >>> import scorch
        >>> a = scorch.from_torch(torch.eye(4))
        >>> print(a.to_sparse_bsr((2, 2)).format)
        (d0, d1) -> (d0 // 2 : d, d1 // 2 : s, d0 % 2 : d, d1 % 2 : d)
        """
        return self._to_torch_block_format(torch.sparse_bsr, blocksize, dense_dim)

    def to_sparse_bsc(
        self, blocksize: Sequence[int], dense_dim: Optional[int] = None
    ) -> STensor:
        """A new tensor in PyTorch's BSC layout with blocks of ``blocksize``: the block
        columns outermost, then the block rows of each, then each block row-major. See
        :meth:`to_sparse_bsr`."""
        return self._to_torch_block_format(torch.sparse_bsc, blocksize, dense_dim)

    def _to_torch_block_format(
        self, layout: torch.layout, blocksize: Sequence[int], dense_dim: Optional[int]
    ) -> STensor:
        dense = 0 if dense_dim is None else int(dense_dim)
        batch = len(self.shape) - 2 - dense
        if dense < 0 or batch < 0:
            raise TensorLayoutError(
                f"a tensor of rank {len(self.shape)} has no two sparse dimensions "
                f"before {dense} dense ones",
                code="block_dimensions_invalid",
            )
        target = _blocked.torch_block_format(
            layout, blocksize, batch_dim=batch, dense_dim=dense
        )
        return self._converted_to(target, None, keep_zeros=False)

    def to_sparse(
        self,
        fmt: Optional[Union[TensorFormat, str, List[str]]] = None,
        *,
        _compile_options: Optional[CompileOptions] = None,
        _compilation_context: Optional[CompilationContext] = None,
        _deferred_options: Optional["_DeferredOptions"] = None,
    ) -> STensor:
        """Convert to a sparse format, in place.

        Drops the zero entries and stores the tensor in the given format. The tensor's
        storage is replaced and the tensor itself is returned; there is no out-of-place
        form. Without ``fmt`` every level becomes compressed.

        Parameters
        ----------
        fmt : TensorFormat, str or list of str, optional
            The target format, for example ``"ds"`` (CSR), ``"ss"`` (DCSR) or ``"oo"``
            (COO). Defaults to compressed at every level.

        Returns
        -------
        STensor
            This tensor, in the new format.

        Notes
        -----
        A rank-1 tensor's single level is built directly with ``torch.nonzero``. For
        rank 2 and higher, most conversions compile a kernel the first time a pair of
        source and target formats is seen, and cache it.

        Examples
        --------
        >>> import torch
        >>> import scorch
        >>> a = scorch.from_torch(torch.tensor([[0., 5.], [0., 0.]]), "A")
        >>> _ = a.to_sparse("ss")     # DCSR; a is converted in place
        >>> print(a.format)
        s,s
        >>> a.values
        tensor([5.])

        See Also
        --------
        to_dense : Convert to a dense format.
        """
        if _AUTOGRAD_VALUES in self.__dict__:
            return _grad.converted(
                self,
                STensor.to_sparse,
                (fmt,),
                {
                    "_compile_options": _compile_options,
                    "_compilation_context": _compilation_context,
                    "_deferred_options": _deferred_options,
                },
            )
        requested_sparse = _blocked_request_of(fmt)
        if self.format.is_blocked or requested_sparse is not None:
            # A blocked source or target: the stored nonzeros, read through the
            # level maps. A blocked target stores every block that holds one.
            if requested_sparse is None:
                requested_sparse = (
                    TensorFormat(["s"] * len(self.shape))
                    if fmt is None
                    else owned_format(parse_format(fmt))
                )
            if LevelType.SINGLETON in requested_sparse.level_types:
                raise TensorStorageError(
                    "to_sparse does not support singleton levels; "
                    "'singleton' requests no supported sparse materialization",
                    code="singleton_level_unsupported",
                )
            return self._converted_to(
                requested_sparse, None, keep_zeros=False, in_place=True
            )
        if len(self.shape) == 1:
            parsed_rank_one_format = None if fmt is None else parse_format(fmt)
            rank_one_format: Optional[TensorFormat]
            rank_one_format = (
                None
                if parsed_rank_one_format is None
                else _owned_sparse_format(parsed_rank_one_format)
            )
            rank_one_options = _call_options(
                _compile_options, _compilation_context, _deferred_options
            )
            if _compilation_context is not None:
                # Checked against the call's options whether or not a kernel runs, as
                # always.  The holder made its snapshot already, being handed a context.
                _compilation_context_at_boundary(
                    _compilation_context, rank_one_options.options()
                )
            if rank_one_format is not None:
                if rank_one_format.get_order() != 1:
                    raise TensorStorageError(
                        f"format rank {rank_one_format.get_order()} does not "
                        "match tensor rank 1",
                        code="format_rank_mismatch",
                    )
                rank_one_kind = rank_one_format.get_level_types()[0]
                if rank_one_kind not in (
                    LevelType.COMPRESSED,
                    LevelType.COORDINATE,
                ):
                    # This branch assembles one supported sparse level; a
                    # dense request is ``to_dense``'s job and SINGLETON is
                    # not executable by the runtime.
                    raise TensorStorageError(
                        "to_sparse builds a compressed or coordinate rank-1 "
                        f"level; {str(rank_one_format)!r} requests no supported "
                        "sparse mode",
                        code="to_sparse_format_not_sparse",
                    )
                output_format = rank_one_format
            else:
                rank_one_kind = LevelType.COMPRESSED
                output_format = TensorFormat(
                    level_formats=[LevelFormat(mode=rank_one_kind)]
                )
            # A sparse receiver must be read as coordinates, not as stored
            # positions: filtering ``self.values`` directly would reinterpret
            # a compressed value array as dense coordinates and silently
            # corrupt the tensor.  Densify out of place under the caller's
            # exact options and context, exactly like the rank>=2 route.
            source_values = (
                self._raw_values
                if self.format.is_dense()
                else self.to_dense(
                    in_place=False,
                    **_nested_conversion_options(
                        rank_one_options, _compilation_context
                    ),
                ).storage.value.reshape(-1)
            )
            # Find indexes of non-zero elements, flatten them
            nonzero_indices = torch.nonzero(source_values).flatten()
            size = len(nonzero_indices)
            # Create a filtered value tensor that only contains non-zero elements
            filtered_values = source_values[nonzero_indices].clone()
            mode_indices = (
                [
                    [
                        torch.tensor(
                            [0, size],
                            dtype=nonzero_indices.dtype,
                            device=nonzero_indices.device,
                        ),
                        nonzero_indices,
                    ]
                ]
                if rank_one_kind is LevelType.COMPRESSED
                else [[nonzero_indices]]
            )
            new_tensor = STensor._from_parts(
                self.name,
                self.shape,
                output_format,
                mode_indices,
                filtered_values,
                mode_order=self.storage.index.mode_order,
            )
            self._set_state(new_tensor.metadata, new_tensor.storage)
        else:
            parsed_requested_format = None if fmt is None else parse_format(fmt)
            requested_format: Optional[TensorFormat]
            requested_format = (
                None
                if parsed_requested_format is None
                else _owned_sparse_format(parsed_requested_format)
            )
            if requested_format is not None:
                if requested_format.get_order() != len(self.shape):
                    raise TensorStorageError(
                        f"format rank {requested_format.get_order()} does not "
                        f"match tensor rank {len(self.shape)}",
                        code="format_rank_mismatch",
                    )
                requested_level_types = tuple(requested_format.get_level_types())
                if any(
                    level_type is LevelType.COORDINATE
                    for level_type in requested_level_types
                ) and any(
                    level_type is not LevelType.COORDINATE
                    for level_type in requested_level_types
                ):
                    raise TensorStorageError(
                        "to_sparse does not support mixed coordinate hierarchies",
                        code="unsupported_mixed_coordinate_hierarchy",
                    )
                if any(
                    level_type is LevelType.SINGLETON
                    for level_type in requested_level_types
                ):
                    # ``validate_runtime_contract`` already declares singleton
                    # levels unrunnable, and the rank-1 arm rejects them before
                    # touching the receiver.  Without this the rank>=2 arm runs
                    # the whole JIT pipeline and leaks a bare ``ValueError``
                    # out of code generation, so an invalid requested format
                    # was not being rejected atomically after all.
                    raise TensorStorageError(
                        "to_sparse does not support singleton levels; "
                        "'singleton' requests no supported sparse materialization",
                        code="singleton_level_unsupported",
                    )
            options = _call_options(
                _compile_options, _compilation_context, _deferred_options
            )
            if (
                requested_format is not None
                and _is_directly_materialized_format(requested_format)
                and requested_format.get_order() == len(self.shape)
            ):
                compile_options = options.options()
                return self._to_sparse_materialized_blocks(
                    requested_format,
                    compile_options=compile_options,
                    compilation_context=_compilation_context_at_boundary(
                        _compilation_context, compile_options
                    ),
                )
            compilation = _call_compilation(options, _compilation_context)

            if fmt is None:
                # TODO: infer output format from input format
                # For now, make every level COMPRESSED
                output_format = TensorFormat(
                    level_formats=[
                        LevelFormat(mode=LevelType.COMPRESSED)
                        for _ in range(len(self.shape))
                    ]
                )
            else:
                if requested_format is None:
                    raise ScorchAssertionError(
                        "requested_format is not None", code="to_sparse_format_missing"
                    )
                output_format = requested_format
            # What the lowering reads: the layout (format, mode order, extents), whether
            # the storage has an index, the value dtype and the result format.
            # The layout is read once: the result bound below reads its extents too.
            layout = self.layout
            key = (
                "to_sparse",
                layout,
                self.has_index,
                self.dtype,
                self.device,
                output_format,
                options.reuse_key,
            )

            def build_cin() -> IndexStmt:
                default_index_vars = [
                    IndexVar(name) for name in ["i", "j", "k", "l", "m", "n"]
                ]
                if len(self.shape) > len(default_index_vars):
                    index_vars = [IndexVar(f"i{i}") for i in range(len(self.shape))]
                else:
                    index_vars = default_index_vars[: len(self.shape)]

                # Permute index_vars by mode_order for ForAll construction
                ordered_index_vars = [
                    index_vars[i] for i in self.storage.index.mode_order
                ]

                if self.has_index:
                    B = TensorVar(
                        name="B",
                        fmt=self.format,
                        shape=self.shape,
                        dtype=self.dtype,
                        mode_order=self.storage.index.mode_order,
                    )
                else:
                    B = TensorVar(
                        name="B",
                        fmt=TensorFormat(
                            level_formats=[
                                LevelFormat(mode=LevelType.DENSE)
                                for _ in range(len(self.shape))
                            ]
                        ),
                        shape=self.shape,
                        dtype=self.dtype,
                        mode_order=self.storage.index.mode_order,
                    )

                A = TensorVar(
                    name="A",
                    fmt=output_format,
                    shape=self.shape,
                    dtype=self.dtype,
                    mode_order=self.storage.index.mode_order,
                )

                access_key = (
                    index_vars[0] if len(index_vars) == 1 else tuple(index_vars)
                )
                rhs_access = B[access_key]
                lhs_access = A[access_key]
                cin_stmt: IndexStmt = TensorAssign(lhs_access, rhs_access)
                for index_var in reversed(ordered_index_vars):
                    cin_stmt = ForAll(index_var, cin_stmt)
                return cin_stmt

            # Refused before the kernel is built or run when a level may pass the
            # position bound.  The kernel stores only the source's nonzero entries, so a
            # shape that can pass reads their exact count (one read of values the
            # conversion reads anyway).
            if math.prod(layout.physical_shape) >= result_bound.MAX_INDEX_POSITION:
                bound = _bound_of_result(
                    key, "to_sparse", layout.physical_shape, output_format, 1
                )
                if bound is not None:
                    bound.refuse_past_limit(
                        [int(torch.count_nonzero(self.storage.value))]
                    )
            module = _generated_kernel(
                key, options, compilation, build_cin, _compile_filtering_zeros
            )

            try:
                result_cpp = module.evaluate(
                    self.shape,
                    self.shape,
                    self._native_mode_indices(),
                    self.storage.value,
                )
            except RuntimeError as error:
                raise_if_native_coded(error)
                raise

            # A generated result like any other: `module.evaluate` above just ran a
            # kernel whose output levels codegen allocated with `torch::empty`. It went
            # through the same four steps written out by hand until now, which also meant
            # it was the one such result still copying its index arrays and still being
            # walked in release.
            new_tensor = _wrap_generated_result(
                shape=self.shape,
                tensor_format=output_format,
                result_cpp=result_cpp,
                mode_order=self.storage.index.mode_order,
                name=self.name,
            )
            self._set_state(new_tensor.metadata, new_tensor.storage)

        return self

    def _to_sparse_materialized_blocks(
        self,
        output_format: TensorFormat,
        *,
        compile_options: CompileOptions,
        compilation_context: CompilationContext,
    ) -> STensor:
        """Materialize a ``d``/``s`` block layout directly, in place.

        A ``d``/``s`` prefix over zero-or-more trailing DENSE levels stores
        one complete dense value block per stored prefix path: a prefix
        path is stored exactly when its block contains any nonzero, and a
        stored block keeps its interior zeros.  With no trailing DENSE level
        the block is one scalar and the rule degenerates to ordinary sparse
        storage, so the same walk serves both directly materialized families
        (see :func:`_is_directly_materialized_format`).  This is the same
        conditional-parent discipline the compiled assembly families use.
        The defective filter kernel is never used: an already-dense source is
        copied directly, while a sparse source obtains its snapshot through
        ordinary non-mutating densification under the caller's exact compiler
        options and timing context.
        """

        kinds = output_format.get_level_types()
        rank = len(kinds)
        shape = tuple(self.shape)
        if rank != len(shape):
            raise TensorStorageError(
                f"format rank {rank} does not match tensor rank {len(shape)}",
                code="format_rank_mismatch",
            )
        suffix = 0
        while suffix < rank and kinds[rank - 1 - suffix] is LevelType.DENSE:
            suffix += 1
        split = rank - suffix
        dense_tensor = self.to_dense(
            in_place=False,
            _compile_options=compile_options,
            _compilation_context=compilation_context,
        )
        dense = dense_tensor.storage.value.reshape(shape)
        block_numel = 1
        for extent in shape[split:]:
            block_numel *= extent
        collapsed = dense.reshape(*shape[:split], block_numel)
        mask = (collapsed != 0).any(dim=-1)
        stored = torch.nonzero(mask)  # lexicographic prefix coordinates
        paths = [tuple(int(x) for x in row) for row in stored]

        mode_indices: List[List[torch.Tensor]] = []
        # ``paths`` is lexicographically sorted (``torch.nonzero`` is
        # row-major), so every prefix's stored children are contiguous and
        # non-decreasing.  Each level therefore groups its children in one
        # pass and carries the enumerated parent prefixes forward, instead of
        # rescanning the whole path list once per parent at every level.
        parents: List[Tuple[int, ...]] = [()]
        for level in range(split):
            if kinds[level] is LevelType.DENSE:
                mode_indices.append([])
                parents = [
                    parent + (coordinate,)
                    for parent in parents
                    for coordinate in range(shape[level])
                ]
                continue

            grouped: Dict[Tuple[int, ...], List[int]] = {}
            for path in paths:
                children = grouped.get(path[:level])
                if children is None:
                    children = []
                    grouped[path[:level]] = children
                if not children or children[-1] != path[level]:
                    children.append(path[level])

            pos = [0]
            crd: List[int] = []
            next_parents: List[Tuple[int, ...]] = []
            for parent in parents:
                for coordinate in grouped.get(parent, ()):
                    crd.append(coordinate)
                    next_parents.append(parent + (coordinate,))
                pos.append(len(crd))
            parents = next_parents
            mode_indices.append(
                [
                    torch.tensor(pos, dtype=torch.int32),
                    torch.tensor(crd, dtype=torch.int32),
                ]
            )
        for _ in range(suffix):
            mode_indices.append([])
        if paths:
            values = collapsed[mask].reshape(-1).clone()
        else:
            values = dense.reshape(-1)[:0].clone()
        new_tensor = STensor._from_parts(
            self.name,
            shape,
            output_format,
            mode_indices,
            values,
            mode_order=self.storage.index.mode_order,
        )
        self._set_state(new_tensor.metadata, new_tensor.storage)
        return self

    def change_mode_order(
        self,
        mode_order: List[int],
        *,
        _compile_options: Optional[CompileOptions] = None,
        _compilation_context: Optional[CompilationContext] = None,
        _target_format: Optional[TensorFormat] = None,
        _keep_every_stored_entry: bool = False,
        _deferred_options: Optional["_DeferredOptions"] = None,
    ) -> STensor:
        """Store the tensor's modes in another order, in place.

        Rewrites the storage so that the stored modes follow ``mode_order``, and updates
        :attr:`shape`. For a 2-D tensor, ``change_mode_order([1, 0])`` stores a CSR
        matrix by columns, which is CSC. Dense, CSR and COO matrices take a path that
        compiles nothing; other formats run a kernel, compiled on the first call and
        cached, that reads the tensor in the old order and writes it in the new order
        through a workspace.

        Parameters
        ----------
        mode_order : list of int
            The new order: element ``p`` is the logical mode stored at position ``p``.
            Must be a permutation of ``range(self.dim())``.

        Returns
        -------
        STensor
            This tensor. When ``mode_order`` is already the tensor's order, nothing
            changes.

        Raises
        ------
        TensorTypeError
            If ``mode_order`` is not a list or tuple of integers.
        TensorLayoutError
            If ``mode_order`` is not a permutation of ``range(self.dim())``.

        Notes
        -----
        The format's level types stay at their storage positions. The path that
        compiles a kernel keeps only entries with nonzero values. :meth:`to_torch` still
        returns the tensor in its logical order.

        Examples
        --------
        >>> import torch
        >>> import scorch
        >>> t = torch.tensor([[1., 0., 2.], [0., 3., 0.]])
        >>> a = scorch.from_torch(t, "A").to_sparse("ds")
        >>> _ = a.change_mode_order([1, 0])      # CSC
        >>> a.shape                              # stored shape
        (3, 2)
        >>> a.to_torch().layout
        torch.sparse_csc
        >>> torch.equal(a.to_torch().to_dense(), t)
        True
        """
        if _AUTOGRAD_VALUES in self.__dict__:
            return _grad.converted(
                self,
                STensor.change_mode_order,
                (mode_order,),
                {
                    "_compile_options": _compile_options,
                    "_compilation_context": _compilation_context,
                    "_target_format": _target_format,
                    "_keep_every_stored_entry": _keep_every_stored_entry,
                    "_deferred_options": _deferred_options,
                },
            )
        dim = len(self.shape)
        if not isinstance(mode_order, (list, tuple)):
            raise TensorTypeError(
                "mode_order must be a sequence of integers",
                code="mode_order_type_invalid",
            )
        if any(
            isinstance(mode, bool) or not isinstance(mode, int) for mode in mode_order
        ):
            raise TensorTypeError(
                "mode_order entries must be integers", code="mode_order_type_invalid"
            )
        if len(mode_order) != dim or sorted(mode_order) != list(range(dim)):
            raise TensorLayoutError(
                f"mode_order must be a permutation of range({dim})",
                code="mode_order_not_permutation",
            )
        if self.format.is_blocked:
            # The order of the blocks: the outermost digit of each dimension, at the
            # levels that hold them, follows ``mode_order``; the levels inside a block
            # and every level type stay where they are. BSR becomes BSC.
            reordered = _blocked.with_block_order(self.format, mode_order)
            if reordered == self.format:
                return self
            return self._converted_to(reordered, None, keep_zeros=True, in_place=True)

        old_mode_order = (
            self.storage.index.mode_order[:]
            if self.storage.index.mode_order is not None
            else [i for i in range(dim)]
        )

        target_format = self.format
        same_format = True
        if _target_format is not None:
            if _target_format.get_order() != dim:
                raise TensorLayoutError(
                    f"_target_format must have {dim} levels, got {_target_format}",
                    code="format_rank_mismatch",
                )
            target_format = _target_format
            same_format = _target_format == self.format
        if old_mode_order == mode_order and same_format:
            return self

        # old_mode_order maps physical_axis -> logical_axis.
        # Compute inverse: logical_axis -> physical_axis.
        inv_old_mode_order = [0] * dim
        for physical_axis, logical_axis in enumerate(old_mode_order):
            inv_old_mode_order[logical_axis] = physical_axis

        # Convert shape from current physical layout to logical layout, then
        # remap to the target physical layout described by mode_order.
        logical_shape = tuple(self.shape[inv_old_mode_order[i]] for i in range(dim))
        result_shape = tuple(logical_shape[i] for i in mode_order)
        perm_old_to_new = [inv_old_mode_order[i] for i in mode_order]

        # No kernel reads a layout whose leading dense levels hold more positions than a
        # 32-bit position addresses, and building one allocates a position entry for
        # each of them first: refused before anything is allocated.
        level_letter = {LevelType.DENSE: "d", LevelType.COMPRESSED: "s"}
        target_letters = "".join(
            level_letter.get(level, "o") for level in target_format.level_types
        )
        if dense_prefix_unaddressable(target_letters, result_shape):
            raise IndexCapacityError(
                f"change_mode_order: format {target_format} on shape "
                f"{list(result_shape)} would start with dense levels that hold more "
                f"positions than the {MAX_INDEX_POSITION} a 32-bit position "
                "addresses; convert the tensor to a format whose first level is "
                "compressed before changing its mode order"
            )

        # Fast path for 2D tensors in core formats. This avoids lowering/compiling
        # a transpose kernel for the common matmul operands.
        fmt_str = str(self.format)
        # These three keep every stored entry already.
        if dim == 2 and fmt_str in {"d,d", "d,s", "o,o"} and same_format:

            def _coalesce_2d_coo(
                row: torch.Tensor, col: torch.Tensor, vals: torch.Tensor, num_cols: int
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                if row.numel() == 0:
                    return (
                        row.to(self.index_dtype),
                        col.to(self.index_dtype),
                        vals,
                    )

                row64 = row.to(torch.int64)
                col64 = col.to(torch.int64)
                key = row64 * int(num_cols) + col64
                perm = torch.argsort(key)
                row_sorted = row64[perm]
                col_sorted = col64[perm]
                vals_sorted = vals[perm]
                key_sorted = key[perm]

                unique_mask = torch.ones_like(key_sorted, dtype=torch.bool)
                if key_sorted.numel() > 1:
                    unique_mask[1:] = key_sorted[1:] != key_sorted[:-1]

                if torch.all(unique_mask).item():
                    return (
                        row_sorted.to(self.index_dtype),
                        col_sorted.to(self.index_dtype),
                        vals_sorted,
                    )

                segment_ids = torch.cumsum(unique_mask.to(torch.int64), dim=0) - 1
                unique_count = int(segment_ids[-1].item() + 1)
                reduced_vals = torch.zeros(
                    unique_count, dtype=vals_sorted.dtype, device=vals_sorted.device
                )
                reduced_vals.scatter_add_(0, segment_ids, vals_sorted)
                unique_positions = torch.nonzero(unique_mask, as_tuple=False).flatten()
                return (
                    row_sorted[unique_positions].to(self.index_dtype),
                    col_sorted[unique_positions].to(self.index_dtype),
                    reduced_vals,
                )

            mode_indices: Optional[List[List[torch.Tensor]]] = None
            values: Optional[torch.Tensor] = None

            if fmt_str == "d,d":
                dense = self._raw_values.reshape(self.shape).permute(*perm_old_to_new)
                values = dense.contiguous().reshape(-1)
                mode_indices = [[], []]
            elif fmt_str == "o,o":
                old_coords = [
                    self.storage._mode_indices[0][0].to(torch.int64),
                    self.storage._mode_indices[1][0].to(torch.int64),
                ]
                new_row = old_coords[perm_old_to_new[0]]
                new_col = old_coords[perm_old_to_new[1]]
                coalesced_row, coalesced_col, coalesced_values = _coalesce_2d_coo(
                    new_row,
                    new_col,
                    self._raw_values,
                    result_shape[1],
                )
                if coalesced_values.numel() != self._raw_values.numel():
                    # Transposing distinct coordinates keeps them distinct, so only an
                    # in-place write to the index arrays after construction gets here.
                    # Refused, as the kernels' index check refuses it, not summed.
                    raise repeated_coordinate_in(
                        torch.stack(old_coords),
                        "this COO tensor's index arrays",
                        "STensor.coalesce() sums them",
                    )
                mode_indices = [
                    [coalesced_row],
                    [coalesced_col],
                ]
                values = coalesced_values
            else:
                crow_indices, col_indices = self.storage._mode_indices[1]
                row_counts = (crow_indices[1:] - crow_indices[:-1]).to(torch.int64)
                old_row = torch.repeat_interleave(
                    torch.arange(
                        self.shape[0], dtype=torch.int64, device=col_indices.device
                    ),
                    row_counts,
                )
                old_col = col_indices.to(torch.int64)
                old_coords = [old_row, old_col]
                new_row = old_coords[perm_old_to_new[0]]
                new_col = old_coords[perm_old_to_new[1]]
                coalesced_row, coalesced_col, coalesced_values = _coalesce_2d_coo(
                    new_row,
                    new_col,
                    self._raw_values,
                    result_shape[1],
                )
                transposed_crow = torch.zeros(
                    result_shape[0] + 1,
                    dtype=self.index_dtype,
                    device=coalesced_row.device,
                )
                if coalesced_row.numel() > 0:
                    row_nnz = torch.bincount(
                        coalesced_row.to(torch.int64), minlength=result_shape[0]
                    )
                    transposed_crow[1:] = torch.cumsum(row_nnz, dim=0)
                mode_indices = [
                    [],
                    [
                        transposed_crow,
                        coalesced_col.to(self.index_dtype),
                    ],
                ]
                values = coalesced_values

            if mode_indices is None or values is None:
                raise TensorStorageError(
                    "mode-order conversion did not produce storage",
                    code="conversion_produced_no_storage",
                )
            new_tensor = STensor._from_parts(
                self.name,
                result_shape,
                self.format,
                mode_indices,
                values,
                mode_order=mode_order[:],
                index_dtype=self.index_dtype,
            )
            self._set_state(new_tensor.metadata, new_tensor.storage)
            return self

        options = _call_options(
            _compile_options, _compilation_context, _deferred_options
        )
        compilation = _call_compilation(options, _compilation_context)
        # What the lowering reads: the layout (format, old mode order, extents), the
        # value dtype, the new mode order, the result format and whether every stored
        # entry is copied.
        key = (
            "change_mode_order",
            self.layout,
            self.dtype,
            self.device,
            tuple(mode_order),
            target_format,
            _keep_every_stored_entry,
            options.reuse_key,
        )

        def build_cin() -> IndexStmt:
            default_index_vars = [
                IndexVar(name) for name in ["i", "j", "k", "l", "m", "n"]
            ]
            if dim > len(default_index_vars):
                index_vars = [IndexVar(f"i{i}") for i in range(dim)]
            else:
                index_vars = default_index_vars[:dim]

            b_index_vars = [index_vars[i] for i in old_mode_order]
            a_index_vars = [index_vars[i] for i in mode_order]

            B = TensorVar(
                name="B",
                fmt=self.format,
                shape=self.shape,
                dtype=self.dtype,
                mode_order=old_mode_order[:],
            )

            A = TensorVar(
                name="A",
                fmt=target_format,
                shape=result_shape,
                dtype=self.dtype,
                mode_order=mode_order[:],
            )

            workspace = Workspace(
                name="wksp",
                dim=len(self.shape),
                dtype=self.dtype,
                mode_order=mode_order[:],
            )

            producer_stmt = TensorAssign(
                workspace[tuple(index_vars)],
                B[tuple(index_vars)],
            )

            for index_var in b_index_vars[::-1]:
                producer_stmt = ForAll(index_var, producer_stmt)

            consumer_stmt = TensorAssign(
                A[tuple(index_vars)],
                workspace[tuple(index_vars)],
            )

            for index_var in a_index_vars[::-1]:
                consumer_stmt = ForAll(index_var, consumer_stmt)

            cin_stmt: IndexStmt = Where(
                producer=producer_stmt,
                consumer=consumer_stmt,
            )
            return cin_stmt

        # The moved tensor stores at most the source's entries, which its own checks
        # hold to the bound; a compressed level the move puts below a level of exactly
        # 2**31 - 1 entries needs one position more, and is refused here.
        if math.prod(result_shape) >= result_bound.MAX_INDEX_POSITION:
            bound = _bound_of_result(
                key, "change_mode_order", result_shape, target_format, 1
            )
            if bound is not None:
                bound.refuse_past_limit([self.storage.value.numel()])
        module = _generated_kernel(
            key,
            options,
            compilation,
            build_cin,
            (
                _compile_keeping_zeros
                if _keep_every_stored_entry
                else _compile_filtering_zeros
            ),
        )

        try:
            result_cpp = module.evaluate(
                result_shape,
                self.shape,
                self._native_mode_indices(),
                self.storage.value,
            )
        except RuntimeError as error:
            raise_if_native_coded(error)
            raise

        new_tensor = STensor._from_parts(
            self.name,
            result_shape,
            target_format,
            _finalize_generated_mode_indices(
                target_format, result_cpp.storage.index.mode_indices
            ),
            result_cpp.storage.value,
            mode_order=mode_order[:],
        )
        self._set_state(new_tensor.metadata, new_tensor.storage)

        return self
