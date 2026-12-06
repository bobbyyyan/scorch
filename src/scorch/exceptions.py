"""Domain exceptions raised at Scorch's public tensor boundaries."""

import re
from dataclasses import FrozenInstanceError
from typing import Dict, Optional, Sequence, Tuple, Type, TypeVar, cast


def _rebuild_error(
    error_type: Type[BaseException],
    args: Tuple[object, ...],
    state: Dict[str, object],
    init_args: Optional[Tuple[object, ...]] = None,
) -> BaseException:
    """An error of ``error_type`` with ``args`` and the attributes ``state``, made
    without calling its ``__init__``: how pickle and ``copy`` rebuild a ``ScorchError``
    or a compiler error (``diagnostics.CompilerError``).

    Python rebuilds an exception by calling its class with its ``args``. A class whose
    constructor takes other values than the message it passes on (keyword-only fields,
    operand ranks, diagnostic objects) is not rebuilt by that call: the call raises, or
    formats a new message from the characters of the old one. The object is made and
    its arguments and attributes are restored instead. The built-in base's own
    ``__init__`` runs with ``init_args``, the arguments that base's own reduction
    gives (``_error_reduction``): an ``OSError`` sets its ``errno``, ``strerror``,
    ``filename`` and ``filename2`` there, from more arguments than it keeps in
    ``args``. Each attribute of ``state`` is set through the type, so one the built-in
    base stores itself (``ImportError.name``) is set where the base reads it.
    """

    initial = args if init_args is None else init_args
    error = error_type.__new__(error_type, *initial)
    _builtin_base(error_type).__init__(error, *initial)  # type: ignore[misc]
    error.args = args
    for name, value in state.items():
        object.__setattr__(error, name, value)
    return error


def _builtin_base(error_type: Type[BaseException]) -> Type[BaseException]:
    return next(c for c in error_type.__mro__ if c.__module__ == "builtins")


# Whether this Python's ``AttributeError`` stores the name of the missing attribute in a
# field of its own (``name``, added in Python 3.10), outside the instance dictionary.
# Before 3.10 an ``AttributeError`` has no ``name`` unless one is assigned, and an
# assigned one is an ordinary attribute, kept with the instance dictionary.
_ATTRIBUTE_ERROR_HAS_NAME_FIELD = "name" in vars(AttributeError)


def _error_reduction(error: BaseException) -> Tuple[object, ...]:
    """How pickle and ``copy`` take ``error`` apart (``__reduce__``), for
    ``_rebuild_error``: its ``args``, its attributes, and the state its built-in base
    keeps outside ``args`` and ``__dict__``, as that base's own reduction reports it
    (an ``OSError``'s file names, as constructor arguments; an ``ImportError``'s
    ``name`` and ``path``). An ``AttributeError``'s ``name`` field, on a Python that
    has one, is kept as well; the object it names (``obj``) is not, as Python's own
    reduction keeps neither. Notes added with ``add_note`` (Python 3.11 and later) are
    in the instance dictionary, and are kept with it.
    """

    builtin = _builtin_base(type(error))
    reduced = builtin.__reduce__(error)
    init_args = cast(Tuple[object, ...], reduced[1])
    state: Dict[str, object] = {}
    if (
        _ATTRIBUTE_ERROR_HAS_NAME_FIELD
        and isinstance(error, AttributeError)
        and error.name is not None
    ):
        state["name"] = error.name
    if len(reduced) > 2 and reduced[2]:
        state.update(cast(Dict[str, object], reduced[2]))
    state.update(error.__dict__)
    return _rebuild_error, (
        type(error),
        error.args,
        state,
        None if init_args == error.args else init_args,
    )


class _PicklableError(Exception):
    """Base class of Scorch's errors that pickle, ``copy`` and ``deepcopy`` rebuild
    without calling their constructor: ``ScorchError``, the compiler's errors and the
    new compiler's errors.

    Python rebuilds an exception by calling its class with its ``args``. An error whose
    constructor takes other values than the message it passes on (a defect record,
    keyword-only fields, operand ranks) is not rebuilt by that call: the call raises,
    or formats a new message from the old one. An error of this class is rebuilt from
    its ``args`` and attributes (``_rebuild_error``), and keeps its message, its fields
    and the notes added to it (``add_note``). A subclass keeps this reduction: one that
    calls the constructor again restores only what the constructor sets, and drops the
    notes.
    """

    def __reduce__(self) -> Tuple[object, ...]:
        return _error_reduction(self)


class ScorchError(_PicklableError):
    """Base class for errors reported by Scorch.

    ``code`` names the defect.  A class with one cause sets it on the class.  A raise
    of a class that covers several causes passes it, ``code="..."``, and that
    instance's code is then the one passed; with none passed it stays ``None``, so a
    raise names its own cause.  Read a code with :func:`defect_code`, which also reads
    a compiler error's diagnostics and the exception an error was raised from.

    Every subclass survives pickle, ``copy`` and ``deepcopy`` with its message, code
    and fields, whatever its constructor takes, and with the notes added to it
    (``add_note``): see ``_PicklableError``.
    """

    code: Optional[str] = None

    def __init__(self, *args: object, code: Optional[str] = None) -> None:
        super().__init__(*args)
        if code is not None:
            self.code = code


# The built-in exception types Scorch raises, each with a Scorch variant that is still
# that type, so an ``except`` clause written for the built-in catches it, and that
# carries the raise's ``code``.
class ScorchTypeError(ScorchError, TypeError):
    """A ``TypeError`` raised by Scorch, with a ``code``."""


class ScorchValueError(ScorchError, ValueError):
    """A ``ValueError`` raised by Scorch, with a ``code``."""


class ScorchAssertionError(ScorchError, AssertionError):
    """A failed internal check, an ``AssertionError``, with a ``code``.

    Raised where an ``assert`` statement stood, so the check also runs under
    ``python -O`` and the failure names the check that failed.
    """


class ScorchNotImplementedError(ScorchError, NotImplementedError):
    """A ``NotImplementedError`` raised by Scorch, with a ``code``."""


class ScorchRuntimeError(ScorchError, RuntimeError):
    """A ``RuntimeError`` raised by Scorch, with a ``code``."""


class KernelBuildError(ScorchRuntimeError):
    """A generated kernel's library failed to build (``jit_build_failed``).

    The message is the failed step's command and output, as before this class existed.
    The fields say which step failed and how, so a caller can tell a compiler that
    refused the kernel's C++ from a build that could not run:

    ``step``
        ``"write"`` (writing the build's files), ``"compile"`` (the compiler, on
        ``main.cpp``) or ``"link"`` (the linker driver).
    ``exit_status``
        The step's program's exit status as ``subprocess`` reports it (negative: the
        signal that ended it), or ``None`` when no program ran to an exit: a file
        could not be written, or the program could not be started.
    ``output``
        The program's output, or the ``OSError``'s message when there was none.
    ``source_lines``
        The first and last line of each of the kernel's sources in ``main.cpp``, in
        order (the preamble, then the generated code), so a compiler message's line
        names the source it is in.
    ``source_parts``
        Each run of lines of ``main.cpp`` with one origin, in order, as ``(origin,
        first line, last line)``: ``"preamble"``, ``"packaged header <file>"`` for a
        header code generation places ahead of a function, or ``"generated code"``.
        A compiler message's line then names the text it is in, so an error in a
        header that several kernels share is not taken for one kernel's own code.
    """

    code = "jit_build_failed"

    def __init__(
        self,
        message: str,
        *,
        step: str,
        exit_status: Optional[int],
        output: str,
        source_lines: Tuple[Tuple[int, int], ...],
        source_parts: Tuple[Tuple[str, int, int], ...],
    ) -> None:
        super().__init__(message)
        self.step = step
        self.exit_status = exit_status
        self.output = output
        self.source_lines = source_lines
        self.source_parts = source_parts


class ScorchLookupError(ScorchError, LookupError):
    """A ``LookupError`` raised by Scorch, with a ``code``."""


class ScorchKeyError(ScorchError, KeyError):
    """A ``KeyError`` raised by Scorch, with a ``code``.

    A mapping's ``__getitem__`` raises it for a missing key: ``Mapping.get`` and ``in``
    catch ``KeyError``, so a narrower ``LookupError`` would break them.
    """


class ScorchImportError(ScorchError, ImportError):
    """An ``ImportError`` raised by Scorch, with a ``code``."""


class ScorchOSError(ScorchError, OSError):
    """An ``OSError`` raised by Scorch, with a ``code``."""


class ScorchFrozenInstanceError(ScorchError, FrozenInstanceError):
    """A write to a sealed value object, a ``FrozenInstanceError``, with a ``code``."""


class TensorValidationError(ScorchError, ValueError):
    """A tensor or one of its value objects is internally inconsistent."""


class TensorFormatError(TensorValidationError):
    """A tensor format cannot be parsed or is structurally invalid."""


class TensorLayoutError(TensorValidationError):
    """Logical and physical layout metadata is inconsistent."""


class TensorIndexError(TensorValidationError):
    """Sparse index arrays violate their declared layout."""


class TensorStorageError(TensorValidationError):
    """Tensor values and sparse index storage are incompatible."""


class TensorDeviceError(TensorValidationError):
    """A tensor uses a device unsupported by Scorch."""


class TensorTypeError(ScorchError, TypeError):
    """A public tensor API received an object of the wrong type."""


class KeywordArgumentError(ScorchTypeError):
    """A product entry (``matmul``, ``einsum``, ``ops.spmv``) was given a keyword argument
    it does not take, or two spellings of one argument that disagree.

    A ``TypeError``, because Python and torch raise one for the same mistakes.  Each raise
    passes its code:

    * ``unknown_keyword_argument``: a name the entry does not take, with Python's own
      message for it;
    * ``format_keywords_conflict``: ``format=`` and its alias ``output_format=`` naming
      different formats.
    """


class CompileSpecError(TensorValidationError):
    """A compile-only tensor specification is invalid."""


class UnsupportedDtypePromotionError(TensorValidationError):
    """Operands' value dtypes promote to a dtype Scorch does not store.

    int8 with uint8 promotes to int16 by PyTorch's rule; Scorch stores neither
    int16 nor a narrower type that holds both, so the operation is refused.
    ``code`` names the defect.
    """

    code = "unsupported_dtype_promotion"


class OperandDtypeMismatchError(TensorValidationError, RuntimeError):
    """A product's operands hold values of different dtypes.

    PyTorch raises ``RuntimeError`` for a mixed-dtype ``matmul``, ``mv``, ``mm``, ``@``
    and ``einsum`` and does not promote, so Scorch raises this, a ``RuntimeError`` as
    well, before it looks up or builds any kernel.  ``code`` names the defect.
    """

    code = "operand_dtype_mismatch"


class EinsumRepeatedIndexError(CompileSpecError):
    """One term of an einsum expression names an index twice (``"ii->i"``, ``"i->ii"``).

    An operand term that repeats a letter asks for the operand's diagonal, which no
    kernel computes yet, and a result term that repeats one has no meaning (PyTorch
    rejects it too).  ``scorch.einsum`` refuses both when it checks the expression's
    labels, before it selects a loop order or looks up a kernel.  ``operand`` is the
    position of the operand whose term repeats the letter, or ``None`` for the result
    term; ``index`` is the letter; ``code`` names the defect.
    """

    code = "einsum_repeated_index"

    def __init__(self, message: str, operand: Optional[int], index: str) -> None:
        super().__init__(message)
        self.operand = operand
        self.index = index


class EinsumScalarResultError(CompileSpecError):
    """An einsum expression with no index letter in any term (``"->"``, ``",->"``).

    Its result is a scalar, the product of rank-0 operands, which PyTorch computes.  A
    scalar result over at least one index (``"ij->"``, ``"i,i->"``) is computed: it is
    the sum over every index, a loop nest around one value.  With no index there is no
    loop, and neither compiler lowers a program that is not a loop nest.
    ``scorch.einsum`` refuses the expression when it checks the labels, before it selects
    a loop order or looks up a kernel.  ``code`` names the defect.
    """

    code = "einsum_scalar_result_unsupported"


class MatmulOperandRankError(CompileSpecError):
    """A ``matmul`` whose operand ranks its generated path does not compute.

    The generated path follows ``torch.matmul``'s rank rules for operands of rank one
    or more (``matmul_rules.matmul_expression``), batched products included.  It refuses
    a rank-0 operand, which ``torch.matmul`` refuses too, and a product with more batch
    modes than einsum has labels for.  Vector x vector, whose result is a scalar, is
    refused by ``einsum`` by code until a scalar result is computed.  Before the refusal
    had a code, ``matmul`` sent every such pair to ``einsum("ij,jk->ik")``, which raised a
    plain ``CompileSpecError`` on the rank; this is a ``CompileSpecError`` too.  ``code``
    names the defect.
    """

    code = "matmul_operand_rank_unsupported"

    def __init__(self, ranks: Tuple[int, int]) -> None:
        self.ranks = ranks
        super().__init__(
            f"matmul of operands of ranks {self.ranks[0]} and {self.ranks[1]}: the "
            "generated path computes operands of rank one or more, with at most as many "
            "batch modes as einsum has labels for"
        )


class EinsumLoopOrderError(CompileSpecError):
    """The loop-order sort left some of an einsum expression's indices unplaced.

    ``utils.topo_sort_characters`` orders the index letters so that each operand is read
    in its storage order where the operands allow it, and gives up some of those orders
    where they contradict one another.  That resolution ends on every graph, so this is
    raised only if it ends with a cycle still in place, which would be a defect in it;
    the expression is refused rather than lowered with a partial order.  ``code`` names
    the defect.
    """

    code = "einsum_loop_order_unresolved"


class UnsupportedScheduleError(ScorchError, NotImplementedError):
    """An explicit schedule was given for a product that no compiler path can schedule.

    A schedule reaches a product three ways: the ``schedule=`` keyword, a
    ``schedule_force`` context, or ``_compile_options`` whose ``requested_schedule`` is
    set.  Each spelling is refused the same way, before any kernel is looked up or
    built, rather than ignored.  Never raised itself: each refusal raises a subclass
    whose ``code`` names the defect, one class and one code per cause, whichever
    spelling and entry point the schedule came through:

    - :class:`ScheduleWithoutSparseOperandError`, below;
    - ``scorch._core.compiler.diagnostics.ScheduleNotThreadedThroughSpMVError``, kept there
      because it is a ``CompileOptionsError`` as well, which this module cannot import
      (``scorch._core.compiler.diagnostics`` imports this one).

    A ``NotImplementedError`` as well, which is what ``matmul``'s refusals raised before
    they had a code, so an ``except NotImplementedError`` clause still catches them.
    """

    code: str = ""


class ScheduleWithoutSparseOperandError(UnsupportedScheduleError):
    """An explicit schedule for a product of two dense operands.

    Two dense torch tensors, or two dense ``STensor`` operands, are multiplied by
    ``torch.matmul``; no Scorch compiler takes the product, so there is nothing a
    schedule could apply to.  The message is the text ``matmul`` raised before the
    refusal had a code.
    """

    code = "schedule_without_sparse_operand"

    def __init__(
        self,
        message: str = "Explicit compiler schedules currently require a sparse operand",
    ) -> None:
        super().__init__(message)


class SparseSolveUnsupportedError(ScorchNotImplementedError):
    """``scorch.sparse.spsolve`` was called where no kernel solves the system.

    Scorch has no sparse solver.  The call is torch's own ``torch.sparse.spsolve`` when
    torch's dispatcher holds a kernel for the backend the operands dispatch to (a CSR
    matrix on a CUDA build with cuDSS), and is refused with this error otherwise: an
    ``STensor`` operand always, and torch tensors whose backend has no kernel, which on
    CPU is every layout (torch raised its uncoded "Could not run 'aten::_spsolve'"
    there).  A ``NotImplementedError``, the type torch raises for a backend without a
    kernel.
    """

    code = "spsolve_unsupported"


class DerivativeUnsupportedError(ScorchNotImplementedError):
    """A gradient was asked of a result whose operation has no derivative.

    torch's convention for such an operation: the forward pass computes, so inference
    with parameters that require grad keeps working, and the result's ``grad_fn``
    raises when a gradient is asked of it, naming what was to be differentiated.  Never
    raised itself: each refusal raises the subclass of its operation, whose ``code``
    names it.  A ``ScorchNotImplementedError``, which is what these refusals raised
    before they had a class of their own, so an ``except`` clause written for it or for
    ``NotImplementedError`` still catches them.
    """

    code: str = ""


class MatmulDerivativeError(DerivativeUnsupportedError):
    """``scorch.matmul``'s result has no derivative for its operands and keywords."""

    code = "matmul_derivative_unsupported"


class EinsumDerivativeError(DerivativeUnsupportedError):
    """``scorch.einsum``'s result has no derivative: the call is in a form the
    derivative does not read, it carries fused post-operations, or the compiler refused
    the einsum that computes an operand's gradient."""

    code = "einsum_derivative_unsupported"


class SparseLinearDerivativeError(DerivativeUnsupportedError):
    """``scorch.sparse_linear_fm``'s result has no derivative for its weight's mode
    order."""

    code = "sparse_linear_derivative_unsupported"


class SparseSoftmaxDerivativeError(DerivativeUnsupportedError):
    """``scorch.sparse_softmax_csr``'s gradient, computed by a native kernel, has no
    derivative of its own: a second derivative (``create_graph=True``) through the
    softmax is refused when it is asked for."""

    code = "sparse_softmax_derivative_unsupported"


class SparseAttentionDerivativeError(DerivativeUnsupportedError):
    """A derivative ``scorch.sparse_attention`` does not give was asked for: a
    forward-mode tangent, or a second derivative (``create_graph=True``). Its
    gradients are computed by a native kernel in reverse mode and have no derivative
    of their own."""

    code = "sparse_attention_derivative_unsupported"


class RepeatedCoordinateError(TensorIndexError):
    """A COO tensor stores one coordinate tuple at two positions.

    Scorch's kernels read every stored coordinate once and never sum two of them, so raw
    COO arrays, or a COO operand whose index arrays were written in place, that repeat a
    tuple are refused, and the caller sums the repeats explicitly with ``coalesce()``
    (Bobby's decision of 2026-10-12).  A torch COO tensor's repeats are summed on import
    instead, as torch defines them.  ``position`` is the later of the two positions,
    ``coordinate`` the repeated tuple, and ``code`` names the defect.  The native index
    check reports the same defect as text, which :func:`raise_if_native_coded` turns
    into this error.
    """

    code = "coo_repeated_coordinate"

    def __init__(
        self, message: str, position: int, coordinate: Tuple[int, ...]
    ) -> None:
        super().__init__(message)
        self.position = position
        self.coordinate = coordinate


class IndexCapacityError(TensorValidationError, RuntimeError):
    """A tensor needs an index the kernels' 32-bit positions and coordinates cannot hold.

    Every kernel declares a level's positions, its loop variables and its coordinates as
    32-bit ``int``.  So each storage level of an operand or a result may hold at most
    ``2**31 - 1`` positions, and no extent may pass that either.  What counts is the
    number of positions a level stores, not the tensor's logical size: a 64,000 x 64,000
    CSR matrix with two million entries stores 64,001 row offsets and two million column
    coordinates, and is computed.  Raised before a kernel is built where the shapes and
    formats decide it, and from the native boundary's own check otherwise, whose text
    :func:`raise_if_native_coded` turns into this error.  A ``RuntimeError`` as well,
    which is what the native check raised before it had a code.  ``code`` names the
    defect.
    """

    code = "index_position_exceeds_int32"


class IndexExtentMismatchError(CompileSpecError, RuntimeError):
    """A product's operands give one index two different extents.

    A kernel bounds an index's loop by one operand's extent and reads every other operand
    that carries the index by it, so a shorter operand would be read past its end.
    ``einsum`` and ``spmv`` refuse an index whose operands give it different extents
    before any kernel is built, and the prebuilt kernels refuse the same operands in their
    native entry checks before they read anything, with this code in the text
    (:func:`raise_if_native_coded`).  ``matmul`` reaches one of the three on every route
    but two dense layouts, where it gives torch's refusal this class.  PyTorch raises
    ``RuntimeError`` for the same mistake in ``matmul``, ``mv``, ``mm``, ``@`` and
    ``einsum``, and so did the prebuilt kernels' native checks, so this is a
    ``RuntimeError`` as well as the ``CompileSpecError`` ``einsum`` raised.
    The compiler refuses the mismatch between known shapes before it builds a kernel, and
    a generated kernel whose extents are not all compiled in refuses it at its entry;
    :func:`raise_if_native_coded` turns that refusal's text into this error.  ``code``
    names the defect.
    """

    code = "einsum_index_extent_mismatch"


# The three classes below follow the rule IndexExtentMismatchError and
# OperandDtypeMismatchError follow: where PyTorch refuses the same call with a
# ``RuntimeError``, Scorch's refusal is a ``RuntimeError`` too, as well as the Scorch class
# it was, so an ``except`` clause written for either catches it.
class OperandRankMismatchError(CompileSpecError, RuntimeError):
    """An operand's rank is not the rank its call gives it.

    ``einsum`` refuses an operand whose term has more or fewer labels than the operand has
    modes, and ``spmv`` a matrix that is not two-dimensional or a vector that is not
    one-dimensional, before any kernel is built.  PyTorch raises ``RuntimeError`` for the
    same calls to ``einsum`` and ``mv``.  ``code`` names the defect.
    """

    code = "einsum_operand_rank_mismatch"


class EinsumOperandCountError(CompileSpecError, RuntimeError):
    """An einsum expression names more or fewer operands than the call passes.

    PyTorch's ``einsum`` raises ``RuntimeError`` for both.  ``code`` names the defect.
    """

    code = "einsum_operand_count_mismatch"


class BroadcastShapeError(TensorLayoutError, RuntimeError):
    """Operands' shapes that torch's broadcasting rule does not join: aligned at the
    right, a pair of extents that differ with neither of them 1.  A ``RuntimeError``, as
    torch raises for the same shapes."""

    code = "broadcast_shapes_incompatible"


class ExpandSizeError(TensorLayoutError, RuntimeError):
    """Sizes ``expand`` and ``broadcast_to`` refuse, as torch refuses them: fewer sizes
    than the tensor has modes, ``-1`` for a leading mode the tensor lacks, or another
    negative size.  A size that differs from an extent other than 1 is a
    ``BroadcastShapeError``."""

    code = "expand_size_invalid"


class DimensionOutOfRangeError(ScorchError, IndexError):
    """A mode index outside the range torch accepts for the tensor's rank (``squeeze``,
    ``unsqueeze``); an ``IndexError``, as torch raises."""

    code = "dimension_out_of_range"


class DimensionRepeatedError(ScorchRuntimeError):
    """A mode named twice in one ``squeeze``, which torch refuses too."""

    code = "dimension_repeated"


class DimensionTypeError(TensorTypeError):
    """A mode index or a size that is not an integer."""

    code = "dimension_type_invalid"


class ElementwiseOperandTypeError(TensorTypeError):
    """An operand of an element-wise operation that is neither a tensor (an STensor, or a
    torch tensor) nor a Python number."""

    code = "elementwise_operand_type_invalid"


class ElementwiseLayoutError(TensorTypeError):
    """A torch sparse operand of an element-wise operation in a layout Scorch does not
    read: BSR, BSC, or a batched (rank 3 or more) CSR or CSC tensor."""

    code = "elementwise_operand_layout_unsupported"


class ElementwiseDeviceError(TensorDeviceError):
    """A torch operand off the CPU in an element-wise operation Scorch computes (one with
    an STensor operand), whose kernels run on the CPU."""

    code = "elementwise_operand_device_unsupported"


class ElementwiseAlphaError(ScorchRuntimeError):
    """An ``alpha`` that torch refuses for the result's dtype: a floating one for an
    integral result, a complex one for a result that is not complex, or a bool one for a
    result that is not bool."""

    code = "elementwise_alpha_invalid"


class ElementwiseOutError(ScorchNotImplementedError):
    """``out=`` given to an element-wise operation that Scorch computes: its result is
    returned, not written into a tensor given."""

    code = "elementwise_out_unsupported"


class DivisorNotScalarError(ScorchNotImplementedError):
    """A sparse tensor divided by a tensor of rank one or more: the quotient is not zero
    where the dividend's implicit zeros meet a zero of the divisor, so it is not the
    dividend's structure, and torch refuses it too."""

    code = "elementwise_divisor_not_scalar"


class SparseDivisorError(ScorchNotImplementedError):
    """A division by a sparse tensor: every implicit zero of the divisor makes the
    quotient infinite or undefined there."""

    code = "elementwise_sparse_divisor"


class InplaceLeafError(ScorchRuntimeError):
    """An in-place operation on an STensor whose values are a leaf that requires grad,
    in grad mode, which torch refuses for a leaf too."""

    code = "stensor_inplace_leaf_requires_grad"


class ImaginaryPartOfRealError(ScorchRuntimeError):
    """``imag`` of an STensor whose values are real, which torch refuses too ("imag is
    not implemented for tensors with non-complex dtypes")."""

    code = "stensor_imag_of_real_dtype"


class ComplexValuesUnsupportedError(ScorchNotImplementedError):
    """An operation with no definition for complex values -- an order or a maximum
    (``relu``, a softmax) -- given complex values, which torch refuses too."""

    code = "complex_values_unsupported"


class InplaceDtypeError(ScorchRuntimeError):
    """An in-place operation whose result dtype cannot be cast to the dtype of the
    tensor it writes (``torch.can_cast``), which torch refuses too."""

    code = "stensor_inplace_result_dtype_uncastable"


class TorchSparseForwardTangentError(ScorchNotImplementedError):
    """A forward-mode tangent through a result returned as a torch sparse tensor (a
    product of two torch sparse operands, an element-wise result of torch operands):
    torch's sparse constructors carry none."""

    code = "torch_sparse_forward_tangent_unsupported"


class STensorForwardTangentError(ScorchNotImplementedError):
    """A forward-mode tangent through an STensor result whose values have no history:
    an STensor carries a tangent only with the history of its values, so an operand
    must require grad as well (``einsum_grad``, ``elementwise``)."""

    code = "stensor_forward_tangent_unsupported"


class EinsumFormError(CompileSpecError, RuntimeError):
    """An einsum expression or sublist that no form of ``torch.einsum`` reads.

    ``scorch.einsum`` takes each form ``torch.einsum`` takes (``scorch._core.broadcasting``)
    and refuses what torch refuses, with the subclass that names the cause.  PyTorch
    raises ``RuntimeError`` for each.
    """


class EinsumExpressionError(EinsumFormError):
    """An einsum expression with more than one ``"->"``."""

    code = "einsum_expression_invalid"


class EinsumEllipsisError(EinsumFormError):
    """An einsum term with a ``"."`` that is not one ellipsis ``"..."``."""

    code = "einsum_ellipsis_invalid"


class EinsumSublistError(EinsumFormError):
    """An einsum sublist that is not a list of integers in ``[0, 52)`` and
    ``Ellipsis``."""

    code = "einsum_sublist_invalid"


class EinsumLabelSpaceError(CompileSpecError, RuntimeError):
    """An einsum needs more labels than the 52 ASCII letters.

    The compiler names every mode by a letter.  An ellipsis mode, and a broadcast mode
    that keeps a label of its own, each take a letter no term uses
    (``scorch._core.broadcasting``); an expression that already uses most of the 52 can leave
    too few.
    """

    code = "einsum_label_space_exhausted"


class EinsumResultLabelError(CompileSpecError, RuntimeError):
    """An einsum result names a label that no operand's term has.

    The result's extent along that label is undefined.  PyTorch's ``einsum`` raises
    ``RuntimeError`` for it.  ``code`` names the defect.
    """

    code = "einsum_result_label_unknown"


class GeneratedKernelCacheError(ScorchError, RuntimeError):
    """A kept generated kernel is not the kernel its call builds.

    Raised only with ``SCORCH_CHECK_KERNEL_CACHE_HITS=1`` (or the cell
    ``scorch._core.stensor._CHECK_GENERATED_KERNEL_HITS``), under which every hit of the
    conversion, addition, SpMV and direct CIN (``ops.lower_and_exec_cin``) kernel
    cache also builds its kernel the full way and compares the two kernels (name and
    shared-object path, and for a direct CIN call the result declaration and the
    alignment plan it keeps beside its kernel).  A difference means the cache key left
    out something the lowering or the build reads.  ``code`` names the defect.
    """

    code = "kept_kernel_differs_from_built"


INT64_MAX = (1 << 63) - 1


class ShapeCapacityError(Exception):
    """A shape that signed int64 cannot hold: one extent, or the product of all of them.

    Scorch holds every extent and every element count as a signed 64-bit integer, as
    torch's sizes and the native boundary's ``int64_t`` shapes do.  A shape is refused
    when one extent passes ``2**63 - 1``, or when the product of its extents does.  A
    shape with a zero extent holds no element, so its count is 0 whatever its other
    extents are, and it is not refused for its count.

    Never raised itself.  Each boundary raises a subclass that is also the type it
    raised before the refusal had a code: :class:`ShapeCapacityLayoutError` a
    :class:`TensorLayoutError`, :class:`ShapeCapacitySpecError` a
    :class:`CompileSpecError`, :class:`ShapeCapacityKernelError` a ``ValueError``, and
    the compiler's ``ShapeCapacityVerificationError`` a ``VerificationError``.  So an
    ``except`` clause written for that type still catches it, and this class catches
    the refusal at every boundary.  The message is the boundary's former text, then the
    extent at fault or the element count, its value and the bound.  ``code`` names the
    defect.  ``owner`` names the shape, ``mode`` the extent at fault (``None`` when the
    element count is), ``value`` that extent or the count, and ``bound`` the limit.
    """

    code: Optional[str] = "shape_exceeds_int64"
    owner: str = ""
    mode: Optional[int] = None
    value: int = 0
    bound: int = INT64_MAX

    def retyped(self, error_type: Type["_ShapeError"]) -> "_ShapeError":
        """This refusal, with the same text and fields, as ``error_type``."""
        error = error_type(*self.args)
        error.owner = self.owner
        error.mode = self.mode
        error.value = self.value
        error.bound = self.bound
        return error


_ShapeError = TypeVar("_ShapeError", bound=ShapeCapacityError)


class ShapeCapacityLayoutError(ShapeCapacityError, TensorLayoutError):
    """The refusal from a tensor layout, which every tensor construction builds."""


class ShapeCapacitySpecError(ShapeCapacityError, CompileSpecError):
    """The refusal from a compile-only spec or a runtime shape snapshot."""


class ShapeCapacityKernelError(ShapeCapacityError, ValueError):
    """The refusal from a kernel's ABI description of a known shape."""


def _integer_text(value: int) -> str:
    """``value`` in decimal, or the power of two it reaches when it is too long to read.

    A shape refused for one extent can hold any integer, and ``str`` refuses one past
    4,300 digits.
    """
    if value.bit_length() <= 128:
        return str(value)
    return f"2**{value.bit_length() - 1} or more"


def shape_capacity_error(
    error_type: Type[_ShapeError],
    message: str,
    owner: str,
    shape: Sequence[int],
    mode: Optional[int],
    value: int,
) -> _ShapeError:
    """The refusal of ``owner`` for extent ``mode`` of ``shape``, or for its count.

    ``mode`` is ``None`` when the element count ``value`` is at fault; ``shape`` is then
    every extent, each within int64.  ``message`` is the text the boundary raised before
    the refusal had a code, and the details follow it.
    """
    bound = f"the signed int64 bound {INT64_MAX} (2**63 - 1)"
    if mode is None:
        extents = ", ".join(str(extent) for extent in shape)
        detail = (
            f"shape ({extents}) holds {_integer_text(value)} elements, "
            f"more than {bound}"
        )
    else:
        detail = f"extent {mode} is {_integer_text(value)}, more than {bound}"
    error = error_type(f"{message}: {detail}")
    error.owner = owner
    error.mode = mode
    error.value = value
    return error


COALESCE_ADVICE = "call coalesce() to sum repeated coordinates"


def format_coordinate(coordinate: Sequence[int]) -> str:
    """``(1, 2)``, and ``(2)`` for one level: the native check's spelling of a tuple."""
    return "(" + ", ".join(str(int(part)) for part in coordinate) + ")"


# csrc/native_abi.h, check_coo_strictly_ascending: its text is this pattern's contract.
_NATIVE_REPEAT = re.compile(
    r"([^\n]*?)COO coordinate \((-?\d+(?:, -?\d+)*)\) is stored at positions (\d+) and "
    r"(\d+); call coalesce\(\) to sum repeated coordinates \[coo_repeated_coordinate\]"
)


# csrc/native_abi.h, SCORCH_INDEX_CAPACITY_CODE: every native refusal under the 32-bit
# position bound ends its line with this code.
_NATIVE_CAPACITY_CODE = " [index_position_exceeds_int32]"

# csrc/native_abi.h, SCORCH_EXTENT_MISMATCH_CODE: a prebuilt kernel's refusal of operands
# that give one index two extents ends its line with this code, and so do a generated
# kernel's (validate_jit_index_extents and the extra tensor check).
_NATIVE_EXTENT_CODE = " [einsum_index_extent_mismatch]"


def raise_if_native_coded(error: BaseException) -> None:
    """Raise the structured form of a native refusal whose text carries a code.

    A kernel's checks can only raise ``c10::Error``, which reaches Python as a
    ``RuntimeError`` carrying text.  Three refusals mark that text with a code: a repeated
    COO coordinate, which becomes :class:`RepeatedCoordinateError`, an index past the
    32-bit position bound, which becomes :class:`IndexCapacityError`, and operands that
    give one index two extents, which becomes :class:`IndexExtentMismatchError`.  Every
    Python call site of a kernel calls this inside ``except RuntimeError`` and re-raises
    the original error when it returns, so a coded refusal leaves Scorch as its
    structured error and every other error is unchanged.  The structured message is the
    native line without the code, which the error's ``code`` attribute carries.  The
    ``try`` costs nothing when nothing is raised (CPython 3.11+).
    """
    text = str(error)
    match = _NATIVE_REPEAT.search(text)
    if match is not None:
        prefix, digits, first, second = match.groups()
        raise RepeatedCoordinateError(
            f"{prefix}COO coordinate ({digits}) is stored at positions {first} and "
            f"{second}; {COALESCE_ADVICE}",
            int(second),
            tuple(int(part) for part in digits.split(", ")),
        ) from error
    if _NATIVE_CAPACITY_CODE in text:
        # The line that carries the code: with TORCH_SHOW_CPP_STACKTRACES a C++ backtrace
        # follows it.
        line = next(part for part in text.splitlines() if _NATIVE_CAPACITY_CODE in part)
        raise IndexCapacityError(line.replace(_NATIVE_CAPACITY_CODE, "")) from error
    if _NATIVE_EXTENT_CODE in text:
        line = next(part for part in text.splitlines() if _NATIVE_EXTENT_CODE in part)
        raise IndexExtentMismatchError(line.replace(_NATIVE_EXTENT_CODE, "")) from error


def defect_code(error: Optional[BaseException]) -> Optional[str]:
    """The code that names the defect ``error`` reports, or ``None`` if it has none.

    The error's own ``code`` comes first, then the first code among its
    ``diagnostics`` (the compiler's errors carry their codes there), then its
    ``defect``'s code (the new compiler's errors), then the same for the exception it
    was raised from (``raise ... from error``), and so on down that chain.
    """

    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        code = getattr(error, "code", None)
        if type(code) is str and code:
            return code
        for diagnostic in getattr(error, "diagnostics", None) or ():
            code = getattr(diagnostic, "code", None)
            if type(code) is str and code:
                return code
        code = getattr(getattr(error, "defect", None), "code", None)
        if type(code) is str and code:
            return code
        error = error.__cause__
    return None
