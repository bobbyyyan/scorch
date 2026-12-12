"""Semantics-preserving torch.fx subgraph fusion for ``scorch.fuse``."""

from __future__ import annotations

import copy
import operator
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.fx

from . import ops
from .compiler.cin import PostOp, PostOps
from .format import LevelFormat, TensorFormat
from .plan import PLAIN_TENSOR_TYPES
from .stensor import STensor
from .utils import parse_format

_TRACE_LOCK = threading.RLock()


def _symbolic_trace(fn: Callable) -> torch.fx.GraphModule:
    """Trace *fn* with scorch.matmul as a leaf node.

    ``ops.matmul`` handles FX proxies directly, so tracing does not mutate the
    ``scorch`` package, ``scorch._core.ops``, or the user's globals.  Serializing FX
    traces also avoids overlapping torch.fx's own temporary tracer hooks when
    multiple compiled functions initialize concurrently.
    """
    with _TRACE_LOCK:
        return torch.fx.symbolic_trace(fn)


# ---------------------------------------------------------------------------
# Elementwise op mapping: torch.fx node target -> PostOp kind
# ---------------------------------------------------------------------------
_ELEMENTWISE_OPS: Dict[Any, str] = {
    operator.add: "add",
    operator.mul: "mul",
    torch.relu: "relu",
    torch.nn.functional.relu: "relu",
    torch.sigmoid: "sigmoid",
    torch.tanh: "tanh",
}


# ---------------------------------------------------------------------------
# FusionSpec: result of FX graph analysis
# ---------------------------------------------------------------------------
@dataclass
class FusionStep:
    """One proven elementwise step in a fusible chain."""

    kind: str
    target: Callable
    chain_arg_index: int
    extra_arg_index: Optional[int] = None
    kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FusionSpec:
    matmul_node: torch.fx.Node
    matmul_arg_indices: List[int]  # which function args feed the matmul
    matmul_kwargs: dict  # e.g. {"format": "dd"}
    post_ops: PostOps
    extra_arg_indices: List[int]  # function arg indices for postop operands
    output_format: Optional[Any] = None
    output_node: Optional[torch.fx.Node] = None
    fused_nodes: List[torch.fx.Node] = field(default_factory=list)
    steps: List[FusionStep] = field(default_factory=list)


# ---------------------------------------------------------------------------
# FX graph analysis
# ---------------------------------------------------------------------------


def _trace_to_placeholder(
    node: Any, placeholders: List[torch.fx.Node]
) -> Optional[int]:
    """If node is a placeholder, return its index. Otherwise None."""
    if node in placeholders:
        return placeholders.index(node)
    return None


def _contains_fx_node(value: Any) -> bool:
    """Return whether a nested FX argument contains a graph node."""
    if isinstance(value, torch.fx.Node):
        return True
    if isinstance(value, (tuple, list)):
        return any(_contains_fx_node(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_fx_node(item) for item in value.values())
    return False


# The constructors torch.fx records for a format argument (format.py, "torch.fx and
# formats"): calls over constants, whose value _folded computes.
_VALUE_CONSTRUCTORS = (TensorFormat, LevelFormat)


def _folded(value: Any) -> Any:
    """``value`` with each graph node that calls a format constructor over constants
    replaced by the value it builds, nested in lists, tuples and dicts. Any other node is
    kept, for ``_contains_fx_node`` to refuse."""
    if isinstance(value, torch.fx.Node):
        if value.op != "call_function" or value.target not in _VALUE_CONSTRUCTORS:
            return value
        args = _folded(value.args)
        kwargs = _folded(dict(value.kwargs))
        if _contains_fx_node(args) or _contains_fx_node(kwargs):
            return value
        return value.target(*args, **kwargs)
    if isinstance(value, (tuple, list)):
        return type(value)(_folded(item) for item in value)
    if isinstance(value, dict):
        return {key: _folded(item) for key, item in value.items()}
    return value


def analyze_fx_graph(graph: torch.fx.Graph, real_args: tuple) -> FusionSpec:
    """Find one structurally proven matmul/post-op fusion subgraph.

    The proof is deliberately conservative: the graph must contain exactly one
    ``scorch.matmul``; both operands and every binary post-op operand must be
    direct placeholders; and accepted nodes must be contiguous.  Anything that
    does not satisfy those conditions is left to eager execution.
    """
    placeholders = [n for n in graph.nodes if n.op == "placeholder"]
    ordered_nodes = list(graph.nodes)
    node_positions = {node: index for index, node in enumerate(ordered_nodes)}

    matmul_nodes = [
        node
        for node in ordered_nodes
        if node.op == "call_function" and node.target is ops.matmul
    ]
    if len(matmul_nodes) != 1:
        raise ValueError("Expected exactly one scorch.matmul in a fusible FX subgraph")
    matmul_node = matmul_nodes[0]

    # The replacement runner accepts the original function arguments.  Do not
    # attempt to reproduce computed operands or dynamic keyword arguments.
    matmul_kwargs = _folded(dict(matmul_node.kwargs))
    if len(matmul_node.args) != 2 or _contains_fx_node(matmul_kwargs):
        raise ValueError("scorch.matmul operands must be direct function arguments")
    # A format is a string or a TensorFormat, which a traced call builds from its text
    # or its levels (format.py, "torch.fx and formats"; folded above).
    if set(matmul_kwargs) - {"format", "output_format"} or any(
        value is not None and not isinstance(value, (str, TensorFormat))
        for value in matmul_kwargs.values()
    ):
        raise ValueError("scorch.matmul kwargs are not proven fusible")

    matmul_arg_indices: List[int] = []
    for arg in matmul_node.args:
        idx = _trace_to_placeholder(arg, placeholders)
        if idx is None or idx >= len(real_args):
            raise ValueError("scorch.matmul operands must be direct function arguments")
        matmul_arg_indices.append(idx)

    post_op_list: List[PostOp] = []
    extra_arg_indices: List[int] = []
    extra_tensor_names: List[str] = []
    fused_nodes = [matmul_node]
    steps: List[FusionStep] = []

    current = matmul_node
    while True:
        users = list(current.users.keys())
        if len(users) != 1:
            break
        next_node = users[0]

        if next_node.op == "output":
            break

        # Without alias/effect analysis, moving a contraction across an
        # interleaved node could observe mutated inputs.  Fuse only adjacent
        # nodes so the rewrite cannot cross any other graph operation.
        if node_positions[next_node] != node_positions[current] + 1:
            break
        if next_node.op != "call_function" or next_node.target not in _ELEMENTWISE_OPS:
            break
        if _contains_fx_node(next_node.kwargs):
            break

        kind = _ELEMENTWISE_OPS[next_node.target]
        step_kwargs = dict(next_node.kwargs)
        if kind in ("add", "mul"):
            node_args = next_node.args
            matching_positions = [
                index for index, arg in enumerate(node_args) if arg is current
            ]
            if len(node_args) != 2 or len(matching_positions) != 1:
                break

            chain_arg_index = matching_positions[0]
            extra_node = node_args[1 - chain_arg_index]
            extra_idx = _trace_to_placeholder(extra_node, placeholders)
            if extra_idx is None or extra_idx >= len(real_args):
                break

            tensor_name = f"postop_{len(extra_tensor_names)}"
            extra_arg_indices.append(extra_idx)
            extra_tensor_names.append(tensor_name)
            post_op_list.append(PostOp(kind=kind, tensor_name=tensor_name))
            steps.append(
                FusionStep(
                    kind=kind,
                    target=next_node.target,
                    chain_arg_index=chain_arg_index,
                    extra_arg_index=extra_idx,
                    kwargs=step_kwargs,
                )
            )
        else:
            if len(next_node.args) != 1 or next_node.args[0] is not current:
                break
            post_op_list.append(PostOp(kind=kind))
            steps.append(
                FusionStep(
                    kind=kind,
                    target=next_node.target,
                    chain_arg_index=0,
                    kwargs=step_kwargs,
                )
            )

        fused_nodes.append(next_node)
        current = next_node

    # Replacing a bare matmul has no fusion benefit.  More importantly, this
    # makes unsupported first consumers (sin, branches, etc.) take the untouched
    # eager path instead of treating an analyzed prefix as the whole function.
    if not steps:
        raise ValueError("No proven fusible post-op chain found")

    post_ops = PostOps(ops=post_op_list, extra_tensors=extra_tensor_names)
    output_format = matmul_kwargs.get(
        "format", matmul_kwargs.get("output_format", None)
    )

    return FusionSpec(
        matmul_node=matmul_node,
        matmul_arg_indices=matmul_arg_indices,
        matmul_kwargs=matmul_kwargs,
        post_ops=post_ops,
        extra_arg_indices=extra_arg_indices,
        output_format=output_format,
        output_node=current,
        fused_nodes=fused_nodes,
        steps=steps,
    )


# ---------------------------------------------------------------------------
# Compilation dispatch
# ---------------------------------------------------------------------------


def _prebuilt_inputs(
    spec: FusionSpec, args: tuple
) -> Optional[tuple[STensor, STensor, torch.Tensor]]:
    """Validate every assumption made by the native fused SpMM kernels."""
    if len(spec.matmul_arg_indices) != 2 or len(spec.extra_arg_indices) != 1:
        return None

    # The native wrapper does not implement schedules, timing side effects, or
    # alternate output layouts.  Only the default/dense format call is exact.
    if set(spec.matmul_kwargs) - {"format"}:
        return None
    requested_format = spec.matmul_kwargs.get("format")
    if requested_format is not None:
        try:
            if str(parse_format(requested_format)) != "d,d":
                return None
        except (AssertionError, TypeError, ValueError):
            return None

    if any(step.chain_arg_index != 0 or step.kwargs for step in spec.steps):
        return None

    a = args[spec.matmul_arg_indices[0]]
    b = args[spec.matmul_arg_indices[1]]
    bias = args[spec.extra_arg_indices[0]]

    if type(a) is not STensor or a.dim() != 2 or str(a.format) != "d,s":
        return None
    # Read off the layout and the values as held: the index or the stored values of rows
    # held as the caller gave them would be built in canonical form (storage.py, _given).
    if list(a.storage.layout.permutation) != [0, 1]:
        return None
    if a.device.type != "cpu" or not a.storage._any_order()[1].is_contiguous():
        return None

    # A torch.Tensor or an nn.Parameter (plan.PLAIN_TENSOR_TYPES): a layer's weight and bias
    # are Parameters.
    if type(b) in PLAIN_TENSOR_TYPES:
        if (
            b.layout != torch.strided
            or b.dim() != 2
            or b.device.type != "cpu"
            or not b.is_contiguous()
        ):
            return None
        b_dtype = b.dtype
        b_requires_grad = b.requires_grad
    elif type(b) is STensor:
        if (
            b.dim() != 2
            or str(b.format) != "d,d"
            or list(b.storage.layout.permutation) != [0, 1]
            or b.device.type != "cpu"
            or not b._raw_values.is_contiguous()
        ):
            return None
        b_dtype = b.dtype
        # The flag, set exactly when the STensor's values carry autograd's history
        # (stensor_grad): what autograd.wanted and the C entry point read.
        b_requires_grad = b._metadata.requires_grad
    else:
        return None

    if (
        type(bias) not in PLAIN_TENSOR_TYPES
        or bias.layout != torch.strided
        or bias.device.type != "cpu"
        or bias.dim() != 1
        or not bias.is_contiguous()
    ):
        return None
    if a.shape[1] != b.shape[0] or bias.shape[0] != b.shape[1]:
        return None
    if not (a.dtype == b_dtype == bias.dtype == torch.float32):
        return None
    # The fused kernel records no gradient, so a call through which one is wanted keeps
    # the eager path, which records it (autograd.py).
    if torch.is_grad_enabled() and (
        a._metadata.requires_grad or b_requires_grad or bias.requires_grad
    ):
        return None

    # The tensor autograd tracks for an STensor's values where it has one, which is the
    # tensor a forward-mode tangent would be on; else the values the kernel will read
    # (_fused_kernel_args), so that rows held as the caller gave them are not sorted for
    # the check (STensor.values would build their canonical form).
    a_values = a._values_as_read(any_order=True)
    b_values = b.values if isinstance(b, STensor) else b
    if any(
        tensor.is_neg() or tensor.is_conj() for tensor in (a_values, b_values, bias)
    ):
        return None
    if torch.autograd.forward_ad._current_level >= 0:
        if any(
            torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
            for tensor in (a_values, b_values, bias)
        ):
            return None
    b_stensor = b if isinstance(b, STensor) else STensor.from_torch(b)
    return a, b_stensor, bias


def _jit_compile_fused(spec: FusionSpec, args: tuple) -> Callable:
    """Build an exact eager equivalent for a proven fusion subgraph.

    This is the correctness fallback when no native fused kernel applies.  It
    deliberately calls the original matmul and exact FX post-op targets instead
    of changing ranks, formats, autograd behavior, operand order, or kwargs.
    """
    del args
    matmul_arg_indices = list(spec.matmul_arg_indices)
    matmul_kwargs = dict(spec.matmul_kwargs)
    steps = list(spec.steps)

    def _jit_runner(call_args: tuple) -> Any:
        a = call_args[matmul_arg_indices[0]]
        b = call_args[matmul_arg_indices[1]]
        result = ops.matmul(a, b, **matmul_kwargs)

        for step in steps:
            if step.extra_arg_index is None:
                result = step.target(result, **step.kwargs)
                continue

            extra = call_args[step.extra_arg_index]
            step_args = (
                (result, extra) if step.chain_arg_index == 0 else (extra, result)
            )
            result = step.target(*step_args, **step.kwargs)

        return result

    return _jit_runner


# The elementwise tail each fused prebuilt kernel folds into its SpMM's row
# epilogue, written out as a separate pass over a finished dense result. Needed only
# when the adaptive tiling selector serves the SpMM instead: the tiled kernels
# (spmm_csr_float_tilej / _tileijk) have no fused epilogue, so on that route the tail
# runs out-of-line -- and is timed that way, against the fused kernel, before the
# selector will route anything (see ops.dispatch_tiled_fused).
#
# The order of operations matches the fused kernels' own: add the bias, then clamp.
# Both are in place on a buffer the tiled kernel just allocated, so nothing the
# caller owns is touched.
_TILED_TAILS: Dict[
    Tuple[str, ...], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
] = {
    ("add",): lambda out, bias: out.add_(bias),
    ("add", "relu"): lambda out, bias: out.add_(bias).relu_(),
}


def _fused_kernel_args(
    result_shape: List[int], a: STensor, b: STensor, bias: torch.Tensor
) -> tuple:
    """The native fused kernel's argument list, written once.

    Both the ordinary fused call and the baseline the tiling selector times against
    need it, and they must be the same call or the selector is comparing against
    something the library would not run.

    The fused kernels (spmm_csr_bias_act) read each row's entries in any order, so a's
    rows held as the caller gave them are passed as they are (STensor._native_operand).
    """
    a_modes, a_values = a._native_operand(any_order=True)
    return (
        result_shape,
        list(a.shape),
        a_modes,
        a_values,
        list(b.shape),
        b._native_mode_indices(),
        b._raw_values,
        bias,
    )


def _try_tiled_fused(
    a: STensor,
    b: STensor,
    bias: torch.Tensor,
    spmm_resolved: Any,
    baseline_tag: str,
    kernel_fn: Callable[..., Any],
    tail: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    gate: tuple,
) -> Optional[torch.Tensor]:
    """Serve this fused SpMM+tail through the adaptive tiling selector, or decline.

    Returns the finished dense result, or ``None`` to mean "run the fused kernel".

    Without this, a fused graph could never reach the tiled kernels at all: the
    selector is gated on the ``spmm_csr_float_v2`` symbol, and a fused graph resolves
    to ``spmm_csr_bias_relu_float``, so ``scorch.fuse`` silently opted every user
    out of tiling. On a high-degree operand that overflows the last-level cache
    (reddit/products-class) that is the difference between the tiled kernel and a
    kernel thrashing on B.

    The selector is handed the *fused* kernel as its baseline and this call's tail as
    the epilogue every tiled candidate must also run, so it can only return a tiled
    kernel measured to beat fusion on this shape, tail included.

    `gate` is `ops.tiling_gate`'s answer, taken by the caller before it built anything,
    so a declined shape never reaches this function: the closures below and the
    composition hints cost nothing on the shapes the selector cannot help. What a
    declined fused call does pay is the gate itself -- a symbol comparison, one
    autotune-level read and the O(1) pre-filter, 0.5 us on an M5 -- which is exactly
    what `ops.matmul` has paid on every prebuilt CSR@dense call since the selector
    shipped, and no more.
    """
    n = a.shape[0]
    k = b.shape[1]
    result_shape = [n, k]

    def _fused_baseline(_nthreads):
        # The fused kernel takes no thread override, so it is timed exactly as it will
        # run -- which is the point. Each arm is measured in the configuration it would
        # actually be dispatched in: the tiled candidates with the composition hints,
        # this one without, because there is nothing to hint at.
        return kernel_fn(*_fused_kernel_args(result_shape, a, b, bias))

    def _tail(result_cpp):
        # Both kernels allocate the [n, k] product in that shape (spmm.h).
        return tail(result_cpp.storage.value, bias)

    served, _shape, _kind, _param = ops.dispatch_tiled_fused(
        a, b, spmm_resolved, _fused_baseline, baseline_tag, _tail, gate
    )
    # `_tail` already turned a tiled result into the finished tensor.
    return served


def _try_prebuilt_fused(spec: FusionSpec, args: tuple) -> Optional[Callable]:
    """Try a native fused kernel, guarded by an eager-equivalent fallback."""
    from .prebuilt_kernels import resolve_prebuilt_fused, resolve_prebuilt_matmul

    prepared = _prebuilt_inputs(spec, args)
    if prepared is None:
        return None

    a, b, _ = prepared
    post_op_kinds = tuple(op.kind for op in spec.post_ops.ops)
    resolved = resolve_prebuilt_fused(
        str(a.format), str(b.format), post_op_kinds, a.dtype
    )
    if resolved is None:
        return None

    fallback = _jit_compile_fused(spec, args)
    kernel_fn = resolved.fn

    # Resolve the untiled SpMM once, here. `resolve_prebuilt_matmul` dispatches on
    # operand ranks, formats and dtypes and nothing else -- every one of which
    # `_prebuilt_inputs` re-checks on each call, pinning rank 2, "d,s" x "d,d" and
    # float32 -- so this is exactly what a per-call resolve would return, without
    # paying for one. `tail is None` (a fused kernel whose post-ops have no
    # out-of-line equivalent here) declines the tiled route entirely.
    tail = _TILED_TAILS.get(post_op_kinds)
    spmm_resolved = (
        resolve_prebuilt_matmul(a, b, output_format="dd") if tail is not None else None
    )

    def _prebuilt_runner(call_args: tuple) -> Any:
        try:
            runtime_inputs = _prebuilt_inputs(spec, call_args)
        except Exception:
            return fallback(call_args)
        if runtime_inputs is None:
            return fallback(call_args)

        a_arg, b_arg, bias = runtime_inputs
        n = a_arg.shape[0]
        k = b_arg.shape[1]
        result_shape = [n, k]

        try:
            # Inside the existing guard on purpose: a selector fault gets the same
            # treatment as a fused-kernel fault, the eager equivalent, rather than
            # its own silent decline (which would hide the fault) or an escape
            # (which would break a working graph).
            #
            # The gate is asked before anything is built, so a shape it declines --
            # every GCN-small and autoencoder layer -- reaches the ordinary call below
            # having allocated nothing: no closure, no argument tuple.
            if spmm_resolved is not None and tail is not None:
                gate = ops.tiling_gate(a_arg, b_arg, spmm_resolved)
                if gate[1]:
                    tiled = _try_tiled_fused(
                        a_arg,
                        b_arg,
                        bias,
                        spmm_resolved,
                        resolved.symbol_name,
                        kernel_fn,
                        tail,
                        gate,
                    )
                    if tiled is not None:
                        return tiled

            result_cpp = kernel_fn(
                *_fused_kernel_args(result_shape, a_arg, b_arg, bias)
            )
            # The [n, k] product as the kernel allocated it (spmm.h), not a view.
            return result_cpp.storage.value
        except Exception:
            # A failed optimization must not turn a supported eager graph into
            # a compile-only failure.
            return fallback(call_args)

    return _prebuilt_runner


def compile_fused(spec: FusionSpec, args: tuple) -> Callable:
    """Try guarded native fusion, then use the exact eager equivalent."""
    step_kinds = tuple(step.kind for step in spec.steps)
    postop_kinds = tuple(op.kind for op in spec.post_ops.ops)
    step_extras = [
        step.extra_arg_index for step in spec.steps if step.extra_arg_index is not None
    ]
    if (
        not spec.steps
        or step_kinds != postop_kinds
        or step_extras != spec.extra_arg_indices
        or any(_ELEMENTWISE_OPS.get(step.target) != step.kind for step in spec.steps)
    ):
        raise ValueError("FusionSpec does not describe one proven post-op chain")
    kernel = _try_prebuilt_fused(spec, args)
    if kernel is not None:
        return kernel
    return _jit_compile_fused(spec, args)


class _CompiledSubgraph(torch.nn.Module):
    """FX-callable adapter around a signature-specific fused runner."""

    def __init__(self, runner: Callable):
        super().__init__()
        self.runner = runner

    def forward(self, *args: Any) -> Any:
        return self.runner(args)


def _rewrite_fused_subgraph(
    graph_module: torch.fx.GraphModule,
    spec: FusionSpec,
    runner: Callable,
) -> torch.fx.GraphModule:
    """Replace only ``spec`` inside a complete copied FX graph."""
    output_node = spec.output_node
    if output_node is None or not spec.fused_nodes:
        raise ValueError("FusionSpec does not identify a complete subgraph")

    module_name = "_scorch_fused"
    suffix = 0
    while hasattr(graph_module, module_name):
        suffix += 1
        module_name = f"_scorch_fused_{suffix}"
    graph_module.add_module(module_name, _CompiledSubgraph(runner))

    graph = graph_module.graph
    placeholders = tuple(node for node in graph.nodes if node.op == "placeholder")
    with graph.inserting_after(output_node):
        fused_node = graph.call_module(module_name, args=placeholders)
    fused_node.meta = dict(output_node.meta)
    output_node.replace_all_uses_with(fused_node)

    for node in reversed(spec.fused_nodes):
        graph.erase_node(node)

    graph.lint()
    graph_module.recompile()
    return graph_module


# ---------------------------------------------------------------------------
# @scorch.fuse decorator
# ---------------------------------------------------------------------------


class fuse:
    """Fuse a sparse product with the elementwise operations that follow it.

    ``@scorch.fuse`` traces the decorated function with
    ``torch.fx.symbolic_trace``. It looks for one ``scorch.matmul`` call followed by
    a chain of elementwise operations on its result (bias add, scaling,
    activation), and replaces that chain in a copy of the traced graph. The rest of
    the graph runs unchanged. If tracing fails, or no chain is found, the original
    function runs.

    The decorator works bare, ``@scorch.fuse``, or with an autotune level,
    ``@scorch.fuse(autotune="max")``, which runs every call inside
    ``scorch.autotune(level)`` (see :func:`set_autotune`).

    Parameters
    ----------
    fn : callable, optional
        The function to wrap. Passed positionally in the bare form.
    autotune : str, optional
        Autotune level for every call: ``"off"``, ``"analytic"``, ``"balanced"``,
        ``"max"`` or ``"learned"``. ``None`` leaves the level unchanged. The level
        selects among kernels; it does not change the result.

    Returns
    -------
    fuse
        A callable that returns what ``fn`` returns.

    Raises
    ------
    TypeError
        If the form ``scorch.fuse(autotune=...)`` is applied to something other
        than one callable.

    Notes
    -----
    **What is fused.** One call of ``scorch.matmul`` (under that name,
    ``scorch.matmul`` or an imported alias), followed by a chain in which each
    operation takes the previous result as its only consumer:

    - ``+`` and ``*`` written as Python operators (``torch.add`` and ``torch.mul``
      are not recognized);
    - ``torch.relu``, ``torch.nn.functional.relu``, ``torch.sigmoid`` and
      ``torch.tanh``.

    Both operands of the product, and the other operand of each ``+`` or ``*``, must
    be arguments of the function. The chain ends at the first value with more than
    one consumer, a computed operand, or an operation not listed; those nodes still
    run. A call with keyword arguments runs the original function.

    **Which kernel runs.** A CSR ``STensor`` (format ``"d,s"``, row-major) times a
    dense matrix, followed by a bias vector added with ``+`` and optionally
    ``relu``, all float32 on the CPU, runs a hand-written fused kernel. Any other
    chain runs ``scorch.matmul`` and the traced operations one after another.

    **Caching.** The function is traced once. The rewritten graph is cached by the
    format and dtype of each ``STensor`` argument and the rank and dtype of each
    ``torch.Tensor`` argument; shapes are not part of the key.

    As with ``torch.fx.symbolic_trace``, the function should be free of side
    effects: Python side effects that run during tracing are not part of the graph
    and do not run again.

    See Also
    --------
    scorch.matmul : The product in the chain.
    scorch.set_autotune : The autotune levels.

    Examples
    --------
    A graph convolution layer that runs the fused CSR, bias and ``relu`` kernel:

    >>> import torch
    >>> import scorch
    >>> from scorch import STensor
    >>> _ = torch.manual_seed(42)
    >>> mask = torch.rand(64, 64) < 0.1
    >>> vals = torch.rand(64, 64) * mask.float()
    >>> adj = STensor.from_csr(vals.to_sparse_csr(), "A")   # format d,s
    >>> x = torch.rand(64, 16)
    >>> bias = torch.rand(16)
    >>> @scorch.fuse
    ... def gcn_layer(adj, x, bias):
    ...     h = scorch.matmul(adj, x, format="dd")
    ...     h = h + bias
    ...     return torch.relu(h)
    >>> out = gcn_layer(adj, x, bias)
    >>> expected = torch.relu(adj.to_torch(layout=torch.strided) @ x + bias)
    >>> torch.allclose(out, expected, atol=1e-4)
    True

    With an autotune level for every call:

    >>> @scorch.fuse(autotune="max")
    ... def fused(adj, x, bias):
    ...     h = scorch.matmul(adj, x, format="dd")
    ...     return torch.relu(h + bias)
    >>> torch.allclose(fused(adj, x, bias), expected, atol=1e-4)
    True
    """

    def __init__(
        self, fn: Optional[Callable] = None, *, autotune: Optional[str] = None
    ):
        self._autotune = autotune
        # Parameterized form @fuse(autotune=...) is called with no fn: defer
        # until the decorated function arrives via the first __call__.
        self._pending = fn is None
        self.fn = fn
        self._fx_graph: Optional[torch.fx.GraphModule] = None
        self._cache: Dict[tuple, Callable] = {}
        self._trace_failed = False
        self._lock = threading.RLock()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # Parameterized-decorator form: @fuse(autotune=...) returns this
        # instance, which is then called with the function to wrap.
        if self._pending:
            if kwargs or len(args) != 1 or not callable(args[0]):
                raise TypeError("scorch.fuse(autotune=...) must decorate a callable")
            return fuse(args[0], autotune=self._autotune)

        if self._autotune is not None:
            from .tiling import autotune as _autotune_scope

            with _autotune_scope(self._autotune):
                return self._run(args, kwargs)
        return self._run(args, kwargs)

    def _run(self, args: tuple, kwargs: Dict[str, Any]) -> Any:
        # _run is only reached in execution mode, where fn was provided.
        assert self.fn is not None

        # Placeholder indexing is positional. Until keyword/default binding is
        # part of the fusion proof, forward keyword calls eagerly and exactly.
        if kwargs:
            return self.fn(*args, **kwargs)

        # Keep lock acquisition ordered global -> instance. FX tracing invokes
        # user code, which may call another compiled function; taking the
        # instance lock first can deadlock two concurrent first calls.
        if not self._trace_failed and self._fx_graph is None:
            with _TRACE_LOCK:
                with self._lock:
                    if not self._trace_failed and self._fx_graph is None:
                        try:
                            self._fx_graph = torch.fx.symbolic_trace(self.fn)
                        except Exception:
                            self._trace_failed = True

        trace_failed = self._trace_failed

        if trace_failed:
            return self.fn(*args)

        cache_key = self._build_cache_key(args)
        executor = self._cache.get(cache_key)
        if executor is None:
            with self._lock:
                executor = self._cache.get(cache_key)
                if executor is None:
                    assert self._fx_graph is not None
                    try:
                        # Copy graph structure, but retain get_attr/call_module
                        # objects by identity so in-place state mutations remain
                        # visible on later calls.
                        rewritten = torch.fx.GraphModule(
                            self._fx_graph,
                            copy.deepcopy(self._fx_graph.graph),
                        )
                        spec = analyze_fx_graph(rewritten.graph, args)
                        runner = compile_fused(spec, args)
                        executor = _rewrite_fused_subgraph(rewritten, spec, runner)
                    except Exception:
                        # Analysis and rewriting are optimizations. Any graph we
                        # cannot prove and construct safely retains eager
                        # semantics instead of returning a partial result.
                        executor = self.fn
                    self._cache[cache_key] = executor

        return executor(*args)

    @staticmethod
    def _build_cache_key(args: tuple) -> tuple:
        parts: List[Any] = []
        for a in args:
            if isinstance(a, STensor):
                parts.append((str(a.format), a.dtype))
            elif isinstance(a, torch.Tensor):
                parts.append((f"dense_{a.dim()}d", a.dtype))
            else:
                parts.append(type(a))
        return tuple(parts)
