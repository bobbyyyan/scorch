"""Adaptive SpMM tiling selector (runtime dispatch for the drop-in CSR SpMM).

Derived and validated offline by timing every candidate kernel and width on 25 cells
on an Intel Core i9-14900K and 20 on an Apple M5 Max: the probe's pick ran at 1.000 and
0.999 of the fastest candidate's throughput (geometric mean over cells), the analytic
cost model's at 0.977 and 0.833. This is the production wiring: it routes scorch.matmul's prebuilt CSR@dense
path (spmm_csr_float_v2) to a column-panel kernel (spmm_csr_float_tilej) — or, for the
very-wide-B tail, the width-panel-relaid 3D kernel (spmm_csr_float_tileijk) — ONLY
on shapes where tiling provably beats v2 (the high-degree, operand-over-LLC thrash
regime: reddit/products-class graphs and the general-library wide-B case), and to
v2 (byte-unchanged) everywhere else.

Design (no regression against v2 on any shape, by construction):
  1. CHEAP O(1) PRE-FILTER (no wavefront W*, which is O(nnz)): from CSR metadata
     alone (J, nnz, degree, N) + the queried LLC size, a shape is tile-ELIGIBLE
     iff the dense operand thrashes the LLC (J*4N > C) AND the degree is high enough
     that column-blocking recovers more B-reuse than its output re-traffic costs
     (the thrash-and-tile rule: deg > max(DEG_FLOOR, 2*J*4N/C)). Everything else
     (all GCN-small/AE/FEM-panel/arxiv shapes) is INELIGIBLE -> v2, zero overhead.
  2. FIRST-CALL MICRO-PROBE: for an eligible (matrix-signature, N), measure the
     candidate set once, memoize the winner (+ its tile params). Subsequent calls
     route to the winner directly. Because v2 is ALWAYS a probed candidate, the
     memoized choice is never slower than v2 -> no regression even if the analytic
     pre-filter is imprecise (it only decides WHICH candidates to probe, never
     forces a tiled kernel). The probe cost (a few extra kernel calls) is bounded
     to big, reused graphs that amortize it over an epoch.

     Candidate set: {v2, tile-j} for the moderate-N thrash regime; {v2, tile-j,
     tile-ijk} once N is WIDE (>= NIJK_MIN). tile-j's output re-traffic grows ~N^2
     (it re-streams C P=J*4N/C times), so at wide N it erodes; tile-ijk relays B
     into contiguous Nc-wide width-panels so its C-traffic is ~N (linear) at the
     cost of an O(J*N) relayout + re-scanning A nk=N/Nc times. That relayout is
     done INSIDE the kernel per call, so the probe times the FULL cost (relayout +
     compute) honestly against tile-j and v2 — no scorch workload has N>=512, so
     tile-ijk is provably NEUTRAL on everything current and only ever a WIN on the
     general-library wide-B case the probe actually measures a speedup for.

Autotune levels (the user-facing knob):
  A compiler-style -O ladder over this selector, trading dispatch overhead for
  execution speed. The GATE (below) is preserved and byte-neutral at EVERY level;
  only the decision made for an already-eligible shape changes.
    off       (DEFAULT) no tiling — is_candidate short-circuits to False (pure v2).
              No kernel is timed at run time unless the user asks for a level.
    analytic  cost-model pick (tile-j@base / tile-ijk@wide-N), then ONE
              v2-confirm before the pick is memoized: 6 kernel invocations against
              balanced's 18. It used to commit unmeasured, which shipped six
              tiled-route regressions over a 236-cell grid (worst 0.373x of untiled);
              balanced, same gate but timing v2, had none. Still TILES eligible
              graphs -> reddit-class keeps the win.
    balanced  first-call micro-probe over {v2, tile-j@{base,/2,/4,/8}, tile-ijk};
              memoized. v2 always a candidate -> never slower than v2.
    max       balanced probe + a PERSISTENT on-disk cache (per-machine) so the
              search is paid once EVER.
    learned   (Phase 2) offline-trained cost model; falls back to analytic until
              a model exists.
  Set via scorch.set_autotune(level) (global) / with scorch.autotune(level): ...
  (thread-local CM + decorator). See src/scorch/__init__.py.

Env (the Python API is primary; env is for override/CI):
  SCORCH_AUTOTUNE=<level>  initial global level (off/analytic/balanced/max/learned).
  SCORCH_AUTOTUNE_CACHE=<path>  persistent-cache location; =0 disables read+write.
  SCORCH_AUTOTUNE_MODEL=<path>  learned-level model file; =0 disables it. Default:
                           $XDG_CACHE_HOME/scorch/autotune_model_<machine id>.json.
  SCORCH_TILING=0          legacy: maps to level "off" (pure v2 baseline).
  SCORCH_TILING_PROBE=0    legacy: maps to "analytic"; =1 maps to "balanced".
  SCORCH_LLC_BYTES=<n>     override the queried last-level cache size (gate knob).
  SCORCH_TILING_DEG_FLOOR / _NIJK_MIN / _LOC_MIN  gate knobs, unchanged at all levels.
  SCORCH_AUTOTUNE_CONFIRM=0  skip the one-shot v2-confirm (restores the pre-2026-08
                             unmeasured analytic/learned behaviour; for A/B only).
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
import warnings
from typing import Any, Callable, Iterable, List, Optional, Tuple

import numpy as np
import torch
import scorch_ops as _ops

from .compiler.scheduler import RelayoutSpec, Schedule, TileSpec
from .plan import invalidate_all as _plan_invalidate_all
from .kernel_timing import candidate_runs as _candidate_runs
from .storage import _canonical_storage

# ---------------------------------------------------------------------------
# Autotune level state (thread-local override over a process-global default).
# Mirrors torch's grad-mode: set_autotune() is the global knob; the `autotune`
# class is a thread-local context manager + decorator. See 00-design.md.
# ---------------------------------------------------------------------------
_LEVELS = ("off", "analytic", "balanced", "max", "learned")


def _validate_level(level) -> str:
    if not isinstance(level, str):
        raise TypeError(f"autotune level must be a str, got {type(level).__name__}")
    lvl = level.strip().lower()
    if lvl not in _LEVELS:
        raise ValueError(f"unknown autotune level {level!r}; expected one of {_LEVELS}")
    return lvl


def _default_level_from_env() -> str:
    """Initial global level. New SCORCH_AUTOTUNE wins; else the legacy
    SCORCH_TILING/SCORCH_TILING_PROBE vars map onto levels; else the built-in
    default 'off': by default no call times kernels to choose one, so a call's cost
    does not depend on whether it is the first on its shape in the process."""
    v = os.environ.get("SCORCH_AUTOTUNE")
    if v is not None and v.strip():
        try:
            return _validate_level(v)
        except ValueError:
            pass  # bad value -> fall through to legacy mapping
    if os.environ.get("SCORCH_TILING", "1") == "0":
        return "off"
    probe = os.environ.get("SCORCH_TILING_PROBE")
    if probe == "0":
        return "analytic"
    if probe == "1":
        return "balanced"
    return "off"


_global_level = _default_level_from_env()
_tls = threading.local()


def _current_level() -> str:
    """The effective level: a thread-local CM override if active, else global.

    Read through ``__dict__.get`` rather than ``getattr(_tls, "level", None)``, and
    not as a style choice: with no override active -- the overwhelmingly common case,
    since an override only exists inside a ``set_autotune`` context manager --
    ``getattr`` with a default raises and catches an AttributeError internally, which
    costs 0.132 us against 0.029 us for the dict lookup (M5, 300k calls, minimum of
    5 batches). Every prebuilt CSR@dense product reads this through ``tiling_gate``,
    so the 0.10 us is on the dispatch path of every SpMM the library serves.

    ``threading.local``'s ``__dict__`` is the per-thread mapping, so this returns
    exactly what the ``getattr`` returned, in every thread, set or unset."""
    lvl = _tls.__dict__.get("level")
    return lvl if lvl is not None else _global_level


def _level_probes(level: str) -> bool:
    """Does this level SEARCH the candidate ladder?

    balanced/max time every candidate; analytic and learned pick one from a cost
    model. Both kinds then measure the pick against v2 once (see maybe_dispatch), so
    this is about search breadth, not about whether any kernel is timed."""
    return level in ("balanced", "max")


def set_autotune(level: str) -> None:
    """Set the autotune level for the process.

    The autotune level controls the tiling selector, which chooses how
    ``scorch.matmul`` runs a float32 CSR x dense product: the untiled kernel, a
    kernel that tiles the columns of the sparse matrix, or one that also tiles the
    columns of the dense operand. ``scorch.fuse`` consults it for its fused CSR x
    dense kernel too. It applies to no other product, to :func:`einsum`, or to
    generated kernels. It considers tiling only for shapes whose dense operand does
    not fit in the last-level cache and, unless a ``"learned"`` model is in use,
    whose sparse rows hold many nonzeros on average. Every other shape runs the
    untiled kernel at every level.

    Levels:

    - ``"off"`` (default): always the untiled kernel. No kernel is timed at run time.
    - ``"analytic"``: a cost model picks a kernel; a tiled pick is timed
      once against the untiled kernel and kept only if it is faster.
    - ``"balanced"``: on the first call for a shape, the candidate kernels, the
      untiled one included, are timed and the fastest is kept for the process.
    - ``"max"``: as ``"balanced"``, and the choice is also stored in a file, so
      later processes on the same machine reuse it.
    - ``"learned"``: a trained cost model picks the kernel, with the same timing
      check as ``"analytic"``. Without a model file for the machine it behaves as
      ``"analytic"``.

    The ``SCORCH_AUTOTUNE`` environment variable sets the level at import. Use
    :class:`autotune` to change the level for a block of code or a function in one
    thread, and :func:`get_autotune` to read the level in force.

    Parameters
    ----------
    level : str
        ``"off"``, ``"analytic"``, ``"balanced"``, ``"max"`` or ``"learned"``.
        Case and surrounding whitespace are ignored.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If ``level`` is a string that names no level.
    TypeError
        If ``level`` is not a string.

    See Also
    --------
    get_autotune : Read the level in force.
    autotune : Set the level for a block of code or a function, in one thread.
    clear_autotune_cache : Delete the file the ``"max"`` level writes.

    Examples
    --------
    >>> import scorch
    >>> scorch.set_autotune("max")
    >>> scorch.get_autotune()
    'max'
    >>> scorch.set_autotune("off")
    """
    global _global_level
    _global_level = _validate_level(level)
    # Cached call plans carry this selector's verdict, so a policy change retires
    # them (scorch._core.plan.GENERATION).
    _plan_invalidate_all()


def get_autotune() -> str:
    """Return the autotune level in force in the calling thread.

    A level set by an active :class:`autotune` block or decorator in this thread
    takes precedence; otherwise the level set by :func:`set_autotune` is returned,
    or the one from the ``SCORCH_AUTOTUNE`` environment variable, or ``"off"``.

    Returns
    -------
    str
        ``"off"``, ``"analytic"``, ``"balanced"``, ``"max"`` or ``"learned"``.

    See Also
    --------
    set_autotune : Set the level for the process.
    autotune : Set the level for a block of code or a function, in one thread.

    Examples
    --------
    >>> import scorch
    >>> scorch.set_autotune("balanced")
    >>> with scorch.autotune("max"):
    ...     scorch.get_autotune()
    'max'
    >>> scorch.get_autotune()
    'balanced'
    >>> scorch.set_autotune("analytic")
    """
    return _current_level()


class autotune:
    """Set the autotune level for a block of code or a function, in one thread.

    Use it as a context manager, ``with scorch.autotune("max"): ...``, or as a
    decorator, ``@scorch.autotune("balanced")``, which runs every call of the
    function at that level. The level applies to the calling thread only and is
    restored on exit; blocks can be nested. The level set by :func:`set_autotune`
    for the process does not change. :func:`set_autotune` describes the levels.

    Parameters
    ----------
    level : str
        ``"off"``, ``"analytic"``, ``"balanced"``, ``"max"`` or ``"learned"``.
        Case and surrounding whitespace are ignored.

    Raises
    ------
    ValueError
        If ``level`` is a string that names no level.
    TypeError
        If ``level`` is not a string.

    See Also
    --------
    set_autotune : Set the level for the process.
    get_autotune : Read the level in force.

    Examples
    --------
    >>> import torch
    >>> import scorch
    >>> A = scorch.from_torch(
    ...     torch.tensor([[1., 0., 2.], [0., 3., 0.], [4., 0., 5.]]), "A"
    ... ).to_sparse("ds")
    >>> B = torch.randn(3, 128)
    >>> with scorch.autotune("off"):
    ...     C = scorch.matmul(A, B)
    >>> @scorch.autotune("balanced")
    ... def run(A, B):
    ...     return scorch.matmul(A, B)
    >>> tuple(run(A, B).shape)
    (3, 128)
    """

    def __init__(self, level: str):
        self.level = _validate_level(level)

    def __enter__(self):
        """Set the level for the calling thread.

        Returns
        -------
        autotune
            This object.
        """
        self._prev = getattr(_tls, "level", None)
        _tls.level = self.level
        _plan_invalidate_all()  # see set_autotune
        return self

    def __exit__(self, *exc):
        """Restore the calling thread's level from before ``__enter__``.

        Returns
        -------
        bool
            ``False``: an exception raised in the block propagates.
        """
        _tls.level = self._prev
        _plan_invalidate_all()
        return False

    def __call__(self, fn):
        """Wrap a function so that each of its calls runs at this level.

        Parameters
        ----------
        fn : callable
            The function to wrap.

        Returns
        -------
        callable
            A function with ``fn``'s name and docstring that enters ``autotune(level)``
            around each call.
        """
        level = self.level

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with autotune(level):  # fresh instance per call -> reentrant
                return fn(*args, **kwargs)

        return wrapper


# Degree floor for tile-j eligibility. Sits ABOVE the shapes where column-blocking
# loses to v2 — sparse-AE weights (deg~=0.01*out, ~41 for the widest stl10 layer)
# and ogbn-products (deg~52; its 2.5GB operand = ~100 LLC-panels, so the panel
# re-traffic swamps the recovered reuse) — and BELOW the graphs where it wins big
# (reddit deg~493, high-degree scattered deg>=199). This keeps AE/products/arxiv/
# small-GCN from even being probed; the probe is still the ultimate no-regression
# safety net for anything that slips through. Env-overridable for A/B.
_DEG_FLOOR = float(os.environ.get("SCORCH_TILING_DEG_FLOOR", "64"))

# Free-dim width at/above which tile-ijk (B width-panel relayout) joins the probe.
# Default 512 sits ABOVE every current scorch workload (GCN hidden dims 16-256, AE
# batch 256), so tile-ijk is provably inert on all of them and only ever enters the
# probe on the general-library wide-B regime. Env-overridable for A/B.
_NIJK_MIN = int(os.environ.get("SCORCH_TILING_NIJK_MIN", "512"))

_HAS_TILEJ = hasattr(_ops, "spmm_csr_float_tilej")
_INT32_MAX = 2**31 - 1
_HAS_TILEIJK = hasattr(_ops, "spmm_csr_float_tileijk")

# memo: signature -> ("v2", None) | ("tilej", Jc) | ("tileijk", (Nc, Jc))
_decision: dict = {}
_llc_bytes: Optional[int] = None


def query_llc() -> int:
    """Effective last-level cache in bytes, queried from the OS (NO hardcoded
    constant; env override wins). macOS: the P-cluster L2 (hw.perflevel0
    .l2cachesize) — on M5 that 16MB shared L2 is the binding cache for the SpMM
    (Apple does not expose the SLC). Linux: L3 from sysfs. Falls back to a safe
    default if the query fails."""
    global _llc_bytes
    if _llc_bytes is not None:
        return _llc_bytes
    env = os.environ.get("SCORCH_LLC_BYTES")
    if env:
        _llc_bytes = int(env)
        return _llc_bytes
    val = None
    try:
        if platform.system() == "Darwin":
            for key in ("hw.perflevel0.l2cachesize", "hw.l2cachesize"):
                try:
                    out = subprocess.check_output(
                        ["sysctl", "-n", key], stderr=subprocess.DEVNULL
                    ).strip()
                    if out:
                        val = int(out)
                        break
                except Exception:
                    continue
        else:  # Linux: largest cache level in sysfs (L3 if present)
            best = 0
            base = "/sys/devices/system/cpu/cpu0/cache"
            if os.path.isdir(base):
                for entry in os.listdir(base):
                    sz = os.path.join(base, entry, "size")
                    if os.path.isfile(sz):
                        s = open(sz).read().strip()
                        mult = (
                            1024
                            if s.endswith("K")
                            else (1024 * 1024 if s.endswith("M") else 1)
                        )
                        n = int(s.rstrip("KM")) * mult
                        best = max(best, n)
            val = best or None
    except Exception:
        val = None
    _llc_bytes = val or (
        16 * 1024 * 1024 if platform.system() == "Darwin" else 36 * 1024 * 1024
    )
    return _llc_bytes


def _panel_width(N: int, C: int) -> int:
    """Contraction-panel width Jc so a panel's B-rows (Jc*4N bytes) fit the LLC."""
    return max(256, int(C // (4 * N)))


def _ijk_params(N: int, M: int, J: int, C: int) -> Tuple[int, int]:
    """Free-dim strip width Nc and contraction-panel width Jc for tile-ijk, from
    the byte cost model the selector's rules were derived with. Nc is bounded so
    the cache-resident output panel Cp (M*Nc bytes) plus a B column-panel both fit
    the LLC; Jc then sizes the B panel to ~C. Nc is rounded down to a multiple of 16
    (SIMD width), floored at 16, and capped at N."""
    bpanel = min(float(J), C / (4.0 * 64))
    denom = 4.0 * (M + bpanel)
    nc = int(C / denom) if denom > 0 else N
    nc = max(16, (nc // 16) * 16)
    nc = min(N, nc)
    jc = min(J, max(256, int(C / (4.0 * max(1, nc)))))
    return nc, jc


def _level_arrays(a) -> Tuple[torch.Tensor, torch.Tensor]:
    """The CSR operand's (positions, coordinates) for a statistic that reads a row's columns
    in any order: as the caller gave them when the rows are not ordered
    (``SparseStorage._any_order``), so that choosing among kernels does not make the sorted
    copy only the column-panel kernels need. A row's positions are the same in both forms.
    """
    level = a.storage._any_order()[0][1]
    return level[0], level[1]


def _signature(a, N: int) -> tuple:
    """Cheap, content-stable key for the sparse operand + free dim. Samples a few
    indptr/indices entries so distinct matrices with equal (M,J,nnz) don't collide;
    stable across re-wrapped STensors of the same CSR (memo survives per-call
    re-wrapping in benchmarks/training loops)."""
    pos, crd = _level_arrays(a)
    nnz = int(crd.numel())
    M = int(pos.numel()) - 1
    J = int(a.shape[1])

    # sample without materializing: a couple of interior entries
    def s(t, i):
        n = t.numel()
        return int(t[i % n].item()) if n else 0

    sig = (
        M,
        J,
        nnz,
        N,
        s(pos, M // 3),
        s(pos, 2 * M // 3),
        s(crd, nnz // 3),
        s(crd, 2 * nnz // 3),
    )
    # Rows held as the caller gave them, not in ascending order: a tiled kernel pays for
    # sorting them (_sorted_operand), so the verdict is not the one for the same rows in order.
    return sig + (1,) if a.storage.unordered_levels else sig


_LOC_MIN = float(os.environ.get("SCORCH_TILING_LOC_MIN", "0.3"))
_LOC_NSAMP = 64


def _operand_over_cache(J: int, N: int, C: int) -> bool:
    """Does the dense operand overflow the last-level cache?

    The physics boundary both gates rest on -- if B fits in cache, streaming it costs
    nothing extra and no tiling can help. Split out because it needs no nnz, which
    lets ``is_candidate`` answer the 99% case (every GCN-small, autoencoder and
    attention shape) on two int operations, without the attribute chain and the pybind
    ``numel()`` call that reading nnz off the index arrays costs."""
    if not _HAS_TILEJ:
        return False
    return J * 4 * N > C


def _eligible(J: int, nnz: int, N: int, C: int) -> bool:
    """Cheap O(1) pre-filter: tile-j can only beat v2 when B thrashes the LLC
    (operand > C) AND there is enough per-column reuse (degree) to recover more
    than the panel re-traffic costs (thrash-and-tile). Degree alone can't tell a
    well-ordered high-degree matrix (FEM) from a scattered one — that needs the
    locality proxy (_scattered), applied only after this passes. The level gate
    (off) is applied by the callers (is_candidate / maybe_dispatch) before here."""
    return _operand_over_cache(J, N, C) and _degree_pays(J, nnz, N, C)


def _degree_pays(J: int, nnz: int, N: int, C: int) -> bool:
    """The nnz-dependent half of the analytic gate: is there enough per-column reuse
    (degree) to recover more than the panel re-traffic costs?

    Assumes the operand-over-cache boundary has already passed, so a caller that
    tested it -- ``is_candidate`` does, to avoid reading nnz on the 99% that fail --
    is not made to test it twice."""
    return nnz / max(1, J) > max(_DEG_FLOOR, 2.0 * (J * 4 * N) / C)


def _locality_ratio(a, J: int) -> float:
    """Cheap sampled LOCALITY proxy in [0,1] (stands in for the O(nnz) wavefront W*).
    A row whose columns ascend has its column span crd[last]-crd[first] in O(1); a row
    held in another order (``SparseStorage.unordered_levels``) has it as its largest
    column less its smallest, read over the sampled rows' entries. The mean span/J over
    ~64 sampled rows is ~1 for a scattered matrix (reddit 0.95, random 0.99) and ~0 for
    a well-ordered/banded one (FEM cant 0.008, band 0.001). This is BOTH the analytic gate
    (_scattered) and a learned-model feature. Uses a private RNG so it never perturbs
    global torch RNG."""
    pos, crd = _level_arrays(a)
    M = int(pos.numel()) - 1
    if M <= 0:
        return 0.0
    n = min(_LOC_NSAMP, M)
    g = torch.Generator().manual_seed(0)
    ridx = torch.randint(0, M, (n,), generator=g)
    b = pos[ridx].to(torch.long)
    e = pos[ridx + 1].to(torch.long)
    nz = e > b
    if not bool(nz.any()):
        return 0.0
    b = b[nz]
    e = e[nz]
    if a.storage.unordered_levels:
        lengths = e - b
        rows = torch.repeat_interleave(torch.arange(lengths.numel()), lengths)
        first = torch.repeat_interleave(b, lengths)
        within = torch.arange(int(lengths.sum())) - torch.repeat_interleave(
            lengths.cumsum(0) - lengths, lengths
        )
        cols = crd[first + within].to(torch.long)
        high = torch.full((lengths.numel(),), -1, dtype=torch.long)
        low = torch.full((lengths.numel(),), torch.iinfo(torch.long).max)
        high = high.scatter_reduce(0, rows, cols, "amax")
        low = low.scatter_reduce(0, rows, cols, "amin")
        span = (high - low).float().mean().item()
    else:
        span = (crd[e - 1].to(torch.long) - crd[b].to(torch.long)).float().mean().item()
    return float(span / max(1, J))


def _scattered(a, J: int) -> bool:
    """tile-j's cross-row B-reuse only exists when access is scattered; this keeps
    FEM/banded matrices (where v2 already streams the band from cache) off the
    tile-j path. The analytic/balanced/max locality gate; learned relaxes it."""
    return _locality_ratio(a, J) > _LOC_MIN


def is_candidate(a, b, level: Optional[str] = None) -> bool:
    """Cheapest possible O(1) pre-gate, called by ops.matmul BEFORE building the
    dispatch closure — so an ineligible shape (all GCN-small/AE/FEM/arxiv) pays
    only a few int comparisons and returns to the byte-identical v2 path with no
    closure, no dict, no signature. This is what makes the wiring provably neutral
    on everything the selector does not touch. Level 'off' short-circuits here so
    the disabled path is the cheapest of all."""
    if not _HAS_TILEJ:
        return False
    if level is None:
        level = _current_level()
    if level == "off":
        return False
    if b.dim() != 2:
        return False
    J = int(a.shape[1])
    N = int(b.shape[1])
    C = query_llc()
    # Answer the 99% here, BEFORE touching an index array: both gates below start with
    # this same test, and nnz is only needed if it passes. Reading nnz costs an
    # attribute chain plus a pybind numel() call -- about a quarter of this function --
    # and every GCN-small / AE / attention shape fails on the two int operations above
    # it. The gates re-test the boundary because maybe_dispatch also calls them with
    # nnz already in hand for the signature.
    if not _operand_over_cache(J, N, C):
        return False
    # learned widens the gate (operand>C only) ONLY when opted-in (SCORCH_AUTOTUNE_WIDEN=1)
    # AND a per-machine model is loaded. DEFAULT: learned uses the analytic gate (no
    # widening) and only improves the within-gate pick.
    return _gate_past_cache(J, N, C, int(_level_arrays(a)[1].numel()), level)


def _gate_past_cache(J: int, N: int, C: int, nnz: int, level: str) -> bool:
    # learned widens the gate (operand>C only) ONLY when opted-in (SCORCH_AUTOTUNE_WIDEN=1)
    # AND a per-machine model is loaded. DEFAULT: learned uses the analytic gate (no
    # widening) and only improves the within-gate pick.
    if level == "learned" and _LEARNED_WIDEN and _load_learned_model() is not None:
        return _eligible_learned(J, N, C)
    return _degree_pays(J, nnz, N, C)


def shape_is_candidate(J: int, N: int, nnz: int) -> bool:
    """``is_candidate`` for a product given as integers: ``J`` contraction columns, ``N``
    free columns, ``nnz`` nonzeros, at the current level. The C entry point's question
    before it makes a torch CSR operand's float32 product itself (csrc/planned_matmul.h,
    planned_matmul_torch_ordinary): only a product the gate declines is one ``ops.matmul``
    would hand straight to v2."""
    if not _HAS_TILEJ:
        return False
    level = _current_level()
    if level == "off":
        return False
    C = query_llc()
    if not _operand_over_cache(J, N, C):
        return False
    return _gate_past_cache(J, N, C, nnz, level)


def decided(a, n: int, level: Optional[str] = None, baseline_tag: str = "v2"):
    """The winner this selector has already memoized for ``a @ B`` at free dim ``n``
    against baseline ``baseline_tag``, as ``(kind, param)``, or ``None`` if it has
    not decided one.

    A read of the memo, never a decision: no gate, no probe, no cost model, no
    write. ``ops.matmul`` uses it to hand the memoized verdict to a call plan
    (plan.py), so a planned call runs exactly the kernel the selector chose for
    that shape — including its measured panel widths — without consulting the
    selector again. ``None`` covers every case where the ordinary path would have
    run v2: level off, an ineligible shape, or a first call whose probe has not
    landed yet."""
    if not _HAS_TILEJ:
        return None
    if level is None:
        level = _current_level()
    if level == "off":
        return None
    return _decision.get((_signature(a, int(n)), level, baseline_tag))


def _sorted_operand(a, timed: bool) -> Tuple[list, torch.Tensor]:
    """A's index arrays and values for a tiled kernel, which finds a panel's part of a row by
    binary search and so needs each row's columns in ascending order.

    A storage holding rows as the caller gave them, unique and not ordered
    (``SparseStorage.unordered_levels``), sorts them the first time they are read this way
    and keeps the sorted copy. A candidate ``timed`` against v2 instead sorts a fresh copy on
    every call it times: v2 reads the rows as given, and an operand built afresh for every
    call (a TopK sparse autoencoder's latents, say) pays the sort on every call it is served
    by a tiled kernel. So the sort is part of the tiled side's measured time, and a verdict
    made on such an operand is memoized apart from one made on rows in order (``_signature``).
    """
    if timed and a.storage.unordered_levels:
        modes, values = a.storage._any_order()
        modes, values = _canonical_storage(a.storage.layout, modes, values)
        return [list(arrays) for arrays in modes], values
    # The detached values (_raw_values): native code never reads the tensor autograd
    # tracks for an STensor's values (stensor_grad).
    return a._native_mode_indices(), a._raw_values


def _tilej_args(a, b, result_shape, Jc, nthreads, timed: bool = False):
    a_modes, a_values = _sorted_operand(a, timed)
    return [
        result_shape,
        a.shape,
        a_modes,
        a_values,
        b.shape,
        b._native_mode_indices(),
        b._raw_values,
        Jc,
        nthreads,
    ]


def _tileijk_args(a, b, result_shape, Nc, Jc, nthreads, timed: bool = False):
    a_modes, a_values = _sorted_operand(a, timed)
    return [
        result_shape,
        a.shape,
        a_modes,
        a_values,
        b.shape,
        b._native_mode_indices(),
        b._raw_values,
        Nc,
        Jc,
        nthreads,
    ]


def _compiler_structural_name(field: str, value: object) -> str:
    """Validate one user-provided tensor or logical-index name."""
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _positive_tuner_width(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _unique_tuner_widths(name: str, values: Iterable[int]) -> Tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of positive integers")
    try:
        candidates = tuple(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of positive integers") from exc
    if not candidates:
        raise ValueError(f"{name} must contain at least one width")

    widths = []
    seen = set()
    for value in candidates:
        width = _positive_tuner_width(f"{name} entry", value)
        if width not in seen:
            seen.add(width)
            widths.append(width)
    return tuple(widths)


def compiler_schedule_search_space(
    nc_values: Iterable[int],
    jc_values: Iterable[int],
    *,
    panel_var: str,
    free_var: str,
) -> Tuple[tuple, ...]:
    """List tiled schedules for a sparse x dense product, as choices for a tuner.

    Returns every combination of a strip width ``Nc`` from ``nc_values``, a panel
    width ``Jc`` from ``jc_values``, a scope for packing the dense operand
    (``panel_var`` or ``free_var``) and an accumulation mode (``"direct"`` into the
    result, or ``"heap"`` through a heap-allocated tile of the result). Each choice
    is a tuple ``("tileijk", (Nc, Jc, scope_var, accum))`` that
    :func:`schedule_from_tuner_choice` turns into a :class:`Schedule`.

    These schedules are for the generated kernel. The tiling selector that
    ``scorch.matmul`` uses (:func:`set_autotune`) does not read them, and they do
    not touch its cache or its cost model.

    Parameters
    ----------
    nc_values : iterable of int
        Positive strip widths for the dense operand's columns. Repeated widths are
        removed, keeping the first occurrence.
    jc_values : iterable of int
        Positive panel widths for the contracted index. Repeated widths are removed.
    panel_var : str
        Name of the contracted index, for example ``"j"`` in ``"ij,jk->ik"``.
    free_var : str
        Name of the dense operand's column index, for example ``"k"``. Must differ
        from ``panel_var``.

    Returns
    -------
    tuple of tuple
        The choices, ``len(nc_values) * len(jc_values) * 4`` of them.

    Raises
    ------
    TypeError
        If a name is not a string or a width is not an integer.
    ValueError
        If a name is empty, the two names are equal, a list of widths is empty, or a
        width is not positive.

    Examples
    --------
    >>> import scorch
    >>> space = scorch.compiler_schedule_search_space(
    ...     [32, 64], [128], panel_var="j", free_var="k"
    ... )
    >>> len(space)
    8
    >>> space[0]
    ('tileijk', (32, 128, 'j', 'direct'))
    """
    panel_var = _compiler_structural_name("panel_var", panel_var)
    free_var = _compiler_structural_name("free_var", free_var)
    if panel_var == free_var:
        raise ValueError("panel_var and free_var must name distinct index variables")

    ncs = _unique_tuner_widths("nc_values", nc_values)
    jcs = _unique_tuner_widths("jc_values", jc_values)
    return tuple(
        ("tileijk", (nc, jc, scope_var, accum))
        for nc in ncs
        for jc in jcs
        for scope_var in (panel_var, free_var)
        for accum in ("direct", "heap")
    )


def schedule_from_tuner_choice(
    choice: tuple,
    *,
    row_var: str,
    panel_var: str,
    free_var: str,
    packed_operand: str,
) -> Optional[Schedule]:
    """Turn a tuner choice into a :class:`Schedule` for the generated kernel.

    A choice ``("tileijk", (Nc, Jc, scope_var, accum))``, as listed by
    :func:`compiler_schedule_search_space`, becomes a schedule with loop order
    ``row_var``, ``panel_var``, ``free_var``, parallel over ``row_var``, that tiles
    ``free_var`` by ``Nc`` (outermost) and ``panel_var`` by ``Jc``, and packs the
    operand ``packed_operand`` into strips ``Nc`` wide. The short form
    ``("tileijk", (Nc, Jc))`` means ``scope_var=panel_var`` and ``accum="direct"``.
    The choices ``("v2", None)`` and ``("tilej", Jc)`` name kernels of the tiling
    selector that have no schedule here; they return ``None``. The tiling selector
    that ``scorch.matmul`` uses does not call this function.

    Parameters
    ----------
    choice : tuple
        ``(kind, parameter)`` with ``kind`` one of ``"v2"``, ``"tilej"`` or
        ``"tileijk"``.
    row_var : str
        Name of the result's row index, for example ``"i"``.
    panel_var : str
        Name of the contracted index, for example ``"j"``.
    free_var : str
        Name of the dense operand's column index, for example ``"k"``.
    packed_operand : str
        Name of the tensor whose strips are packed: the dense operand.

    Returns
    -------
    Schedule or None
        The schedule, or ``None`` for a ``"v2"`` or ``"tilej"`` choice.

    Raises
    ------
    TypeError
        If ``choice`` or one of its fields has the wrong type.
    ValueError
        If the names are not distinct, ``kind`` is unknown, or a width, scope or
        accumulation mode is invalid.

    Examples
    --------
    >>> import scorch
    >>> choice = ("tileijk", (32, 128, "j", "direct"))
    >>> schedule = scorch.schedule_from_tuner_choice(
    ...     choice, row_var="i", panel_var="j", free_var="k", packed_operand="B"
    ... )
    >>> type(schedule).__name__
    'Schedule'
    >>> print(scorch.schedule_from_tuner_choice(
    ...     ("v2", None), row_var="i", panel_var="j", free_var="k", packed_operand="B"
    ... ))
    None
    """
    structural_names = {
        "row_var": row_var,
        "panel_var": panel_var,
        "free_var": free_var,
        "packed_operand": packed_operand,
    }
    for field, value in structural_names.items():
        _compiler_structural_name(field, value)
    index_names = (row_var, panel_var, free_var)
    if len(set(index_names)) != len(index_names):
        raise ValueError("row_var, panel_var, and free_var must be distinct")

    if not isinstance(choice, tuple):
        raise TypeError("tuner choice must be a (kind, parameter) tuple")
    if len(choice) != 2:
        raise ValueError("tuner choice must contain exactly (kind, parameter)")

    kind, parameter = choice
    if not isinstance(kind, str):
        raise TypeError("tuner choice kind must be a string")
    if kind not in ("v2", "tilej", "tileijk"):
        raise ValueError(
            "unknown tuner choice kind "
            f"{kind!r}; expected 'v2', 'tilej', or 'tileijk'"
        )

    if kind == "v2":
        if parameter is not None:
            raise ValueError("normalized 'v2' choice must use parameter None")
        return None

    if kind == "tilej":
        _positive_tuner_width("tilej Jc", parameter)
        return None

    if not isinstance(parameter, tuple):
        raise TypeError(
            "normalized 'tileijk' parameter must be an "
            "(Nc, Jc) or (Nc, Jc, scope_var, accum) tuple"
        )
    if len(parameter) not in (2, 4):
        raise ValueError(
            "normalized 'tileijk' parameter must contain exactly (Nc, Jc) or "
            "(Nc, Jc, scope_var, accum)"
        )
    nc = _positive_tuner_width("tileijk Nc", parameter[0])
    jc = _positive_tuner_width("tileijk Jc", parameter[1])
    scope_var = panel_var
    accum = "direct"
    if len(parameter) == 4:
        scope_var = _compiler_structural_name("tileijk scope_var", parameter[2])
        if scope_var not in (panel_var, free_var):
            raise ValueError(
                "tileijk scope_var must name the supplied panel_var or free_var"
            )
        accum = parameter[3]
        if not isinstance(accum, str):
            raise TypeError("tileijk accum must be a string")
        if accum not in ("direct", "heap"):
            raise ValueError("tileijk accum must be 'direct' or 'heap'")

    return Schedule(
        loop_order=(row_var, panel_var, free_var),
        tiles=(
            TileSpec(
                free_var,
                nc,
                placement="outermost",
                accum=accum,
                unroll=False,
            ),
            TileSpec(
                panel_var,
                jc,
                placement=f"child_of:{free_var}_out",
                kind="panel",
                accum="direct",
            ),
        ),
        relayout=RelayoutSpec(
            operand=packed_operand,
            pack_var=free_var,
            strip_width=nc,
            scope_var=scope_var,
        ),
        tag="tuner-tileijk",
        parallel_loop=row_var,
    )


def _dispatch_decision(a, b, result_shape, kind, param, nt, epilogue=None):
    """Run the memoized winner. Returns (result, True) for a tiled kernel or
    None (== "use the caller's byte-identical baseline path") for kind 'v2'.

    ``result`` is the native result object, or whatever ``epilogue`` returns when
    the caller supplied one."""
    if kind == "tilej":
        out = _ops.spmm_csr_float_tilej(*_tilej_args(a, b, result_shape, param, nt))
    elif kind == "tileijk":
        Nc, Jc = param
        out = _ops.spmm_csr_float_tileijk(
            *_tileijk_args(a, b, result_shape, Nc, Jc, nt)
        )
    else:
        return None  # v2
    return (out if epilogue is None else epilogue(out)), True


def _jc_ladder(base: int) -> list:
    """Coarse tile-j panel-width ladder {base, base/2, base/4, base/8} for the
    balanced/max probe (see tilej_width_never_tuned). A COARSE ladder captures ~the
    entire width win; a fine sweep buys ~0.2% for ~10x the search. Clamp each rung
    >=16 (SIMD floor) and dedup so a small base doesn't emit collapsed duplicates.
    Real structured/power-law matrices sit at base (~0.92-1.0 of best); the smaller
    rungs exist to grab the uniform-random (appu-like) tail where base overshoots."""
    out, seen = [], set()
    for d in (1, 2, 4, 8):
        jc = max(16, base // d)
        if jc not in seen:
            seen.add(jc)
            out.append(jc)
    return out


# ---------------------------------------------------------------------------
# Persistent autotune cache (the "max" level): pay the probe once EVER per
# machine. JSON at $XDG_CACHE_HOME/scorch/autotune.json, keyed machine_id -> sig
# -> [kind, param]. Best-effort: any I/O error degrades silently to in-memory.
# Invalidation = version bump (whole file) or machine mismatch (keyed out).
# ---------------------------------------------------------------------------
_CACHE_VERSION = 1
_cache_loaded = False
_persist_cache: Optional[dict] = None
# The host's fixed facts, read once, and the last id with the LLC it hashed.
_host_facts: Optional[str] = None
_machine_id_val: Optional[Tuple[int, str]] = None


def _cache_path() -> Optional[str]:
    env = os.environ.get("SCORCH_AUTOTUNE_CACHE")
    if env == "0":
        return None  # disabled
    if env:
        return env
    if platform.system() == "Windows":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache"
        )
    return os.path.join(base, "scorch", "autotune.json")


def _machine_id() -> str:
    """Stable per-machine fingerprint so a cache built on one host is never
    applied on another (system + arch + CPU brand + core count + LLC bytes).

    The LLC is the one in force now, ``query_llc()``: the SCORCH_LLC_BYTES override,
    a value a test set, or the OS query. Verdicts and models found under one LLC so
    stay apart from those of another, whichever the process looked up first. The
    host's facts cannot change in a process and are read once; the id is hashed
    again only when the LLC differs from the one it last hashed."""
    global _host_facts, _machine_id_val
    llc = query_llc()
    last = _machine_id_val
    if last is not None and last[0] == llc:
        return last[1]
    if _host_facts is None:
        brand = ""
        try:
            if platform.system() == "Darwin":
                brand = (
                    subprocess.check_output(
                        ["sysctl", "-n", "machdep.cpu.brand_string"],
                        stderr=subprocess.DEVNULL,
                    )
                    .decode()
                    .strip()
                )
            elif platform.system() == "Linux" and os.path.isfile("/proc/cpuinfo"):
                with open("/proc/cpuinfo") as f:
                    for line in f:
                        if line.lower().startswith("model name"):
                            brand = line.split(":", 1)[1].strip()
                            break
        except Exception:
            brand = ""
        _host_facts = "|".join(
            (platform.system(), platform.machine(), brand, str(os.cpu_count()))
        )
    mid = hashlib.sha1(f"{_host_facts}|{llc}".encode()).hexdigest()[:16]
    _machine_id_val = (llc, mid)
    return mid


def _load_persist_cache() -> dict:
    global _cache_loaded, _persist_cache
    if _cache_loaded and _persist_cache is not None:
        return _persist_cache
    _cache_loaded = True
    _persist_cache = {}
    path = _cache_path()
    if not path or not os.path.isfile(path):
        return _persist_cache
    try:
        with open(path) as f:
            data = json.load(f)
        # Invalidate the whole file on a version bump.
        if isinstance(data, dict) and data.get("version") == _CACHE_VERSION:
            ent = data.get("entries")
            if isinstance(ent, dict):
                _persist_cache = ent
    except Exception:
        _persist_cache = {}
    return _persist_cache


def _sig_key(sig: tuple, baseline_tag: str = "v2") -> str:
    """Persistent-cache key for a shape signature under one baseline.

    The default baseline keeps its historical unprefixed key, so a cache written
    before other baselines existed stays readable."""
    key = ",".join(str(x) for x in sig)
    return key if baseline_tag == "v2" else f"{baseline_tag}|{key}"


def _persist_get(sig: tuple, baseline_tag: str = "v2"):
    """Return a cached (kind, param) for this machine+signature+baseline, or None."""
    entry = (
        _load_persist_cache().get(_machine_id(), {}).get(_sig_key(sig, baseline_tag))
    )
    if entry is None:
        return None
    kind, param = entry[0], entry[1]
    if kind == "tileijk" and isinstance(param, list):
        param = tuple(param)  # JSON list -> (Nc, Jc)
    return (kind, param)


def _persist_put(sig: tuple, kind: str, param, baseline_tag: str = "v2") -> None:
    """Record a measured winner. Atomic (temp + os.replace), best-effort."""
    path = _cache_path()
    if not path:
        return
    cache = _load_persist_cache()
    stored = list(param) if isinstance(param, tuple) else param
    cache.setdefault(_machine_id(), {})[_sig_key(sig, baseline_tag)] = [kind, stored]
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump({"version": _CACHE_VERSION, "entries": cache}, f)
        os.replace(tmp, path)
    except Exception:
        pass  # never let a cache write break a matmul


def clear_autotune_cache() -> None:
    """Delete the file of kernel choices that the ``"max"`` autotune level writes.

    The ``"max"`` level stores the kernel it chose for each shape in a JSON file,
    keyed by machine, so that later processes do not time the kernels again. The file
    is ``$XDG_CACHE_HOME/scorch/autotune.json`` (``~/.cache/scorch/autotune.json``
    when ``XDG_CACHE_HOME`` is unset), or the path in the ``SCORCH_AUTOTUNE_CACHE``
    environment variable. This function deletes the file and the copy read into
    memory. Choices already made in this process stay in memory and are reused; a
    shape not yet seen in this process, and every shape in a new process, is timed
    again. Compiled kernels are not affected.

    A missing file is not an error, and other errors from the deletion are ignored.

    Returns
    -------
    None

    See Also
    --------
    set_autotune : Select the ``"max"`` level.

    Examples
    --------
    >>> import scorch
    >>> scorch.clear_autotune_cache()
    """
    global _persist_cache, _cache_loaded
    _persist_cache = {}
    _cache_loaded = True
    _plan_invalidate_all()  # see set_autotune
    path = _cache_path()
    if path:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except Exception:
            pass


def _ijk_beats_tilej_bytes(N, M, J, nnz, Jc_tj, Nc, C):
    """Analytic-level tiebreak (no probe): predicted DRAM bytes for tile-ijk (INCLUDING
    the one-shot O(J*N) relayout: read B + write the relaid strips) vs tile-j (which
    re-streams C P=ceil(J/Jc) times, so ~N^2), by the byte model the selector's rules
    were derived with; used by the analytic level, which does not probe."""
    BN = 4.0 * N
    Cwr = M * BN
    A = 8.0 * nnz
    P = max(1, -(-J // max(1, Jc_tj)))  # ceil(J / Jc_tj)
    tj = J * BN + P * 2 * Cwr + A + P * M * 4
    nk = max(1, -(-N // max(1, Nc)))  # ceil(N / Nc)
    ijk = J * BN + Cwr + A * nk + 2 * J * BN  # compute + relayout
    return ijk < tj


# ---------------------------------------------------------------------------
# Learned level: an offline-trained gradient-boosted cost model predicts each
# candidate's runtime in O(1); we argmin over the SAME probe candidate set with a v2
# floor. Falls back to analytic when no per-machine model is present. The features,
# the candidate list, the decision functions and the tree walker here are the only
# definitions: bench/autotune/ (collect, train) imports them, so the model is trained
# on the features and evaluated by the decisions the runtime uses.
# ---------------------------------------------------------------------------

# Feature vector order (a candidate row). All quantities are cheap / inference-
# computable from CSR metadata + a fixed-size sample; no O(nnz) wavefront.
_FEATURES = (
    "f_log_degree",
    "f_locality",
    "f_degree_cv",
    "f_log2_N",
    "f_thrash",
    "f_log_nnz",
    "f_log_M",
    "f_log_J",
    "f_log_operand",
    "f_log_output",
    "f_is_tilej",
    "f_is_tileijk",
    "f_jc_frac",
    "f_log_P",
    "f_log_nk",
    "f_log_cand_bytes",
    "f_cand_over_output",
)

_LEARNED_MARGIN = float(os.environ.get("SCORCH_AUTOTUNE_MARGIN", "0.03"))
# Confirming a tiled pick against v2 is now unconditional at every non-probing level
# (see maybe_dispatch), so this is the ESCAPE HATCH rather than the opt-in it used to
# be: SCORCH_AUTOTUNE_CONFIRM=0 restores the old unmeasured behaviour, which is what
# the confirm's one-time cost is measured against.
_CONFIRM_TILED = os.environ.get("SCORCH_AUTOTUNE_CONFIRM", "1") != "0"
# Retained so existing callers and tests that force confirming on keep working; it no
# longer changes behaviour, because analytic and learned always confirm.
_LEARNED_CONFIRM = os.environ.get("SCORCH_AUTOTUNE_CONFIRM", "0") == "1"
_CV_NSAMP = int(os.environ.get("SCORCH_TILING_CV_NSAMP", "4096"))
# Gate policy for learned. DEFAULT = WIDEN (operand>C only, relax degree+locality).
# The data showed keep-gate (analytic gate) is NOT worth it -- it barely beats analytic
# on an Apple M5 Max (0.917 vs 0.876) and LOSES on an Intel Core i9-14900K (0.873 vs
# 0.879) -- because analytic's DEG_FLOOR=64 EXCLUDES mid-degree scattered matrices (deg
# 16-64) where tiling genuinely wins (scatter_deg50: tile-j 1.7x over v2). Widening
# catches those analytic false-negatives; a tiled pick in the widened-only region
# (operand>C but analytic gate rejects) is CONFIRMED vs v2 (keep the faster) -> provably
# no-regression there. The analytic-eligible region used to be exempt from that confirm,
# on the theory that the model plus its v2 floor was reliable inside the gate; a
# 236-cell grid showed it is not (inline_1 at N=512 passes the ordinary gate and the
# model still shipped 0.385x of untiled), so the confirm is now unconditional. Result:
# 0.972 (Apple M5 Max) / 0.977 (Intel Core i9-14900K) of oracle vs analytic 0.876/0.879.
# SCORCH_AUTOTUNE_WIDEN=0 reverts to the analytic gate.
_LEARNED_WIDEN = os.environ.get("SCORCH_AUTOTUNE_WIDEN", "1") == "1"


def _cand_bytes(kind, M, J, nnz, N, Jc, Nc) -> float:
    """Predicted DRAM bytes for a candidate (mirrors tiling's byte model; a model
    feature, so the tree can reproduce the analytic decision and learn the residual)."""
    BN = 4.0 * N
    Cwr = M * BN
    A = 8.0 * nnz
    if kind == "tilej":
        P = max(1, -(-int(J) // max(1, int(Jc))))
        return J * BN + P * 2 * Cwr + A + P * M * 4
    if kind == "tileijk":
        nk = max(1, -(-int(N) // max(1, int(Nc))))
        return J * BN + Cwr + A * nk + 2 * J * BN
    return J * BN + Cwr + A  # v2


def _featurize(M, J, nnz, N, C, locality, degree_cv, kind, Jc, Nc):
    """Canonical feature vector (order == _FEATURES) for one candidate. Pure function
    of cheap inputs; imported by the offline trainer so train==serve by construction."""
    Jf = max(1.0, float(J))
    Nf = max(1.0, float(N))
    Mf = max(1.0, float(M))
    nnzf = max(1.0, float(nnz))
    degree = nnzf / Jf
    operand = Jf * 4.0 * Nf
    output = Mf * 4.0 * Nf
    cb = max(1.0, _cand_bytes(kind, Mf, Jf, nnzf, Nf, Jc, Nc))
    P = max(1, -(-int(J) // max(1, int(Jc)))) if kind == "tilej" else 0
    nk = max(1, -(-int(N) // max(1, int(Nc)))) if kind == "tileijk" else 0
    return [
        math.log(max(1e-6, degree)),
        float(locality),
        float(degree_cv),
        math.log2(Nf),
        operand / C,
        math.log(nnzf),
        math.log(Mf),
        math.log(Jf),
        math.log(max(1.0, operand)),
        math.log(output),
        float(kind == "tilej"),
        float(kind == "tileijk"),
        float(Jc) / Jf,
        math.log1p(P),
        math.log1p(nk),
        math.log(cb),
        cb / output,
    ]


def _build_stacked(spec: dict) -> dict:
    """Per-tree JSON -> stacked padded (T, maxnodes) numpy arrays for the fast walker."""
    trees = spec["trees"]
    T = len(trees)
    maxn = max(len(t["feature"]) for t in trees)
    feat = np.zeros((T, maxn), dtype=np.int64)
    thr = np.zeros((T, maxn), dtype=np.float64)
    left = np.zeros((T, maxn), dtype=np.int64)
    right = np.zeros((T, maxn), dtype=np.int64)
    val = np.zeros((T, maxn), dtype=np.float64)
    maxdepth = 0
    for i, t in enumerate(trees):
        n = len(t["feature"])
        feat[i, :n] = t["feature"]
        thr[i, :n] = t["threshold"]
        left[i, :n] = t["left"]
        right[i, :n] = t["right"]
        val[i, :n] = t["value"]
        d = 0
        stack = [(0, 0)]
        while stack:
            node, dd = stack.pop()
            if t["left"][node] == -1:
                d = max(d, dd)
            else:
                stack.append((t["left"][node], dd + 1))
                stack.append((t["right"][node], dd + 1))
        maxdepth = max(maxdepth, d)
    return dict(
        T=T,
        feat=feat,
        thr=thr,
        left=left,
        right=right,
        val=val,
        init=float(spec["init"]),
        lr=float(spec["learning_rate"]),
        maxdepth=maxdepth,
        feature_names=list(spec["feature_names"]),
    )


def _walker_predict(stacked: dict, X) -> "np.ndarray":
    """FAST pure-numpy GBT inference (== sklearn.predict). Level-synchronous over a
    (K candidates x T trees) node-index matrix: only `maxdepth` python iterations,
    each a few numpy ops on a K*T array (~50-200us for K~7, T~400). Memoized per
    signature upstream, so this is a first-call-only cost.

    X is cast to float32 BEFORE the threshold compares: sklearn's decision trees store
    X as float32 internally, so a float64 compare near a split boundary would take a
    different branch and desync the walker from sklearn.predict (the export we ship)."""
    X = np.asarray(X, dtype=np.float32)
    K = X.shape[0]
    T = stacked["T"]
    feat = stacked["feat"]
    thr = stacked["thr"]
    left = stacked["left"]
    right = stacked["right"]
    val = stacked["val"]
    trange = np.arange(T)[None, :]
    krange = np.arange(K)[:, None]
    state = np.zeros((K, T), dtype=np.int64)
    for _ in range(stacked["maxdepth"]):
        nf = feat[trange, state]
        nthr = thr[trange, state]
        safe_nf = np.where(nf >= 0, nf, 0)
        xval = X[krange, safe_nf]
        goleft = xval <= nthr
        nxt = np.where(goleft, left[trange, state], right[trange, state])
        state = np.where(nf < 0, state, nxt)
    return stacked["init"] + stacked["lr"] * val[trange, state].sum(axis=1)


# --- per-machine model loading (lazy, machine-keyed; env override -> cache dir -> None)
_LEARNED_VERSION = 1
_learned_loaded = False
_learned_model: Optional[dict] = None
_learned_llc: Optional[int] = None  # the LLC the loaded model's machine id hashed


def _user_cache_dir() -> str:
    if platform.system() == "Windows":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache"
        )
    return os.path.join(base, "scorch")


def _learned_model_file(machine_id: str) -> str:
    """Where the model for ``machine_id`` is installed: one file per machine in the
    user's cache directory. ``bench/autotune/autotune.py train`` writes here by
    default, so the trainer and this loader name the file the same way."""
    return os.path.join(_user_cache_dir(), f"autotune_model_{machine_id}.json")


def _learned_model_path() -> Optional[str]:
    """The model file the learned level reads: ``$SCORCH_AUTOTUNE_MODEL`` if it is set
    (``0`` disables the level's model), else this machine's file in the user's cache
    directory if it exists, else None. The package never looks inside its own source
    tree, so an installed copy and a checkout find the same file."""
    env = os.environ.get("SCORCH_AUTOTUNE_MODEL")
    if env == "0":
        return None  # learned disabled -> analytic fallback
    if env:
        return env  # explicit override
    cand = _learned_model_file(_machine_id())
    if os.path.isfile(cand):
        return cand
    return None


def _load_learned_model() -> Optional[dict]:
    """The stacked model for THIS machine, or None (-> analytic fallback). Cached.
    Rejected on version bump, machine mismatch, or feature-schema drift.

    The model is found and checked by the machine id, which hashes the LLC in force
    (``_machine_id``), so the cache holds the answer for one LLC and a call under
    another loads again. The check reads ``_llc_bytes`` itself: this runs on every
    call at the learned level, and a call of ``query_llc()`` would cost more than the
    flag test it sits beside."""
    global _learned_loaded, _learned_model, _learned_llc
    if _learned_loaded and _learned_llc == _llc_bytes:
        return _learned_model
    _learned_loaded = True
    _learned_llc = query_llc()
    _learned_model = None
    path = _learned_model_path()
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            spec = json.load(f)
        if (
            spec.get("version") != _LEARNED_VERSION
            or spec.get("machine_id") != _machine_id()
            or list(spec.get("feature_names", [])) != list(_FEATURES)
        ):
            return None
        _learned_model = _build_stacked(spec)
    except Exception:
        _learned_model = None  # any error -> silent analytic fallback
    return _learned_model


def _reset_learned_model_cache() -> None:
    """Force the next _load_learned_model() to re-read from disk (tests / retrain)."""
    global _learned_loaded, _learned_model, _learned_llc
    _learned_loaded = False
    _learned_model = None
    _learned_llc = None


def _degree_cv(a) -> float:
    """Degree-skew std/mean over ~4096 sampled rows (the discriminator between
    power-law skewed graphs -- large Jc fine -- and uniform-random -- small Jc).
    Private RNG; O(sample) from indptr, never O(nnz)."""
    pos = _level_arrays(a)[0]
    M = int(pos.numel()) - 1
    if M <= 0:
        return 0.0
    n = min(_CV_NSAMP, M)
    g = torch.Generator().manual_seed(1)
    ridx = torch.randint(0, M, (n,), generator=g)
    degs = (pos[ridx + 1].to(torch.long) - pos[ridx].to(torch.long)).float()
    m = degs.mean().item()
    if m <= 0:
        return 0.0
    return float(degs.std(unbiased=False).item() / m)


def _eligible_learned(J: int, N: int, C: int) -> bool:
    """Widened gate for the learned level: keep ONLY the operand>C prefilter (the
    physics boundary -- B fits cache => no tiling helps -- and the cost boundary --
    operand>C => a >=16-36MB B-stream => a matmul big enough to absorb the O(1)
    prediction). Relax the degree floor + locality pre-exclusion; the model + v2 floor
    route the newly-admitted products/arxiv/FEM/banded shapes. Every sub-ms GCN-small/
    AE/attention shape fails operand>C at int-comparison cost => byte-neutral 99%."""
    return _operand_over_cache(J, N, C)


def _ijk_candidate(M: int, J: int, N: int, C: int) -> Optional[Tuple[int, int]]:
    """tile-ijk's ``(Nc, Jc)``, or None when it is not a candidate. It joins only once
    N is wide enough that tile-j's ~N^2 output re-traffic erodes (>= _NIJK_MIN) and
    the width strip actually splits N (Nc < N, so more than one strip)."""
    if _HAS_TILEIJK and N >= _NIJK_MIN:
        Nc, Jc = _ijk_params(N, M, J, C)
        if Nc < N:
            return Nc, Jc
    return None


def _analytic_choice(M: int, J: int, N: int, nnz: int, C: int) -> Tuple[str, Any]:
    """The analytic level's pick, before the confirm against v2, for a shape that
    passed the gate and the locality test: tile-ijk when the byte model says its
    relayout pays for itself, else tile-j at the panel width. Returns
    ``("tileijk", (Nc, Jc))`` or ``("tilej", Jc)``. A pure function of the shape,
    so the learned level's trainer evaluates this exact decision."""
    Jc = _panel_width(N, C)
    ijk = _ijk_candidate(M, J, N, C)
    if ijk is not None and _ijk_beats_tilej_bytes(N, M, J, nnz, Jc, ijk[0], C):
        return "tileijk", ijk
    return "tilej", Jc


def _learned_candidates(M: int, J: int, N: int, C: int) -> List[Tuple[str, int, int]]:
    """The candidates the learned level predicts, as ``(kind, Jc, Nc)``: v2, tile-j
    at each width of the panel ladder, and tile-ijk when it is a candidate."""
    cands = [("v2", 0, 0)]
    for jc in _jc_ladder(_panel_width(N, C)):
        cands.append(("tilej", int(jc), 0))
    ijk = _ijk_candidate(M, J, N, C)
    if ijk is not None:
        cands.append(("tileijk", int(ijk[1]), int(ijk[0])))
    return cands


def _learned_decide(a, b, M, J, N, nnz, C, model):
    """Predict each candidate's runtime, argmin with a v2 floor. Returns (kind, param)
    where param is None | Jc | (Nc, Jc). Measurement-free (the 'analytic cost')."""
    return _learned_choice(M, J, N, nnz, C, _locality_ratio(a, J), _degree_cv(a), model)


def _learned_choice(M, J, N, nnz, C, loc, dcv, model):
    """``_learned_decide`` given the two sampled features: a pure function of the
    shape and the model, so the trainer evaluates this exact decision."""
    cands = _learned_candidates(M, J, N, C)
    X = np.array(
        [_featurize(M, J, nnz, N, C, loc, dcv, k, jc, nc) for (k, jc, nc) in cands],
        dtype=np.float64,
    )
    pred = _walker_predict(model, X)  # predicted log-time (lower = faster)
    v2_pred = float(pred[0])
    # v2 floor: only leave v2 for a tiled kernel the model predicts BEATS v2 by margin.
    best = None
    for i in range(1, len(cands)):
        if best is None or pred[i] < pred[best]:
            best = i
    if best is not None and float(pred[best]) < v2_pred + math.log(
        max(1e-9, 1.0 - _LEARNED_MARGIN)
    ):
        k, jc, nc = cands[best]
        return ("tilej", jc) if k == "tilej" else ("tileijk", (nc, jc))
    return ("v2", None)


def _interleaved_times(fns, rounds: int = 2) -> list:
    """Time each candidate `rounds` times with the candidates INTERLEAVED, and
    return the best (minimum) seconds for each, in input order.

    Timing one candidate to completion before starting the next -- which is what
    this replaces -- hands whatever runs later a machine the earlier candidates
    warmed: on a turbo or hybrid part the clock is still ramping and the OpenMP
    team has not settled. It mattered here in a specific way: the caller's
    baseline is always the first candidate, so the safe fallback was the one arm
    that never ran on a warm machine, in the routine whose whole purpose is to
    guarantee we never lose to it.

    Every candidate is warmed before any is timed, then each round runs them all,
    rotating the start so no candidate keeps the first slot. The call budget is
    unchanged: one warmup plus `rounds` timings per candidate, exactly what
    timing them one at a time spent.

    What a rotation does NOT do is change any candidate's predecessor -- the cyclic
    order is fixed, so only the absolute position moves. Where arms differ wildly in
    cost, a slow neighbour is then a per-arm offset that survives every round rather
    than variance, and a fresh permutation each round would be the right answer. It
    is not the right answer here, for two reasons. The list is short and its arms are
    the same product through different kernels, so they are within a few x of each
    other. And with the baseline entered at both ends, the two control arms have
    DIFFERENT predecessors -- one follows a baseline, one follows the candidate -- so
    the spread between them, which is exactly the margin `_clears_noise` demands,
    already carries one dose of whatever the neighbour effect is worth. A shuffle
    would also make a dispatch decision nondeterministic across runs, and that
    decision is memoized; a verdict that varies run to run is worse than one carrying
    a bias the margin absorbs.

    The magnitude is not guesswork in one direction only: on a chunk-width grid whose
    arms DID differ 10x in cost, rotation against a fresh permutation was measured on
    a settled machine and the rotated order came out clean -- 0.979-1.013 on cells
    running provably identical code, against 1.001-1.051 shuffled. So the property is
    real but its cost here was below the floor, and a rotation is not what voided that
    grid. The machine did: that grid started seconds after a 24-thread test suite
    finished, and the same code on a settled machine read 1.023-1.041 on the cells
    that had read 2.26-3.90.

    Results are deliberately not returned. Retaining one output per candidate
    would multiply peak memory by the candidate count, and at a wide free
    dimension a single output is hundreds of megabytes -- reddit at N=1024 is
    950 MB. The caller re-runs the winner for its output instead, which costs one
    call against a budget of three per candidate.
    """
    n = len(fns)
    best = [float("inf")] * n
    for fn in fns:
        fn()
    for r in range(rounds):
        for i in range(n):
            j = (i + r) % n
            t0 = time.perf_counter()
            fns[j]()
            dt = time.perf_counter() - t0
            if dt < best[j]:
                best[j] = dt
    return best


def _clears_noise(t_tiled: float, t_first: float, t_last: float) -> bool:
    """Does a tiled candidate beat the baseline by more than the measurement can
    explain?

    `t_first` and `t_last` are two timings of the SAME baseline function with the
    same arguments, entered at opposite ends of the candidate list -- an A/A
    control, measured on this machine, for this shape, in this probe. Their ratio
    is what this cell's noise floor actually is; the house rule is that nothing
    inside the noise floor counts, and this is where a selector can apply it
    without a tuned constant, because it measures the floor rather than assuming
    one.

    The comparison is deliberately doubly conservative: the baseline is the
    *faster* of the two identical arms, and the tiled candidate must beat it by
    more than the *spread* between them. So a cell whose true margin is inside
    the floor fails closed to the baseline. That trades an unmeasurable win --
    which we could not have claimed anyway -- against an unbounded regression:
    the probe memoizes its verdict permanently, so a coin flip decided by noise
    is not a one-call mistake, it is every subsequent call on that shape.
    """
    base = t_first if t_first < t_last else t_last
    spread = (t_last / t_first) if t_last > t_first else (t_first / t_last)
    return t_tiled * spread < base


def _time_candidates(cands: list) -> Tuple[list, dict]:
    """Time ``cands``, a list of ``(kind, param, fn)``, with _interleaved_times, and
    return ``(times, raised)``: ``raised`` maps the ``(kind, param)`` of each tiled
    candidate whose ``fn`` raised an Exception to its error.

    A tiled candidate that raises is not a candidate. It runs no more, and its time --
    that of a call that did nothing -- is meaningless, so a caller must leave it out
    of its verdict. Uncaught, its error left nothing in the memo, so every later call
    on the shape timed the candidates again and raised again. A baseline (kind "v2")
    that raises is the caller's own path, which raises the same way without the
    selector, so its error propagates.

    Every entry runs through the same wrapper, so the wrapper costs every arm the same
    and the A/A spread between the two baseline entries still measures the cell's
    floor. Entries with the same ``fn`` -- the baseline, entered at both ends -- share
    one wrapper, so the timer is still handed the same function object twice."""
    raised: dict = {}

    def guarded(kind, param, fn):
        def run():
            if (kind, param) in raised:
                return None
            try:
                return fn()
            except Exception as error:
                if kind == "v2":
                    raise
                raised[(kind, param)] = error
                return None

        return run

    wrapped: dict = {}
    for kind, param, fn in cands:
        if fn not in wrapped:
            wrapped[fn] = guarded(kind, param, fn)
    # Recorded, under a timing context (scorch.timing), as candidate runs: they choose
    # the kernel, and the call's own result comes from the run after the verdict.
    with _candidate_runs():
        return _interleaved_times([wrapped[fn] for _, _, fn in cands]), raised


# The directories whose frames a selector warning skips to reach the user's call:
# scorch's package (this module sits at its root) and torch's.
_LIBRARY_DIRS = tuple(
    os.path.dirname(os.path.abspath(path)) + os.sep
    for path in (__file__, torch.__file__)
)


def _user_stacklevel() -> int:
    """The ``stacklevel`` with which a ``warnings.warn`` in this function's caller names
    the first frame outside scorch and torch: the user's call.

    A fixed number cannot do that. How many scorch frames lie between the user and the
    selector depends on the route: ops.matmul directly, ``x @ A`` through autograd.py,
    ``scorch.fuse``'s fused path, or a torch CSR operand that the C entry point
    hands back to ops.matmul. torch's frames are skipped too: a ``torch`` call the shim
    serves would otherwise name torch's own dispatch line. When every frame is a
    library frame, the outermost one is named."""
    level = 1
    frame = sys._getframe(1)  # the caller, which calls warnings.warn
    while frame.f_back is not None and os.path.abspath(
        frame.f_code.co_filename
    ).startswith(_LIBRARY_DIRS):
        frame = frame.f_back
        level += 1
    return level


def _warn_candidates_raised(raised: dict) -> None:
    """The warning for tiled candidates that raised while the selector ran them for a
    verdict, attributed to the user's call (_user_stacklevel). ``raised`` maps each
    one's ``(kind, param)`` to its error. A shape warns once: the verdict that follows
    is memoized."""
    named = "; ".join(
        f"{kind} (parameter {param!r}) raised {type(error).__name__}: {error}"
        for (kind, param), error in raised.items()
    )
    warnings.warn(
        f"scorch's tiling selector: while choosing a kernel for this product, {named}. "
        "It is left out of the choice, which is kept for this process only.",
        RuntimeWarning,
        stacklevel=_user_stacklevel(),
    )


def _confirm_vs_baseline(
    a,
    b,
    result_shape,
    kind,
    param,
    nt,
    baseline_fn,
    nthreads,
    epilogue=None,
    raised: Optional[dict] = None,
):
    """One-shot confirm: time {predicted winner, the caller's baseline} once each and
    keep the faster.

    A predicted winner that raises an Exception while it is timed is not a candidate:
    the verdict is v2, and its error is added to ``raised`` (see _time_candidates).
    A baseline that raises is the caller's own path, and its error propagates.

    Keeps a level that does not run the full ladder probe no-slower than *that
    caller's own baseline*, at 9 kernel invocations (3 entries x 1 warmup + 2
    timed; the baseline is entered twice as its own control) against the probe's
    22. Memoized by the caller, so a shape pays this once.

    ``epilogue`` is timed as part of the tiled candidate. A caller whose baseline
    folds an elementwise tail into the SpMM -- ``scorch.fuse``'s fused
    SpMM+bias+act -- must pay for that tail on the tiled side too, since the tiled
    kernels have no fused epilogue and run it as a separate pass over the output.
    Timing the bare tiled kernel against a fused baseline would credit the tiled
    kernel with work it did not do."""
    if kind == "tilej":
        run = lambda: _ops.spmm_csr_float_tilej(
            *_tilej_args(a, b, result_shape, param, nt, timed=True)
        )
    else:
        run = lambda: _ops.spmm_csr_float_tileijk(
            *_tileijk_args(a, b, result_shape, param[0], param[1], nt, timed=True)
        )
    win = run if epilogue is None else (lambda: epilogue(run()))

    def base():
        return baseline_fn(nthreads)

    # The baseline is entered TWICE, at both ends, and the three are interleaved.
    # Two reasons. Order: timing the tiled candidate first and the baseline second
    # -- which is what this used to do -- gave the baseline the warmer machine, so
    # this level was biased the opposite way from the ladder probe below, and
    # neither bias was measured. Floor: two timings of the same baseline are an A/A
    # control, and without one there is no way to tell a real 3% win from noise
    # before memoizing the verdict for good. See _interleaved_times, _clears_noise.
    times, failed = _time_candidates(
        [("v2", None, base), (kind, param, win), ("v2", None, base)]
    )
    if failed:
        if raised is not None:
            raised.update(failed)
        return ("v2", None)
    t_first, t_win, t_last = times

    # The "v2" sentinel keeps its historical name at every level of this module and
    # in the on-disk cache; it means "run the caller's own baseline path", which is
    # the drop-in SpMM for `matmul` and the fused kernel for `scorch.fuse`.
    if _clears_noise(t_win, t_first, t_last):
        return (kind, param)
    return ("v2", None)


def maybe_dispatch(
    a,
    b,
    result_shape,
    baseline_fn,
    nthreads: Optional[int],
    level: Optional[str] = None,
    epilogue: Optional[Callable] = None,
    baseline_tag: str = "v2",
):
    """Return (result, used_tiled: bool) or None to signal "use the caller's own
    baseline path". Only ever returns a tiled kernel (tile-j / tile-ijk) when it
    has been MEASURED (balanced/max probe, or the one-shot confirm) to beat
    `baseline_fn` on this shape by more than that measurement's own noise floor.

    The baseline is entered as a candidate twice, at both ends of the list, and
    every candidate is timed interleaved. So the baseline is never the only arm
    timed on a cold machine, and the two identical baseline arms give the probe an
    A/A control for this exact cell -- which is what "beat it" is measured
    against. A tiled candidate whose win is inside that floor fails closed to the
    baseline. Being a candidate is not on its own enough to make the guarantee
    true: the verdict is memoized for the process, and at "max" persisted for the
    machine, so a margin decided by noise is not one bad call but every later call
    on that shape.

    `baseline_fn(nthreads)` is the caller's own alternative, and `baseline_tag`
    names it. Two callers dispatch this kernel family and they are asking different
    questions: `ops.matmul`'s baseline is the drop-in SpMM `spmm_csr_float_v2`,
    while `scorch.fuse`'s fused path baseline is a fused SpMM+bias+act kernel,
    which folds the elementwise tail into the SpMM's row epilogue and so is faster
    than the drop-in SpMM plus a separate pass. "tile-j beats the drop-in SpMM" does
    NOT imply "tile-j plus a separate tail beats the fused kernel", so each verdict
    is memoized under its own `baseline_tag`; sharing one entry would let either
    caller run a kernel that lost its own comparison.

    `epilogue`, when supplied, is applied to every tiled candidate's result -- inside
    the timed region during the probe/confirm, and on the memoized dispatch -- and
    its return value is what this function hands back. It exists so a fused caller's
    tail is charged to the tiled side, which has no fused epilogue of its own.

    `level` selects the decision strategy for an eligible shape (off/analytic/
    balanced/max/learned); when None it is resolved from the current thread-local /
    global autotune level. The eligibility GATE is identical at every non-off level.

    At every level above off, a tiled candidate that raises an Exception while the
    selector runs it for a verdict -- timed by the probe or the confirm, or run for
    this call's output just before its verdict is memoized -- is left out, with a
    RuntimeWarning; with no tiled candidate left, the verdict is v2. Such a verdict
    is memoized for the process but not written to max's file. A baseline that
    raises is the caller's own path and is not caught.

    Under a timing context (``scorch.timing``) the candidates' runs are recorded as
    candidate runs, and the kernel that makes this call's result as the call's own."""
    if not _HAS_TILEJ:
        return None
    if level is None:
        level = _current_level()
    if level == "off":
        return None
    if b.dim() != 2:
        return None
    J = int(a.shape[1])
    N = int(b.shape[1])
    M = int(a.shape[0])
    nnz = int(_level_arrays(a)[1].numel())
    if nnz > _INT32_MAX:
        # The tiled kernels take int32 offsets whole. v2 runs an operand past that bound as row
        # panels (native_abi.h, abi_csr_row_panels); these kernels have no such form.
        return None
    C = query_llc()
    # learned uses the WIDENED gate (operand>C only) iff opted-in AND a model is loaded;
    # by default it uses the analytic gate + the _scattered pre-gate below (so
    # banded/FEM/low-degree -> v2 exactly like analytic). Model-absent -> analytic
    # branch. Either way the 99% (operand<=C) short-circuits to v2 here.
    learned_model = _load_learned_model() if level == "learned" else None
    if learned_model is not None and _LEARNED_WIDEN:
        if not _eligible_learned(J, N, C):
            return None
    elif not _eligible(J, nnz, N, C):
        return None

    nt = nthreads if nthreads is not None else -1
    Jc = _panel_width(N, C)
    sig = _signature(a, N)
    # Memoize per (signature, level, baseline): different levels can pick different
    # winners (analytic->tile-j@base; balanced/max->probed width/kernel), and a
    # different baseline is a different question (see the docstring).
    memo_key = (sig, level, baseline_tag)

    def _dispatch_verdict(kind, param):
        """Run the memoized winner."""
        return _dispatch_decision(a, b, result_shape, kind, param, nt, epilogue)

    def _adopt(kind, param, raised, run=None):
        """Memoize the verdict this call has just made, and serve the call from it.

        A tiled verdict's kernel runs once here, before the verdict is memoized:
        ``run()`` if given, else the memoized dispatch. If it raises an Exception, the
        verdict becomes v2. Memoized, a tiled verdict whose kernel raises would make
        every later call on the shape raise. ``raised`` maps each candidate that
        raised while it was timed (_time_candidates), and this one if it raised, to
        its error. When it is not empty a RuntimeWarning names them, and max does not
        write the verdict to its file: a raise can be transient (MemoryError, say),
        and the file outlives the process. Returns what maybe_dispatch returns."""
        served = None
        if kind != "v2":
            try:
                served = run() if run is not None else _dispatch_verdict(kind, param)
            except Exception as error:
                raised[(kind, param)] = error
                kind, param = "v2", None
        _decision[memo_key] = (kind, param)
        if raised:
            _warn_candidates_raised(raised)
        elif level == "max":
            # pay the search once EVER
            _persist_put(sig, kind, param, baseline_tag)
        return served

    cached = _decision.get(memo_key)
    if cached is not None:
        return _dispatch_verdict(cached[0], cached[1])

    # "max": a prior run may have already measured the winner for this machine.
    if level == "max":
        pc = _persist_get(sig, baseline_tag)
        if pc is not None:
            _decision[memo_key] = pc
            return _dispatch_verdict(pc[0], pc[1])

    # "learned" (model present): predict every candidate's runtime in O(1) and argmin
    # with a predicted v2 floor, then confirm that pick against v2 by measurement once.
    # The gate was WIDENED above, so this skips the analytic _scattered pre-exclusion;
    # the model plus the confirm handle the newly-admitted products/arxiv/FEM/banded
    # shapes (they land on v2 unless a tiled kernel is measured to win). Memoized per
    # (sig, level). SCORCH_AUTOTUNE_CONFIRM=0 removes the confirm, for A/B only.
    if learned_model is not None:
        # DEFAULT (not widened): apply the analytic locality gate first so banded/FEM/
        # low-degree shapes route to v2 exactly like analytic -> the model only decides
        # in the region where it is reliable (scattered high-degree: reddit/scatter/
        # power-law -> big wins).
        if not _LEARNED_WIDEN and not _scattered(a, J):
            _decision[memo_key] = ("v2", None)
            return None
        kind, param = _learned_decide(a, b, M, J, N, nnz, C, learned_model)
        raised: dict = {}
        # When WIDENED, a tiled pick in the widened-only region (analytic gate would
        # reject) extrapolates into v2-territory, so confirm it against v2 once
        # (guaranteed no-regression; memoized). Data-driven: without this, the FEM
        # matrices regressed to 0.72 of oracle on an Intel Core i9-14900K.
        # SCORCH_AUTOTUNE_CONFIRM=1 forces confirm always.
        if kind != "v2":
            # Confirm EVERY tiled pick, not just the ones in the widened-only region.
            # Restricting the confirm to picks the analytic gate would have rejected
            # left a hole exactly where the model is most confident and still wrong:
            # inline_1 at N=512 passes the ordinary gate (eligible and scattered), so
            # no confirm ran, and the model's tile-ijk pick shipped at 0.385x of
            # untiled — the same cell and the same mistake analytic made. Measured over
            # 236 cells, this hole accounted for 3 of learned's 4 regressions.
            if _CONFIRM_TILED:
                kind, param = _confirm_vs_baseline(
                    a,
                    b,
                    result_shape,
                    kind,
                    param,
                    nt,
                    baseline_fn,
                    nthreads,
                    epilogue,
                    raised,
                )
        return _adopt(kind, param, raised)

    # Locality gate (first time only, then memoized): well-ordered/banded matrices
    # (FEM) pass the degree filter but have no cross-row B-reuse for the tile path
    # to recover — v2 already streams their band from cache. Route them to v2.
    if not _scattered(a, J):
        _decision[memo_key] = ("v2", None)
        return None

    # tile-ijk (B width-panel relayout) joins the candidate set only once N is wide
    # enough that tile-j's ~N^2 output re-traffic erodes (>= NIJK_MIN, above every
    # current workload) AND the width-strip actually splits N (Nc < N -> >1 strip).
    ijk = _ijk_candidate(M, J, N, C)

    if not _level_probes(level):
        # analytic: the byte model picks tile-j@base, or tile-ijk when it says the
        # relayout pays for itself.
        kind, param = _analytic_choice(M, J, N, nnz, C)
        # ...and then that pick is CONFIRMED against v2, once, before being memoized.
        #
        # The premise this level used to rest on — "passing the gate implies tile-j
        # beats v2, so nothing needs timing" — is false, and measurably so. Over a
        # 236-cell grid on an Intel Core i9-14900K, analytic shipped six tiled-route
        # regressions, the worst a 2.68x slowdown (audikw_1 at N=128, 0.373x of untiled,
        # against a 1.9% noise floor), while `balanced` — same gate, but it times v2 —
        # had none. The gate cannot be tightened out of this with the features on hand:
        # span proxy 0.823 both loses (crankseg_1) and wins (mouse_gene), and degree
        # ~200 likewise (crankseg_1 loses, scatter200 wins).
        #
        # So analytic now measures, once per shape, and only two candidates:
        # six kernel invocations against the eighteen a full ladder probe costs. That
        # makes every non-off level no-regression-vs-v2 by construction rather than by
        # the gate happening to be right. What still separates analytic from balanced
        # is the search: analytic checks one width, balanced searches the ladder.
        raised = {}
        if _CONFIRM_TILED:
            kind, param = _confirm_vs_baseline(
                a,
                b,
                result_shape,
                kind,
                param,
                nt,
                baseline_fn,
                nthreads,
                epilogue,
                raised,
            )
        return _adopt(kind, param, raised)

    # balanced/max first-call micro-probe: time every candidate, keep the fastest's
    # result. v2 is always a candidate -> the winner is never slower than v2. The
    # coarse Jc ladder {base,/2,/4,/8} grabs the uniform-random (appu-like) tail
    # where base overshoots. Because the relayout runs INSIDE spmm_csr_float_tileijk,
    # timing that call accounts for the relayout honestly against tile-j and v2.
    def _tailed(fn):
        """Charge the caller's elementwise tail to a tiled candidate's clock."""
        return fn if epilogue is None else (lambda: epilogue(fn()))

    def _baseline():
        return baseline_fn(nthreads)

    # Heterogeneous param slot (None | Jc int | (Nc,Jc) tuple) -> annotate `list`.
    # The baseline needs no `_tailed`: a fused baseline already folds its own tail.
    cands: list = [("v2", None, _baseline)]
    for jc in _jc_ladder(Jc):
        cands.append(
            (
                "tilej",
                jc,
                _tailed(
                    lambda jc=jc: _ops.spmm_csr_float_tilej(
                        *_tilej_args(a, b, result_shape, jc, nt, timed=True)
                    )
                ),
            )
        )
    if ijk is not None:
        cands.append(
            (
                "tileijk",
                ijk,
                _tailed(
                    lambda: _ops.spmm_csr_float_tileijk(
                        *_tileijk_args(
                            a, b, result_shape, ijk[0], ijk[1], nt, timed=True
                        )
                    )
                ),
            )
        )

    # The baseline again, at the far end of the list: the same function with the
    # same arguments as cands[0]. Two identical arms at opposite ends are this
    # cell's A/A control, so the probe measures its own noise floor instead of
    # assuming one, and they bracket the tiled candidates so no candidate is
    # compared against a baseline timed only on a cold machine.
    cands.append(("v2", None, _baseline))

    # Interleaved, not one candidate at a time -- see _interleaved_times. A tiled
    # candidate that raises is left out (see _time_candidates).
    times, raised = _time_candidates(cands)
    t_first, t_last = times[0], times[-1]

    # The winner is chosen among the tiled candidates only; both baseline entries
    # are controls, and either one winning means the same thing (route to v2).
    best_i, best_t = -1, float("inf")
    for i in range(1, len(cands) - 1):
        if (cands[i][0], cands[i][1]) not in raised and times[i] < best_t:
            best_i, best_t = i, times[i]

    if best_i < 0 or not _clears_noise(best_t, t_first, t_last):
        # Inside the floor, or no tiled candidate left: fail closed to the
        # baseline. A verdict here is memoized for the process (and for the
        # machine, at "max"), so guessing from noise is not a one-call error.
        best_kind, best_param = "v2", None
    else:
        best_kind, best_param = cands[best_i][0], cands[best_i][1]

    def _winner():
        # Re-run the winner for its output rather than retaining every candidate's:
        # one dense output per candidate is hundreds of megabytes at a wide free
        # dimension. One call on a budget of three per candidate, and only on the
        # tiled branch -- when the baseline wins, the caller runs it anyway.
        out = cands[best_i][2]()
        return out, True

    # None when the verdict is v2: the caller runs its own baseline.
    return _adopt(best_kind, best_param, raised, _winner)
