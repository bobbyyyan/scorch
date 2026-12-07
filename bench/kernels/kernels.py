#!/usr/bin/env python3
"""Sparse kernel time on SuiteSparse matrices: ``import scorch as torch`` against
``import torch``.

Each cell is one operation on one matrix of ``matrices.MATRICES``, written the way a
PyTorch user writes it, once with PyTorch and once with Scorch. Operands are ordinary
``torch`` tensors: the matrix as a float32 CSR tensor with int64 indices, as
``Tensor.to_sparse_csr()`` builds it, and dense float32 operands drawn uniformly from
[0, 1) with a seed per matrix and operation.

==========  ==========================================  ===============================
operation   PyTorch (the baseline)                      Scorch
==========  ==========================================  ===============================
SpMV        ``torch.matmul(A, x)``                      ``scorch.matmul(A, x)``
SpMM        ``torch.matmul(A, X)``, ``k`` = 16, 64, 256  ``scorch.matmul(A, X)``
SDDMM       ``torch.sparse.sampled_addmm(A, U, V,``     ``scorch.einsum("ij,ik,kj->ij",``
            ``beta=0)`` times ``A``'s values, ``k`` = 64   ``A, U, V, format="ds")``
SpGEMM      ``torch.matmul(A, A)`` (CSR; on a build     ``scorch.matmul(A, A)``
            without MKL, ``torch.sparse.mm`` in COO)
==========  ==========================================  ===============================

Correctness: every result is compared with a float64 reference computed by SciPy, and
an entry passes when ``|y - y_ref| <= gamma_n * (|A| |X|) + 2 n 2**-150`` elementwise,
with ``gamma_n = n u / (1 - n u)``, ``u = 2**-24`` and ``n`` the number of products
summed into that entry (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd
ed., section 3.1). The second term is the error of gradual underflow, which several
matrices reach: their entries below the smallest normal float32 are stored as
subnormals or as 0. The bound holds for any order of summation, so it accepts every
correct float32 kernel. A cell is skipped (recorded as ``unsupported``) when
its dense operands would take more than 4 GiB, and for SpGEMM when the matrix is not
square or ``A @ A`` takes more than 10^9 multiply-adds.

The timing method (two passes, shuffled rounds, an A/A copy of the Scorch arm, first
call recorded separately) is that of ``bench/harness.py``; threads are PyTorch's
defaults unless ``--threads`` is given.

    python bench/kernels/kernels.py download        # the 94 matrices, into ~/suitesparse
    python bench/kernels/kernels.py run
    python bench/kernels/kernels.py run --matrix-dir ~/suitesparse --ops spmv spmm64 \\
        --only filter2D bcsstk12
    python bench/kernels/kernels.py select          # check MATRICES against the index
    python bench/report.py bench/results/kernels/<run> [<run on another host>]
"""

from __future__ import annotations

import argparse
import functools
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # bench/
import harness  # noqa: E402
from harness import Arm, Cell, Unsupported  # noqa: E402
from harness import rounding_bound, within_rounding_bound  # noqa: E402
from matrices import MATRICES, select_matrices  # noqa: E402
from suitesparse import download, find_matrix, load_csr  # noqa: E402

OPS = ("spmv", "spmm16", "spmm64", "spmm256", "sddmm64", "spgemm")
DENSE_BYTES_CAP = 4 << 30
SPGEMM_FLOPS_CAP = 1e9


# ---------------------------------------------------------------------------
# Error bound
# ---------------------------------------------------------------------------


def csr_parts(t) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
    """``(indptr, indices, values, shape)`` of a sparse result, any layout."""
    import torch

    if hasattr(t, "storage") and hasattr(t, "to_torch"):  # an STensor
        index = t.storage.index
        if str(t.format) != "d,s" or list(index.mode_order or [0, 1]) != [0, 1]:
            raise TypeError(f"expected a CSR STensor, got format {t.format}")
        pos, crd = index.mode_indices[1][0], index.mode_indices[1][1]
        return (
            pos.numpy().astype(np.int64),
            crd.numpy().astype(np.int64),
            t.storage.value.detach().double().numpy(),
            tuple(t.shape),
        )
    if t.layout == torch.sparse_csr:
        return (
            t.crow_indices().numpy(),
            t.col_indices().numpy(),
            t.values().detach().double().numpy(),
            tuple(t.shape),
        )
    if t.layout == torch.sparse_coo:
        return csr_parts(t.coalesce().to_sparse_csr())
    if t.layout == torch.strided:
        return csr_parts(t.to_sparse_csr())
    raise TypeError(f"unexpected result layout {t.layout}")


def check_sparse(result, ref, absref, n_terms_per_row: np.ndarray):
    """The bound for a sparse result; entries missing from ``result`` count as 0."""
    import scipy.sparse

    indptr, indices, values, shape = csr_parts(result)
    got = scipy.sparse.csr_matrix((values, indices, indptr), shape=shape)
    got.sum_duplicates()
    diff = (got - ref).tocsr()
    diff.sum_duplicates()
    if diff.nnz == 0:
        return True, 0.0, 0.0
    bound = absref.tocsr()
    rows = np.repeat(np.arange(shape[0]), np.diff(diff.indptr))
    b = rounding_bound(
        np.asarray(bound[rows, diff.indices]).ravel(), n_terms_per_row[rows]
    )
    err = np.abs(diff.data)
    tiny = np.finfo(np.float64).tiny
    ok = bool(np.all(err <= b + tiny)) and bool(np.all(np.isfinite(values)))
    return ok, float(err.max()), float(np.max(err / np.maximum(b, tiny)))


def check(result, reference) -> Tuple[bool, float, float, str]:
    kind, ref, absref, n_terms = reference
    fn = within_rounding_bound if kind == "dense" else check_sparse
    ok, err, ratio = fn(result, ref, absref, n_terms)
    return ok, err, float("nan"), f"largest error / bound {ratio:.3g}"


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _matrix(path: str):
    """The last matrix read; the cells of one matrix run one after another."""
    return load_csr(Path(path))


def load_inputs(op: str, path: str, name: str) -> Dict[str, Any]:
    """The operands of one cell; raises ``Unsupported`` past the size caps."""
    import torch

    a_sp = _matrix(path)
    m, n = a_sp.shape
    row_nnz = np.diff(a_sp.indptr)
    gen = torch.Generator().manual_seed(zlib.crc32(f"{name}:{op}".encode()))
    A = torch.sparse_csr_tensor(
        torch.from_numpy(a_sp.indptr.astype(np.int64)),
        torch.from_numpy(a_sp.indices.astype(np.int64)),
        torch.from_numpy(a_sp.data),
        size=(m, n),
        check_invariants=False,  # built from a sorted SciPy CSR matrix
    )
    inputs: Dict[str, Any] = {"op": op, "A": A, "a_sp": a_sp, "m": m, "n": n}
    k = int(op.lstrip("abcdefghijklmnopqrstuvwxyz") or 1)
    if op != "spgemm" and 4 * (m + n) * k > DENSE_BYTES_CAP:
        raise Unsupported(f"dense operands over {DENSE_BYTES_CAP >> 30} GiB")
    if op == "spmv":
        inputs["X"] = torch.rand(n, generator=gen)
    elif op.startswith("spmm"):
        inputs["X"] = torch.rand((n, k), generator=gen)
    elif op.startswith("sddmm"):
        inputs["U"] = torch.rand((m, k), generator=gen)
        inputs["V"] = torch.rand((k, n), generator=gen)
    elif op == "spgemm":
        if m != n:
            raise Unsupported("SpGEMM A @ A needs a square matrix")
        col_nnz = np.bincount(a_sp.indices, minlength=n)
        flops = float(np.dot(col_nnz.astype(np.float64), row_nnz.astype(np.float64)))
        if flops > SPGEMM_FLOPS_CAP:
            raise Unsupported(f"{flops:.2e} multiply-adds, over {SPGEMM_FLOPS_CAP:.0e}")
    else:
        raise ValueError(op)
    return inputs


def reference(inputs: Dict[str, Any]):
    """``(kind, A op B in float64, |A| op |B|, products summed per entry)``.

    Computed once per cell, in the first pass, and released before timing. The
    number of products bounds the rounding error: ``n_i`` (the entries of row ``i``)
    for SpMV, SpMM and SpGEMM, ``k + 1`` for SDDMM (a dot product of length ``k``,
    then a product with ``A``'s value)."""
    import scipy.sparse

    op, a_sp, m, n = inputs["op"], inputs["a_sp"], inputs["m"], inputs["n"]
    a64 = a_sp.astype(np.float64)
    row_nnz = np.diff(a_sp.indptr)
    if op == "spmv" or op.startswith("spmm"):
        x64 = inputs["X"].double().numpy()
        terms = row_nnz if op == "spmv" else row_nnz[:, None]
        return "dense", a64 @ x64, abs(a64) @ np.abs(x64), terms
    if op.startswith("sddmm"):
        u64, v64 = inputs["U"].double().numpy(), inputs["V"].double().numpy().T
        k = u64.shape[1]
        rows_of = np.repeat(np.arange(m), row_nnz)
        dots = np.empty(a_sp.nnz)
        step = max(1, (1 << 27) // (8 * k))  # 128 MiB of gathered rows at a time
        for s0 in range(0, a_sp.nnz, step):
            r, c = rows_of[s0 : s0 + step], a_sp.indices[s0 : s0 + step]
            dots[s0 : s0 + step] = np.einsum("ij,ij->i", u64[r], v64[c])
        # U and V are nonnegative, so the dot products equal their absolute values.
        ref = scipy.sparse.csr_matrix(
            (a64.data * dots, a_sp.indices, a_sp.indptr), (m, n)
        )
        absref = scipy.sparse.csr_matrix(
            (np.abs(a64.data) * dots, a_sp.indices, a_sp.indptr), (m, n)
        )
        return "sparse", ref, absref, np.full(m, k + 1)
    if op == "spgemm":
        return "sparse", (a64 @ a64).tocsr(), (abs(a64) @ abs(a64)).tocsr(), row_nnz
    raise ValueError(op)


def prepare(kind: str, inputs: Dict[str, Any]):
    import torch

    op, A = inputs["op"], inputs["A"]
    if kind == "scorch_dropin":
        import scorch

        if op.startswith("sddmm"):
            U, V = inputs["U"], inputs["V"]
            return lambda: scorch.einsum("ij,ik,kj->ij", A, U, V, format="ds")
        B = A if op == "spgemm" else inputs["X"]
        return lambda: scorch.matmul(A, B)
    if op.startswith("sddmm"):
        U, V, vals = inputs["U"], inputs["V"], A.values()
        m, n = inputs["m"], inputs["n"]

        def sddmm():
            s = torch.sparse.sampled_addmm(A, U, V, beta=0.0)
            return torch.sparse_csr_tensor(
                s.crow_indices(), s.col_indices(), s.values() * vals, size=(m, n)
            )

        return sddmm
    if op == "spgemm":
        try:
            torch.matmul(A, A)
            return lambda: torch.matmul(A, A)
        except RuntimeError as e:
            if "MKL" not in str(e):
                raise
            coo = A.to_sparse_coo().coalesce()  # CSR x CSR needs MKL
            return lambda: torch.sparse.mm(coo, coo)
    X = inputs["X"]
    return lambda: torch.matmul(A, X)


def _phase(op: str) -> Tuple[str, str]:
    for family in ("spmv", "spmm", "sddmm", "spgemm"):
        if op.startswith(family):
            k = op[len(family) :]
            return family, f"k={k}" if k else ""
    raise ValueError(op)


def cells(ops: Sequence[str], found: List[Tuple[Tuple, Path]]) -> Iterator[Cell]:
    for (ssid, group, name, rows, cols, nnz), path in found:
        for op in ops:
            phase, config = _phase(op)
            yield Cell(
                workload="kernels",
                params={
                    "phase": phase,
                    "config": config,
                    "dataset": f"{group}/{name}",
                    "nnz": nnz,
                },
                arms=[
                    Arm(
                        "pytorch",
                        "PyTorch",
                        functools.partial(prepare, "pytorch"),
                        baseline=True,
                    ),
                    Arm(
                        "scorch_dropin",
                        "Scorch (drop-in)",
                        functools.partial(prepare, "scorch_dropin"),
                    ),
                ],
                load=functools.partial(load_inputs, op, str(path), name),
                reference=reference,
                check=check,
                aa_of="scorch_dropin",
            )


def _selected(
    only: Optional[Sequence[str]],
) -> List[Tuple[int, str, str, int, int, int]]:
    """The matrices named by ``--only``, or all of them; an unknown name stops the
    run rather than shrinking it."""
    if not only:
        return list(MATRICES)
    unknown = sorted(set(only) - {m[2] for m in MATRICES})
    if unknown:
        raise SystemExit(
            f"--only: not in the benchmark's matrices: {', '.join(unknown)}"
        )
    return [m for m in MATRICES if m[2] in only]


def cmd_run(args: argparse.Namespace) -> int:
    opts = harness.options(args, "kernels", __file__, args.argv)
    if args.smoke:
        return harness.run(lambda: cells(args.ops, _smoke_matrices(opts.out)), opts)
    roots = [Path(d).expanduser() for d in args.matrix_dir]
    entries = _selected(args.only)
    found = [(m, find_matrix(roots, m[1], m[2])) for m in entries]
    missing = [m for m, p in found if p is None]
    if missing:
        print(
            f"{len(missing)} of {len(entries)} matrices not found under "
            f"{', '.join(map(str, roots))}: "
            + ", ".join(f"{m[1]}/{m[2]}" for m in missing[:10])
            + (" ..." if len(missing) > 10 else ""),
            file=sys.stderr,
        )
        if args.require_all:
            return 2
    present = [(m, p) for m, p in found if p is not None]
    opts.extra_env["matrix_dirs"] = [str(r) for r in roots]
    opts.extra_env["matrices_missing"] = [f"{m[1]}/{m[2]}" for m in missing]
    return harness.run(lambda: cells(args.ops, present), opts)


def _smoke_matrices(out: Path) -> List[Tuple[Tuple, Path]]:
    """Two small random matrices written as .npz, for the smoke run."""
    import scipy.sparse

    out.mkdir(parents=True, exist_ok=True)
    found = []
    for i, (m, n) in enumerate(((300, 300), (200, 350))):
        a = scipy.sparse.random(
            m, n, density=0.03, format="csr", random_state=i, dtype=np.float32
        )
        path = out / f"smoke{i}.npz"
        np.savez(
            path,
            indptr=a.indptr,
            indices=a.indices,
            data=a.data,
            shape=np.array(a.shape),
        )
        found.append(((i, "smoke", f"smoke{i}", m, n, a.nnz), path))
    return found


def cmd_select(args: argparse.Namespace) -> int:
    drawn = select_matrices(Path(args.index).expanduser())
    for m in drawn:
        print(m)
    if drawn != MATRICES:
        print("the draw differs from MATRICES", file=sys.stderr)
        return 1
    print(f"{len(drawn)} matrices, equal to MATRICES")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    root = Path(args.matrix_dir).expanduser()
    entries = _selected(args.only)
    failed = download(entries, root)
    print(f"{len(entries) - len(failed)} of {len(entries)} matrices in {root}")
    for f in failed:
        print(f"  failed: {f}", file=sys.stderr)
    return 1 if failed else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="time the operations on the matrix set")
    r.add_argument("--matrix-dir", nargs="+", default=["~/suitesparse"])
    r.add_argument("--ops", nargs="+", default=list(OPS), choices=OPS)
    r.add_argument("--only", nargs="+", help="only these matrix names")
    r.add_argument(
        "--require-all",
        action="store_true",
        help="exit with status 2 if a matrix of the set is not found",
    )
    harness.add_arguments(r)
    d = sub.add_parser("download", help="fetch the matrix set from sparse.tamu.edu")
    d.add_argument("--matrix-dir", default="~/suitesparse")
    d.add_argument("--only", nargs="+", help="only these matrix names")
    s = sub.add_parser("select", help="draw the matrix set and compare with MATRICES")
    s.add_argument("--index", default="~/.ssgetpy/index.db")
    args = parser.parse_args(argv)
    args.argv = argv  # harness.options starts each cell's process with them
    commands = {"run": cmd_run, "download": cmd_download, "select": cmd_select}
    return commands[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
