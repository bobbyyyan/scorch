"""Finding, reading and downloading SuiteSparse matrices, for the benchmarks in
``bench/kernels/`` and the autotune tooling in ``bench/autotune/``.

A matrix is found under a directory as ``<dir>/<group>/<name>/<name>.mtx`` (the layout
of a SuiteSparse archive, which ``download`` writes), ``<dir>/<group>/<name>.npz``,
``<dir>/<group>/<name>/<name>.npz``, ``<dir>/<name>/<name>.npz``,
``<dir>/<name>/<name>.mtx`` or ``<dir>/<name>.mtx``. An ``.npz`` file holds
``indptr``, ``indices``, ``data`` and ``shape``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


def _candidate_paths(root: Path, group: str, name: str) -> List[Path]:
    return [
        root / group / name / f"{name}.mtx",
        root / group / f"{name}.npz",
        root / group / name / f"{name}.npz",
        root / name / f"{name}.npz",
        root / name / f"{name}.mtx",
        root / f"{name}.mtx",
    ]


def find_matrix(roots: Sequence[Path], group: str, name: str) -> Optional[Path]:
    for root in roots:
        for p in _candidate_paths(root, group, name):
            if p.exists():
                return p
    return None


def load_csr(path: Path):
    """Read a matrix as a SciPy CSR matrix: float32 values, sorted, no duplicates,
    no explicit zeros.  A pattern matrix gets the value 1 at every entry."""

    import scipy.io
    import scipy.sparse

    if path.suffix == ".npz":
        z = np.load(str(path))
        a = scipy.sparse.csr_matrix(
            (z["data"], z["indices"], z["indptr"]),
            shape=tuple(int(s) for s in z["shape"]),
        )
    else:
        a = scipy.sparse.csr_matrix(scipy.io.mmread(str(path)))
    if a.dtype.kind == "c":
        a = a.real
    if a.dtype.kind not in "f":
        a = scipy.sparse.csr_matrix(
            (np.ones(a.nnz), a.indices, a.indptr), shape=a.shape
        )
    a = a.astype(np.float32)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    return a


URL = "https://sparse.tamu.edu/MM/{group}/{name}.tar.gz"
USER_AGENT = "matrix-download/1.0"


def download(
    entries: Sequence[Tuple[int, str, str, int, int, int]], root: Path
) -> List[str]:
    """Fetch the Matrix Market file of each matrix into
    ``<root>/<group>/<name>/<name>.mtx``, the layout ``find_matrix`` reads, and skip
    matrices already there. Each archive is streamed and only ``<name>/<name>.mtx``
    is written (some archives also hold right-hand sides and other matrices).
    Returns ``group/name: reason`` for every matrix that failed."""
    import shutil
    import tarfile
    import urllib.request

    failed = []
    for i, (_, group, name, _, _, nnz) in enumerate(entries, 1):
        target = root / group / name / f"{name}.mtx"
        if target.exists():
            continue
        print(f"[{i}/{len(entries)}] {group}/{name} ({nnz:,} entries)", flush=True)
        partial = target.with_name(target.name + ".partial")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            url = URL.format(group=group, name=name)
            # The server refuses urllib's default User-Agent.
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as resp:
                with tarfile.open(fileobj=resp, mode="r|gz") as tar:
                    for info in tar:
                        if info.name == f"{name}/{name}.mtx" and info.isfile():
                            src = tar.extractfile(info)
                            assert src is not None
                            with open(partial, "wb") as out:
                                shutil.copyfileobj(src, out, 1 << 20)
                            break
                    else:
                        raise FileNotFoundError(f"{name}/{name}.mtx not in {url}")
            partial.replace(target)
        except Exception as exc:  # noqa: BLE001 - reported, the rest continue
            partial.unlink(missing_ok=True)
            for d in (target.parent, target.parent.parent):
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
            failed.append(f"{group}/{name}: {type(exc).__name__}: {exc}")
            print(f"  failed: {failed[-1]}", flush=True)
    return failed
