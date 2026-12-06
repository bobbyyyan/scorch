"""The matrices and widths the learned level is trained on.

The set spans the structure the tiling selector reacts to. Four synthetic families
are square, ``float32``, with values uniform in [0, 1) and a fixed seed:

- ``scatter``: every row has the same number of entries, at uniformly random columns
  (no locality, no degree skew);
- ``powerlaw``: random columns, row lengths drawn from a Pareto distribution
  (shape 2), the degree skew of social and web graphs;
- ``band``: every column within a fixed distance of the diagonal (high locality);
- ``mix``: a fraction ``p`` of each row's entries at random columns and the rest in
  a band of half-width 64, which moves locality from banded (p = 0) to scattered
  (p = 1).

Real matrices are three graphs of the GCN example (Reddit, ogbn-arxiv,
ogbn-products), as their normalized adjacency ``D^-1/2 (A + I) D^-1/2``, and nine
SuiteSparse matrices: five finite-element matrices and four SNAP graphs.

Synthetic matrices are timed at widths 64 to 8192; the graphs at widths up to 1024
(products up to 256, its dense operand being large); SuiteSparse matrices at 64 to
4096.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # bench/
import harness  # noqa: E402
from suitesparse import find_matrix, load_csr  # noqa: E402

WIDE = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
GRAPH = (64, 128, 256, 512, 1024)
SUITESPARSE_WIDTHS = (64, 128, 256, 512, 1024, 2048, 4096)

# (SuiteSparse id, group, name, rows, cols, nnz, family)
SUITESPARSE: Tuple[Tuple[int, str, str, int, int, int, str], ...] = (
    (2375, "Williams", "cant", 62451, 62451, 4007383, "fem"),
    (369, "Boeing", "pwtk", 217918, 217918, 11524432, "fem"),
    (2373, "Williams", "pdb1HYS", 36417, 36417, 4344765, "fem"),
    (39, "HB", "bcsstk17", 10974, 10974, 428650, "fem"),
    (52, "HB", "bcsstk30", 28924, 28924, 2043492, "fem"),
    (2296, "SNAP", "ca-CondMat", 23133, 23133, 186936, "social"),
    (2295, "SNAP", "ca-AstroPh", 18772, 18772, 396160, "social"),
    (2320, "SNAP", "as-735", 7716, 7716, 26467, "social"),
    (2290, "SNAP", "email-Enron", 36692, 36692, 367662, "social"),
)


@dataclass(frozen=True)
class Entry:
    family: str
    name: str
    build: Callable[[], Optional[scipy.sparse.csr_matrix]]
    widths: Sequence[int]


def _csr(rows, cols, data, shape) -> scipy.sparse.csr_matrix:
    x = scipy.sparse.csr_matrix((data, (rows, cols)), shape=shape, dtype=np.float32)
    x.sum_duplicates()
    x.sort_indices()
    return x


def scatter(m: int, degree: int, seed: int = 0) -> scipy.sparse.csr_matrix:
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(m), degree)
    cols = rng.integers(0, m, size=m * degree)
    return _csr(rows, cols, rng.random(m * degree, dtype=np.float32), (m, m))


def powerlaw(m: int, mean_degree: int, seed: int = 0) -> scipy.sparse.csr_matrix:
    rng = np.random.default_rng(seed)
    raw = rng.pareto(2.0, m) + 1.0
    degrees = np.clip(np.round(raw * mean_degree / raw.mean()), 1, m // 2).astype(int)
    rows = np.repeat(np.arange(m), degrees)
    cols = rng.integers(0, m, size=rows.size)
    return _csr(rows, cols, rng.random(rows.size, dtype=np.float32), (m, m))


def band(m: int, half_width: int, seed: int = 0) -> scipy.sparse.csr_matrix:
    rng = np.random.default_rng(seed)
    offsets = np.arange(-half_width, half_width + 1)
    rows = np.repeat(np.arange(m), offsets.size)
    cols = rows + np.tile(offsets, m)
    keep = (cols >= 0) & (cols < m)
    rows, cols = rows[keep], cols[keep]
    return _csr(rows, cols, rng.random(rows.size, dtype=np.float32), (m, m))


def mix(m: int, degree: int, p: float, seed: int = 0) -> scipy.sparse.csr_matrix:
    rng = np.random.default_rng(seed)
    n_random = int(round(degree * p))
    n_band = degree - n_random
    rows = np.repeat(np.arange(m), degree)
    cols = np.empty(m * degree, dtype=np.int64)
    slot = np.tile(np.arange(degree), m)
    banded = slot < n_band
    centre = rows[banded]
    lo = np.maximum(0, centre - 64)
    hi = np.minimum(m, centre + 65)
    cols[banded] = lo + (rng.random(centre.size) * (hi - lo)).astype(np.int64)
    cols[~banded] = rng.integers(0, m, size=int((~banded).sum()))
    return _csr(rows, cols, rng.random(rows.size, dtype=np.float32), (m, m))


def graph(name: str, data_dir: Optional[str]) -> scipy.sparse.csr_matrix:
    data = harness.load_example("gcn", "data")
    g = data.load_graph(name, harness.data_dir(data_dir))
    a = data.normalized_adjacency(g.edge_index, g.num_nodes)
    x = scipy.sparse.csr_matrix(
        (a.values().numpy(), a.col_indices().numpy(), a.crow_indices().numpy()),
        shape=tuple(a.shape),
    )
    x.sort_indices()
    return x


def entries(
    matrix_dirs: Sequence[Path], data_dir: Optional[str], smoke: bool = False
) -> List[Entry]:
    if smoke:
        return [
            # Degree 100 passes the analytic gate's degree floor (64) at the smoke
            # runs' 256 KiB cache, so every level reaches its decision.
            Entry("scatter", "scatter_deg100", lambda: scatter(3000, 100), (64, 256)),
            Entry("band", "band_bw64", lambda: band(3000, 64), (64, 256)),
        ]
    out: List[Entry] = []
    for d in (16, 50, 120, 200, 500):
        m = 30000 if d <= 200 else 16000
        out.append(
            Entry("scatter", f"scatter_deg{d}", lambda m=m, d=d: scatter(m, d), WIDE)
        )
    for d in (50, 200):
        out.append(
            Entry("powerlaw", f"powerlaw_avg{d}", lambda d=d: powerlaw(30000, d), WIDE)
        )
    for w in (4, 16, 64):
        out.append(Entry("band", f"band_bw{w}", lambda w=w: band(40000, w), WIDE))
    for d in (50, 200):
        for p in (0, 25, 50, 75, 100):
            out.append(
                Entry(
                    "mix",
                    f"mix_p{p}_deg{d}",
                    lambda d=d, p=p: mix(30000, d, p / 100.0),
                    WIDE,
                )
            )
    for name, widths in (
        ("reddit", GRAPH),
        ("ogbn-arxiv", GRAPH),
        ("ogbn-products", GRAPH[:3]),
    ):
        out.append(Entry("graph", name, lambda n=name: graph(n, data_dir), widths))
    for _, group, name, _, _, _, family in SUITESPARSE:

        def build(group=group, name=name):
            path = find_matrix(matrix_dirs, group, name)
            return None if path is None else load_csr(path)

        out.append(Entry(family, name, build, SUITESPARSE_WIDTHS))
    return out
