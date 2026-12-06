"""The SuiteSparse matrices of the kernel benchmarks, and how they are read.

The set is drawn from the SuiteSparse Matrix Collection index (the one the ``ssgetpy``
package downloads to ``~/.ssgetpy/index.db``) by ``select_matrices``: real and pattern
matrices with 10^4 to 2.9 * 10^7 stored entries, in 16 strata (stored entries by
decade, and mean entries per row), six matrices per stratum drawn with a fixed seed,
at most one per SuiteSparse group. ``MATRICES`` is that draw;
``python bench/kernels/kernels.py select`` draws it again and checks it is unchanged.

Matrix files are found as ``<dir>/<group>/<name>/<name>.mtx`` (the layout of a
SuiteSparse archive), ``<dir>/<group>/<name>.npz``, ``<dir>/<group>/<name>/<name>.npz``,
``<dir>/<name>/<name>.npz``, ``<dir>/<name>/<name>.mtx`` or ``<dir>/<name>.mtx``; an
``.npz`` file holds ``indptr``, ``indices``, ``data`` and ``shape``. ``download``
fetches the set from https://sparse.tamu.edu into the first layout.
"""

from __future__ import annotations

import math
import random
import sqlite3
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Stratification of the draw: nonzeros by decade, and mean nonzeros per row.
NNZ_BINS: Tuple[Tuple[float, float], ...] = (
    (1e4, 1e5),
    (1e5, 1e6),
    (1e6, 1e7),
    (1e7, 2.9e7),
)
ROW_BINS: Tuple[Tuple[float, float], ...] = ((0, 4), (4, 16), (16, 64), (64, math.inf))
PER_STRATUM = 6
SEED = 2026

# (SuiteSparse id, group, name, rows, cols, nnz), filled from ``select`` output.
MATRICES: List[Tuple[int, str, str, int, int, int]] = [
    (1430, "Oberwolfach", "filter2D", 1668, 1668, 10750),
    (1822, "Meszaros", "plddb", 3069, 5049, 10839),
    (1506, "Pajek", "Journals", 124, 124, 12068),
    (2189, "JGD_SL6", "D_7", 1270, 971, 12714),
    (2418, "AG-Monien", "grid2", 3296, 3296, 12864),
    (1932, "JGD_BIBD", "bibd_17_4", 136, 2380, 14280),
    (2006, "JGD_Groebner", "robot24c1_mat5", 404, 302, 15118),
    (336, "Bai", "rw5151", 5151, 5151, 20199),
    (2311, "SNAP", "p2p-Gnutella08", 6301, 6301, 20777),
    (2062, "JGD_Homology", "mk11-b2", 6930, 990, 20790),
    (2677, "VDOL", "freeFlyingRobot_5", 2878, 2878, 24582),
    (698, "LPnetlib", "lp_truss", 1000, 8806, 27836),
    (157, "HB", "gemat12", 4929, 4929, 33044),
    (34, "HB", "bcsstk12", 1473, 1473, 34241),
    (660, "LPnetlib", "lp_qap12", 3192, 8856, 38304),
    (363, "Boeing", "nasa1824", 1824, 1824, 39208),
    (1190, "Rajat", "rajat06", 10922, 10922, 46983),
    (78, "HB", "beacxc", 497, 506, 50409),
    (2850, "Negre", "dendrimer", 730, 730, 63024),
    (919, "Hohn", "fd18", 16428, 16428, 63406),
    (412, "FIDAP", "ex14", 3251, 3251, 65875),
    (701, "LPnetlib", "lp_wood1p", 244, 2595, 70216),
    (1680, "Meszaros", "aa03", 825, 8627, 70806),
    (1726, "Meszaros", "model5", 1888, 11802, 89925),
    (1624, "Bai", "mhd4800a", 4800, 4800, 102252),
    (2569, "Bodendiek", "CurlCurl_0", 11083, 11083, 113343),
    (791, "Okunbor", "aft01", 8205, 8205, 125567),
    (1218, "GHS_indef", "aug3dcqp", 35543, 35543, 128115),
    (2434, "AG-Monien", "shock-9", 36476, 36476, 142580),
    (2052, "JGD_Homology", "D6-6", 120576, 23740, 146520),
    (1821, "Meszaros", "nsir", 4453, 10057, 154939),
    (818, "Simon", "raefsky5", 6316, 6316, 167178),
    (1459, "Pajek", "dictionary28", 52652, 52652, 178076),
    (1721, "Meszaros", "mod2", 34774, 66409, 199810),
    (578, "Hollinger", "jan99jac120", 41374, 41374, 229385),
    (2829, "TAMU_SmartGridCenter", "ACTIVSg70K", 69999, 69999, 238627),
    (1332, "Toledo", "deltaX", 68600, 21961, 247424),
    (2568, "Davis", "FX_March2010", 1319, 9498, 301899),
    (346, "Boeing", "bcsstm36", 23052, 23052, 320606),
    (354, "Boeing", "crystm02", 13965, 13965, 322905),
    (768, "Nemeth", "nemeth04", 9506, 9506, 394808),
    (236, "HB", "psmigr_2", 3140, 3140, 540022),
    (899, "Shen", "e40r0100", 17281, 17281, 553562),
    (781, "Nemeth", "nemeth17", 9506, 9506, 629620),
    (1394, "Andrianov", "pf2177", 9728, 9728, 725144),
    (2598, "DIMACS10", "ky2010", 161672, 161672, 787778),
    (930, "FEMLAB", "sme3Da", 12504, 12504, 874887),
    (2004, "JGD_Groebner", "HFE18_96_in", 2372, 4096, 933343),
    (1435, "Oberwolfach", "gyro", 17361, 17361, 1021159),
    (2604, "DIMACS10", "mn2010", 259777, 259777, 1227102),
    (1297, "GHS_indef", "boyd2", 466316, 466316, 1500397),
    (1670, "Mittelmann", "neos", 479119, 515905, 1526794),
    (1308, "GHS_indef", "sparsine", 50000, 50000, 1548988),
    (2038, "JGD_Homology", "ch7-9-b4", 317520, 105840, 1587600),
    (1859, "QLi", "majorbasis", 160000, 160000, 1750416),
    (2222, "TSOPF", "TSOPF_FS_b162_c3", 30798, 30798, 1801300),
    (2788, "SNAP", "loc-Gowalla", 196591, 196591, 1900654),
    (1235, "GHS_indef", "exdata_1", 6001, 6001, 2269500),
    (1419, "Sandia", "ASIC_680k", 682862, 682862, 2638997),
    (761, "Nasa", "nasasrb", 54870, 54870, 2677324),
    (2510, "DIMACS10", "belgium_osm", 1441295, 1441295, 3099940),
    (932, "FEMLAB", "sme3Dc", 42930, 42930, 3148656),
    (803, "Rothberg", "3dtube", 45330, 45330, 3213618),
    (1774, "Meszaros", "stat96v3", 33841, 1113780, 3317736),
    (1396, "Rajat", "rajat29", 643994, 643994, 3760246),
    (537, "Gupta", "gupta2", 62064, 62064, 4248286),
    (2239, "TSOPF", "TSOPF_RS_b300_c3", 42138, 42138, 4413449),
    (1423, "GHS_psdef", "apache2", 715176, 715176, 4817870),
    (2291, "SNAP", "wiki-Talk", 2394385, 2394385, 5021410),
    (1201, "Hamrle", "Hamrle3", 1447360, 1447360, 5514242),
    (2336, "Fluorem", "PR02R", 161070, 161070, 8185136),
    (1995, "JGD_GL7d", "GL7d22", 349443, 822922, 8251000),
    (2268, "Bourchtein", "atmosmodm", 1489752, 1489752, 10319760),
    (1257, "GHS_psdef", "crankseg_1", 52804, 52804, 10614210),
    (1658, "Mittelmann", "rail4284", 4284, 1096894, 11284032),
    (1285, "DNVS", "troll", 213453, 213453, 11985111),
    (1876, "Zaoui", "kkt_power", 2063494, 2063494, 12771361),
    (2786, "SNAP", "higgs-twitter", 456626, 456626, 14855842),
    (2277, "Freescale", "circuit5M_dc", 3523317, 3523317, 14865409),
    (1514, "Pajek", "patents", 3774768, 3774768, 14970767),
    (1362, "PARSEC", "Si41Ge41H72", 185639, 185639, 15011265),
    (2294, "SNAP", "cit-Patents", 3774768, 3774768, 16518948),
    (2647, "Janna", "CoupCons3D", 416800, 416800, 17277420),
    (943, "Schenk_AFE", "af_shell4", 504855, 504855, 17562051),
    (2281, "Belcastro", "human_gene2", 14340, 14340, 18068388),
    (2547, "Janna", "StocF-1465", 1465137, 1465137, 21005389),
    (2491, "DIMACS10", "kron_g500-logn18", 262144, 262144, 21165908),
    (2329, "Dziekonski", "gsm_106857", 589446, 589446, 21758924),
    (2577, "DIMACS10", "333SP", 3712815, 3712815, 22217266),
    (2178, "JGD_Relat", "rel9", 9888048, 274669, 23667183),
    (2512, "DIMACS10", "germany_osm", 11548845, 11548845, 24738362),
    (1990, "JGD_GL7d", "GL7d17", 1548650, 955128, 25978098),
    (2896, "FlowIPM22", "Spielman_k300", 9045202, 9045202, 27226204),
    (2648, "Janna", "ML_Laplace", 377002, 377002, 27582698),
]


def select_matrices(index_db: Path) -> List[Tuple[int, str, str, int, int, int]]:
    """Draw the matrix set from the SuiteSparse index.

    Candidates are the real and binary (pattern) matrices with 10^4 to 2.9 * 10^7
    stored nonzeros.  They are split into 16 strata by ``NNZ_BINS`` x ``ROW_BINS``;
    from each stratum ``PER_STRATUM`` matrices are drawn at random with seed ``SEED``,
    at most one per SuiteSparse group, so that one family cannot fill a stratum.
    """

    con = sqlite3.connect(str(index_db))
    rows = con.execute(
        "select id, matrixgroup, name, rows, cols, nnz, dtype from matrices"
    ).fetchall()
    con.close()
    rng = random.Random(SEED)
    chosen: List[Tuple[int, str, str, int, int, int]] = []
    for lo_n, hi_n in NNZ_BINS:
        for lo_r, hi_r in ROW_BINS:
            stratum = sorted(
                r
                for r in rows
                if r[6] in ("real", "binary")
                and lo_n <= r[5] < hi_n
                and lo_r <= r[5] / r[3] < hi_r
            )
            rng.shuffle(stratum)
            groups: set = set()
            for r in stratum:
                if len(groups) == PER_STRATUM:
                    break
                if r[1] in groups:
                    continue
                groups.add(r[1])
                chosen.append((r[0], r[1], r[2], r[3], r[4], r[5]))
    return sorted(chosen, key=lambda m: m[5])


# ---------------------------------------------------------------------------
# Loading matrices
# ---------------------------------------------------------------------------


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
