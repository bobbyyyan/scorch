"""Write website/src/js/cora-data.js: the Cora adjacency matrix for the landing page.

Input is the Planetoid file ind.cora.graph (a pickled dict from node to neighbor list,
https://github.com/kimiyoung/planetoid/tree/master/data). The graph is symmetrized,
self loops are dropped, and rows and columns are put in reverse Cuthill-McKee order
(scipy.sparse.csgraph). The nonzeros are stored as (row, column) pairs of little-endian
uint16, sorted by row and then column, base64-encoded.

    python website/figures/cora.py path/to/ind.cora.graph
"""
import base64
import collections
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee

OUT = Path(__file__).resolve().parent.parent / "src" / "js" / "cora-data.js"
N = 2708  # nodes in Cora; ind.cora.graph also lists test-set ids past this range


class _Unpickler(pickle.Unpickler):
    """Load only the dict, defaultdict, list and int objects the file holds."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "defaultdict"):
            return collections.defaultdict
        if module in ("builtins", "__builtin__") and name in ("dict", "list"):
            return {"dict": dict, "list": list}[name]
        raise pickle.UnpicklingError(f"refused {module}.{name}")


graph = _Unpickler(io.BytesIO(Path(sys.argv[1]).read_bytes()), encoding="latin1").load()
rows, cols = [], []
for i, neighbors in graph.items():
    for j in neighbors:
        if i < N and j < N and i != j:
            rows += [i, j]
            cols += [j, i]
A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N)).tocsr()
A.data[:] = 1
perm = reverse_cuthill_mckee(A, symmetric_mode=True)
B = A[perm][:, perm].tocoo()
order = np.lexsort((B.col, B.row))
pairs = np.stack([B.row[order], B.col[order]], 1).astype("<u2")
data = {"n": N, "nnz": int(B.nnz), "rcm": base64.b64encode(pairs.tobytes()).decode()}
OUT.write_text(
    "// Cora citation graph adjacency (Planetoid ind.cora.graph), symmetrized, no self loops.\n"
    "// Pairs (row, col) as little-endian uint16, sorted by row then column, with rows and\n"
    "// columns in reverse Cuthill-McKee order (scipy.sparse.csgraph).\n"
    "// Written by website/figures/cora.py.\n"
    "window.SCORCH_CORA = " + json.dumps(data) + ";\n"
)
print(f"n={N} nnz={B.nnz} -> {OUT}")
