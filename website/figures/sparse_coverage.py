"""Measure which PyTorch calls on sparse tensors compute, and write the data the site shows.

A functional test, not a benchmark: each call runs once on small operands, and its
result is compared with the same expression on dense float64 tensors.

    # in a process that never imports Scorch
    python website/figures/sparse_coverage.py probe torch  website/figures/coverage/<name>.json
    # the same calls under `import scorch as torch`
    PYTHONPATH=src python website/figures/sparse_coverage.py probe scorch website/figures/coverage/<name>.json
    # the operations compared, under PyTorch alone and through Scorch's own API
    python website/figures/sparse_coverage.py compare torch  website/figures/compare/<name>.json
    PYTHONPATH=src python website/figures/sparse_coverage.py compare scorch website/figures/compare/<name>.json
    # combine the run files into website/src/js/coverage-data.js and compare-data.js
    python website/figures/sparse_coverage.py merge

The run files are not committed; the two data files the merge writes are. The site shows
PyTorch's CPU wheels for macOS (ARM64, without MKL) and Linux (x86-64, with MKL).

`probe torch` must run in its own process: importing Scorch can change what PyTorch's
own functions do, so a run that imported it would not measure PyTorch alone.

Products: 28 spellings of a product with a sparse operand (operators, torch functions,
torch.sparse functions, F.linear, Tensor methods), for the sparse layouts COO, CSR, CSC,
BSR and BSC (and nine pairs of them for sparse x sparse), in float32, float64, float16,
bfloat16, complex64 and int64. A call's outcome is "ok" when it returns a result within
the dtype's tolerance of the float64 reference, "wrong" when it returns a different
result, and "error" when it raises. Other operations: 35 elementwise, reduction,
conversion and indexing operations on a float32 operand in each layout, with outcome
"ok" or "error" and the layout of the result.
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import re
import subprocess
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "coverage"
OUT_JS = HERE.parent / "src" / "js" / "coverage-data.js"

LAYOUTS = ["coo", "csr", "csc", "bsr", "bsc"]
DTYPES = ["float32", "float64", "float16", "bfloat16", "complex64", "int64"]
TOLERANCE = {"float32": 1e-4, "float64": 1e-10, "float16": 2e-2, "bfloat16": 5e-2, "complex64": 1e-4, "int64": 0.0}
SXS_PAIRS = [(a, a) for a in LAYOUTS] + [("coo", "csr"), ("csr", "coo"), ("csr", "csc"), ("csc", "csr")]

# (family, spelling, roles, call, reference). A role is (name, shape, "S" sparse | "D" dense).
# `call` takes the namespace the code imported as `torch` (PyTorch, or Scorch under the
# drop-in import) and the operands; `reference` takes dense float64 operands.
S64, S46, D43, D36, C63, V4, V6, X34, B6 = (6, 4), (4, 6), (4, 3), (3, 6), (6, 3), (4,), (6,), (3, 4), (6,)
PRODUCTS = [
    ("sparse x dense", "A @ X", [("A", S64, "S"), ("X", D43, "D")], lambda T, A, X: A @ X, lambda A, X: A @ X),
    ("sparse x dense", "torch.matmul(A, X)", [("A", S64, "S"), ("X", D43, "D")], lambda T, A, X: T.matmul(A, X), lambda A, X: A @ X),
    ("sparse x dense", "torch.mm(A, X)", [("A", S64, "S"), ("X", D43, "D")], lambda T, A, X: T.mm(A, X), lambda A, X: A @ X),
    ("sparse x dense", "A.mm(X)", [("A", S64, "S"), ("X", D43, "D")], lambda T, A, X: A.mm(X), lambda A, X: A @ X),
    ("sparse x dense", "torch.addmm(C, A, X)", [("C", C63, "D"), ("A", S64, "S"), ("X", D43, "D")], lambda T, C, A, X: T.addmm(C, A, X), lambda C, A, X: C + A @ X),
    ("sparse x dense", "torch.addmm(C, A, X, beta=2, alpha=3)", [("C", C63, "D"), ("A", S64, "S"), ("X", D43, "D")], lambda T, C, A, X: T.addmm(C, A, X, beta=2, alpha=3), lambda C, A, X: 2 * C + 3 * (A @ X)),
    ("sparse x dense", "torch.sparse.mm(A, X)", [("A", S64, "S"), ("X", D43, "D")], lambda T, A, X: T.sparse.mm(A, X), lambda A, X: A @ X),
    ("sparse x dense", "torch.sparse.mm(A, X, 'sum')", [("A", S64, "S"), ("X", D43, "D")], lambda T, A, X: T.sparse.mm(A, X, "sum"), lambda A, X: A @ X),
    ("sparse x dense", "torch.sparse.addmm(C, A, X)", [("C", C63, "D"), ("A", S64, "S"), ("X", D43, "D")], lambda T, C, A, X: T.sparse.addmm(C, A, X), lambda C, A, X: C + A @ X),
    ("sparse x dense", "torch.smm(A, X)", [("A", S64, "S"), ("X", D43, "D")], lambda T, A, X: T.smm(A, X), lambda A, X: A @ X),
    ("sparse x dense", "torch.hspmm(A, X)", [("A", S64, "S"), ("X", D43, "D")], lambda T, A, X: T.hspmm(A, X), lambda A, X: A @ X),
    ("sparse x dense", "torch.einsum('ij,jk->ik', A, X)", [("A", S64, "S"), ("X", D43, "D")], lambda T, A, X: T.einsum("ij,jk->ik", A, X), lambda A, X: A @ X),
    ("sparse x dense", "F.linear(x, W)", [("x", X34, "D"), ("W", S64, "S")], lambda T, x, W: T.nn.functional.linear(x, W), lambda x, W: x @ W.T),
    ("sparse x dense", "F.linear(x, W, b)", [("x", X34, "D"), ("W", S64, "S"), ("b", B6, "D")], lambda T, x, W, b: T.nn.functional.linear(x, W, b), lambda x, W, b: x @ W.T + b),
    ("dense x sparse", "X @ A", [("X", D36, "D"), ("A", S64, "S")], lambda T, X, A: X @ A, lambda X, A: X @ A),
    ("dense x sparse", "torch.matmul(X, A)", [("X", D36, "D"), ("A", S64, "S")], lambda T, X, A: T.matmul(X, A), lambda X, A: X @ A),
    ("dense x sparse", "torch.mm(X, A)", [("X", D36, "D"), ("A", S64, "S")], lambda T, X, A: T.mm(X, A), lambda X, A: X @ A),
    ("dense x sparse", "torch.addmm(C, X, A)", [("C", (3, 4), "D"), ("X", D36, "D"), ("A", S64, "S")], lambda T, C, X, A: T.addmm(C, X, A), lambda C, X, A: C + X @ A),
    ("dense x sparse", "torch.sparse.mm(X, A)", [("X", D36, "D"), ("A", S64, "S")], lambda T, X, A: T.sparse.mm(X, A), lambda X, A: X @ A),
    ("matrix x vector", "A @ v", [("A", S64, "S"), ("v", V4, "D")], lambda T, A, v: A @ v, lambda A, v: A @ v),
    ("matrix x vector", "torch.mv(A, v)", [("A", S64, "S"), ("v", V4, "D")], lambda T, A, v: T.mv(A, v), lambda A, v: A @ v),
    ("matrix x vector", "torch.addmv(y, A, v)", [("y", V6, "D"), ("A", S64, "S"), ("v", V4, "D")], lambda T, y, A, v: T.addmv(y, A, v), lambda y, A, v: y + A @ v),
    ("matrix x vector", "w @ A", [("w", V6, "D"), ("A", S64, "S")], lambda T, w, A: w @ A, lambda w, A: w @ A),
    ("sparse x sparse", "A @ B", [("A", S64, "S"), ("B", S46, "S")], lambda T, A, B: A @ B, lambda A, B: A @ B),
    ("sparse x sparse", "torch.matmul(A, B)", [("A", S64, "S"), ("B", S46, "S")], lambda T, A, B: T.matmul(A, B), lambda A, B: A @ B),
    ("sparse x sparse", "torch.mm(A, B)", [("A", S64, "S"), ("B", S46, "S")], lambda T, A, B: T.mm(A, B), lambda A, B: A @ B),
    ("sparse x sparse", "torch.sparse.mm(A, B)", [("A", S64, "S"), ("B", S46, "S")], lambda T, A, B: T.sparse.mm(A, B), lambda A, B: A @ B),
    # SDDMM: X @ Y computed only where M stores an entry. Every stored value is nonzero.
    ("sampled", "torch.sparse.sampled_addmm(M, X, Y)", [("M", S64, "S"), ("X", (6, 5), "D"), ("Y", (5, 4), "D")],
     lambda T, M, X, Y: T.sparse.sampled_addmm(M, X, Y), lambda M, X, Y: M + (X @ Y) * (M != 0)),
]

# (name, call on a sparse operand a, a second sparse operand b and a dense D)
OTHERS = [
    ("a + b", lambda T, a, b, D: a + b),
    ("a + D (dense)", lambda T, a, b, D: a + D),
    ("D + a", lambda T, a, b, D: D + a),
    ("a * b", lambda T, a, b, D: a * b),
    ("a * D", lambda T, a, b, D: a * D),
    ("a * 2.0", lambda T, a, b, D: a * 2.0),
    ("a / 2.0", lambda T, a, b, D: a / 2.0),
    ("a + 1.0", lambda T, a, b, D: a + 1.0),
    ("torch.relu(a)", lambda T, a, b, D: T.relu(a)),
    ("a.abs()", lambda T, a, b, D: a.abs()),
    ("a.sqrt()", lambda T, a, b, D: a.sqrt()),
    ("torch.tanh(a)", lambda T, a, b, D: T.tanh(a)),
    ("torch.sin(a)", lambda T, a, b, D: T.sin(a)),
    ("torch.exp(a)", lambda T, a, b, D: T.exp(a)),
    ("a.pow(2)", lambda T, a, b, D: a.pow(2)),
    ("a.sum()", lambda T, a, b, D: a.sum()),
    ("a.sum(dim=1)", lambda T, a, b, D: a.sum(dim=1)),
    ("torch.sparse.sum(a, 1)", lambda T, a, b, D: T.sparse.sum(a, 1)),
    ("a.mean()", lambda T, a, b, D: a.mean()),
    ("a.amax(1)", lambda T, a, b, D: a.amax(1)),
    ("torch.sparse.softmax(a, 1)", lambda T, a, b, D: T.sparse.softmax(a, 1)),
    ("torch.sparse.log_softmax(a, 1)", lambda T, a, b, D: T.sparse.log_softmax(a, 1)),
    ("a.to_dense()", lambda T, a, b, D: a.to_dense()),
    ("a.to_sparse()", lambda T, a, b, D: a.to_sparse()),
    ("a.to_sparse_csr()", lambda T, a, b, D: a.to_sparse_csr()),
    ("a.to_sparse_csc()", lambda T, a, b, D: a.to_sparse_csc()),
    ("a.to_sparse_bsr((2, 2))", lambda T, a, b, D: a.to_sparse_bsr((2, 2))),
    ("a.t()", lambda T, a, b, D: a.t()),
    ("a.to(torch.float64)", lambda T, a, b, D: a.to(T.float64)),
    ("a.clone()", lambda T, a, b, D: a.clone()),
    ("D.sparse_mask(a)", lambda T, a, b, D: D.sparse_mask(a)),
    ("a.index_select(0, i)", lambda T, a, b, D: a.index_select(0, T.tensor([0, 2]))),
    ("torch.cat([a, b])", lambda T, a, b, D: T.cat([a, b])),
    ("a[0]", lambda T, a, b, D: a[0]),
    ("F.dropout(a, 0.5)", lambda T, a, b, D: T.nn.functional.dropout(a, 0.5, True)),
]


def dense_operand(torch, shape, block):
    """float64 values in [0.5, 2.5) with about 40% nonzero and one all-zero row; with
    block, the nonzeros fill whole blocks so BSR and BSC store exactly them."""
    if block is None:
        mask = (torch.rand(shape, dtype=torch.float64) < 0.4).double()
    else:
        blocks = (torch.rand((shape[0] // block[0], shape[1] // block[1]), dtype=torch.float64) < 0.5).double()
        mask = blocks.repeat_interleave(block[0], 0).repeat_interleave(block[1], 1)
    mask[1, :] = 0
    return mask * (torch.rand(shape, dtype=torch.float64) * 2 + 0.5)


def to_layout(t, layout):
    return {
        "coo": lambda: t.to_sparse(),
        "csr": lambda: t.to_sparse_csr(),
        "csc": lambda: t.to_sparse_csc(),
        "bsr": lambda: t.to_sparse_bsr((2, 2)),
        "bsc": lambda: t.to_sparse_bsc((2, 2)),
    }[layout]()


def cast(torch, t, dtype):
    d = getattr(torch, dtype)
    return (t * 3).round().to(d) if dtype == "int64" else t.to(d)


def clean_message(text):
    """PyTorch's message without the paths of the machine PyTorch was built on: an
    internal assert names its source file by an absolute path, shortened here to the part
    inside PyTorch's source tree."""
    text = re.sub(r"\s*\(Triggered internally at [^)]*\)", "", text)
    return re.sub(r'"/[^"]*?/((?:aten|c10|torch)/[^"]*)"', r'"\1"', text)


def error_text(e):
    first = str(e).strip().splitlines()[0] if str(e).strip() else ""
    return clean_message(f"{type(e).__name__}: {first}")[:200]


def probe_products(torch, T):
    rows = []
    for family, spelling, roles, call, reference in PRODUCTS:
        sparse = [r[0] for r in roles if r[2] == "S"]
        layouts = [dict(zip(sparse, p)) for p in SXS_PAIRS] if len(sparse) == 2 else [{sparse[0]: l} for l in LAYOUTS]
        for lay in layouts:
            for dtype in DTYPES:
                torch.manual_seed(0)
                base = []
                for name, shape, kind in roles:
                    if kind == "S":
                        base.append(dense_operand(torch, shape, (2, 2) if lay[name] in ("bsr", "bsc") else None))
                    else:
                        base.append(torch.rand(shape, dtype=torch.float64) * 2 - 1)
                row = {"family": family, "spelling": spelling, "layouts": [lay[n] for n in sparse], "dtype": dtype}
                try:
                    args = [to_layout(cast(torch, b, dtype), lay[n]) if k == "S" else cast(torch, b, dtype)
                            for b, (n, _, k) in zip(base, roles)]
                    out = call(T, *args)
                    got = out.to_dense() if out.layout != torch.strided else out
                    got = got.to(torch.complex128 if dtype == "complex64" else torch.float64)
                    ref = reference(*[cast(torch, b, dtype).to(torch.float64) for b in base])
                    err = (got - ref).abs().max().item() / max(ref.abs().max().item(), 1e-30)
                    row["outcome"] = "ok" if err <= TOLERANCE[dtype] else "wrong"
                    row["result_layout"] = str(out.layout).replace("torch.", "")
                    if row["outcome"] == "wrong":
                        row["error"] = f"relative error {err:.2g}"
                except Exception as e:
                    row["outcome"] = "error"
                    row["error"] = error_text(e)
                rows.append(row)
    return rows


def probe_others(torch, T):
    rows = []
    for name, call in OTHERS:
        for layout in LAYOUTS:
            torch.manual_seed(0)
            block = (2, 2) if layout in ("bsr", "bsc") else None
            a, b = (to_layout(dense_operand(torch, (6, 4), block).float(), layout) for _ in range(2))
            D = torch.rand(6, 4)
            row = {"op": name, "layout": layout}
            try:
                out = call(T, a, b, D)
                row["outcome"] = "ok"
                row["result_layout"] = str(getattr(out, "layout", type(out).__name__)).replace("torch.", "")
            except Exception as e:
                row["outcome"] = "error"
                row["error"] = error_text(e)
            rows.append(row)
    return rows


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], cwd=HERE, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        # a tree without .git, such as a git archive: the commit it was made from, if given
        return os.environ.get("SCORCH_COMMIT")


def probe(run, out_path):
    import torch

    warnings.filterwarnings("ignore")
    T = importlib.import_module("scorch") if run == "scorch" else torch
    meta = {
        "run": run,
        "os": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mkl": torch.backends.mkl.is_available(),
    }
    if run == "scorch":
        meta["scorch"] = T.__version__
        meta["commit"] = git_commit()
    data = {"meta": meta, "products": probe_products(torch, T), "others": probe_others(torch, T)}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(data, indent=1) + "\n")
    ok = sum(r["outcome"] == "ok" for r in data["products"])
    print(f"{out_path}: {ok} of {len(data['products'])} product calls ok; torch {torch.__version__}, MKL {meta['mkl']}")


def merge():
    runs = [json.loads(p.read_text()) for p in sorted(DATA.glob("*.json"))]
    first = runs[0]
    calls = [[row["family"], row["spelling"], row["layouts"], row["dtype"]] for row in first["products"]]
    others = [[row["op"], row["layout"]] for row in first["others"]]
    messages = []

    def message_index(row):
        if "error" not in row:
            return -1
        text = clean_message(row["error"])
        if text not in messages:
            messages.append(text)
        return messages.index(text)

    compact = []
    for r in runs:
        assert [[x["family"], x["spelling"], x["layouts"], x["dtype"]] for x in r["products"]] == calls
        assert [[x["op"], x["layout"]] for x in r["others"]] == others
        compact.append({
            "meta": r["meta"],
            # one letter per call, in the order of `calls` and `others`: o ok, w wrong, e error
            "products": "".join(row["outcome"][0] for row in r["products"]),
            "others": "".join(row["outcome"][0] for row in r["others"]),
            # index into `messages` per call, or -1
            "product_messages": [message_index(row) for row in r["products"]],
            "other_messages": [message_index(row) for row in r["others"]],
        })
    body = json.dumps({"calls": calls, "others": others, "messages": messages, "runs": compact},
                      separators=(",", ":"))
    OUT_JS.write_text(
        "// Which PyTorch calls on sparse tensors compute, under `import torch` and under\n"
        "// `import scorch as torch`, on each machine measured.\n"
        "// Written by website/figures/sparse_coverage.py.\n"
        f"window.SCORCH_COVERAGE = {body};\n"
    )
    for r in compact:
        m = r["meta"]
        print(f"{m['os']} {m['machine']} {m['run']}: {r['products'].count('o')} of {len(calls)} product calls ok,"
              f" {r['others'].count('o')} of {len(others)} other calls ok")
    print(f"wrote {OUT_JS} from {len(runs)} runs, {len(messages)} distinct messages")


# ---------------------------------------------------------------------------------------
# Operations compared between PyTorch and Scorch. For each operation, storage format and
# dtype: PyTorch computes it when any of its spellings returns the right result; Scorch is
# called through its own API (scorch.einsum, STensor operators) on Scorch tensors.
# ---------------------------------------------------------------------------------------
OP_DTYPES = ["float32", "float64", "float16", "bfloat16", "complex64", "int64", "int32", "int8", "uint8"]
OP_FORMATS = ["coo", "csr", "csc", "dcsr", "dcsc", "bsr", "bsc"]
OP_FORMATS_3D = ["coo3", "csf", "dss"]
TORCH_LAYOUT = {"coo": "coo", "csr": "csr", "csc": "csc", "bsr": "bsr", "bsc": "bsc", "coo3": "coo"}
# Scorch's format for each column: the level formats and whether the mode order is
# transposed, or for BSR and BSC the STensor method that converts to PyTorch's block
# layout, called with blocks of 2 x 2 as PyTorch's tensors are.
SCORCH_FORMAT = {"coo": ("oo", False), "csr": ("ds", False), "csc": ("ds", True), "dcsr": ("ss", False),
                 "dcsc": ("ss", True), "bsr": ("to_sparse_bsr", False), "bsc": ("to_sparse_bsc", False),
                 "coo3": ("ooo", False), "csf": ("sss", False), "dss": ("dss", False)}
E = "einsum"

# (key, label, roles, PyTorch spellings [(spelling, call(torch, *operands))], Scorch call, reference)
# Roles: (name, shape, kind): "S" sparse in the column's format, "R" sparse in CSR whatever the
# column, "P" a sparse pattern (stored values 1) in the column's format, "D" dense.
OPS = [
    ("spmm", "Sparse × dense (SpMM)", [("A", (6, 4), "S"), ("X", (4, 3), "D")],
     [("A @ X", lambda t, A, X: A @ X), ("torch.mm(A, X)", lambda t, A, X: t.mm(A, X)),
      ("torch.sparse.mm(A, X)", lambda t, A, X: t.sparse.mm(A, X)), ("torch.smm(A, X)", lambda t, A, X: t.smm(A, X)),
      ("torch.hspmm(A, X)", lambda t, A, X: t.hspmm(A, X)), ("torch.einsum('ij,jk->ik', A, X)", lambda t, A, X: t.einsum("ij,jk->ik", A, X))],
     lambda s, A, X: s.einsum("ij,jk->ik", A, X, format="dd"), lambda A, X: A @ X),
    ("dxs", "Dense × sparse", [("X", (3, 6), "D"), ("A", (6, 4), "S")],
     [("X @ A", lambda t, X, A: X @ A), ("torch.mm(X, A)", lambda t, X, A: t.mm(X, A)),
      ("torch.sparse.mm(X, A)", lambda t, X, A: t.sparse.mm(X, A)), ("torch.einsum('ij,jk->ik', X, A)", lambda t, X, A: t.einsum("ij,jk->ik", X, A))],
     lambda s, X, A: s.einsum("ij,jk->ik", X, A, format="dd"), lambda X, A: X @ A),
    ("spmv", "Sparse matrix × vector (SpMV)", [("A", (6, 4), "S"), ("v", (4,), "D")],
     [("A @ v", lambda t, A, v: A @ v), ("torch.mv(A, v)", lambda t, A, v: t.mv(A, v)),
      ("torch.einsum('ij,j->i', A, v)", lambda t, A, v: t.einsum("ij,j->i", A, v))],
     lambda s, A, v: s.einsum("ij,j->i", A, v, format="d"), lambda A, v: A @ v),
    ("vxs", "Vector × sparse matrix", [("w", (6,), "D"), ("A", (6, 4), "S")],
     [("w @ A", lambda t, w, A: w @ A), ("torch.einsum('i,ij->j', w, A)", lambda t, w, A: t.einsum("i,ij->j", w, A))],
     lambda s, w, A: s.einsum("i,ij->j", w, A, format="d"), lambda w, A: w @ A),
    ("spgemm", "Sparse × sparse (SpGEMM)", [("A", (6, 4), "S"), ("B", (4, 6), "S")],
     [("A @ B", lambda t, A, B: A @ B), ("torch.mm(A, B)", lambda t, A, B: t.mm(A, B)),
      ("torch.sparse.mm(A, B)", lambda t, A, B: t.sparse.mm(A, B)), ("torch.einsum('ij,jk->ik', A, B)", lambda t, A, B: t.einsum("ij,jk->ik", A, B))],
     lambda s, A, B: s.einsum("ij,jk->ik", A, B, format="ds"), lambda A, B: A @ B),
    ("spgemm_csr", "Sparse × sparse, right operand in CSR", [("A", (6, 4), "S"), ("B", (4, 6), "R")],
     [("A @ B", lambda t, A, B: A @ B), ("torch.mm(A, B)", lambda t, A, B: t.mm(A, B)),
      ("torch.sparse.mm(A, B)", lambda t, A, B: t.sparse.mm(A, B))],
     lambda s, A, B: s.einsum("ij,jk->ik", A, B, format="ds"), lambda A, B: A @ B),
    ("sddmm", "Sampled dense × dense (SDDMM)", [("M", (6, 4), "P"), ("X", (6, 5), "D"), ("Y", (5, 4), "D")],
     [("torch.sparse.sampled_addmm(M, X, Y, beta=0)", lambda t, M, X, Y: t.sparse.sampled_addmm(M, X, Y, beta=0)),
      ("M * (X @ Y)", lambda t, M, X, Y: M * (X @ Y)),
      ("torch.einsum('ij,ik,kj->ij', M, X, Y)", lambda t, M, X, Y: t.einsum("ij,ik,kj->ij", M, X, Y))],
     lambda s, M, X, Y: s.einsum("ij,ik,kj->ij", M, X, Y, format="ds"), lambda M, X, Y: M * (X @ Y)),
    ("mul_ss", "Sparse ⊙ sparse (elementwise)", [("A", (6, 4), "S"), ("B", (6, 4), "S")],
     [("A * B", lambda t, A, B: A * B), ("torch.einsum('ij,ij->ij', A, B)", lambda t, A, B: t.einsum("ij,ij->ij", A, B))],
     lambda s, A, B: s.einsum("ij,ij->ij", A, B, format="ds"), lambda A, B: A * B),
    ("mul_sd", "Sparse ⊙ dense (elementwise)", [("A", (6, 4), "S"), ("D", (6, 4), "D")],
     [("A * D", lambda t, A, D: A * D), ("torch.einsum('ij,ij->ij', A, D)", lambda t, A, D: t.einsum("ij,ij->ij", A, D))],
     lambda s, A, D: s.einsum("ij,ij->ij", A, D, format="ds"), lambda A, D: A * D),
    ("add_ss", "Sparse + sparse", [("A", (6, 4), "S"), ("B", (6, 4), "S")],
     [("A + B", lambda t, A, B: A + B)],
     lambda s, A, B: A + B, lambda A, B: A + B),
    ("rowsum", "Row sums", [("A", (6, 4), "S")],
     [("A.sum(dim=1)", lambda t, A: A.sum(dim=1)), ("torch.sparse.sum(A, 1)", lambda t, A: t.sparse.sum(A, 1)),
      ("torch.einsum('ij->i', A)", lambda t, A: t.einsum("ij->i", A))],
     lambda s, A: s.einsum("ij->i", A, format="d"), lambda A: A.sum(dim=1)),
]
OPS_3D = [
    ("ttv", "Tensor × vector", [("T", (4, 5, 6), "S"), ("v", (6,), "D")],
     [("T @ v", lambda t, T, v: T @ v), ("torch.einsum('ijk,k->ij', T, v)", lambda t, T, v: t.einsum("ijk,k->ij", T, v))],
     lambda s, T, v: s.einsum("ijk,k->ij", T, v, format="dd"), lambda T, v: T @ v),
    ("ttm", "Tensor × matrix", [("T", (4, 5, 6), "S"), ("M", (6, 3), "D")],
     [("T @ M", lambda t, T, M: T @ M), ("torch.bmm(T, M.expand(4, 6, 3))", lambda t, T, M: t.bmm(T, M.expand(4, 6, 3))),
      ("torch.einsum('ijk,kl->ijl', T, M)", lambda t, T, M: t.einsum("ijk,kl->ijl", T, M))],
     lambda s, T, M: s.einsum("ijk,kl->ijl", T, M, format="ddd"), lambda T, M: T @ M),
    ("mttkrp", "MTTKRP", [("T", (4, 5, 6), "S"), ("B", (5, 3), "D"), ("C", (6, 3), "D")],
     [("torch.einsum('ijk,jr,kr->ir', T, B, C)", lambda t, T, B, C: t.einsum("ijk,jr,kr->ir", T, B, C))],
     lambda s, T, B, C: s.einsum("ijk,jr,kr->ir", T, B, C, format="dd"),
     lambda T, B, C: __import__("torch").einsum("ijk,jr,kr->ir", T, B, C)),
]


def op_values(torch, shape, kind, dtype):
    """float64 operand values. Integer dtypes get small whole numbers so that int8 and
    uint8 products cannot overflow; patterns store ones."""
    integer = dtype in ("int64", "int32", "int8", "uint8")
    if kind == "D":
        v = torch.rand(shape, dtype=torch.float64) * 2
        return v.round() if integer else v - 1
    mask = (torch.rand(shape, dtype=torch.float64) < 0.4).double()
    if len(shape) == 2:
        mask[1, :] = 0
    if kind == "P":
        return mask
    v = torch.rand(shape, dtype=torch.float64) * 2 + 0.5
    return mask * (v.round() if integer else v)


def op_values_blocked(torch, shape, kind, dtype):
    """As op_values, with nonzeros filling whole 2 x 2 blocks, for BSR and BSC."""
    integer = dtype in ("int64", "int32", "int8", "uint8")
    blocks = (torch.rand((shape[0] // 2, shape[1] // 2), dtype=torch.float64) < 0.5).double()
    mask = blocks.repeat_interleave(2, 0).repeat_interleave(2, 1)
    if kind == "P":
        return mask
    v = torch.rand(shape, dtype=torch.float64) * 2 + 0.5
    return mask * (v.round() if integer else v)


def probe_ops(torch, run):
    scorch = importlib.import_module("scorch") if run == "scorch" else None
    rows = []
    for ops, formats in ((OPS, OP_FORMATS), (OPS_3D, OP_FORMATS_3D)):
        for key_, label, roles, spellings, scorch_call, reference in ops:
            for fmt in formats:
                for dtype in OP_DTYPES:
                    torch.manual_seed(0)
                    row = {"op": key_, "label": label, "format": fmt, "dtype": dtype}
                    available = fmt in (TORCH_LAYOUT if run == "torch" else SCORCH_FORMAT)
                    if not available:
                        row["outcome"] = "none"
                        rows.append(row)
                        continue
                    base = []
                    for name, shape, kind in roles:
                        blocked = kind in ("S", "P") and fmt in ("bsr", "bsc")
                        base.append((op_values_blocked if blocked else op_values)(torch, shape, kind, dtype))
                    ref = reference(*[b.to(getattr(torch, dtype)).to(torch.float64) for b in base])

                    def operand(b, kind):
                        t = b.to(getattr(torch, dtype))
                        if kind == "D":
                            return t
                        f = "csr" if kind == "R" else fmt
                        if run == "torch":
                            return to_layout(t, TORCH_LAYOUT[f])
                        level, transposed = SCORCH_FORMAT[f]
                        st = scorch.from_torch(t, "T")
                        if level.startswith("to_sparse_"):
                            return getattr(st, level)((2, 2))
                        st = st.to_sparse(level)
                        return st.change_mode_order([1, 0]) if transposed else st

                    def outcome(call):
                        try:
                            args = [operand(b, k) for b, (_, _, k) in zip(base, roles)]
                            out = call(args)
                            if scorch is not None and isinstance(out, scorch.STensor):
                                # in the layout of the result's format, sparse for a sparse one
                                out = out.to_torch()
                            got = out.to_dense() if out.layout != torch.strided else out
                            got = got.to(torch.complex128 if dtype == "complex64" else torch.float64)
                            if got.shape != ref.shape:
                                return "wrong", f"result shape {tuple(got.shape)}"
                            err = (got - ref).abs().max().item() / max(ref.abs().max().item(), 1e-30)
                            return ("ok", None) if err <= TOLERANCE.get(dtype, 0.0) else ("wrong", f"relative error {err:.2g}")
                        except Exception as e:
                            return "error", error_text(e)

                    if run == "torch":
                        results = [(sp, *outcome(lambda a, f=f: f(torch, *a))) for sp, f in spellings]
                        row["spellings"] = [[sp, o, m] for sp, o, m in results]
                        row["outcome"] = "ok" if any(o == "ok" for _, o, _ in results) else (
                            "wrong" if any(o == "wrong" for _, o, _ in results) else "error")
                    else:
                        o, m = outcome(lambda a: scorch_call(scorch, *a))
                        row["outcome"] = o
                        if m:
                            row["error"] = m
                    rows.append(row)
    return rows


def probe_ops_main(run, out_path):
    import torch

    warnings.filterwarnings("ignore")
    meta = {"run": run, "os": platform.system(), "machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "mkl": torch.backends.mkl.is_available()}
    if run == "scorch":
        meta["scorch"] = importlib.import_module("scorch").__version__
        meta["commit"] = git_commit()
    rows = probe_ops(torch, run)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"meta": meta, "ops": rows}, indent=1) + "\n")
    avail = [r for r in rows if r["outcome"] != "none"]
    print(f"{out_path}: {sum(r['outcome'] == 'ok' for r in avail)} of {len(avail)} available calls ok"
          f" ({len(rows)} cells); torch {torch.__version__}, MKL {meta['mkl']}")


COMPARE = HERE / "compare"
OUT_COMPARE_JS = HERE.parent / "src" / "js" / "compare-data.js"


def merge_compare():
    """Combine website/figures/compare/*.json into website/src/js/compare-data.js."""
    runs = [json.loads(p.read_text()) for p in sorted(COMPARE.glob("*.json"))]
    cells = [[r["op"], r["format"], r["dtype"]] for r in runs[0]["ops"]]
    labels = {r["op"]: r["label"] for r in runs[0]["ops"]}
    messages, spellings = [], []

    def idx(lst, value):
        if value not in lst:
            lst.append(value)
        return lst.index(value)

    compact = []
    for r in runs:
        assert [[x["op"], x["format"], x["dtype"]] for x in r["ops"]] == cells
        entry = {"meta": r["meta"], "outcomes": "".join(x["outcome"][0] for x in r["ops"])}
        if r["meta"]["run"] == "torch":
            # per cell: [spelling index, outcome letter, message index or -1] for each spelling
            entry["detail"] = [[[idx(spellings, sp), o[0], idx(messages, clean_message(m)) if m else -1]
                                for sp, o, m in x.get("spellings", [])] for x in r["ops"]]
        else:
            entry["detail"] = [idx(messages, clean_message(x["error"])) if "error" in x else -1 for x in r["ops"]]
        compact.append(entry)
    body = json.dumps({"ops": [[k, labels[k]] for k in dict.fromkeys(c[0] for c in cells)],
                       "formats": OP_FORMATS, "formats3d": OP_FORMATS_3D, "dtypes": OP_DTYPES,
                       "cells": cells, "spellings": spellings, "messages": messages, "runs": compact},
                      separators=(",", ":"))
    OUT_COMPARE_JS.write_text(
        "// Which sparse operations PyTorch and Scorch compute, for each storage format and dtype,\n"
        "// on each machine measured. Written by website/figures/sparse_coverage.py.\n"
        f"window.SCORCH_COMPARE = {body};\n"
    )
    for r in compact:
        m = r["meta"]
        o = r["outcomes"]
        print(f"{m['os']} {m['machine']} {m['run']}: {o.count('o')} of {len(o) - o.count('n')} available cells ok")
    print(f"wrote {OUT_COMPARE_JS}: {len(runs)} runs, {len(messages)} messages, {len(spellings)} spellings")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "probe" and sys.argv[2] in ("torch", "scorch"):
        probe(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "compare" and sys.argv[2] in ("torch", "scorch"):
        probe_ops_main(sys.argv[2], sys.argv[3])
    elif sys.argv[1:] == ["merge"]:
        merge()
        merge_compare()
    else:
        sys.exit(__doc__)
