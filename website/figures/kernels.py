"""Write website/src/js/kernels.js: the loop nests the landing page steps through.

For the 4 x 6 example matrix stored as CSR ("ds"), DCSR ("ss") and COO ("oo"), run
``scorch.einsum("ij,j->i", A, x, format="d")`` (SpMV), check the result against
``torch.einsum`` in float64, and keep the loop nest of the C++ kernel Scorch generated:
the lines between zeroing the output and assembling the result, with comments and
blank lines removed. Run it from the repository root after changing code generation:

    PYTHONPATH=src python website/figures/kernels.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

# A fresh kernel cache, so every kernel is generated in this process.
os.environ["TORCH_EXTENSIONS_DIR"] = tempfile.mkdtemp(prefix="scorch-site-kernels-")

import torch  # noqa: E402

import scorch  # noqa: E402
import scorch._core.utils as su  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "src" / "js" / "kernels.js"
M = torch.tensor(
    [[1, 0, 0, 2, 0, 0], [0, 0, 0, 0, 0, 0], [0, 3, 4, 0, 0, 5], [6, 0, 0, 0, 7, 0]],
    dtype=torch.float32,
)
x = torch.arange(1, 7, dtype=torch.float32)

sources = []
_prepare = su._prepare_jit_build


def _record(name, cpp_sources, *args, **kwargs):
    sources.append("\n".join(cpp_sources))
    return _prepare(name, cpp_sources, *args, **kwargs)


# ops.py and stensor.py import the function by name, so replace every reference.
for module in list(sys.modules.values()):
    if getattr(module, "__name__", "").startswith("scorch") and getattr(module, "_prepare_jit_build", None) is _prepare:
        module._prepare_jit_build = _record


def loop_nest(src: str) -> str:
    lines = src.splitlines()
    start = next(i for i, ln in enumerate(lines) if "scorch_zero_dense(C_values" in ln)
    end = next(i for i, ln in enumerate(lines) if "// Assemble final result" in ln)
    kept = [ln for ln in lines[start + 1 : end] if ln.strip() and not ln.strip().startswith("//")]
    indent = min(len(ln) - len(ln.lstrip()) for ln in kept)
    return "\n".join(ln[indent:] for ln in kept)


out = {}
for fmt in ("ds", "ss", "oo"):
    A = scorch.from_torch(M, "A").to_sparse(fmt)
    before = len(sources)
    y = scorch.einsum("ij,j->i", A, x, format="d")
    y = y.to_torch() if hasattr(y, "to_torch") else y
    ref = torch.einsum("ij,j->i", M.double(), x.double()).float()
    if not torch.allclose(y, ref):
        sys.exit(f"{fmt}: SpMV result {y.tolist()} differs from torch.einsum {ref.tolist()}")
    spmv = [s for s in sources[before:] if "scorch_zero_dense(C_values" in s]
    if len(spmv) != 1:
        sys.exit(f"{fmt}: expected one SpMV kernel, found {len(spmv)}")
    out[fmt] = loop_nest(spmv[0])
    print(f"== {fmt}\n{out[fmt]}")

OUT.write_text(
    '// Loop nests that Scorch generates for scorch.einsum("ij,j->i", A, x, format="d")\n'
    "// with A the 4 x 6 example matrix in each format. Written by website/figures/kernels.py;\n"
    "// generated comments and blank lines are removed, the code is otherwise unchanged.\n"
    "window.SCORCH_KERNELS = " + json.dumps(out, indent=1) + ";\n"
)
print(f"wrote {OUT}")
