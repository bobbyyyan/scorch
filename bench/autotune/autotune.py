#!/usr/bin/env python3
"""Train and check the model of Scorch's ``learned`` autotune level for this machine.

When the dense operand of a sparse-dense product (``scorch.matmul(A, B)`` with ``A``
CSR) does not fit in the last-level cache, Scorch can run a column-panel kernel
(tile-j) or a width-strip kernel (tile-ijk) in place of the row kernel (v2). The
autotune level decides how the kernel is chosen: ``analytic`` uses a byte-count cost
model, ``balanced`` and ``max`` time the candidates, and ``learned`` predicts each
candidate's time with a model fitted to timings from this machine, then confirms the
pick against v2 once. Without a model, ``learned`` behaves as ``analytic``.

    python bench/autotune/autotune.py collect     # time the candidate kernels
    python bench/autotune/autotune.py train       # fit the model, report held-out quality
    python bench/autotune/autotune.py verify      # time scorch.matmul at every level

``collect`` writes ``bench/results/autotune/<machine id>/training.csv``; ``train``
fits the model and writes it where the learned level looks for it,
``$XDG_CACHE_HOME/scorch/autotune_model_<machine id>.json`` (by default under
``~/.cache/scorch/``); ``verify`` times the levels on the shared benchmark harness.
Set ``SCORCH_AUTOTUNE=learned`` or call ``scorch.set_autotune("learned")`` to use the
model. The machine id covers the CPU, its core count and its cache size, so a model
is never used on another machine.

The training set (``training_set.py``) includes three graphs of the GCN example
(downloaded on first use; ``--data-dir``) and nine SuiteSparse matrices
(``download`` fetches them into ``--matrix-dir``). Matrices that are not found are
skipped and listed. ``train`` needs scikit-learn (``requirements.txt``); using the
model does not.

``--smoke`` runs each command on two small synthetic matrices with the cache size
set to 256 KiB, so that they reach the tiled kernels: it checks that the commands
work, and its model is for that setting only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # bench/
sys.path.insert(0, str(Path(__file__).resolve().parent))

import collect  # noqa: E402
import train  # noqa: E402
import training_set  # noqa: E402
import verify  # noqa: E402
from suitesparse import download  # noqa: E402

SMOKE_LLC = 256 * 1024


def smoke_cache() -> None:
    """Make the selector see a 256 KiB last-level cache for the rest of the
    process."""
    from scorch._core import tiling as T

    T._llc_bytes = SMOKE_LLC
    T._reset_learned_model_cache()


def cmd_download(args: argparse.Namespace) -> int:
    root = Path(args.matrix_dir).expanduser()
    entries = [m[:6] for m in training_set.SUITESPARSE]
    failed = download(entries, root)
    print(f"{len(entries) - len(failed)} of {len(entries)} matrices in {root}")
    return 1 if failed else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser(
        "collect", help="time every candidate kernel on the training set"
    )
    collect.add_arguments(c)
    c.add_argument(
        "--smoke",
        action="store_true",
        help="two small matrices, one round: checks the command works",
    )
    t = sub.add_parser("train", help="fit the model and report its held-out quality")
    train.add_arguments(t)
    t.add_argument(
        "--smoke", action="store_true", help="use the cache size of the smoke runs"
    )
    v = sub.add_parser("verify", help="time scorch.matmul at every autotune level")
    verify.add_arguments(v)
    d = sub.add_parser("download", help="fetch the SuiteSparse matrices of the set")
    d.add_argument("--matrix-dir", default="~/suitesparse")
    args = parser.parse_args(argv)
    if getattr(args, "smoke", False):
        smoke_cache()
    commands = {
        "collect": collect.run,
        "train": train.run,
        "verify": verify.run,
        "download": cmd_download,
    }
    return commands[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
