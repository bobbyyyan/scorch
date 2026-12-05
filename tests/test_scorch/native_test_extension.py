"""Test extensions that compile scorch_ops' own native code (``csrc/header.h``).

A test that holds a native rule (a validation, a growth bound, a workspace) to its Python
table or to its documented behavior compiles the rule into an extension of its own and
calls it. ``header.h`` is scorch_ops' prelude, and ``native_abi.h``, which it includes,
builds into scorch_ops only (``SCORCH_ABI_WATCH_OWNER``). So the test extension is built
as scorch_ops is: with ``SCORCH_ABI_WATCH_OWNER`` defined, in the C++ standard torch's
extension builder chooses.

The extension is a second owner, so it has its own copy of the owner's state (the write-
witness table and the thread-policy count in ``scorch_policy.h``), which scorch_ops never
writes. A rule tested this way must read neither. Its name holds a digest of every header
in ``csrc/`` and of the source, so an edited header is never served by an older build.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

from torch.utils.cpp_extension import load_inline

CSRC = Path(__file__).resolve().parents[2] / "src" / "scorch" / "csrc"

# As scorch_ops is compiled (the first of scorch._core._native.EXTRA_COMPILE_ARGS).
_OWNER_FLAGS = ("-DSCORCH_ABI_WATCH_OWNER=1",)


def load_native_test_extension(
    stem: str,
    source: str,
    functions: Sequence[str],
    extra_cflags: Sequence[str] = ("-O0",),
) -> Any:
    """Build (or load the cached build of) ``source``, which includes headers from
    ``csrc/``, as a torch extension named after ``stem`` and the digest above."""

    flags = list(_OWNER_FLAGS) + list(extra_cflags)
    digest = hashlib.sha256()
    for header in sorted(CSRC.glob("*.h")):
        digest.update(header.name.encode() + b"\0" + header.read_bytes() + b"\0")
    digest.update(source.encode() + b"\0" + "\0".join(flags).encode())
    return load_inline(
        name=f"{stem}_{digest.hexdigest()[:12]}",
        cpp_sources=source,
        functions=list(functions),
        extra_include_paths=[str(CSRC)],
        extra_cflags=flags,
        verbose=False,
    )
