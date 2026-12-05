"""Build a generated kernel's C++ text as Scorch builds it, for tests that lower CIN
themselves."""

import re
from pathlib import Path
from typing import Any, Tuple, Union

from scorch._core import utils
from scorch._core.compiler.codegen import GeneratedSource

_KERNEL_ABI_HEADER = (
    Path(__file__).resolve().parents[2] / "src" / "scorch" / "csrc" / "kernel_abi.h"
)


def _interface_fields() -> Tuple[str, ...]:
    """The members of ``ScorchKernelInterface`` in declaration order, read from
    csrc/kernel_abi.h so that a table written here follows the header."""

    text = _KERNEL_ABI_HEADER.read_text(encoding="utf-8")
    body = re.search(
        r"typedef struct ScorchKernelInterface \{(.*?)\} ScorchKernelInterface;",
        text,
        re.S,
    )
    assert body is not None, "csrc/kernel_abi.h declares no ScorchKernelInterface"
    code = re.sub(r"//[^\n]*", "", body.group(1))
    fields = tuple(
        re.search(r"(\w+)\s*$", declaration.strip()).group(1)  # type: ignore[union-attr]
        for declaration in code.split(";")
        if declaration.strip()
    )
    assert fields[0] == "abi_version", fields
    return fields


def interface_initializer(**fields: str) -> str:
    """The braced initializer of a ``ScorchKernelInterface`` whose named members hold
    these C++ expressions; every other member is zero, as in a designated initializer.

    Positional, in declaration order: designated initializers are C++20, and a kernel's
    translation unit is C++17 (utils._KERNEL_COMPILE_FLAGS).
    """

    order = _interface_fields()
    unknown = sorted(set(fields) - set(order))
    assert not unknown, f"ScorchKernelInterface has no member {unknown}"
    last = max((order.index(name) for name in fields), default=-1)
    return "{" + ", ".join(fields.get(name, "0") for name in order[: last + 1]) + "}"


# What codegen writes around the names a kernel library declares (codegen._macro_guarded,
# codegen._with_fixed_declarator): each name undefined as a macro and restored after it.
_PUSHED_AND_UNDEFINED = re.compile(r'^#pragma push_macro\("(\w+)"\)\n#undef \1\n', re.M)
_POPPED = re.compile(r'^#pragma pop_macro\("\w+"\)\n', re.M)
_POPPED_AT_END = re.compile(r'(?:\n#pragma pop_macro\("\w+"\))+\Z')
_SPLIT_DECLARATOR = re.compile(r'\)\n(?:#pragma pop_macro\("\w+"\)\n)+[ \t]*\{\n')


def without_push_pop_macro(source: str) -> str:
    """``source``, C++ text codegen wrote, without the ``#pragma push_macro`` /
    ``#undef`` / ``#pragma pop_macro`` lines that keep a macro from replacing the names
    a kernel library declares, and with the function's declarator back on the line of
    its opening brace: the kernel's code, for a test that reads what the kernel does
    rather than how its names are kept from macros."""

    text = _SPLIT_DECLARATOR.sub(") {\n", source)
    text = _PUSHED_AND_UNDEFINED.sub("", text)
    text = _POPPED_AT_END.sub("", text)
    return _POPPED.sub("", text)


def build_generated_kernel(
    cpp_code: Union[str, GeneratedSource], name: str = "kernel"
) -> Any:
    """Compile ``cpp_code``, a kernel library's code from ``LLIRLowerer``, after the
    packaged preamble with the current compile options, and load it through scorch_ops
    (``utils._load_kernel``). A ``GeneratedSource`` also gives the lines of each
    packaged header in it, which a failed build's error reports; a string gives none.
    The object returned is scorch_ops' ``GeneratedKernel``; its ``evaluate`` takes the
    arguments Scorch passes and returns a ``scorch_ops.Tensor``."""

    options = utils._resolve_compile_options(None)
    generated = (
        cpp_code if isinstance(cpp_code, GeneratedSource) else GeneratedSource(cpp_code)
    )
    return utils._load_kernel(
        name,
        [utils.jit_preamble_text(), generated.text],
        ["evaluate"],
        list(options.build.extra_cflags),
        list(options.build.extra_ldflags),
        compile_options=options,
        packaged_header_lines=((), generated.packaged_header_lines),
    )


def build_kernel_library(directory: str, source: str, name: str) -> Any:
    """Build a hand-written kernel library, ``source`` after the packaged preamble, in
    ``directory`` with the current compile options, and load it through scorch_ops."""

    options = utils._resolve_compile_options(None)
    request = utils._JITBuildRequest(
        name=name,
        cpp_sources=(utils.jit_preamble_text(), source),
        functions=("evaluate",),
        extra_cflags=options.build.extra_cflags,
        extra_ldflags=options.build.extra_ldflags,
        build_directory=directory,
        build_options=options.build,
    )
    return utils._build_and_load_kernel(request)
