"""Linking the C++ runtime into a library that does not share it with PyTorch.

A process holds one libstdc++, the first one loaded, and ``import torch`` loads the
system's. A library built by a newer compiler can need symbols that one lacks, and then
it cannot load: gcc 13 instantiates std::string's members in a C++20 translation unit
itself, and they call ``_M_replace_cold`` (GLIBCXX_3.4.31), where the system libstdc++
of Ubuntu 20.04 ends at GLIBCXX_3.4.28 and CXXABI_1.3.12.

Two libraries Scorch builds can hold their own copy instead, linked statically with its
symbols kept local, because nothing of the runtime crosses their interfaces: their
interfaces are C (arrays, callbacks, and release functions that live in the library),
and no exception leaves either side. They are a generated kernel's library
(``compiler/compile_options.py``, ``KernelCxxRuntime``) and scorch_kernels, the library
of the hand-written kernels (``_native.py``). scorch_ops cannot: it passes PyTorch's C++
objects to and from PyTorch.

This module holds what both links share, and imports nothing of Scorch or PyTorch, so
``_native.py`` can use it while scorch_ops is being loaded.
"""

import struct
from typing import Tuple

# The archives a static C++ runtime links: libstdc++ itself, and libgcc_eh, the unwinder
# -static-libgcc puts in place of libgcc_s.
STATIC_RUNTIME_ARCHIVES: Tuple[str, ...] = ("libstdc++.a", "libgcc_eh.a")

# The link flags of a static C++ runtime: libstdc++ and libgcc linked into the library,
# their symbols kept local (--exclude-libs), and the sections nothing reaches dropped
# (--gc-sections).
STATIC_RUNTIME_LINK_FLAGS: Tuple[str, ...] = (
    "-static-libstdc++",
    "-static-libgcc",
    "-Wl,--exclude-libs,ALL",
    "-Wl,--gc-sections",
)

# The archives carry their own debug information, which would make a generated kernel's
# library about 8.9 MB instead of 0.75 MB (gcc 13 on x86-64 Linux, 2026-12-02). A link
# leaves debug information out (-S) when no object it links has any, so then it drops
# only the archives'. An object compiled with -g (by a compiler wrapper such as
# tests/sanitizers/sanitizer_cxx.sh) keeps all of it.
STRIP_DEBUG_FLAG = "-Wl,-S"


def elf_object_has_debug_info(path: str) -> bool:
    """Whether the ELF file at ``path`` has a DWARF ``.debug_info`` section (or
    ``.zdebug_info``, the old name of a compressed one), read from its section headers.
    A file that cannot be read, or is not ELF, has none."""

    try:
        with open(path, "rb") as file:
            data = file.read()
    except OSError:
        return False
    if len(data) < 6 or data[:4] != b"\x7fELF" or data[4] not in (1, 2):
        return False
    if data[5] not in (1, 2):
        return False
    order = "<" if data[5] == 1 else ">"
    try:
        if data[4] == 2:  # ELFCLASS64
            (table,) = struct.unpack_from(order + "Q", data, 0x28)
            entry_size, count, names_index = struct.unpack_from(
                order + "HHH", data, 0x3A
            )
            header = order + "IIQQQQIIQQ"
        else:  # ELFCLASS32
            (table,) = struct.unpack_from(order + "I", data, 0x20)
            entry_size, count, names_index = struct.unpack_from(
                order + "HHH", data, 0x2E
            )
            header = order + "IIIIIIIIII"
        if table == 0 or entry_size < struct.calcsize(header):
            return False

        def section(index: int) -> Tuple[int, ...]:
            return struct.unpack_from(header, data, table + index * entry_size)

        first = section(0)
        if count == 0:  # more sections than e_shnum holds: section 0's sh_size
            count = first[5]
        if names_index == 0xFFFF:  # SHN_XINDEX: section 0's sh_link
            names_index = first[6]
        names_offset, names_size = section(names_index)[4:6]
        names = data[names_offset : names_offset + names_size]
        for index in range(count):
            start = section(index)[0]
            name = names[start : names.find(b"\0", start)]
            if name in (b".debug_info", b".zdebug_info"):
                return True
    except (struct.error, IndexError):
        return False
    return False
