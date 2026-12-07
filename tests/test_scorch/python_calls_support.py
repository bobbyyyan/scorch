"""Count the Python calls a function makes into scorch's autograd.py, by qualified name.

test_dense_product_made_shaped.py pins the calls a training step makes there, and
test_no_gradient_wanted_makes_no_autograd_calls.py checks that a call through which no
gradient is wanted makes none. Both count with sys.setprofile and name each call by the
qualified name of its function (``_Structure.mm``, ``_SparseMM.backward``), because
several functions in autograd.py share a bare name (``forward``, ``mm``).

A code object holds its qualified name (``co_qualname``) only from Python 3.11, and
pyproject.toml admits 3.10. On 3.10 the name is read from the bytecode that makes the
function: before 3.11, MAKE_FUNCTION takes the qualified name from the stack, and the
compiler loads it as a constant right after the code object.
"""

import collections
import dis
import functools
import gc
import os
import sys
import types
from typing import Callable, Dict

AUTOGRAD_PY = os.path.join("scorch", "_core", "autograd.py")

# List, dict and set comprehensions are left out of the count: Python 3.12 inlines them
# into the function that holds them (PEP 709), so they are frames of their own, and
# calls, only before 3.12. Generator expressions are frames on every version.
_INLINED = ("<listcomp>", "<dictcomp>", "<setcomp>")


def qualified_name(code: types.CodeType) -> str:
    """The qualified name of the function whose code is ``code``, as its
    ``__qualname__`` gives it."""
    if sys.version_info >= (3, 11):
        return code.co_qualname
    return _qualified_names(code.co_filename)[code]


@functools.lru_cache(maxsize=None)
def _qualified_names(path: str) -> Dict[types.CodeType, str]:
    """Python 3.10: every code object compiled from the source file ``path``, mapped to
    its qualified name. The file is compiled with the arguments the import system uses,
    so these code objects compare equal to the ones the imported module runs."""
    with open(path, "rb") as source:
        module = compile(source.read(), path, "exec", dont_inherit=True)
    names = {}
    pending = [module]
    while pending:
        code = pending.pop()
        loaded = collections.deque(maxlen=2)
        for instruction in dis.get_instructions(code):
            # dis has already added an EXTENDED_ARG prefix into the argument of the
            # instruction that follows it, which is the instruction that loads.
            if instruction.opname == "EXTENDED_ARG":
                continue
            if instruction.opname == "MAKE_FUNCTION":
                made, name = loaded
                assert made.opname == name.opname == "LOAD_CONST", (path, made, name)
                names[made.argval] = name.argval
            loaded.append(instruction)
        pending.extend(c for c in code.co_consts if isinstance(c, types.CodeType))
    return names


def autograd_calls(call: Callable[[], object]) -> Dict[str, int]:
    """autograd.py's Python calls while ``call()`` runs, by qualified name (a generator
    counts once per resumption), with the collector off so that it cannot add any."""
    codes: collections.Counter = collections.Counter()

    def profile(frame, event, arg):
        if event == "call" and frame.f_code.co_filename.endswith(AUTOGRAD_PY):
            codes[frame.f_code] += 1

    gc.collect()
    gc.disable()
    sys.setprofile(profile)
    try:
        call()
    finally:
        sys.setprofile(None)
        gc.enable()
    calls: collections.Counter = collections.Counter()
    for code, n in codes.items():
        name = qualified_name(code)
        if not name.endswith(_INLINED):
            calls[name] += n
    return dict(calls)
