"""Count the Python calls a function makes into scorch's autograd.py, by qualified name.

test_dense_product_made_shaped.py pins the calls a training step makes there, and
test_no_gradient_wanted_makes_no_autograd_calls.py checks that a call through which no
gradient is wanted makes none. Both count with sys.setprofile and name each call by the
qualified name of its function (``co_qualname``: ``_Structure.mm``,
``_SparseMM.backward``), because several functions in autograd.py share a bare name
(``forward``, ``mm``).
"""

import collections
import gc
import os
import sys
from typing import Callable, Dict

AUTOGRAD_PY = os.path.join("scorch", "_core", "autograd.py")

# List, dict and set comprehensions are left out of the count: Python 3.12 inlines them
# into the function that holds them (PEP 709), so they are frames of their own, and
# calls, only on 3.11. Generator expressions are frames on every version.
_INLINED = ("<listcomp>", "<dictcomp>", "<setcomp>")


def autograd_calls(call: Callable[[], object]) -> Dict[str, int]:
    """autograd.py's Python calls while ``call()`` runs, by qualified name (a generator
    counts once per resumption), with the collector off so that it cannot add any."""
    calls: collections.Counter = collections.Counter()

    def profile(frame, event, arg):
        code = frame.f_code
        if (
            event == "call"
            and code.co_filename.endswith(AUTOGRAD_PY)
            and not code.co_qualname.endswith(_INLINED)
        ):
            calls[code.co_qualname] += 1

    gc.collect()
    gc.disable()
    sys.setprofile(profile)
    try:
        call()
    finally:
        sys.setprofile(None)
        gc.enable()
    return dict(calls)
