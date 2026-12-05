"""Scorch's native extension, compiled for this machine the first time it is imported.

The compiled module is not part of Scorch's distribution. ``scorch._core._native`` compiles it
from the package's C++ sources, or loads the copy it compiled before, and this module
puts the compiled module in ``sys.modules`` in its own place, so that
``import scorch_ops`` binds the extension whether or not ``scorch`` was imported first.
"""

import importlib
import sys

# Marks this module while it runs: ``scorch._core._native.ensure_loaded`` meets it half
# executed when ``import scorch_ops`` comes before ``import scorch``.
_SCORCH_OPS_SHIM = True

sys.modules[__name__] = importlib.import_module("scorch._core._native").load()
