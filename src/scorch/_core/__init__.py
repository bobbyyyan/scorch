"""Scorch's implementation. The public API is the ``scorch`` package itself.

Every implementation module lives here so that the ``scorch`` namespace holds only the
public API: under ``import scorch as torch``, a name ``scorch`` does not define is
PyTorch's own, and a module added here cannot hide one of PyTorch's names.
"""

import os

# The ``scorch`` package directory, which holds ``csrc/`` (the C++ sources).
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
