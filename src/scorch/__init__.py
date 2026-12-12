import torch

# Compiles scorch_ops, Scorch's native extension, on the first import (later imports
# load the compiled copy); every module imported below uses it.
from ._core import _native
from ._core.ops import (
    einsum,
    fast_transpose,
    matmul,
    precompile_kernels,
    sparse_attention,
    sparse_linear,
    sparse_linear_fm,
    sparse_softmax_csr,
)
from ._core.stensor import STensor
from .exceptions import (
    CompileSpecError,
    ScorchError,
    TensorDeviceError,
    TensorFormatError,
    TensorIndexError,
    TensorLayoutError,
    TensorStorageError,
    TensorTypeError,
    TensorValidationError,
)
from ._core.format import LevelFormat, LevelType, TensorFormat, parse_format
from ._core.level_map import LevelMap
from ._core.blocked import bsc, bsr
from ._core.layout import TensorLayout, TensorMetadata, TensorSpec
from ._core.storage import SparseStorage, TensorIndex
from ._core.compiler.scheduler import RelayoutSpec, Schedule, TileSpec, schedule_force
from ._core.trace import fuse
from ._core.threads import set_num_threads
from ._core.kernel_timing import KernelTime, KernelTiming, timing
from ._core.tiling import (
    autotune,
    clear_autotune_cache,
    compiler_schedule_search_space,
    get_autotune,
    schedule_from_tuner_choice,
    set_autotune,
)

# scorch.sparse is torch.sparse's namespace with the calls Scorch answers itself;
# without this import the module __getattr__ below would return torch.sparse.
from . import sparse  # noqa: F401
from ._core import torch_operators as _torch_operators

# The import of _native is for its side effect, and torch has a _native of its own.
del _native


def _keep_pre_core_module_names():
    """Pickles written before the implementation moved to ``scorch._core`` name the
    modules its classes lived in then (``scorch.format.TensorFormat``,
    ``scorch.storage.SparseStorage``, ...); an STensor saved with ``torch.save`` is such
    a pickle. Each of those names stays in ``sys.modules`` as the module that defines the
    classes now, so the pickles still load. Nothing is bound in this package: under
    ``import scorch as torch``, ``torch.layout`` and ``torch.storage`` stay PyTorch's.
    """

    import importlib
    import sys

    for name in (
        "compiler.scheduler",
        "format",
        "layout",
        "stensor",
        "storage",
        "tiling",
        "trace",
    ):
        module = importlib.import_module(f"{__name__}._core.{name}")
        sys.modules[f"{__name__}.{name}"] = module


_keep_pre_core_module_names()
del _keep_pre_core_module_names

# torch's own + and - of sparse tensors run Scorch's kernels from here on
# (_core/torch_operators.py, module note); SCORCH_TORCH_OPERATORS=0 keeps torch's.
_torch_operators.install_from_environment()
del _torch_operators

from_torch = STensor.from_torch
from_coo = STensor.from_coo
from_csr = STensor.from_csr
from_components = STensor.from_components


# precompile_kernels()


def __getattr__(name):
    """
    This function is called when an attribute is not found in the module.
    """
    return getattr(torch, name)


__version__ = "0.1.0"

__all__ = [
    "STensor",
    "TensorSpec",
    "TensorLayout",
    "TensorMetadata",
    "SparseStorage",
    "TensorIndex",
    "TensorFormat",
    "LevelFormat",
    "LevelType",
    "LevelMap",
    "bsr",
    "bsc",
    "parse_format",
    "ScorchError",
    "TensorValidationError",
    "TensorFormatError",
    "TensorLayoutError",
    "TensorIndexError",
    "TensorStorageError",
    "TensorDeviceError",
    "TensorTypeError",
    "CompileSpecError",
    "RelayoutSpec",
    "Schedule",
    "TileSpec",
    "autotune",
    "clear_autotune_cache",
    "compiler_schedule_search_space",
    "einsum",
    "fast_transpose",
    "from_torch",
    "from_coo",
    "from_csr",
    "from_components",
    "fuse",
    "get_autotune",
    "matmul",
    "schedule_force",
    "schedule_from_tuner_choice",
    "set_autotune",
    "set_num_threads",
    "timing",
    "KernelTime",
    "KernelTiming",
    "sparse_attention",
    "sparse_linear",
    "sparse_linear_fm",
    "sparse_softmax_csr",
    "__version__",
]
