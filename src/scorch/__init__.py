import torch

# Compiles scorch_ops, Scorch's native extension, on the first import (later imports
# load the compiled copy); every module imported below uses it.
from . import _native  # noqa: F401
from .ops import (
    einsum,
    fast_transpose,
    matmul,
    precompile_kernels,
    sparse_attention,
    sparse_linear,
    sparse_linear_fm,
    sparse_softmax_csr,
)
from .stensor import STensor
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
from .format import LevelFormat, LevelType, TensorFormat, parse_format
from .layout import TensorLayout, TensorMetadata, TensorSpec
from .storage import SparseStorage, TensorIndex
from .compiler.scheduler import RelayoutSpec, Schedule, TileSpec, schedule_force
from .trace import compile
from .threads import set_num_threads
from .tiling import (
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


__version__ = "0.0.1"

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
    "compile",
    "einsum",
    "fast_transpose",
    "from_torch",
    "from_coo",
    "from_csr",
    "from_components",
    "get_autotune",
    "matmul",
    "schedule_force",
    "schedule_from_tuner_choice",
    "set_autotune",
    "set_num_threads",
    "sparse_attention",
    "sparse_linear",
    "sparse_linear_fm",
    "sparse_softmax_csr",
    "__version__",
]
