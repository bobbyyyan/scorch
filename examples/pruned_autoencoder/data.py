"""Image datasets for the pruned autoencoder, as flattened tensors in [0, 1].

==========  =====================  ===========  =======  =======
name        torchvision class      input size   train    test
==========  =====================  ===========  =======  =======
``mnist``   ``MNIST``              784          60,000   10,000
``svhn``    ``SVHN``               3,072        73,257   26,032
``stl10``   ``STL10``              27,648       5,000    8,000
==========  =====================  ===========  =======  =======

Images download on first use into ``root`` (default ``$SCORCH_DATA_DIR``, else
``~/.cache/scorch/data``). STL-10's train split holds its 5,000 labeled images; its
100,000 unlabeled images are not used.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Iterator, Optional, Tuple

import torch

DATASETS = ("mnist", "svhn", "stl10")


def default_root() -> Path:
    env = os.environ.get("SCORCH_DATA_DIR")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "scorch" / "data"


def _to_tensor(ds) -> torch.Tensor:
    data = ds.data
    data = torch.as_tensor(data) if not isinstance(data, torch.Tensor) else data
    return data.reshape(data.shape[0], -1).float().div_(255.0)


def load_images(
    name: str, root: Optional[Path] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(train, test)`` images of one of ``DATASETS``, each ``(n, input size)``."""
    import torchvision

    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {', '.join(DATASETS)}")
    root = str(Path(root) if root is not None else default_root())

    def make(train: bool):
        if name == "mnist":
            return torchvision.datasets.MNIST(root, train=train, download=True)
        cls = (
            torchvision.datasets.SVHN if name == "svhn" else torchvision.datasets.STL10
        )
        return cls(root, split="train" if train else "test", download=True)

    return _to_tensor(make(True)), _to_tensor(make(False))


def batches(
    data: torch.Tensor, batch_size: int, seed: int
) -> Callable[[], Iterator[torch.Tensor]]:
    """A function that returns an iterator over one shuffled pass of ``data``; each
    call reshuffles."""
    g = torch.Generator().manual_seed(seed)

    def one_pass() -> Iterator[torch.Tensor]:
        order = torch.randperm(data.shape[0], generator=g)
        for a in range(0, data.shape[0], batch_size):
            yield data[order[a : a + batch_size]]

    return one_pass
