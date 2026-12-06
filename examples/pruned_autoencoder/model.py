"""A pruned autoencoder whose sparse weight matrices run on Scorch.

The model is a four-layer fully connected autoencoder for images (encoder
``input -> h1 -> h2``, decoder ``h2 -> h1 -> input``, ReLU between layers and a sigmoid
at the output). It is trained dense, then pruned by gradual magnitude pruning (Zhu and
Gupta, 2017): during fine-tuning, the smallest-magnitude weights of each layer are set
to zero, the fraction rising along

    s(t) = s_final + (s_initial - s_final) * (1 - t / T) ** 3,    0 <= t <= T

until every layer reaches the target sparsity, and training continues with that mask
fixed. Starting each target from the previous one gives one model per sparsity
(``SPARSITIES``).

A pruned layer computes ``act(W x + b)`` with ``W`` sparse. ``SparseAutoencoder`` keeps
each ``W`` as a CSR matrix and runs the four layers with ``scorch.sparse_linear_fm``,
which computes the sparse product, the bias and the activation in one kernel, on
activations stored feature by feature ``(features, batch)``, so the batch is transposed
once on the way in and once on the way out.

This module imports only PyTorch and Scorch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

import scorch

LAYERS = ("enc1", "enc2", "dec1", "dec2")
ACTIVATIONS = ("relu", "relu", "relu", "sigmoid")
SPARSITIES = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)


@dataclass(frozen=True)
class Config:
    input_dim: int
    hidden: Tuple[int, int]
    dense_epochs: int
    # Epochs of gradual pruning from one sparsity to the next, then of training
    # with the mask fixed.
    ramp_epochs: int = 2
    finetune_epochs: int = 2
    lr: float = 1e-3
    batch_size: int = 256


CONFIGS: Dict[str, Config] = {
    "mnist": Config(784, (1024, 512), dense_epochs=20),
    "svhn": Config(3072, (2048, 1024), dense_epochs=10),
    "stl10": Config(27648, (4096, 2048), dense_epochs=30),
}


class Autoencoder(nn.Module):
    """The dense model, trained and pruned in PyTorch."""

    def __init__(self, input_dim: int, hidden: Sequence[int]) -> None:
        super().__init__()
        h1, h2 = hidden
        self.enc1 = nn.Linear(input_dim, h1)
        self.enc2 = nn.Linear(h1, h2)
        self.dec1 = nn.Linear(h2, h1)
        self.dec2 = nn.Linear(h1, input_dim)

    def layers(self) -> Iterator[nn.Linear]:
        return (getattr(self, name) for name in LAYERS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.enc1(x))
        x = F.relu(self.enc2(x))
        x = F.relu(self.dec1(x))
        return torch.sigmoid(self.dec2(x))


def magnitude_masks(model: Autoencoder, sparsity: float) -> Dict[str, torch.Tensor]:
    """For each layer, the mask that keeps its ``1 - sparsity`` largest-magnitude
    weights."""
    masks = {}
    for name, layer in zip(LAYERS, model.layers()):
        w = layer.weight.detach().abs().flatten()
        drop = int(round(sparsity * w.numel()))
        mask = torch.ones_like(w, dtype=torch.bool)
        if drop > 0:
            mask[torch.topk(w, drop, largest=False).indices] = False
        masks[name] = mask.view_as(layer.weight)
    return masks


def apply_masks(model: Autoencoder, masks: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, layer in zip(LAYERS, model.layers()):
            layer.weight.mul_(masks[name])


def cubic_sparsity(step: int, total: int, s_initial: float, s_final: float) -> float:
    """Zhu and Gupta's schedule: ``s_final`` at ``step = total``."""
    t = min(max(step / max(total, 1), 0.0), 1.0)
    return s_final + (s_initial - s_final) * (1.0 - t) ** 3


def _epochs(
    model: Autoencoder,
    batches: Callable[[], Iterable[torch.Tensor]],
    epochs: int,
    opt: torch.optim.Optimizer,
    on_step: Optional[Callable[[int], None]] = None,
) -> float:
    step, loss_sum, count = 0, 0.0, 0
    model.train()
    for _ in range(epochs):
        for x in batches():
            loss = F.mse_loss(model(x), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if on_step is not None:
                on_step(step)
            loss_sum, count = loss_sum + loss.item(), count + 1
    return loss_sum / max(count, 1)


def train_dense(
    model: Autoencoder,
    batches: Callable[[], Iterable[torch.Tensor]],
    epochs: int,
    lr: float,
) -> float:
    """Train with Adam on the reconstruction error; returns the mean training loss."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    return _epochs(model, batches, epochs, opt)


def prune_gradually(
    model: Autoencoder,
    batches: Callable[[], Iterable[torch.Tensor]],
    steps_per_epoch: int,
    s_initial: float,
    s_final: float,
    ramp_epochs: int,
    finetune_epochs: int,
    lr: float,
    prune_every: int = 10,
) -> Dict[str, torch.Tensor]:
    """Raise every layer's sparsity from ``s_initial`` to ``s_final`` along the cubic
    schedule over ``ramp_epochs`` (updating the masks every ``prune_every`` steps), then
    fine-tune with the final masks. Returns the masks; the model's pruned weights are
    zero."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    total = ramp_epochs * steps_per_epoch
    state = {"masks": magnitude_masks(model, s_initial)}
    apply_masks(model, state["masks"])

    def ramp(step: int) -> None:
        if step % prune_every == 0 or step == total:
            s = cubic_sparsity(step, total, s_initial, s_final)
            state["masks"] = magnitude_masks(model, s)
        apply_masks(model, state["masks"])

    _epochs(model, batches, ramp_epochs, opt, ramp)
    state["masks"] = magnitude_masks(model, s_final)
    apply_masks(model, state["masks"])
    _epochs(
        model,
        batches,
        finetune_epochs,
        opt,
        lambda step: apply_masks(model, state["masks"]),
    )
    return state["masks"]


@torch.no_grad()
def reconstruction_mse(
    model: Callable[[torch.Tensor], torch.Tensor],
    data: torch.Tensor,
    batch_size: int = 1024,
) -> float:
    total = 0.0
    for a in range(0, data.shape[0], batch_size):
        x = data[a : a + batch_size]
        total += float(F.mse_loss(model(x), x, reduction="sum"))
    return total / data.numel()


def sparsity_of(model: Autoencoder) -> Dict[str, float]:
    return {
        name: float((layer.weight == 0).float().mean())
        for name, layer in zip(LAYERS, model.layers())
    }


class SparseAutoencoder:
    """Inference with the pruned weights as CSR matrices, on Scorch.

    ``forward`` runs the four layers with ``scorch.sparse_linear_fm``: each computes
    ``act(W h + b)`` for activations ``h`` of shape ``(features, batch)`` in one
    kernel."""

    def __init__(self, model: Autoencoder) -> None:
        # CSR STensors built once: sparse_linear_fm converts a torch.Tensor weight to
        # one on every call.
        self.weights = [
            scorch.from_csr(layer.weight.detach().to_sparse_csr(), name)
            for name, layer in zip(LAYERS, model.layers())
        ]
        self.biases = [layer.bias.detach().clone() for layer in model.layers()]

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        h = scorch.fast_transpose(x)  # (batch, input) -> (input, batch)
        for w, b, act in zip(self.weights, self.biases, ACTIVATIONS):
            h = scorch.sparse_linear_fm(h, w, b, act)
        return h.T

    def nnz(self) -> int:
        return sum(w._nnz() for w in self.weights)
