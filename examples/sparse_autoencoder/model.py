"""A TopK sparse autoencoder (Gao et al., 2024) whose decoder runs on Scorch.

A sparse autoencoder reconstructs a language model's activation ``x`` (here GPT-2
small's residual stream, width 768) from a much wider latent vector of which only
``k`` entries are nonzero:

    x_n, mu, std = normalize(x)                       (per token: mean 0, std 1)
    z = TopK(W_enc (x_n - b_pre) + b_enc)             (k = 32 of 32,768 or 131,072)
    x_hat = (W_dec z + b_pre) * std + mu

The latents of a batch of tokens form a sparse matrix with ``k`` entries per row, so
the decoder is a sparse-dense matrix product (SpMM) of a CSR matrix with the
``(n_latents, 768)`` decoder matrix: about ``n_latents / k`` (1,024 to 4,096) times
fewer multiply-adds than the dense product that most sparse-autoencoder code computes.
``decode`` builds the CSR matrix straight from the TopK result and multiplies it with
``scorch.matmul``.

The weights are the autoencoders OpenAI released with the paper, for GPT-2 small;
``from_openai_state_dict`` reads their files. This module imports only PyTorch and
Scorch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import torch
from torch import nn

import scorch


@dataclass
class Latents:
    """The TopK latents of a batch of tokens: row ``t`` has the nonzero values
    ``values[t]`` at the latent indices ``indices[t]``."""

    # Both (tokens, k); the indices are int64.
    values: torch.Tensor
    indices: torch.Tensor
    n_latents: int

    def to_csr(self, sorted_columns: bool = False) -> torch.Tensor:
        """The latents as a ``(tokens, n_latents)`` CSR tensor, ``k`` entries a row.

        Each row's columns are the token's indices in ``torch.topk``'s order, distinct and
        not ascending. Scorch reads such rows as they are; PyTorch's own sparse kernels
        require each row's columns sorted, which ``sorted_columns=True`` gives, at the cost
        of a sort of every row."""
        tokens, k = self.values.shape
        crow = torch.arange(0, tokens * k + 1, k, dtype=torch.int64)
        indices, values = self.indices, self.values
        if sorted_columns:
            order = torch.argsort(indices, dim=1)
            indices = torch.gather(indices, 1, order)
            values = torch.gather(values, 1, order)
        return torch.sparse_csr_tensor(
            crow,
            indices.reshape(-1),
            values.reshape(-1),
            (tokens, self.n_latents),
            check_invariants=False,
        )

    def to_dense(self) -> torch.Tensor:
        z = self.values.new_zeros(self.values.shape[0], self.n_latents)
        return z.scatter_(1, self.indices, self.values)


@dataclass
class Normalization:
    # Each token's mean and standard deviation, both (tokens, 1).
    mu: torch.Tensor
    std: torch.Tensor


class TopKSAE(nn.Module):
    """TopK sparse autoencoder with the parameters of OpenAI's release.

    ``w_dec`` is stored as ``(n_latents, d_model)``, row ``j`` the direction of latent
    ``j``, which is the layout a CSR-times-dense product reads row by row."""

    def __init__(self, d_model: int, n_latents: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.n_latents = n_latents
        self.pre_bias = nn.Parameter(torch.zeros(d_model))
        self.latent_bias = nn.Parameter(torch.zeros(n_latents))
        self.w_enc = nn.Parameter(torch.zeros(n_latents, d_model))
        self.w_dec = nn.Parameter(torch.zeros(n_latents, d_model))

    @classmethod
    def from_openai_state_dict(cls, state: Dict[str, Any]) -> "TopKSAE":
        """From a file of ``openai/sparse_autoencoder`` (its ``Autoencoder`` with a
        TopK activation followed by ReLU, inputs normalized per token)."""
        if state.get("activation") != "TopK":
            raise ValueError(
                f"expected a TopK autoencoder, got {state.get('activation')!r}"
            )
        act = state.get("activation_state_dict", {})
        if act.get("postact_fn", "ReLU") != "ReLU":
            raise ValueError(f"unexpected activation after TopK: {act['postact_fn']!r}")
        n_latents, d_model = state["encoder.weight"].shape
        sae = cls(int(d_model), int(n_latents), int(act["k"]))
        with torch.no_grad():
            sae.pre_bias.copy_(state["pre_bias"])
            sae.latent_bias.copy_(state["latent_bias"])
            sae.w_enc.copy_(state["encoder.weight"])
            sae.w_dec.copy_(state["decoder.weight"].T)
        return sae

    @staticmethod
    def normalize(x: torch.Tensor, eps: float = 1e-5):
        mu = x.mean(dim=-1, keepdim=True)
        x = x - mu
        std = x.std(dim=-1, keepdim=True)
        return x / (std + eps), Normalization(mu, std)

    def encode(self, x: torch.Tensor):
        """``(Latents, Normalization)`` of the activations ``x`` ``(tokens, d_model)``."""
        xn, norm = self.normalize(x)
        pre = torch.nn.functional.linear(
            xn - self.pre_bias, self.w_enc, self.latent_bias
        )
        top = torch.topk(pre, self.k, dim=-1)
        return Latents(torch.relu(top.values), top.indices, self.n_latents), norm

    def decode(self, z: Latents, norm: Normalization) -> torch.Tensor:
        """The reconstruction, with the sparse product computed by Scorch."""
        out = scorch.matmul(z.to_csr(), self.w_dec)
        return (out + self.pre_bias) * norm.std + norm.mu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, norm = self.encode(x)
        return self.decode(z, norm)


def normalized_mse(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Per token ``|x_hat - x|^2 / |x|^2``, the measure of OpenAI's example code."""
    return (x_hat - x).pow(2).sum(-1) / x.pow(2).sum(-1)
