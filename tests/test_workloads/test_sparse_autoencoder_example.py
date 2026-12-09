"""examples/sparse_autoencoder: OpenAI's TopK autoencoder, decoded by Scorch."""

from __future__ import annotations

import pytest
import torch

from workload_support import load_example

model_mod = load_example("sparse_autoencoder", "model")


def _openai_state(n_latents=512, d_model=48, k=8, seed=0):
    """A state dict in the layout of openai/sparse_autoencoder's files."""
    g = torch.Generator().manual_seed(seed)
    return {
        "pre_bias": torch.randn(d_model, generator=g),
        "latent_bias": torch.randn(n_latents, generator=g) * 0.1,
        "encoder.weight": torch.randn(n_latents, d_model, generator=g),
        "decoder.weight": torch.randn(d_model, n_latents, generator=g),
        "stats_last_nonzero": torch.zeros(n_latents, dtype=torch.long),
        "activation": "TopK",
        "activation_state_dict": {"k": k, "postact_fn": "ReLU"},
    }


def _openai_forward(state, x):
    """The forward pass of openai/sparse_autoencoder's Autoencoder, in float64."""
    x = x.double()
    mu = x.mean(-1, keepdim=True)
    xc = x - mu
    std = xc.std(-1, keepdim=True)
    xn = xc / (std + 1e-5)
    pre = (xn - state["pre_bias"].double()) @ state["encoder.weight"].double().T
    pre = pre + state["latent_bias"].double()
    top = torch.topk(pre, state["activation_state_dict"]["k"], dim=-1)
    z = torch.zeros_like(pre).scatter_(-1, top.indices, torch.relu(top.values))
    out = z @ state["decoder.weight"].double().T + state["pre_bias"].double()
    return out * std + mu


def test_matches_openai_forward():
    state = _openai_state()
    sae = model_mod.TopKSAE.from_openai_state_dict(dict(state))
    x = torch.randn(100, 48) * 2 + 0.5
    with torch.no_grad():
        got = sae(x)
    torch.testing.assert_close(
        got.double(), _openai_forward(state, x), atol=1e-3, rtol=1e-3
    )
    assert sae.k == 8 and sae.n_latents == 512


def test_latents_csr_equals_dense():
    sae = model_mod.TopKSAE.from_openai_state_dict(_openai_state())
    with torch.no_grad():
        z, _ = sae.encode(torch.randn(30, 48))
    for sorted_columns in (False, True):
        csr = z.to_csr(sorted_columns=sorted_columns)
        assert csr.layout == torch.sparse_csr
        assert torch.equal(csr.crow_indices(), torch.arange(0, 30 * 8 + 1, 8))
        cols = csr.col_indices().view(30, 8)
        assert torch.equal(cols.sort(dim=1).values, z.indices.sort(dim=1).values)
        assert bool((cols.sort(dim=1).values.diff(dim=1) > 0).all())  # distinct
        if sorted_columns:
            assert bool((cols.diff(dim=1) > 0).all())
        else:
            assert torch.equal(cols, z.indices)  # topk's order, as given
        torch.testing.assert_close(csr.to_dense(), z.to_dense())


def test_refuses_other_activations():
    state = _openai_state()
    state["activation"] = "ReLU"
    with pytest.raises(ValueError, match="TopK"):
        model_mod.TopKSAE.from_openai_state_dict(state)


def test_normalized_mse():
    x = torch.tensor([[3.0, 4.0]])
    assert float(model_mod.normalized_mse(x * 1.1, x)) == pytest.approx(0.01)
