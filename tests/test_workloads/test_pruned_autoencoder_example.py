"""examples/pruned_autoencoder: gradual magnitude pruning and the Scorch forward."""

from __future__ import annotations

import pytest
import torch

from workload_support import load_example

model_mod = load_example("pruned_autoencoder", "model")
data_mod = load_example("pruned_autoencoder", "data")


def test_cubic_schedule():
    s = [model_mod.cubic_sparsity(t, 100, 0.5, 0.9) for t in range(0, 101, 10)]
    assert s[0] == pytest.approx(0.5) and s[-1] == pytest.approx(0.9)
    assert all(a <= b for a, b in zip(s, s[1:]))
    assert model_mod.cubic_sparsity(150, 100, 0.5, 0.9) == pytest.approx(0.9)


def test_magnitude_masks_keep_the_largest_weights():
    torch.manual_seed(0)
    model = model_mod.Autoencoder(20, (16, 8))
    masks = model_mod.magnitude_masks(model, 0.75)
    for name, layer in zip(model_mod.LAYERS, model.layers()):
        m, w = masks[name], layer.weight.detach().abs()
        assert int(m.sum()) == w.numel() - round(0.75 * w.numel())
        assert float(w[m].min()) >= float(w[~m].max())


def test_gradual_pruning_reaches_the_target_and_keeps_zeros():
    torch.manual_seed(0)
    data = torch.rand(256, 32)
    model = model_mod.Autoencoder(32, (24, 12))
    batches = data_mod.batches(data, 32, 0)
    model_mod.train_dense(model, batches, 1, 1e-3)
    masks = model_mod.prune_gradually(
        model, batches, 8, 0.0, 0.8, 1, 1, 1e-3, prune_every=2
    )
    for name, layer in zip(model_mod.LAYERS, model.layers()):
        n = layer.weight.numel()
        assert int((~masks[name]).sum()) == round(0.8 * n)
        assert bool((layer.weight[~masks[name]] == 0).all())


def test_scorch_forward_matches_pytorch():
    torch.manual_seed(0)
    model = model_mod.Autoencoder(40, (32, 16)).eval()
    model_mod.apply_masks(model, model_mod.magnitude_masks(model, 0.9))
    sparse = model_mod.SparseAutoencoder(model)
    for batch in (1, 7, 64):
        x = torch.rand(batch, 40)
        with torch.no_grad():
            torch.testing.assert_close(sparse(x), model(x), atol=1e-5, rtol=1e-4)
    assert sparse.nnz() == sum(
        int((layer.weight != 0).sum()) for layer in model.layers()
    )
