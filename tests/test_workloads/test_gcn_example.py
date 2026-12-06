"""examples/gcn: the model Scorch trains matches PyTorch, forward and backward."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from workload_support import load_example

model_mod = load_example("gcn", "model")
data_mod = load_example("gcn", "data")


def _dense_reference(model, x, adj_dense):
    """The same network with dense float64 products."""
    h = x.double()
    convs = list(model.convs)
    for i, conv in enumerate(convs):
        h = adj_dense @ (h @ conv.lin.weight.double().T) + conv.bias.double()
        if i < len(convs) - 1:
            if len(model.norms):
                bn = model.norms[i]
                h = (h - bn.running_mean.double()) / torch.sqrt(
                    bn.running_var.double() + bn.eps
                ) * bn.weight.double() + bn.bias.double()
            h = torch.relu(h)
    return torch.log_softmax(h, dim=-1)


def test_normalized_adjacency_matches_the_formula():
    g = data_mod.synthetic_graph(num_nodes=50, avg_degree=4, seed=3)
    adj = data_mod.normalized_adjacency(g.edge_index, g.num_nodes, torch.float64)
    a = torch.zeros(50, 50, dtype=torch.float64)
    a[g.edge_index[0], g.edge_index[1]] = 1.0
    a += torch.eye(50, dtype=torch.float64)
    d = a.sum(1).pow(-0.5)
    torch.testing.assert_close(adj.to_dense(), d[:, None] * a * d[None, :])
    assert adj.crow_indices().dtype == torch.int64
    assert torch.equal(adj.to_dense(), adj.to_dense().T)


def test_symmetrize_drops_loops_and_repeats():
    ei = torch.tensor([[0, 1, 1, 2, 2], [1, 0, 1, 0, 0]])
    out = data_mod.symmetrize(ei, 3)
    assert out.tolist() == [[0, 0, 1, 2], [1, 2, 0, 0]]


@pytest.mark.parametrize("batch_norm", [False, True])
def test_forward_matches_dense_reference(batch_norm):
    torch.manual_seed(0)
    g = data_mod.synthetic_graph(num_nodes=400, num_features=32, seed=1)
    adj = data_mod.normalized_adjacency(g.edge_index, g.num_nodes)
    model = model_mod.GCN(
        32, 24, g.num_classes, num_layers=3 if batch_norm else 2, batch_norm=batch_norm
    ).eval()
    if batch_norm:
        for bn in model.norms:
            bn.running_mean.uniform_(-0.1, 0.1)
            bn.running_var.uniform_(0.5, 2.0)
    with torch.no_grad():
        out = model(g.x, adj)
        fused = model_mod.fused_inference(model, g.x, adj)
    ref = _dense_reference(model, g.x, adj.to(torch.float64).to_dense())
    torch.testing.assert_close(out.double(), ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(fused.double(), ref, atol=1e-3, rtol=1e-3)


def test_gradients_match_pytorch():
    torch.manual_seed(0)
    g = data_mod.synthetic_graph(num_nodes=300, num_features=16, seed=2)
    adj = data_mod.normalized_adjacency(g.edge_index, g.num_nodes)
    model = model_mod.GCN(16, 8, g.num_classes, dropout=0.0).train()
    loss = F.nll_loss(model(g.x, adj)[g.train_mask], g.y[g.train_mask])
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}

    ref = model_mod.GCN(16, 8, g.num_classes, dropout=0.0).double().train()
    ref.load_state_dict(model.state_dict())
    a = adj.to(torch.float64).to_dense()
    h = g.x.double()
    for i, conv in enumerate(ref.convs):
        h = a @ conv.lin(h) + conv.bias
        if i < len(ref.convs) - 1:
            h = torch.relu(h)
    F.nll_loss(torch.log_softmax(h, -1)[g.train_mask], g.y[g.train_mask]).backward()
    for n, p in ref.named_parameters():
        torch.testing.assert_close(grads[n].double(), p.grad, atol=1e-4, rtol=1e-3)


def test_fused_inference_refuses_training_mode():
    model = model_mod.GCN(4, 4, 2)
    with pytest.raises(ValueError, match="eval mode"):
        model_mod.fused_inference(model, torch.rand(3, 4), torch.eye(3).to_sparse_csr())


def test_kipf_weight_decay_applies_to_the_first_layer_only():
    model = model_mod.GCN(8, 4, 2)
    groups = model.parameter_groups(5e-4, first_layer_only=True)
    first = {id(p) for p in model.convs[0].parameters()}
    assert {id(p) for p in groups[0]["params"]} == first
    assert groups[1]["weight_decay"] == 0.0
    assert len(groups[0]["params"]) + len(groups[1]["params"]) == len(
        list(model.parameters())
    )


def test_ogb_download_does_not_ask_on_stdin(monkeypatch, tmp_path):
    """OGB asks on stdin before downloading ogbn-products (1.38 GB). load_graph answers
    for the caller, so a run without a terminal does not stop, and it puts OGB's
    function back afterwards."""
    pytest.importorskip("ogb")
    import ogb.nodeproppred as nodeproppred
    import ogb.nodeproppred.dataset_pyg as dataset_pyg

    class Stop(Exception):
        pass

    answers = []

    class Dataset:
        def __init__(self, name, root):
            # The real class calls this module function before it downloads.
            answers.append(dataset_pyg.decide_download("https://example.invalid/x"))
            raise Stop

    def asks(url):
        # OGB's decide_download, without the request for the file's size.
        return input("This will download 1.38GB. Will you proceed? (y/N)\n") == "y"

    def no_terminal(prompt=""):
        raise EOFError("no terminal")

    monkeypatch.setattr(nodeproppred, "PygNodePropPredDataset", Dataset)
    monkeypatch.setattr(dataset_pyg, "decide_download", asks)
    monkeypatch.setattr("builtins.input", no_terminal)
    with pytest.raises(Stop):
        data_mod.load_graph("ogbn-products", root=tmp_path)
    assert answers == [True]
    assert dataset_pyg.decide_download is asks
