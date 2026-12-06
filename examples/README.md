# Examples

Four models whose sparse operations run on Scorch, each trained or run with the
settings of the paper it comes from, with the accuracy that paper reports next to the
result.

| Example | Model | Sparse operation | Data |
|---|---|---|---|
| [`gcn`](gcn) | Graph convolutional network (Kipf and Welling, 2017), training and inference | the normalized adjacency matrix times node features, `scorch.matmul` | Cora, CiteSeer, PubMed, ogbn-arxiv, Reddit, ogbn-products |
| [`sparse_attention`](sparse_attention) | Transformer encoder with Longformer or BigBird attention, trained on the Long Range Arena text task | attention over a CSR pattern, forward and backward, `scorch.sparse_attention` | IMDB reviews as bytes |
| [`sparse_autoencoder`](sparse_autoencoder) | OpenAI's TopK sparse autoencoders for GPT-2 small (Gao et al., 2024) | the latents, 32 per token, times the decoder, `scorch.matmul` | GPT-2 small activations |
| [`pruned_autoencoder`](pruned_autoencoder) | Image autoencoder pruned to 50–99% zeros by gradual magnitude pruning (Zhu and Gupta, 2017) | pruned weights times activations, `scorch.sparse_linear_fm` | MNIST, SVHN, STL-10 |

Each directory has a README with its commands and settings. The model files
(`model.py`) import only PyTorch, NumPy and Scorch; the data loaders need the packages
in `requirements.txt`:

```shell
pip install -r examples/requirements.txt
python examples/gcn/train.py --dataset cora
```

Datasets download on first use into `$SCORCH_DATA_DIR`, or `~/.cache/scorch/data` when
it is not set. The [tutorials](../docs/source/tutorials) walk through each model,
and [`bench/workloads/`](../bench/workloads) times them.
