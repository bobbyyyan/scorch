# Pruned autoencoder

Pruning sets most of a trained network's weights to zero and keeps its accuracy by
training on with those weights held at zero. A pruned layer computes
$\operatorname{act}(W x + b)$ with $W$ sparse, so its product with a batch of inputs
is a sparse-dense matrix product (SpMM) whose cost falls with the number of weights
kept. `examples/pruned_autoencoder/` trains image autoencoders on MNIST, SVHN and
STL-10, prunes them to 50–99% zeros by gradual magnitude pruning (Zhu and Gupta,
2017), and runs the pruned models on Scorch.

## Pruning a layer by magnitude

Magnitude pruning keeps a layer's largest weights in absolute value:

```python
import torch
import torch.nn.functional as F
import scorch

torch.manual_seed(0)
layer = torch.nn.Linear(784, 1024)                  # a trained layer, in practice
sparsity = 0.9

w = layer.weight.detach()
drop = torch.topk(w.abs().flatten(), int(sparsity * w.numel()), largest=False).indices
mask = torch.ones(w.numel(), dtype=torch.bool)
mask[drop] = False
w_pruned = w * mask.view_as(w)
kept = int(mask.sum())
print(f"{kept:,} of {w.numel():,} weights kept")    # 80,282 of 802,816 weights kept
```

`examples/pruned_autoencoder/model.py` does this to every layer during training,
raising the sparsity step by step along Zhu and Gupta's cubic schedule and training
between steps.

## The layer on Scorch

{func}`scorch.sparse_linear` takes the arguments of `F.linear` plus an activation, and
computes the product, the bias add and the activation in one kernel. Its weight is a
CSR {class}`~scorch.STensor`; build it once and reuse it, because a `torch.Tensor`
weight is converted to one on every call:

```python
W = scorch.from_csr(w_pruned.to_sparse_csr(), "W")  # once per layer
b = layer.bias.detach()
x = torch.rand(256, 784)                            # a batch of 256 images

y = scorch.sparse_linear(x, W, b, "relu")           # relu(x @ W.T + b), one kernel
assert torch.allclose(y, F.relu(F.linear(x, w_pruned, b)), atol=1e-3, rtol=1e-3)
```

The tolerance `atol = rtol = 1e-3` is the one Scorch's tests use.

## A stack of layers

`sparse_linear` computes on the transpose of `x`, a `(features, batch)` matrix with
one row per input feature, and transposes the result back. In a stack of layers those
transposes can go: {func}`scorch.sparse_linear_fm` takes and returns activations in
`(features, batch)` order, so one layer's output is the next one's input.
{func}`scorch.fast_transpose` transposes once before the first layer, and the result
is transposed once after the last:

```python
layer2 = torch.nn.Linear(1024, 784)
W2 = scorch.from_csr(layer2.weight.detach().to_sparse_csr(), "W2")
b2 = layer2.bias.detach()

h = scorch.fast_transpose(x)                        # (batch, 784) -> (784, batch)
h = scorch.sparse_linear_fm(h, W, b, "relu")        # (1024, batch)
h = scorch.sparse_linear_fm(h, W2, b2, "sigmoid")   # (784, batch)
out = h.T                                           # (batch, 784)

ref = torch.sigmoid(F.linear(F.relu(F.linear(x, w_pruned, b)), layer2.weight, b2))
assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)
```

`sparse_linear` and `sparse_linear_fm` run a hand-written kernel for `float32`
operands. For other dtypes they compute the same result with PyTorch operations.

## The model

`SparseAutoencoder` in `examples/pruned_autoencoder/model.py` runs a pruned model this
way:

```{literalinclude} ../../../examples/pruned_autoencoder/model.py
:start-at: class SparseAutoencoder
```

## Run the example

```bash
pip install -r examples/requirements.txt
python examples/pruned_autoencoder/train.py --dataset mnist
python examples/pruned_autoencoder/train.py --dataset stl10 --threads 8
```

The script trains the dense model, prunes it to 50%, 70%, 80%, 90%, 95% and 99% in
turn (two epochs of gradual pruning and two of fine-tuning per stage), saves each
model under `$SCORCH_DATA_DIR/pruned_autoencoder/<dataset>/` (by default
`~/.cache/scorch/data`), and prints a table of test reconstruction error and time
per sparsity. `examples/pruned_autoencoder/README.md` lists the layer sizes of each
dataset.

## Measure it

`bench/workloads/pruned_autoencoder.py` times the pruned models' inference at each
sparsity with a layer computed five ways: `F.linear` with the pruned weights stored
dense (the baseline), `torch.sparse.mm`, PyTorch Geometric's `SparseTensor`,
`scorch.matmul`, and `scorch.sparse_linear_fm` as in `SparseAutoencoder`. It reads the
models `train.py` saved.

```bash
python bench/workloads/pruned_autoencoder.py --datasets mnist svhn
python bench/report.py bench/results/pruned_autoencoder/<run>
```

## See also

- {doc}`Sparse autoencoder </tutorials/sparse_autoencoder>`: sparse activations
  instead of sparse weights.
- {doc}`Neural-network operations </user_guide/neural_network_ops>`: the parameters of
  {func}`~scorch.sparse_linear`, {func}`~scorch.sparse_linear_fm` and
  {func}`~scorch.fast_transpose`.
- {doc}`Benchmarks </performance/benchmarks>`: the measurement method.
