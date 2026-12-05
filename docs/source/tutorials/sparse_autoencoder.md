# Sparse autoencoder

An autoencoder maps its input to a smaller code and reconstructs the input from
it. The model in `examples/sparse_autoencoder/` has an encoder `Linear → ReLU`
that maps the input to a 256-value code and a decoder `Linear → sigmoid` that maps
the code back, trained with mean squared error.

The example trains with dense inputs. At test time it converts each input batch
to a PyTorch CSR tensor, so the encoder's first product, `input @ W.T`, is an SpMM
with a sparse left operand, which Scorch computes. A CSR SpMM does work
proportional to the number of nonzeros, so it does less work the more zeros the
input has; most pixels of an MNIST digit are zero. The second half of the page
covers the opposite case, a linear layer whose weight is sparse.

The code uses `import scorch as torch`, as the example does. Under it,
`torch.matmul` is Scorch's, and the other names used here (`torch.relu`,
`torch.sigmoid`, `nn.Module`, `nn.Linear`) are PyTorch's.

## The model

The encoder's linear layer is written out as `SparseLinear`, whose forward pass
is an explicit `torch.matmul`; the decoder is an `nn.Linear`. This is the model of
`scorch_sparse_autoencoder.py`:

```python
import scorch as torch
import torch.nn as nn


class SparseLinear(nn.Module):
    """A linear layer whose forward pass is input @ W.T + bias."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=torch.nn.init.calculate_gain("relu"))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / fan_in**0.5
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input):
        # With a CSR input, this is a CSR x dense SpMM on Scorch.
        return torch.matmul(input, self.weight.t()) + self.bias


class SparseAutoencoder(nn.Module):
    def __init__(self, input_size, encoding_dim=256):
        super().__init__()
        self.encoder = SparseLinear(input_size, encoding_dim)
        self.decoder = nn.Linear(encoding_dim, input_size)

    def forward(self, x):
        x = torch.relu(self.encoder(x))     # encode: [batch, 256]
        x = torch.sigmoid(self.decoder(x))  # decode: [batch, input_size]
        return x
```

The weights are dense. The sparsity is in the input: a CSR batch makes
`torch.matmul` in `SparseLinear.forward` a product of a 2-D sparse matrix and a
dense matrix, which Scorch runs with its hand-written CSR × dense kernel. A dense
batch makes it a product of two dense tensors, which `scorch.matmul` passes to
PyTorch's `torch.matmul`.

## Running the model on a sparse batch

The program below runs the model on a batch with about 90% zeros, once as a CSR
tensor and once dense, and checks that the outputs agree:

```python
torch.manual_seed(0)
model = SparseAutoencoder(784).eval()        # 784 = 28 * 28 MNIST pixels

batch = torch.rand(16, 784)
batch[batch < 0.9] = 0.0                     # about 90% zeros
sparse_batch = batch.to_sparse_csr()         # PyTorch CSR tensor

with torch.no_grad():
    out = model(sparse_batch)                # encoder runs a CSR x dense SpMM on Scorch
    ref = model(batch)                       # dense input: PyTorch's matmul
assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)
print(out.shape)                             # torch.Size([16, 784])
```

The tolerance `atol = rtol = 1e-3` is the one Scorch's tests use.

:::{note}
`.to_sparse_csr()` makes PyTorch print a `UserWarning` that sparse CSR support is
in beta. The example scripts silence it with `warnings.filterwarnings`.
:::

## Sparse weights: `sparse_linear`

{func}`~scorch.sparse_linear` takes the arguments of
`torch.nn.functional.linear` plus an optional activation, and computes
`act(x @ weight.T + bias)` in one kernel: the SpMM, the bias add and the
activation (`None`, `"relu"` or `"sigmoid"`) run in one parallel region. Its
sparse operand is the weight, a CSR `[out, in]` matrix such as the weight of a
pruned layer, and `x` is a dense `[batch, in]` tensor. This is the opposite case
from `SparseLinear` above, whose input is sparse.

```python
import scorch
import torch.nn.functional as F

torch.manual_seed(0)

batch, cin, cout = 16, 784, 256
x = torch.rand(batch, cin)                   # dense activations [batch, in]
W_dense = torch.rand(cout, cin)
W_dense[W_dense < 0.9] = 0.0                 # about 90% zeros
b = torch.rand(cout)

W = scorch.from_csr(W_dense.to_sparse_csr(), "weight")   # build once, reuse

y = scorch.sparse_linear(x, W, b, "relu")
ref = F.relu(F.linear(x, W_dense, b))
assert torch.allclose(y, ref, atol=1e-3, rtol=1e-3)
print(y.shape)                               # torch.Size([16, 256])
```

`sparse_linear` also takes a dense `torch.Tensor` weight, but then converts it to
CSR on every call. Build the {class}`~scorch.STensor` weight once, as above, when
you call the layer repeatedly.

## Transposed activations: `sparse_linear_fm` and `fast_transpose`

`sparse_linear` computes on the transpose of `x`, an `[in, batch]` matrix with
one row per input feature: it transposes `x` with {func}`~scorch.fast_transpose`,
calls {func}`~scorch.sparse_linear_fm`, and returns the transpose of the result
as a view. `sparse_linear_fm` takes and returns transposed activations
(`[in, batch]` in, `[out, batch]` out), so in a stack of layers one layer's
output feeds the next without a transpose. Transpose once before the first layer
and once after the last:

```python
x_fm = scorch.fast_transpose(x)              # [batch, in] -> [in, batch]
assert torch.equal(x_fm, x.T.contiguous())

y_fm = scorch.sparse_linear_fm(x_fm, W, b, "relu")   # relu(W @ x_fm + b[:, None])
print(y_fm.shape)                                    # torch.Size([256, 16])

assert torch.allclose(y_fm.T, ref, atol=1e-3, rtol=1e-3)
```

`fast_transpose` is a cache-blocked transpose for 2-D `float32` tensors, and its
result is equal to `x.T.contiguous()`. For other inputs it returns
`x.T.contiguous()`.

:::{note}
`sparse_linear` and `sparse_linear_fm` run a hand-written kernel for `float32`
operands. For other dtypes, or a build without the kernel, they compute the same
result with dense PyTorch operations.
:::

See {doc}`/user_guide/neural_network_ops` for the parameters of these functions.

## Running the full example

`examples/sparse_autoencoder/` has a PyTorch version and a Scorch version of the
model. Train with the PyTorch script, then test both. Run them from
`examples/sparse_autoencoder/`:

```bash
mkdir -p models
python torch_sparse_autoencoder.py --mode train --dataset mnist   # saves models/mnist_sparse_autoencoder.pt
python scorch_sparse_autoencoder.py --mode test --dataset mnist
python torch_sparse_autoencoder.py --mode test --dataset mnist
```

Training saves `models/<dataset>_sparse_autoencoder.pt` and does not create the
`models/` directory. In test mode both scripts convert each test batch to CSR;
the Scorch script computes the encoder's product with Scorch and the PyTorch
script with PyTorch. Each prints the average test loss and the inference time.

The example needs `torchvision`, which `setup.sh` does not install. `--dataset`
takes these values; torchvision downloads them to `./data`:

| Dataset | `input_size` | Preprocessing |
|---|---|---|
| `mnist` | 784 | 28 × 28, flattened |
| `cifar10` | 1024 | Converted to grayscale, 32 × 32, flattened |
| `cifar100` | 1024 | Converted to grayscale, 32 × 32, flattened |
| `celeba` | 4096 | Converted to grayscale, resized to 64 × 64, flattened |

The code has 256 values (`encoding_dim=256`) for every dataset. Flags:
`--mode` (`test`), `--dataset` (`mnist`), `--batch-size` (64, for training),
`--test-batch-size` (1000), `--epochs` (10), `--lr` (0.01) and `--no-cuda`. Both
scripts run on the CPU.

The CGO 2026 paper reports 1.05–5.80× speedups over PyTorch Sparse on end-to-end
graph neural network, sparse autoencoder and sparse transformer workloads,
measured on an Intel Core i9-14900K and an Apple M1 Ultra with the paper's version
of Scorch.

## See also

- {doc}`/user_guide/neural_network_ops`: {func}`~scorch.sparse_linear`,
  {func}`~scorch.sparse_linear_fm` and {func}`~scorch.fast_transpose`.
- {doc}`/tutorials/spmm`: the sparse × dense product in the encoder.
- {doc}`/tutorials/gcn`: another model built on SpMM.
