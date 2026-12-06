# Sparse autoencoder

A sparse autoencoder reconstructs a language model's activations from a much wider
latent vector of which only a few entries are nonzero; interpretability research
reads the latents as features of the model. In a TopK sparse autoencoder (Gao et al.,
2024) each token keeps its `k` largest latents:

$$z = \operatorname{TopK}\big(W_\text{enc} (x - b_\text{pre}) + b_\text{enc}\big), \qquad \hat{x} = W_\text{dec}^\top z + b_\text{pre},$$

with $x$ normalized per token. The latents of a batch of tokens form a sparse matrix
with `k` entries per row, so the decoder is a sparse-dense matrix product (SpMM). For
OpenAI's released autoencoders for GPT-2 small (`k = 32` of 32,768 or 131,072
latents) it does 1,024 to 4,096 times fewer multiply-adds than the dense product most
sparse-autoencoder code computes. `examples/sparse_autoencoder/` runs those
autoencoders and computes the decoder with {func}`scorch.matmul`.

## The latents as a CSR matrix

`torch.topk` returns each token's `k` values and latent indices, two `(tokens, k)`
tensors. They are already a CSR matrix with `k` entries per row: the row pointers are
`0, k, 2k, ...`, and within a row the indices only need sorting:

```python
import torch
import scorch

torch.manual_seed(0)
tokens, d_model, n_latents, k = 64, 768, 4096, 32
w_enc = torch.randn(n_latents, d_model) / d_model**0.5
w_dec = torch.randn(n_latents, d_model) / k**0.5    # row j: the direction of latent j
x = torch.randn(tokens, d_model)

top = torch.topk(x @ w_enc.T, k, dim=-1)            # values and indices, (tokens, k)
values, indices = torch.relu(top.values), top.indices

order = torch.argsort(indices, dim=1)               # sort each row's latents
crow = torch.arange(0, tokens * k + 1, k)
z = torch.sparse_csr_tensor(crow,
                            torch.gather(indices, 1, order).reshape(-1),
                            torch.gather(values, 1, order).reshape(-1),
                            (tokens, n_latents), check_invariants=True)
```

## The decoder product

`scorch.matmul` multiplies the CSR latents with the decoder matrix, reading only the
`k` rows of `w_dec` each token selects. The dense reference scatters the latents
into a `(tokens, n_latents)` matrix first, as OpenAI's code does:

```python
x_hat = scorch.matmul(z, w_dec)                     # (tokens, d_model), SpMM

dense_z = torch.zeros(tokens, n_latents).scatter_(1, indices, values)
assert torch.allclose(x_hat, dense_z @ w_dec, atol=1e-3, rtol=1e-3)
print(f"{k * d_model:,} multiply-adds per token instead of {n_latents * d_model:,}")
```

The tolerance `atol = rtol = 1e-3` is the one Scorch's tests use. Under
`import scorch as torch`, `torch.matmul(z, w_dec)` is the same call.

## The model

`examples/sparse_autoencoder/model.py` holds the TopK result in `Latents`, a
dataclass, and builds the CSR matrix the same way:

```{literalinclude} ../../../examples/sparse_autoencoder/model.py
:start-at: class Latents
:end-before: def to_dense
```

`TopKSAE` loads OpenAI's files, stores the decoder as `(n_latents, d_model)` (the
layout the CSR product reads row by row), and decodes with Scorch:

```{literalinclude} ../../../examples/sparse_autoencoder/model.py
:start-at: def encode
:end-before: def forward
:dedent:
```

## Run the example

```bash
pip install -r examples/requirements.txt
python examples/sparse_autoencoder/run.py
python examples/sparse_autoencoder/run.py --family v5_128k --tokens 8192
```

The first run downloads the autoencoder (202 MB for `v5_32k`, 808 MB for `v5_128k`),
GPT-2 small (about 500 MB) and the IMDB review archive (84 MB), whose test reviews
supply the text. The script computes the activations after block 8 of GPT-2 small,
encodes and decodes them, and prints the normalized reconstruction error
$\lVert \hat{x} - x \rVert^2 / \lVert x \rVert^2$ and the time of the decoder product,
dense and with Scorch.

## Measure it

`bench/workloads/sparse_autoencoder.py` times the decode and the whole autoencoder
for 64 to 32,768 tokens with the decoder product computed four ways: the dense
product of OpenAI's code (the baseline), `F.embedding_bag` with per-sample weights,
`torch.sparse.mm`, and `scorch.matmul`.

```bash
python bench/workloads/sparse_autoencoder.py --families v5_32k
python bench/report.py bench/results/sparse_autoencoder/<run>
```

## See also

- {doc}`SpMM </tutorials/spmm>`: the product on its own.
- {doc}`Pruned autoencoder </tutorials/pruned_autoencoder>`: sparse weights instead
  of sparse activations.
- {doc}`Benchmarks </performance/benchmarks>`: the measurement method.
