# Sparse-attention transformer

Dense self-attention over a sequence of length $S$ computes and stores an
$S \times S$ score matrix per head. Sparse attention keeps the scores of a chosen
set of query-key pairs, the attention mask, and runs the softmax and the
weighted sum of values over those pairs only. BigBird (Zaheer et al., NeurIPS
2020) is one such scheme. This tutorial builds the attention core of the model in
`examples/sparse_transformer/`, which computes the weighted sum of values with
Scorch's `einsum("bhij,bhjd->bhid", probs, value)`: `probs` is a sparse
`[B, H, S, S]` tensor of attention weights, `value` a dense `[B, H, S, D]`
tensor, and the result a dense `[B, H, S, D]` tensor. The page uses the same
`import scorch as torch` import as the example, under which `torch.einsum` and
`torch.matmul` are Scorch's.

## Masked attention

Scaled dot-product attention is

$$\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V.$$

With a mask, the softmax of each query row runs over the keys inside the mask only,
which gives the same values as a dense softmax with $-\infty$ at the positions
outside the mask. The example computes it in four steps:

1. **Scores.** Compute $QK^\top / \sqrt{d}$ as a dense `[B, H, S, S]` tensor.
2. **Mask to COO.** Keep the scores at the `(b, h, i, j)` positions inside the mask in
   a PyTorch COO tensor (`torch.sparse_coo_tensor`).
3. **Sparse softmax.** `torch.sparse.softmax(..., dim=-1)` normalizes each query
   row over its stored entries.
4. **Weighted sum of values.** `torch.einsum("bhij,bhjd->bhid", probs, value)`
   multiplies the sparse weights by the dense values on Scorch.

## The attention core

This code follows `BigBirdSparseAttention.forward` in the example, with a
sliding-window mask in which each token attends to itself and its two neighbors
($|i - j| \le 1$). It needs no dataset and no `torchtext`, and it checks the
result against dense masked attention.

```python
import scorch as torch

torch.manual_seed(0)
B, H, S, D = 1, 2, 6, 4            # batch, heads, sequence length, head size

q = torch.rand(B, H, S, D)
k = torch.rand(B, H, S, D)
v = torch.rand(B, H, S, D)

scale = 1.0 / (D**0.5 + 1e-6)
scores = torch.matmul(q, k.transpose(-1, -2)) * scale     # dense [B, H, S, S]

# Mask: keep (b, h, i, j) with |i - j| <= 1
idx = [(b, h, i, j)
       for b in range(B) for h in range(H)
       for i in range(S) for j in range(max(0, i - 1), min(S, i + 2))]
indices = torch.tensor(idx, dtype=torch.long).t()         # [4, nnz]

# Read the kept scores through the flattened (b, h, i, j) offset
flat = (indices[0] * H * S * S + indices[1] * S * S
        + indices[2] * S + indices[3])
values = scores.reshape(-1)[flat]

sparse_scores = torch.sparse_coo_tensor(indices, values, scores.size())
probs = torch.sparse.softmax(sparse_scores, dim=-1)              # PyTorch's sparse softmax
context = torch.einsum("bhij,bhjd->bhid", probs, v).to_torch()   # Scorch

print(context.shape)                                      # torch.Size([1, 2, 6, 4])

# Dense reference: -inf outside the mask
allow = (torch.arange(S)[:, None] - torch.arange(S)[None, :]).abs() <= 1
masked = scores.masked_fill(~allow, float("-inf"))
ref = torch.matmul(torch.softmax(masked, dim=-1), v)

assert torch.allclose(context, ref, atol=1e-3, rtol=1e-3)
```

- **`.to_torch()`.** {func}`~scorch.einsum` returns an {class}`~scorch.STensor`,
  here in the dense format `d,d,d,d`. `.to_torch()` converts it to a
  `torch.Tensor` for the PyTorch layers that follow.
- **The first call compiles.** No hand-written kernel matches this 4-D product,
  so the first call compiles one; later calls load it from the cache.
- **PyTorch's sparse functions.** Under `import scorch as torch`, `torch.sparse`
  is Scorch's `scorch.sparse` module, which defines only `spsolve` and returns
  PyTorch's own object for every other name. `torch.sparse.softmax` and
  `torch.sparse_coo_tensor` are PyTorch's.
- **The mask is data.** A different mask changes how `idx` is built; the softmax
  and `einsum` lines stay the same.

The example builds its mask with `block_size=16` and `num_sliding_blocks=2`: it
keeps $(i, j)$ when $|i - j| \le 2$ and both $i$ and $j$ are multiples of 16, so
each kept pair is a diagonal entry $(16m, 16m)$. `num_random_blocks` is stored
but not used. In the rest of the transformer block, dropout, the residual
connections, layer normalization and the feed-forward layers
(`Linear → GELU → Linear`) are PyTorch code.

:::{tip}
The score step, $QK^\top$ evaluated only at the positions inside the mask, is an
SDDMM.
The code above computes the full dense `scores` and then reads the kept entries;
the {doc}`SDDMM tutorial </tutorials/sddmm>` computes only the entries at the
nonzeros of a mask.
:::

## Fused kernels

The steps above build several intermediates: the dense score matrix, a COO value
array and the softmax output. Scorch has two functions that work on a CSR mask
shared by all heads and do more of the work in one kernel.

{func}`~scorch.sparse_softmax_csr` computes `softmax(scale * values)` within
each CSR row span `[crow[i], crow[i+1])`, in parallel over rows. You pass the
unscaled scores and the scale:

```python
import scorch

allow_csr = allow.float().to_sparse_csr()                 # the same mask, as CSR
crow, col = allow_csr.crow_indices(), allow_csr.col_indices()

raw = torch.matmul(q, k.transpose(-1, -2))[0, 0]          # batch 0, head 0, unscaled
w = scorch.sparse_softmax_csr(crow, raw[allow], scale)    # one weight per mask entry
assert torch.allclose(w, probs.to_dense()[0, 0][allow], atol=1e-3, rtol=1e-3)
```

`raw[allow]` lists the scores inside the mask row by row, in increasing column
order within a row, which is the order of the CSR value array.

{func}`~scorch.sparse_attention` computes the whole chain (the scores at the mask
positions, the row softmax and the weighted sum of values) in one parallel pass
over query rows, for all heads:

$$\text{out}[i, h] = \sum_{j} \operatorname{softmax}_j\!\big(\text{scale} \cdot Q[i,h] \cdot K[j,h]\big)\, V[j,h],$$

where $j$ runs over the stored columns of row $i$ of the mask. `Q`, `K` and `V`
are dense `[S, H, D]` tensors for one sequence, and the result is a dense
`[S, H, D]` tensor:

```python
Q, K, V = (t[0].transpose(0, 1).contiguous() for t in (q, k, v))   # [S, H, D]

out = scorch.sparse_attention(crow, col, Q, K, V, scale)
print(out.shape)                                          # torch.Size([6, 2, 4])
assert torch.allclose(out.transpose(0, 1), context[0], atol=1e-3, rtol=1e-3)
```

Both functions run a hand-written kernel for `float32` inputs. For other dtypes,
or a build without the kernel, they compute the same values with PyTorch
operations; the two results agree up to floating-point rounding. See
{doc}`/user_guide/neural_network_ops` for their parameters.

## Running the full example

`examples/sparse_transformer/` holds two versions of a two-layer text classifier:
`torch_sparse_transformer.py` (PyTorch) and `scorch_sparse_transformer.py`
(Scorch). In test mode the PyTorch version computes the context with
`torch.sparse.mm` for each batch element and head; the Scorch version uses the
`einsum` above. Train with the PyTorch script, then test both with the saved
weights:

```bash
cd examples/sparse_transformer
mkdir -p model
python torch_sparse_transformer.py --mode train --dataset imdb
python scorch_sparse_transformer.py --mode test --dataset imdb \
    --model_path model/bigbird_model_sparse_imdb.pt.1_epochs
python torch_sparse_transformer.py --mode test --dataset imdb \
    --model_path model/bigbird_model_sparse_imdb.pt.1_epochs
```

Training saves the weights after each epoch to `<model_path>.<epoch>_epochs`,
with `model_path` defaulting to `model/bigbird_model_sparse_<dataset>.pt`, and
does not create the `model/` directory. Testing loads `--model_path` as given, so
pass the file the training run wrote. A test run prints the average loss, the
accuracy and the inference time.

- **Flags:** `--dataset` (`imdb`), `--mode` (`test`), `--batch_size` (64),
  `--epochs` (1), `--lr` (0.001), `--model_path`. The PyTorch script also takes
  `--gpu`.
- **Model:** `embed_dim=128`, `num_heads=4`, `num_layers=2`, `block_size=16`,
  `num_random_blocks=2`, `num_sliding_blocks=2`, `intermediate_size=256`.
- **Datasets:** `imdb` (2 classes) and `ag_news` (4 classes) come from
  `torchtext`. `yahoo_answers` (10 classes) reads
  `data/yahoo_answers_csv/train.csv` and `data/yahoo_answers_csv/test.csv`, which
  you provide.
- **Device:** `scorch_sparse_transformer.py` moves the model to CUDA when
  `torch.cuda.is_available()`. Scorch's kernels run on the CPU, so on a machine
  with an NVIDIA GPU set `CUDA_VISIBLE_DEVICES=""`.

:::{warning}
Both scripts import `torchtext` (`IMDB`, `AG_NEWS`, `get_tokenizer`,
`build_vocab_from_iterator`), which `setup.sh` does not install. The last
`torchtext` release on PyPI is 0.18.0, from April 2024, and it may not load with
the PyTorch version in your environment. In that case, pin a PyTorch and
`torchtext` pair that load together, or replace the dataset loading with your own
tokenizer and vocabulary. The attention core above does not use `torchtext`.
:::

The CGO 2026 paper reports 1.05–5.80× speedups over PyTorch Sparse on end-to-end
graph neural network, sparse autoencoder and sparse transformer workloads,
measured on an Intel Core i9-14900K and an Apple M1 Ultra with the paper's version
of Scorch.

## See also

- {doc}`/user_guide/neural_network_ops`: {func}`~scorch.sparse_attention`,
  {func}`~scorch.sparse_softmax_csr` and the sparse linear layers.
- {doc}`/tutorials/sddmm`: attention scores computed only at the nonzeros of a
  mask.
- {doc}`/user_guide/operations`: {func}`~scorch.einsum` and the forms of its
  expression.
