# Sparse attention

Self-attention over a sequence of $n$ tokens scores every query against every key: an
$n \times n$ matrix per head. Sparse attention scores each query only against the keys
an attention pattern lists, so its cost grows with the number of pattern entries
rather than with $n^2$. Longformer (Beltagy et al., 2020) and BigBird (Zaheer et al.,
2020) are the two published patterns this page uses.

Scorch takes the pattern as the CSR structure of an $n \times n$ boolean matrix: row
$i$ lists the keys query $i$ attends to. {func}`scorch.sparse_attention` computes, for
every head $h$,

$$\text{out}[i, h] = \sum_{j \in \text{row } i} \operatorname{softmax}_j\!\big(\text{scale} \cdot Q[i,h] \cdot K[j,h]\big)\, V[j,h]$$

in one native kernel, forward and backward, without storing anything of size
$n \times n$. The model in `examples/sparse_attention/` trains a Longformer or BigBird
encoder with it on the text task of the Long Range Arena benchmark.

## The pattern

Each query attends to its neighbours within distance 1 and to token 0, a global token
that attends to every key, which is the Longformer pattern with a window of 3:

```python
import math

import torch
import scorch

n, half = 8, 1
rows = [list(range(n))]                             # token 0 attends to every key
for i in range(1, n):
    window = range(max(0, i - half), min(n, i + half + 1))
    rows.append(sorted({0, *window}))               # token 0, then the window
crow = torch.tensor([0] + [len(r) for r in rows]).cumsum(0)
col = torch.tensor([j for r in rows for j in r])
print(f"{col.numel()} of {n * n} scores kept")      # 34 of 64 scores kept
```

Within a row the columns must be sorted. `examples/sparse_attention/model.py` builds
the two published patterns with tensor operations, for any length:

| Pattern | Each query attends to | Kept at 4,096 tokens |
|---|---|---:|
| `longformer_pattern(n, window=512)` | the 512 keys around it and the first token, which attends to every key | 12.2% |
| `bigbird_pattern(n, block=64)` | in blocks of 64 tokens: the neighbouring blocks, the first and last blocks, and 3 random blocks; the first and last blocks attend to every key | 15.2% |

## Attention over the pattern

`scorch.sparse_attention` takes `Q`, `K` and `V` of shape `(n, heads, head_dim)`; all
heads share the pattern. Its result equals dense attention with every position outside
the pattern masked out, which PyTorch's `scaled_dot_product_attention` computes with a
boolean mask:

```python
torch.manual_seed(0)
heads, head_dim = 2, 4
q, k, v = (torch.randn(n, heads, head_dim, requires_grad=True) for _ in range(3))
scale = 1 / math.sqrt(head_dim)

out = scorch.sparse_attention(crow, col, q, k, v, scale)   # (n, heads, head_dim)

allowed = torch.zeros(n, n, dtype=torch.bool)
allowed[torch.repeat_interleave(torch.arange(n), crow.diff()), col] = True
ref = torch.nn.functional.scaled_dot_product_attention(
    q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
    attn_mask=allowed, scale=scale,
).transpose(0, 1)
assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)
```

The gradients with respect to `Q`, `K` and `V` are native too. The backward pass
recomputes the attention weights from each row's log-sum-exp rather than storing them:

```python
grads = torch.autograd.grad(out.square().sum(), (q, k, v))
grads_ref = torch.autograd.grad(ref.square().sum(), (q, k, v))
for g, g_ref in zip(grads, grads_ref):
    assert torch.allclose(g, g_ref, atol=1e-3, rtol=1e-3)
```

## The same attention from general operations

Attention over a pattern is three sparse operations, and Scorch has each as a general
operation: the scores at the pattern's entries (an SDDMM), the softmax of each row, and
the weights times the values (an SpMM). For one head:

```python
from scorch import STensor

ones = torch.ones(col.numel())
pattern = STensor.from_csr(
    torch.sparse_csr_tensor(crow, col, ones, (n, n), check_invariants=True), "pattern")
qh, kh, vh = (t[:, 0].detach().contiguous() for t in (q, k, v))

scores = scorch.einsum("ij,ik,jk->ij", pattern, qh, kh)            # q_i . k_j, pattern entries
weights = scorch.sparse_softmax_csr(crow, scores.values, scale)    # softmax within each row
probs = torch.sparse_csr_tensor(crow, col, weights, (n, n), check_invariants=True)
out_head = scorch.matmul(probs, vh)                                # weights times values
assert torch.allclose(out_head, out[:, 0].detach(), atol=1e-3, rtol=1e-3)
```

This form makes three passes and stores the scores and the weights, one value per
pattern entry each; `sparse_attention` makes one pass and stores neither. The
benchmark below times both.

## The model

`examples/sparse_attention/model.py` is the encoder of the Long Range Arena benchmark
(Tay et al., 2021) with this attention: pre-LayerNorm blocks, GELU feed-forward layers
and a classifier on a learned CLS token. A batch is packed rather than padded: its
sequences are concatenated, and `pack_patterns` joins their patterns into one
block-diagonal pattern, so no query attends across sequences and no work goes to
padding.

```{literalinclude} ../../../examples/sparse_attention/model.py
:start-at: class SparseSelfAttention
:end-before: class SparseAttentionClassifier
```

## Run the example

```bash
python examples/sparse_attention/train.py --pattern longformer
python examples/sparse_attention/train.py --pattern bigbird --threads 8
```

The IMDB archive (84 MB) downloads on first use into `$SCORCH_DATA_DIR` (by default
`~/.cache/scorch/data`). The script trains with the Long Range Arena settings (4 layers,
width 256, 4 heads, sequences of up to 4,096 bytes, 20,000 steps of 32 reviews) and
prints the test accuracy next to the one the benchmark's paper reports: 62.85% for
Longformer and 64.02% for BigBird. `examples/sparse_attention/README.md` lists the
settings and where they differ from the original code.

## Measure it

`bench/workloads/sparse_attention.py` times one encoder layer in inference with the
attention computed four ways: PyTorch's `scaled_dot_product_attention` with a boolean
mask (the baseline), FlexAttention compiled with `torch.compile` (where Inductor
compiles it for the CPU), `scorch.sparse_attention`, and the three general operations
above. The grid covers both patterns, the Long Range Arena and the base model sizes,
sequences of 1,024 to 16,384 tokens, and batches of 1 and 8.

```bash
python bench/workloads/sparse_attention.py --patterns longformer --sizes base
python bench/report.py bench/results/sparse_attention/<run>
```

## See also

- {doc}`SDDMM </tutorials/sddmm>`: the score step on its own.
- {doc}`Neural-network operations </user_guide/neural_network_ops>`: the parameters of
  {func}`~scorch.sparse_attention` and {func}`~scorch.sparse_softmax_csr`.
- {doc}`Benchmarks </performance/benchmarks>`: the measurement method.
