# Neural-network operations

Scorch has five functions for the layers of sparse neural networks: a linear
layer with a sparse weight, the same layer on transposed activations, a dense
transpose, a row-wise softmax over CSR values, and masked multi-head attention.
Each runs a hand-written C++ kernel from the native `scorch_ops` extension. The
linear layers compute the SpMM, the bias add and the activation in one parallel
loop, and the attention kernel computes the scores, the softmax and the weighted
sum in one pass; in PyTorch each of these steps is a separate call.

These functions do not go through the compiler that serves
{func}`~scorch.matmul` and {func}`~scorch.einsum` (see
{doc}`operations </user_guide/operations>`).

:::{admonition} Inputs other than float32
:class: tip
The kernels take float32 tensors. For other dtypes the functions fall back to
PyTorch operations:

- `sparse_linear` and `sparse_linear_fm` compute a layer of any other dtype
  (float64, float16, bfloat16, complex64, complex128) as a dense PyTorch product,
  except that a PyTorch sparse weight's product is Scorch's `matmul`. A complex
  layer with `activation="relu"` raises `ComplexValuesUnsupportedError`.
- `fast_transpose` returns `x.T.contiguous()` for any dtype.
- `sparse_softmax_csr` computes float64 in float64, and float16 and bfloat16 in
  float32 with the result rounded to their dtype once at the end.
- `sparse_attention` does not fall back: it has native kernels for float32 and
  float64, and computes float16 and bfloat16 in float32 with the result rounded to
  their dtype once at the end.
- Complex values raise `ComplexValuesUnsupportedError` in `sparse_softmax_csr` and
  `sparse_attention`, as `torch.softmax` refuses them.
:::

The examples import PyTorch and Scorch under their own names:

```python
import torch
import scorch
```

---

## `sparse_linear`: linear layer with a sparse weight

```python
def sparse_linear(
    x: torch.Tensor,
    weight: Union[STensor, torch.Tensor],
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
) -> torch.Tensor
```

Computes `act(x @ weight.T + bias)` for `x` of shape `[batch, in]` and returns
`[batch, out]`. The arguments are those of `torch.nn.functional.linear` plus an
activation, so `act(F.linear(x, W, b))` becomes
`scorch.sparse_linear(x, W, b, "relu")`. The SpMM, the bias add and the
activation run in one parallel loop.

### Parameters

`x`
: Dense `[batch, in]` tensor.

`weight`
: The `[out, in]` weight: a CSR {class}`~scorch.STensor`, or a `torch.Tensor`
  (dense or sparse CSR) that is converted with `to_sparse_csr()` on every call.

`bias`
: Optional dense `[out]` tensor.

`activation`
: `None`, `"relu"` or `"sigmoid"`. `"none"` and `"identity"` mean `None`. Any
  other value raises `ValueError`.

**Returns** a dense `[batch, out]` tensor. It is the transpose of the
`[out, batch]` result of {func}`~scorch.sparse_linear_fm`, returned as a view,
so it is not contiguous.

:::{tip}
Build the CSR weight once, outside the loop, and pass the same `STensor` to
every call:

```python
W = scorch.from_csr(W_dense.to_sparse_csr(), "W")   # build once
for x in batches:
    y = scorch.sparse_linear(x, W, b, "relu")       # reuse
```
:::

### Example

```python
batch, in_f, out_f = 64, 512, 256
W_dense = (torch.rand(out_f, in_f) < 0.1).float()      # 10% of entries are 1
W = scorch.from_csr(W_dense.to_sparse_csr(), "W")      # CSR STensor
b = torch.rand(out_f)
x = torch.rand(batch, in_f)

y = scorch.sparse_linear(x, W, b, activation="relu")   # [batch, out]

ref = torch.relu(x @ W_dense.T + b)
assert torch.allclose(y, ref, atol=1e-3, rtol=1e-3)
```

With `activation=None` the result matches `x @ W_dense.T + b`, and with
`"sigmoid"` it matches `torch.sigmoid(x @ W_dense.T + b)`, at the same
tolerance.

Gradients flow to `x`, to `bias`, and to a weight that requires grad. A CSR
`STensor` weight gets a CSR `STensor` gradient with the same stored entries. A
`torch.Tensor` weight, dense or CSR, gets the gradient `F.linear` gives it: a dense
`[out, in]` tensor with an entry for every position, including the zeros the
conversion to CSR drops, since the layer is linear in those too. To train only the
stored entries of a pruned weight, pass it as an `STensor`.

```python
x = torch.rand(batch, in_f, requires_grad=True)
scorch.sparse_linear(x, W, b, "relu").sum().backward()
print(x.grad.shape)                                    # torch.Size([64, 512])
```

`sparse_linear` transposes `x` with {func}`~scorch.fast_transpose`, calls
{func}`~scorch.sparse_linear_fm`, and returns the transpose of its result. A
stack of sparse layers can call `sparse_linear_fm` directly and transpose only
at the ends (next section).

---

## `sparse_linear_fm`: linear layer on transposed activations

```python
def sparse_linear_fm(
    x_fm: Union[torch.Tensor, STensor],
    weight: Union[STensor, torch.Tensor],
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
) -> torch.Tensor
```

Computes `act(weight @ x_fm + bias[:, None])` and returns a dense `[out, batch]`
tensor. Activations are stored transposed, `[features, batch]`: one row per
feature and one column per example (`fm` stands for feature-major in the code).
The `[out, batch]` output of one layer is the `[in, batch]` input of the next, so
a stack of layers transposes the input once at the start and the output once at
the end, as in the {doc}`sparse autoencoder </tutorials/sparse_autoencoder>`.

### Parameters

`x_fm`
: Dense `[in, batch]` input, a `torch.Tensor` or a dense
  {class}`~scorch.STensor`.

`weight`
: The `[out, in]` weight, in the same convention as `F.linear`: a CSR
  {class}`~scorch.STensor`, or a `torch.Tensor` converted to CSR on every call.

`bias`
: Optional dense `[out]` tensor, added to every column.

`activation`
: As for `sparse_linear`.

**Returns** a dense `[out, batch]` tensor.

### Example

The result is the transpose of the `sparse_linear` result:

```python
x_fm = scorch.fast_transpose(x.detach())               # [in, batch]
h_fm = scorch.sparse_linear_fm(x_fm, W, b, "relu")     # [out, batch]

ref = torch.relu(W_dense @ x_fm + b[:, None])
assert torch.allclose(h_fm, ref, atol=1e-3, rtol=1e-3)

y = scorch.sparse_linear(x.detach(), W, b, "relu")     # [batch, out]
assert torch.allclose(h_fm, y.T, atol=1e-3, rtol=1e-3)
```

Two layers with one transpose at each end:

```python
W1 = scorch.from_csr((torch.rand(128, in_f) < 0.1).float().to_sparse_csr(), "W1")
W2 = scorch.from_csr((torch.rand(out_f, 128) < 0.1).float().to_sparse_csr(), "W2")
b1, b2 = torch.rand(128), torch.rand(out_f)

x_fm = scorch.fast_transpose(x.detach())               # [in, batch]
h1 = scorch.sparse_linear_fm(x_fm, W1, b1, "relu")     # [128, batch]
h2 = scorch.sparse_linear_fm(h1, W2, b2, None)         # [out, batch]
out = scorch.fast_transpose(h2)                        # [batch, out]
```

---

## `fast_transpose`: contiguous transpose

```python
def fast_transpose(x: torch.Tensor) -> torch.Tensor
```

Returns a contiguous `[C, R]` tensor equal to `x.T.contiguous()` for a 2-D
`[R, C]` float32 tensor. The kernel is cache-blocked and transposes small tiles
with SIMD instructions (8 × 8 with AVX2, 4 × 4 with NEON). `sparse_linear` uses
it to transpose its input.

- **Input:** a 2-D float32 tensor. Any other rank or dtype returns
  `x.T.contiguous()`.
- **Output:** a new contiguous tensor. `x.T` is a view of `x`; `fast_transpose`
  copies the data.
- **Gradients:** recorded; the gradient of a transpose is the transposed
  gradient.

### Example

```python
x = torch.rand(1024, 768)
xt = scorch.fast_transpose(x)               # [768, 1024]

assert torch.equal(xt, x.T.contiguous())    # equal element for element
```

---

## `sparse_softmax_csr`: row-wise softmax over CSR values

```python
def sparse_softmax_csr(
    crow_indices: torch.Tensor,
    values: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor
```

Computes `softmax(scale * values)` separately over the stored entries of each
row, positions `crow_indices[i]` to `crow_indices[i+1] - 1`, and returns a
tensor of the same length as `values`. In sparse attention (SDDMM, softmax,
SpMM) this is the softmax step. The kernel reads each row's entries in order
(maximum, then exponentials and their sum, then division), allocates no
intermediate tensor the size of `values`, and runs rows in parallel on
PyTorch's intra-op thread pool.

### Parameters

`crow_indices`
: CSR row pointers, length `nrows + 1`.

`values`
: The CSR values, float32.

`scale`
: Factor applied to the values before the softmax, for example `1/sqrt(d)` in
  attention. Default `1.0`.

**Returns** a dense tensor the same length as `values`.

**Gradients:** the result is differentiable with respect to `values`. For float32
a native kernel computes the gradient from the output `y` and the incoming
gradient `g`: `scale * y * (g - sum(g * y))` over each row. The same kernel gives
the forward-mode derivative (`torch.autograd.forward_ad`). A second derivative
(`create_graph=True`, then a gradient of the gradient) raises
`SparseSoftmaxDerivativeError` (code `sparse_softmax_derivative_unsupported`) when
it is computed. Other dtypes get PyTorch's derivative of the PyTorch operations
that compute them.

### Example

```python
import torch.nn.functional as F

M = (torch.rand(8, 8) < 0.4).float()
csr = M.to_sparse_csr()
crow = csr.crow_indices()
vals = csr.values()

scale = 0.5
w = scorch.sparse_softmax_csr(crow, vals, scale=scale)

for i in range(8):
    a, b = crow[i].item(), crow[i + 1].item()
    if b > a:
        ref = F.softmax(scale * vals[a:b], dim=0)
        assert torch.allclose(w[a:b], ref, atol=1e-4)
```

The weights of each nonempty row sum to 1.

---

## `sparse_attention`: masked multi-head attention

```python
def sparse_attention(
    crow_indices: torch.Tensor,
    col_indices: torch.Tensor,
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor
```

Computes multi-head attention restricted to a CSR mask that all heads share.
For query row `i` and head `h`,

$$
\text{out}[i,h] \;=\; \sum_{j} \operatorname*{softmax}_{j}\!\big(\text{scale}\cdot Q[i,h]\cdot K[j,h]\big)\, V[j,h]
$$

where `j` ranges over the columns stored in row `i` of the mask
(`crow_indices`, `col_indices`). This is dense attention with the scores outside
the mask set to $-\infty$, computed only at the mask's stored positions.

The `scorch_sparse_attention_csr_float` kernel makes one parallel pass over the
rows. For each row and head it computes the scores (an SDDMM), the softmax, and
the weighted sum of `V`, with no intermediate tensor the size of the mask. See
the {doc}`sparse transformer tutorial </tutorials/sparse_transformer>` for an
attention layer built on it.

### Parameters

`crow_indices`, `col_indices`
: The CSR structure of the `[S, S]` mask. Only the positions are read; the
  mask's values are ignored.

`Q`, `K`, `V`
: Dense `[S, H, D]` tensors of one dtype (`S` sequence length, `H` heads, `D`
  head dimension), as `q_proj(x).view(S, H, D)` produces them.

`scale`
: Factor applied to the scores, usually `1/sqrt(D)`. Default `1.0`.

**Returns** a dense `[S, H, D]` tensor. A row with no stored columns gives a
zero output row.

**Gradients:** the result is differentiable with respect to `Q`, `K` and `V`, so
a model that uses it trains in Scorch. The backward pass is native: it recomputes
each attention weight from its row's log-sum-exp, which the forward pass keeps
(`[S, H]` values, not one per stored position), computes the gradient of `Q` in a
pass over the rows of the mask and those of `K` and `V` in a pass over the rows of
its transpose. It uses no atomic updates, so the gradients are the same for every
thread count. Only the gradients autograd needs are computed. A call that needs no
gradient runs the inference kernel alone. A forward-mode derivative
(`torch.autograd.forward_ad`) and a second derivative (`create_graph=True`, then a
gradient of the gradient) raise `SparseAttentionDerivativeError` (code
`sparse_attention_derivative_unsupported`): the first at the call, the second
when it is computed.

### Example

```python
S, H, D = 128, 4, 32
mask = (torch.rand(S, S) < 0.1).float()
csr = mask.to_sparse_csr()
Q = torch.rand(S, H, D)
K = torch.rand(S, H, D)
V = torch.rand(S, H, D)
scale = 1.0 / (D ** 0.5)

out = scorch.sparse_attention(
    csr.crow_indices(), csr.col_indices(), Q, K, V, scale=scale,
)                                            # [S, H, D]

# Dense masked attention for comparison
ref = torch.zeros(S, H, D)
for h in range(H):
    scores = (Q[:, h] @ K[:, h].T) * scale
    scores = scores.masked_fill(mask == 0, float("-inf"))
    attn = torch.softmax(scores, dim=1).nan_to_num(0.0)   # empty rows give 0
    ref[:, h] = attn @ V[:, h]

assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)
```

---

## Which function to call

| Computation | Function |
|---|---|
| Linear layer with a sparse weight, `[batch, in]` to `[batch, out]` | {func}`~scorch.sparse_linear` |
| A stack of sparse linear layers on `[features, batch]` activations | {func}`~scorch.sparse_linear_fm`, with {func}`~scorch.fast_transpose` at each end |
| Contiguous transposed copy of a float32 matrix | {func}`~scorch.fast_transpose` |
| Softmax over each row of a CSR value array | {func}`~scorch.sparse_softmax_csr` |
| Multi-head attention restricted to a fixed sparsity mask | {func}`~scorch.sparse_attention` |
| Any other sparse product or contraction | {func}`~scorch.matmul` / {func}`~scorch.einsum` (see {doc}`/user_guide/operations`) |

## See also

- {doc}`/tutorials/sparse_autoencoder`: an autoencoder built on a chain of
  `sparse_linear_fm` calls.
- {doc}`/tutorials/sparse_transformer`: sparse attention with
  `sparse_attention` and `sparse_softmax_csr`.
- {doc}`/api/operations`: the API reference for these functions.
