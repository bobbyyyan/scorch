# Tuning guide

This page lists what affects Scorch's run time in an application and what you
can set: the kernel cache, how often sparse operands are built, the
neural-network kernels, the thread count, the autotune level, and, on Linux, how
memory for large results is allocated.

In short:

1. **Warm the cache.** A call that goes to the compiler compiles a kernel the
   first time it meets a new combination of operation, formats and dtype. Time
   later calls, or call {func}`~scorch.precompile_kernels` at startup.
2. **Build sparse operands once.** Convert a weight or adjacency matrix to an
   `STensor` outside the loop that uses it.
3. **Use the neural-network kernels.** {func}`~scorch.sparse_linear` and
   {func}`~scorch.sparse_linear_fm` compute SpMM, bias and activation in one
   kernel.
4. **Set the thread count with `scorch.set_num_threads`.**
5. **Choose an autotune level** for large CSR × dense products (see
   {doc}`/user_guide/autotuning`).
6. **On Linux, let results larger than 32 MiB reuse memory.** glibc maps each
   such result afresh on every call; two settings of the environment remove
   most of that cost.

---

## 1. Warm the compile cache

A call that the hand-written kernels do not serve goes to the compiler. The
first call for a new combination of operation, formats and dtype generates C++
with OpenMP and compiles it; conversions such as `to_sparse("ss")` can compile a
kernel too. The compiled library is cached in memory and on disk under
`TORCH_EXTENSIONS_DIR` (PyTorch's default extensions directory when unset), so a
later call with the same combination, in the same process or a new one, does not
compile again. The hand-written kernels (CSR × dense, CSR × vector, CSR × CSR,
COO × dense and COO × COO in `matmul`) compile nothing.

A benchmark that times only the first call measures the compiler. Run each
operation once before timing it:

```python
import torch
import scorch

dense = torch.where(torch.rand(2048, 2048) < 0.05, torch.rand(2048, 2048), 0.0)
A = scorch.from_torch(dense, "A").to_sparse("ss")    # DCSR
B = torch.randn(2048, 128)

_ = scorch.einsum("ij,jk->ik", A, B, format="dd")    # compiles, or loads from disk
# ... time later calls
```

{func}`~scorch.timing` reports what a call ran. A generated kernel's record has
`kind` `"generated"` and the library's `path`; a hand-written kernel's has
`"prebuilt"` and PyTorch's product `"torch"`, both with no path:

```python
A_csr = scorch.from_torch(dense, "A").to_sparse("ds")    # CSR

with scorch.timing() as t:
    Y = scorch.matmul(A_csr, B)
print([(r.kind, r.path) for r in t.records])         # [('prebuilt', None)]
```

{func}`~scorch.precompile_kernels` compiles five common `einsum` kernels ahead of
time: CSR × dense → dense, COO × dense → dense, COO × CSR → dense,
CSR × CSR → dense and CSR × CSR → CSR. It is not called at import.

```python
scorch.precompile_kernels()        # prints "Precompiled kernels."
```

:::{tip}
After changing Scorch's code generation, point `TORCH_EXTENSIONS_DIR` at an empty
directory (the test suite does this) so that kernels are compiled again instead
of loaded from the cache.
:::

---

## 2. Build sparse operands once

Converting a dense tensor to a sparse {class}`~scorch.STensor` builds its index
arrays. In a training loop or an inference server, convert once, outside the
loop, and pass the same `STensor` to every call:

```python
A = scorch.from_torch(dense, "A").to_sparse("ds")    # build the CSR STensor once

for B in [torch.randn(2048, 128) for _ in range(3)]:
    Y = scorch.matmul(A, B)                           # reuse A
```

{func}`~scorch.sparse_linear` accepts a CSR `STensor` or a dense weight. A dense
weight is converted to CSR on every call, so pass the `STensor` in a loop.

---

## 3. Use the neural-network kernels

A sparse linear layer is an SpMM, a bias add and an activation. With PyTorch
these are separate operations, each a pass over the output. In
`sparse_linear`, one hand-written kernel computes all three, after transposing
the input.

Instead of

```python
import torch.nn.functional as F
y = F.relu(F.linear(x, W_dense, b))        # product, bias add, ReLU
```

write

```python
batch, in_f, out_f = 64, 512, 256
W_dense = (torch.rand(out_f, in_f) < 0.1).float()
W = scorch.from_csr(W_dense.to_sparse_csr(), "W")   # build the CSR weight once
b = torch.rand(out_f)
x = torch.rand(batch, in_f)

y = scorch.sparse_linear(x, W, b, activation="relu")
ref = torch.relu(x @ W_dense.T + b)
assert torch.allclose(y, ref, atol=1e-3, rtol=1e-3)
```

`activation` is `None`, `"relu"` or `"sigmoid"`. The other arguments are those
of `torch.nn.functional.linear`.

### Stacks of layers

`sparse_linear` transposes its input with {func}`~scorch.fast_transpose`, runs
{func}`~scorch.sparse_linear_fm` on the `[in, batch]` layout, and transposes the
result back. For several layers in a row, transpose once at each end and call
`sparse_linear_fm` in between; each layer's `[out, batch]` output is the next
layer's input:

```python
W1, b1 = W, b
W2 = scorch.from_csr((torch.rand(out_f, out_f) < 0.1).float().to_sparse_csr(), "W2")
b2 = torch.rand(out_f)

x_fm = scorch.fast_transpose(x)                         # [in, batch]
h1_fm = scorch.sparse_linear_fm(x_fm, W1, b1, "relu")   # [out, batch]
h2_fm = scorch.sparse_linear_fm(h1_fm, W2, b2, "relu")  # [out, batch]
y = scorch.fast_transpose(h2_fm)                        # [batch, out]
```

`fast_transpose` is a cache-blocked transpose and returns the same values as
`x.T.contiguous()`:

```python
x = torch.rand(1024, 768)
xt = scorch.fast_transpose(x)                       # [768, 1024]
assert torch.equal(xt, x.T.contiguous())
```

For other dtypes these functions fall back to PyTorch operations; see
{doc}`/user_guide/neural_network_ops` for the details and for the attention
kernels ({func}`~scorch.sparse_attention`, {func}`~scorch.sparse_softmax_csr`).

---

## 4. Set the thread count

Scorch's kernels run in parallel with OpenMP or on PyTorch's intra-op thread
pool. With no thread count set, Scorch sizes each parallel region from the work
and may use every processor the process can run on. On a CPU with performance
and efficiency cores this can be more threads than PyTorch's pool, which keeps
to the performance cores.

A thread count is in force once any of these holds:

- `scorch.set_num_threads(n)` has been called;
- `OMP_NUM_THREADS` or `MKL_NUM_THREADS` was set when `scorch` was imported;
- `torch.get_num_threads()` differs from its value when `scorch` was imported.

From then on, a region whose size Scorch chooses uses at most
`min(torch.get_num_threads(), processors)` threads, and a region sized by the
runtime (an OpenMP region with no thread count, or PyTorch's pool) uses
PyTorch's count, as PyTorch's own operations do.

Call `scorch.set_num_threads(n)`. It calls `torch.set_num_threads(n)` and
records that a count was set. A `torch.set_num_threads` call made before
`import scorch`, or one that sets the count PyTorch already had at import, is
not detected.

```python
scorch.set_num_threads(4)
print(torch.get_num_threads())     # 4
```

---

## 5. Choose an autotune level

The autotune level affects one thing: which hand-written kernel computes a
float32 CSR × dense product (in `matmul`, and in the fused kernel of
`@scorch.fuse`). Products whose dense operand fits in the last-level cache
run the default kernel `spmm_csr_float_v2` at every level, and so, except under
`learned` with a model, do products whose matrix has few nonzeros per column or
a banded structure. For the others, Scorch can choose a kernel that tiles the
product so that the part of the dense operand in use stays in cache. The default
level is `off`: no kernel is timed at run time, and every product runs the default
kernel. The other levels pay for their choice on the first call for each product
(with `analytic`, by running the default kernel six times and the tiled kernel four
times), so set one where the same large product runs many times in a process.

| Level | When to use it |
|-------|----------------|
| `off` | **Default.** Always the default kernel; no kernel is timed at run time. |
| `analytic` | A cost model picks one tiled kernel, which is timed once against the default kernel on the first call. |
| `balanced` | Every candidate kernel and width is timed on the first call for each product, and the fastest is kept for the process. |
| `max` | As `balanced`, and the result is saved to disk, so later processes on the same machine do not time again. |
| `learned` | Experimental. A model trained on the machine predicts the fastest kernel; without a model file it behaves as `analytic`. |

Set the level for the process, for a block, or for a function. The API follows
`torch.no_grad`:

```python
scorch.set_autotune("balanced")            # for the process
print(scorch.get_autotune())               # balanced

with scorch.autotune("max"):               # for this block, restored on exit
    Y = scorch.matmul(A, B)

@scorch.autotune("analytic")               # for each call of this function
def forward(A, B):
    return scorch.matmul(A, B)
```

`SCORCH_AUTOTUNE=max python ...` sets the initial level for a run, and
`scorch.clear_autotune_cache()` deletes the `max` level's file.
{doc}`/user_guide/autotuning` describes the kernels, the conditions a product
must meet and each level in detail.

---

## 6. Reuse memory for large results (Linux)

An operation that returns a new dense tensor allocates it on every call. On
Linux, glibc's `malloc` serves a request above its mmap threshold with a new
memory mapping and unmaps it when the tensor is freed. glibc raises the
threshold when a mapped block is freed, but never above 32 MiB on a 64-bit
system (`M_MMAP_THRESHOLD` in `mallopt(3)`). So each result larger than 32 MiB
lands in new pages, and Linux zero-fills each 4 KiB page at its first write,
with one page fault per page: 16,384 faults for a 64 MiB result. Sparse-to-dense
conversion and the sum of a dense and a sparse tensor write each element of the
result about once, so these faults can take most of the call. Results of 32 MiB
or less usually come from the heap after the first call. This holds for every
large tensor PyTorch allocates, not only for Scorch's results.

Two settings remove most of this time. Both are read when the process starts,
so set them in the environment of the command that starts Python; they apply
to the whole process.

- **Keep freed memory for reuse.** With

  ```bash
  GLIBC_TUNABLES=glibc.malloc.mmap_max=0:glibc.malloc.trim_threshold=4294967296 \
    python app.py
  ```

  `malloc` takes every block from its heap and keeps freed memory there, so a
  call's result reuses the pages of an earlier one. The older variables
  `MALLOC_MMAP_MAX_=0` and `MALLOC_TRIM_THRESHOLD_=4294967296` have the same
  effect. The cost is memory: the process does not return freed memory to the
  system, so its resident size stays near its peak.
- **Use 2 MiB pages.** With `THP_MEM_ALLOC_ENABLE=1`, PyTorch's CPU allocator
  asks Linux for transparent huge pages for large tensors. New memory is still
  zero-filled on every call, but in 2 MiB pages: a few hundred faults for a
  64 MiB result instead of 16,384. Linux grants them only when
  `/sys/kernel/mm/transparent_hugepage/enabled` is `always` or `madvise`.

Time per call (median of 16 runs) on an AMD EPYC 9334, with the threads on 8
cores that share one L3 cache, glibc 2.39 and PyTorch 2.13; float32 COO
operands with 5% nonzeros:

| Operation | Result | Threads | Default | Freed memory kept | 2 MiB pages |
|-----------|--------|---------|---------|-------------------|-------------|
| `to_dense()`, 4096 × 4096 | 64 MiB | 1 | 34.2 ms | 3.7 ms | 6.2 ms |
| | | 8 | 10.3 ms | 0.77 ms | 2.2 ms |
| dense + COO, 4096 × 4096 | 64 MiB | 1 | 37.5 ms | 5.0 ms | 7.9 ms |
| | | 8 | 10.9 ms | 1.6 ms | 2.9 ms |
| `to_dense()`, 8192 × 8192 | 256 MiB | 1 | 139 ms | 15.1 ms | 22.1 ms |
| | | 8 | 43.1 ms | 4.7 ms | 6.9 ms |

---

## 7. Environment variables

The Python API is the main interface. These variables are optional, and their
defaults are the settings described on this page. Section 6 describes two
settings of glibc and PyTorch for large results.

| Variable | Effect |
|----------|--------|
| `TORCH_EXTENSIONS_DIR` | Directory of the on-disk kernel cache. |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | When set at import, Scorch keeps its parallel regions within PyTorch's thread count (section 4). |
| `SCORCH_AUTOTUNE` | Initial autotune level (`off`, `analytic`, `balanced`, `max`, `learned`). |
| `SCORCH_AUTOTUNE_CACHE=<path>` | Location of the `max` level's file; `0` disables it. |
| `SCORCH_LLC_BYTES=<n>` | Last-level cache size in bytes, in place of the size queried from the OS. |
| `SCORCH_MATCH_HOST_THREADS=0` | The CSR × dense kernel and the neural-network kernels stop receiving `torch.get_num_threads()` and choose their own thread count. |
| `SCORCH_ATPARALLEL_PIPELINE=0` | The CSR × dense kernel and `sparse_linear_fm` run on a separate OpenMP team instead of PyTorch's intra-op pool. Has an effect only while `SCORCH_MATCH_HOST_THREADS` is on. |
| `SCORCH_REGBLOCK_DUAL=0` | Generated kernels for a sparse × dense contraction with a dense output keep one loop nest, without the register-blocked branch for 8 or fewer output columns. |

{doc}`/user_guide/autotuning` lists the remaining autotune variables.

---

## Next steps

- {doc}`/performance/benchmarks`: the benchmark harnesses and how to run them.
- {doc}`/user_guide/autotuning`: the autotune API, kernels and conditions.
- {doc}`/user_guide/neural_network_ops`: the linear-layer, transpose, softmax and
  attention kernels.
