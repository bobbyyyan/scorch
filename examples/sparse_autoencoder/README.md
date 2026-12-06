# Sparse autoencoder

A TopK sparse autoencoder (Gao et al., 2024) reconstructs a language model's
activations from a wide latent vector with only `k` nonzero entries. This example runs
OpenAI's released autoencoders for GPT-2 small (layer 8, `k = 32`, 32,768 or 131,072
latents) on GPT-2's activations and computes the decoder with Scorch: the latents of a
batch of tokens are a CSR matrix with 32 entries a row, multiplied with the decoder
matrix by `scorch.matmul`.

| File | Contents |
|---|---|
| `model.py` | `TopKSAE` (normalization, encoder, TopK, decoder) loaded from OpenAI's files, and `Latents`, the TopK result as a CSR or dense matrix. Imports only PyTorch and Scorch. |
| `data.py` | The autoencoder files (checked against their published MD5), GPT-2 small through `transformers`, and the activations, cached. |
| `run.py` | Encode and decode, reconstruction error, and the time of the decoder product. |

## Run

```shell
pip install -r ../requirements.txt
python run.py
python run.py --family v5_128k --tokens 8192
```

The first run downloads the autoencoder (202 MB for `v5_32k`, 808 MB for `v5_128k`)
and the IMDB review archive (84 MB) into `$SCORCH_DATA_DIR`, or `~/.cache/scorch/data`
when it is not set, and GPT-2 small (about 500 MB) into the Hugging Face cache.

With the defaults it prints:

```text
v5_32k: 32,768 latents, k = 32, 4,096 tokens of GPT-2 small layer 8
normalized MSE |x_hat - x|^2 / |x|^2: mean 0.0730, median 0.0697
decoder product: dense ... ms, Scorch ... ms (...x)
```

The normalized MSE is the measure of OpenAI's example code. The times depend on the
machine; the dense product does `n_latents / k` = 1,024 times the multiply-adds of
the sparse one.

## Activations

The residual stream after block 8 of GPT-2 small, on contexts of 64 tokens, as in the
paper. The paper does not name the text its activations came from; this example uses
the 25,000 test reviews of the IMDB movie-review archive (Maas et al., 2011), English
web text, with GPT-2's end-of-text token between reviews.

## Using the model in your own code

```python
import torch
from model import TopKSAE
from data import load_sae_state

sae = TopKSAE.from_openai_state_dict(load_sae_state("v5_32k", layer=8))
z, norm = sae.encode(x)          # x: (tokens, 768) GPT-2 activations
x_hat = sae.decode(z, norm)      # scorch.matmul(z.to_csr(), sae.w_dec) inside
```

## Timing

`bench/workloads/sparse_autoencoder.py` times the decode and the whole autoencoder
against the dense decode, `F.embedding_bag` and `torch.sparse.mm`; see
`bench/workloads/README.md`.
