# Sparse attention

A transformer encoder whose self-attention follows the Longformer or the BigBird
pattern, trained with Scorch on the text task of the Long Range Arena benchmark:
classifying IMDB movie reviews as positive or negative from their bytes.
`scorch.sparse_attention` computes the attention of every layer, forward and backward,
over the positions the pattern keeps; nothing of size `n × n` is stored.

| File | Contents |
|---|---|
| `model.py` | The two patterns as CSR structures (`longformer_pattern`, `bigbird_pattern`), packing of a batch into one block-diagonal pattern (`pack_patterns`), the encoder (`SparseAttentionClassifier`) and its sizes (`CONFIGS`). Imports only PyTorch, NumPy and Scorch. |
| `data.py` | The IMDB reviews, encoded as bytes and read straight from the archive, and packed batches. |
| `train.py` | Training and evaluation with the Long Range Arena settings. |

## The patterns

| Pattern | Each query attends to | Kept at 4,096 tokens |
|---|---|---:|
| Longformer (Beltagy et al., 2020) | the 512 keys around it (256 on each side) and the CLS token, which attends to every key | 12.2% |
| BigBird (Zaheer et al., 2020) | in blocks of 64 tokens: the neighbouring blocks, the first and last blocks, and 3 random blocks; the first and last blocks attend to every key | 15.2% |

## Run

```shell
python train.py --pattern longformer
python train.py --pattern bigbird --threads 8
```

The archive (84 MB) downloads on first use into `$SCORCH_DATA_DIR`, or
`~/.cache/scorch/data` when it is not set; `--data-dir` overrides both. The script
prints the loss every 50 steps, the accuracy on 2,000 test reviews every
`--eval-every` steps, and at the end the accuracy on the 25,000 test reviews next to
the one the Long Range Arena paper reports: 62.85% for Longformer and 64.02% for
BigBird (Tay et al., 2021, Table 1).

## Settings

The defaults are those of the Long Range Arena text task (`base_tc_config.py` and the
model code of the Long Range Arena repository):

| Setting | Value |
|---|---|
| Model | 4 layers, width 256, 4 heads, feed-forward width 1,024, dropout 0.1 |
| Input | UTF-8 bytes, byte `b` as id `b + 1`, at most 4,096 bytes per review, a learned CLS vector in front |
| Positions | fixed sinusoidal |
| Classifier | the CLS position: linear (1,024), ReLU, linear (2) |
| Optimizer | Adam, betas 0.9 and 0.98, epsilon 1e-9, decoupled weight decay 0.1 |
| Learning rate | `0.05 * min(1, step / 8000) / sqrt(max(step, 8000))`, highest (5.6e-4) at step 8,000 |
| Steps | 20,000 batches of 32 reviews |
| Evaluation | the test split (the benchmark has no separate validation split) |

The paper gives the text task a length of 4K; the released configuration file sets
1,000. This example uses 4,096 (`--max-len` changes it). Two other differences from the
Long Range Arena code:

- **No padding.** A batch is packed: its reviews are concatenated and the attention
  pattern is block diagonal, so no query attends across reviews and no work is spent
  on padding positions. The result for each review is the one padding and masking
  give.
- **No dropout on the attention weights.** `scorch.sparse_attention` computes the
  weights inside one kernel and has no dropout; the Long Range Arena code applies
  dropout 0.1 to them. Dropout on the other activations is as in that code.

On a 6-thread Apple M5 Max a training step takes about 4 seconds, so the 20,000 steps
take about a day; the backward pass of the attention is about half of each step.

## Timing

`bench/workloads/sparse_attention.py` times one layer of this encoder in inference
against PyTorch's `scaled_dot_product_attention` with a boolean mask and against
FlexAttention; see `bench/workloads/README.md`.
