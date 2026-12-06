# Pruned autoencoder

An image autoencoder whose weight matrices are pruned to 50–99% zeros and then run on
Scorch as sparse matrices. The model is trained dense, then pruned by gradual
magnitude pruning (Zhu and Gupta, 2017) with fine-tuning, one model per sparsity.
Each layer computes `act(W x + b)` with `W` a CSR matrix, through
`scorch.sparse_linear_fm`, which computes the product, the bias and the activation in
one kernel.

| File | Contents |
|---|---|
| `model.py` | The autoencoder, magnitude masks, Zhu and Gupta's cubic schedule, dense training and gradual pruning, and `SparseAutoencoder`, the pruned model on Scorch. Imports only PyTorch and Scorch. |
| `data.py` | MNIST, SVHN and STL-10 through `torchvision`, as flattened tensors in [0, 1]. |
| `train.py` | Training, pruning to every sparsity, checkpoints, and a table of test error and time. |

## Run

```shell
pip install -r ../requirements.txt
python train.py --dataset mnist
python train.py --dataset stl10 --threads 8
```

| Dataset | Input | Layers | Dense epochs |
|---|---:|---|---:|
| `mnist` | 784 | 784 → 1024 → 512 → 1024 → 784 | 20 |
| `svhn` | 3,072 | 3072 → 2048 → 1024 → 2048 → 3072 | 10 |
| `stl10` | 27,648 | 27648 → 4096 → 2048 → 4096 → 27648 | 30 |

Images download on first use into `$SCORCH_DATA_DIR`, or `~/.cache/scorch/data` when
it is not set; `--data-dir` overrides both. The models are saved under
`<data dir>/pruned_autoencoder/<dataset>/` (`dense.pt` and `sparsity_<s>.pt`, each
with its test reconstruction error); `bench/workloads/pruned_autoencoder.py` reads
them.

## Pruning

After dense training, the script prunes to 50%, 70%, 80%, 90%, 95% and 99% in turn,
each stage starting from the model of the previous one:

1. Over two epochs the sparsity of every layer rises from the previous target to the
   new one along `s(t) = s_final + (s_initial - s_final)(1 - t/T)^3`; every 10 steps
   the smallest-magnitude weights of each layer are set to zero.
2. Two more epochs of training with that mask fixed.

Every layer ends at exactly the target sparsity. On MNIST the test error after
pruning to 50–90% is lower than the dense model's, because the pruning stages are
also more training; it rises at 95% and 99%.

## Using the model in your own code

```python
from model import Autoencoder, SparseAutoencoder

model = Autoencoder(784, (1024, 512))
model.load_state_dict(torch.load("sparsity_0.90.pt")["state_dict"])
sparse = SparseAutoencoder(model)     # CSR weights, scorch.sparse_linear_fm per layer
x_hat = sparse(images)                # images: (batch, 784)
```

## Timing

`bench/workloads/pruned_autoencoder.py` times the pruned models against the dense
model, `torch.sparse.mm` and PyG; see `bench/workloads/README.md`.
