# Graph Convolutional Networks

## Setup

In this directory:

```shell
pip install -r requirements.txt
pip install --no-build-isolation torch-scatter
```

`torch_gcn.py` imports torch-scatter. PyPI has only its source code, which compiles
against the PyTorch already installed; `--no-build-isolation` lets the build find that
PyTorch. [PyG's installation page](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
lists prebuilt wheels for common PyTorch versions.

`dgl_gcn.py` and `dgl_gcn-ogbn-arxiv.py` need [DGL](https://github.com/dmlc/dgl) and an
environment of their own: DGL's latest release (2.4.0) supports PyTorch up to 2.4, and
Scorch needs PyTorch 2.6 or later. These two scripts do not import Scorch.

## Training

```shell
python pyg_gcn.py --mode train --dataset <dataset_name>
```

Options for `dataset_name` are `cora`, `citeseer`, `pubmed`, and `ogbn-arxiv`.

## Inference

```shell
python torch_gcn.py --mode test --dataset <dataset_name>
python scorch_gcn.py --mode test --dataset <dataset_name>
python pyg_gcn.py --mode test --dataset <dataset_name>
python dgl_gcn.py --mode test --dataset <dataset_name>
```
