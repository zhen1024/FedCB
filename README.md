# FedCB

This repository contains the core implementation of Federated Collaborative
Bridge for Recommendation (FedCB).

## Requirements

- Python 3.10 or later
- A CUDA-capable PyTorch installation

Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Data layout

Place the processed files under the following paths:

```text
data/
  100k/
    ratings.dat
    item_genre.pt
    item_graphs.pt
  ml-1m/
    ratings.dat
    item_genre.pt
    item_graphs.pt
  lastfm-2k/
    ratings.dat
    item_genre.pt
```

The raw datasets are not redistributed in this archive. Download them from
their official sources and follow the formats described in `DATASETS.md`.

## Running FedCB

The default random seed is 123. Other command-line parameters retain their
default values.

```bash
python train.py
python train.py --dataset ml-1m
python train.py --dataset lastfm-2k
```

Training logs, checkpoints, and intermediate predictions are written to
`log/`, `checkpoints/`, and `save/`, respectively.

## Acknowledgement

The recommendation backbone builds on the public implementation of CoFedRec,
which in turn reuses parts of PFedRec. Please cite the corresponding papers
when using this code.
