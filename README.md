# FedIHSC

FedIHSC is a personalized federated learning method for heterogeneous client data.
Each client estimates a low-rank component of its local model update and retains
the residual for personalization. The server groups clients by the similarity
of their learned subspaces and tracks a low-rank representation of each group's
updates over time.

This repository runs a single-process simulation with a CNN on pre-partitioned
CIFAR-10 and CIFAR-100. All clients participate in each round.

## Quick start

Use Python 3.10 or newer. For GPU training, install the
[PyTorch build for your CUDA environment](https://pytorch.org/get-started/locally/)
before installing the remaining dependencies. Run these commands from the
repository root with a prepared partition in `dataset/`.

```bash
python -m pip install -r requirements.txt
python main.py --dataset Cifar10 --check-data
python main.py --dataset Cifar10
```

For CIFAR-100, run:

```bash
python main.py --dataset Cifar100 --check-data
python main.py --dataset Cifar100
```

For a short CPU test, use `python main.py --dataset Cifar10 --device cpu -gr 0 -ls 1`.
This evaluates the initial models and performs one local epoch per client.
For the full list of options, use `python main.py --help`.

## Data

The two short folder names use the following partition metadata.

| Folder | Classes | Clients | Dirichlet α |
| --- | ---: | ---: | ---: |
| `dataset/Cifar10/` | 10 | 100 | 0.3 |
| `dataset/Cifar100/` | 100 | 100 | 0.1 |

Each folder needs its matching `config.json`, plus `train/` and `test/`.
Each split contains one file per client, from `0.npz` to `99.npz`.
For example, client 0 uses `dataset/Cifar10/train/0.npz` and
`dataset/Cifar10/test/0.npz`. A configuration file alone cannot reproduce the
original sample assignments. Use the matching preprocessed partitions.

The loader accepts the FedLoRE format, an NPZ archive with a `data` dictionary
containing `x` and `y`, or separate arrays named `x` and `y`.
Load only trusted archives because the dictionary format uses Python pickle.
Images must already be preprocessed in NCHW order with shape `[N, 3, 32, 32]`.
Labels are zero-based integer class indices. The loader casts images to float32
and preserves the original sample order and scaling.

Multiple partitions can coexist under names of the form
`Cifar10_0.3_100` or `Cifar100_0.1_50`. Supported suffixes combine α of 0.1
or 0.3 with 50 or 100 clients. A long folder name supplies the split metadata
when its config is absent. To select a partition explicitly:

```bash
python main.py --dataset Cifar10_0.3_100
```

An exact folder name takes priority. A long name can also select a matching
short folder. Without a dataset argument the program prefers
`Cifar100_0.3_50`, then `Cifar10`, then `Cifar10_0.3_100`, then the first
remaining partition in sorted order. The selected settings are printed at startup.

## Training and evaluation

| Option | Default | Meaning |
| --- | ---: | --- |
| `--global_rounds` | 150 | Last round index, inclusive |
| `--pre_round` | 5 | Full-model warm-up rounds |
| `--local_epochs` | 5 | SGD epochs per client per round |
| `--batch_size` | 256 | Local mini-batch size |
| `--local_learning_rate` | 0.01 | SGD learning rate |
| `--device` | cuda | Falls back to CPU if CUDA is unavailable |
| `--device_id` | 0 | Visible CUDA device |

The batch size in the partition metadata describes data preparation.
The command-line training batch size is independent of it.

The default loop uses zero-based indices 0 through 150. Each round starts with
model distribution and evaluation, followed by local training and aggregation.
Clients initialize their factors after local training at index 4. At index 5,
they combine the global model with local residuals. Clients share a single
aggregate until spectral clustering after local training at index 25.
The server initializes cluster-specific projections at index 30 and first
updates their bases incrementally at index 40. The history length is five
updates and the basis update interval is ten rounds. There are ten clusters.

The server averages participating clients equally within each group.
Test accuracy is the total number of correct predictions divided by the total
number of test examples. The reported standard deviation is across client
accuracies. The final **Best accuracy** is the largest evaluated test accuracy
over the run. Metrics are printed to standard output.

The PyTorch seed and spectral clustering random state are both 0.
Hardware, numerical libraries, and data partitions can affect results.

## Code map

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Command-line options, device selection and training |
| [system/config.py](system/config.py) | Layer ranks, window length and clustering schedule |
| [system/client/clientihsc.py](system/client/clientihsc.py) | Local training and personalized updates |
| [system/server/serverihsc.py](system/server/serverihsc.py) | Spectral clustering and group aggregation |
| [system/utils/tensor_ops.py](system/utils/tensor_ops.py) | HOSVD, projection and incremental SVD |
| [system/utils/data_utils.py](system/utils/data_utils.py) | Partition selection and validation |
| [system/trainmodel/models.py](system/trainmodel/models.py) | CNN and classifier split |

## Acknowledgements

This implementation builds on [FedLoRE](https://github.com/zeruishao/FedLoRE)
by Zerui Shao and colleagues ([IEEE TPDS, 2025](https://doi.org/10.1109/TPDS.2025.3548444)).
The upstream implementation credits [PFLlib](https://github.com/TsingZ0/PFLlib)
for its federated learning framework.
