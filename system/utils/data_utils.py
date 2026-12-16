"""Locate and validate pre-partitioned CIFAR data relative to this repository."""

import json
import re
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2] / "dataset"
NAME = re.compile(r"(Cifar100|Cifar10)(?:_(0\.1|0\.3)_(50|100))?", re.IGNORECASE)


def describe(folder):
    match = NAME.fullmatch(folder.name)
    if not match:
        raise ValueError(f"Unsupported dataset directory: {folder.name}")
    name, alpha, clients = match.groups()
    classes = int(name[5:])
    config_path = folder / "config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8-sig"))
        if config_path.exists()
        else {}
    )
    if alpha is None:
        if not {"alpha", "num_clients"} <= config.keys():
            raise ValueError(
                f"Missing alpha or num_clients in {config_path}. Use a full split name instead."
            )
        alpha, clients = config["alpha"], config["num_clients"]
    expected = {
        "num_classes": classes,
        "num_clients": int(clients),
        "alpha": float(alpha),
    }
    for key, value in expected.items():
        if key in config and float(config[key]) != value:
            raise ValueError(
                f"{config_path}: {key}={config[key]} conflicts with directory name."
            )
    return classes, float(alpha), int(clients)


def resolve_dataset(request=None):
    if not ROOT.is_dir():
        raise ValueError(f"Place the partition folders under {ROOT}.")
    folders = [
        f
        for f in sorted(ROOT.iterdir())
        if f.is_dir()
        and NAME.fullmatch(f.name)
        and ((f / "train").is_dir() or (f / "test").is_dir())
    ]
    if not folders:
        raise ValueError(
            f"No client partitions under {ROOT}. Add train/ and test/ inside each dataset folder."
        )
    if request:
        match = NAME.fullmatch(request)
        if not match:
            raise ValueError("Use a folder name such as Cifar10 or Cifar10_0.3_100.")
        base, alpha, clients = match.groups()
        options = [f for f in folders if f.name.lower() == request.lower()]
        if not options:
            options = [
                f
                for f in folders
                if f.name.split("_")[0].lower() == base.lower()
                and (alpha is None or describe(f)[1:] == (float(alpha), int(clients)))
            ]
        if len(options) != 1:
            raise ValueError(
                f"Select one matching partition with --dataset. Available: {', '.join(f.name for f in folders)}"
            )
        folder = options[0]
    else:
        # Prefer the original default when installed, then a standard CIFAR-10 split.
        priority = ["cifar100_0.3_50", "cifar10", "cifar10_0.3_100"]
        folder = min(
            folders,
            key=lambda f: (
                priority.index(f.name.lower())
                if f.name.lower() in priority
                else len(priority)
            ),
        )
    classes, alpha, clients = describe(folder)
    for part in ("train", "test"):
        directory = folder / part
        expected = {f"{i}.npz" for i in range(clients)}
        actual = {p.name for p in directory.glob("*.npz") if p.stem.isdigit()}
        if expected != actual:
            raise ValueError(
                f"{directory}: expected client IDs 0 to {clients - 1}. "
                f"Missing: {sorted(expected - actual)[:5]}. Unexpected: {sorted(actual - expected)[:5]}."
            )
    return folder.name, classes, alpha, clients


def read_client_data(dataset, idx, is_train=True):
    path = ROOT / dataset / ("train" if is_train else "test") / f"{idx}.npz"
    try:
        # The original FedLoRE data format stores a pickled dictionary.
        with np.load(path, allow_pickle=True) as archive:
            data = archive["data"].tolist() if "data" in archive else archive
            x = np.asarray(data["x"])
            y = np.asarray(data["y"])
        if x.ndim != 4 or x.shape[1:] != (3, 32, 32) or not len(x):
            raise ValueError(f"Expected nonempty images [N,3,32,32], got {x.shape}")
        if y.shape == (len(x), 1):
            y = y[:, 0]
        if (
            y.shape != (len(x),)
            or not np.isfinite(y).all()
            or not np.equal(y, np.floor(y)).all()
        ):
            raise ValueError("Expected one integer class label per image")
        classes = 100 if dataset.lower().startswith("cifar100") else 10
        if y.min() < 0 or y.max() >= classes:
            raise ValueError(f"Labels must be in [0,{classes - 1}]")
        return list(
            zip(
                torch.as_tensor(x, dtype=torch.float32),
                torch.as_tensor(y, dtype=torch.int64),
            )
        )
    except Exception as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
