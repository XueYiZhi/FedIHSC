"""Run the FedIHSC CNN on an existing CIFAR partition."""

import argparse
import copy
import os

import torch
from torch import nn

from system.config import CLUSTER_ROUND, CLUSTERS, HISTORY
from system.server.serverihsc import FedIHSC
from system.trainmodel.models import CNN, BaseHeadSplit
from system.utils.data_utils import read_client_data, resolve_dataset


def load_model(args):
    args.model = CNN(in_features=3, num_classes=args.num_classes, dim=1600).to(
        args.device
    )


def run(args):
    torch.manual_seed(0)
    for i in range(args.prev, args.times):
        print(f"Run {i + 1}/{args.times} | FedIHSC | CNN | {args.device}")
        print(
            f"Rounds 0-{args.global_rounds} | local epochs {args.local_epochs} | "
            f"batch size {args.batch_size} | learning rate {args.local_learning_rate}"
        )
        load_model(args)
        head = copy.deepcopy(args.model.fc)
        args.model.fc = nn.Identity()
        args.model = BaseHeadSplit(args.model, head)
        server = FedIHSC(args, i)
        server.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-data", "--dataset", help="Partition folder, e.g. Cifar10 or Cifar10_0.3_100"
    )
    parser.add_argument(
        "--check-data", action="store_true", help="Validate every client file and exit"
    )
    parser.add_argument(
        "-gr",
        "--global_rounds",
        type=int,
        default=150,
        help="Final round index (inclusive)",
    )
    parser.add_argument("-ls", "--local_epochs", type=int, default=5)
    parser.add_argument("-lbs", "--batch_size", type=int, default=256)
    parser.add_argument("-lr", "--local_learning_rate", type=float, default=0.01)
    parser.add_argument("-pv", "--prev", type=int, default=0, help="First run index")
    parser.add_argument(
        "-t", "--times", type=int, default=1, help="Exclusive upper bound on run index"
    )
    parser.add_argument("-dev", "--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("-did", "--device_id", default="0")
    parser.add_argument(
        "-prd", "--pre_round", type=int, default=5, help="Number of warm-up rounds"
    )
    # Accept the original launch flags, validating them against the selected partition.
    parser.add_argument(
        "-nb", "--num_classes", type=int, help="Optional check against the dataset"
    )
    parser.add_argument(
        "-nc", "--num_clients", type=int, help="Optional check against the dataset"
    )
    parser.add_argument("-m", "--model", type=str.lower, choices=["cnn"], default="cnn")
    parser.add_argument(
        "-algo", "--algorithm", choices=["FedIHSC", "FedLoRE"], help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.algorithm == "FedLoRE":
        print("Legacy label FedLoRE detected. This repository runs FedIHSC.")
    args.algorithm = "FedIHSC"
    expected_classes, expected_clients = args.num_classes, args.num_clients
    if not HISTORY <= args.pre_round <= CLUSTER_ROUND:
        parser.error(f"--pre_round must be between {HISTORY} and {CLUSTER_ROUND}")
    if (
        args.global_rounds < 0
        or min(args.batch_size, args.local_epochs) < 1
        or not 0 <= args.prev < args.times
    ):
        parser.error("Check round, batch, epoch and run counts.")
    try:
        args.dataset, args.num_classes, args.alpha, args.num_clients = resolve_dataset(
            args.dataset
        )
        print(
            f"Dataset {args.dataset} | classes {args.num_classes} | alpha {args.alpha} | clients {args.num_clients}"
        )
        if expected_classes not in (None, args.num_classes) or expected_clients not in (
            None,
            args.num_clients,
        ):
            parser.error(
                "The requested class or client count conflicts with the selected data."
            )
        if args.check_data:
            for train in (True, False):
                total = sum(
                    len(read_client_data(args.dataset, i, train))
                    for i in range(args.num_clients)
                )
                print(f"{'Train' if train else 'Test'}: {total} samples")
            print("All client files passed validation.")
            return
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.num_clients < CLUSTERS:
        parser.error(f"Training requires at least {CLUSTERS} clients.")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable. Using CPU.")
        args.device = "cpu"
    run(args)


if __name__ == "__main__":
    main()
