"""Federated training with spectral clustering and cluster-specific projections."""

from collections import defaultdict

import torch
from sklearn.cluster import SpectralClustering

from system.client.clientihsc import FedIHSCClient
from system.config import CLUSTER_ROUND, CLUSTERS, HISTORY, SERVER_RANKS
from system.server.serverbase import Server
from system.utils.tensor_ops import LowRankProjector, append_update


def mean_state(states):
    """Average equally over participating clients in their original order."""
    totals = {}
    count = 0
    for state in states:
        for key, value in state.items():
            totals[key] = totals.get(key, 0) + value
        count += 1
    return {key: value / count for key, value in totals.items()}


def projection_distances(bases):
    projections = [u @ u.T for u in bases]
    distances = torch.zeros((len(bases), len(bases)))
    for i, p in enumerate(projections):
        for j in range(i + 1, len(bases)):
            distances[i, j] = distances[j, i] = torch.norm(p - projections[j], p="fro")
    return distances


class FedIHSC(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.set_clients(FedIHSCClient)
        self.pre_round = args.pre_round
        self.cur_round = 0
        self.cluster_number = CLUSTERS
        self.cluster_aggregates = {}
        self.history = defaultdict(dict)
        self.projectors = defaultdict(lambda: LowRankProjector(SERVER_RANKS))

    def train(self):
        for i in range(self.global_rounds + 1):
            self.cur_round = i
            self.send_models()
            print(f"\n-------------Round number: {i}-------------")
            self.evaluate()
            for client in self.clients:
                client.train()
            if i == CLUSTER_ROUND:
                self.clustering()
            self.aggregate_parameters()
        print("\nBest accuracy.")
        print(max(self.rs_test_acc))

    def send_models(self):
        for client in self.clients:
            if self.cur_round < self.pre_round:
                client.set_parameters(self.global_model)
            elif self.cur_round == self.pre_round:
                client.set_parameters_lora(self.global_model)
            else:
                client.set_parameters_lora(self.cluster_aggregates[client.cluster])

    def clustering(self):
        """Average distances over modes within each layer, then over layers."""
        layer_distances = []
        for key, factors in self.clients[0].projector.factors.items():
            mode_distances = []
            for mode in range(len(factors)):
                bases = [c.projector.factors[key][mode].float() for c in self.clients]
                mode_distances.append(projection_distances(bases))
            layer_distances.append(torch.stack(mode_distances).mean(dim=0))
        distances = torch.stack(layer_distances).mean(dim=0)
        positive = distances[distances > 0]
        if not positive.numel():
            raise ValueError(
                "All client subspaces coincide. Check the partitions and local updates."
            )
        sigma = torch.median(positive)
        affinity = torch.exp(-(distances**2) / (2 * sigma**2))
        labels = SpectralClustering(
            n_clusters=self.cluster_number, affinity="precomputed", random_state=0
        ).fit_predict(affinity.numpy())
        for client, label in zip(self.clients, labels):
            client.cluster = int(label)

    def aggregate_parameters(self):
        if self.cur_round < self.pre_round:
            self.global_model = mean_state(c.model.state_dict() for c in self.clients)
            return
        # Until clustering all clients share group zero.
        groups = defaultdict(list)
        for client in self.clients:
            groups[client.cluster].append(client.lowrank_gradient_dict)
        self.cluster_aggregates = {}
        for cid, updates in groups.items():
            aggregate = mean_state(updates)
            history = self.history[cid]
            for key, update in aggregate.items():
                append_update(history, key, update)
                if self.cur_round >= CLUSTER_ROUND + HISTORY:
                    aggregate[key] = self.projectors[cid].estimate(
                        key, history[key], self.cur_round
                    )
            self.cluster_aggregates[cid] = aggregate
