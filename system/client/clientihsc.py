"""Local SGD and personalized model updates."""

from system.client.clientbase import Client
from system.config import CLIENT_RANKS, HISTORY
from system.utils.tensor_ops import LowRankProjector, append_update


class FedIHSCClient(Client):
    def __init__(self, args, id, train_samples, test_samples):
        super().__init__(args, id, train_samples, test_samples)
        self.old_model_dict = {}
        self.lowrank_gradient_dict = {}
        self.history = {}
        self.projector = LowRankProjector(CLIENT_RANKS)
        self.round = 0
        self.cluster = 0

    def train(self):
        train_loader = self.load_train_data()
        self.model.train()
        for _ in range(self.local_epochs):
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                loss = self.loss(self.model(x), y)
                loss.backward()
                self.optimizer.step()

        for key, value in self.model.state_dict().items():
            append_update(self.history, key, value - self.old_model_dict[key])
        if self.round >= HISTORY - 1:
            for key, history in self.history.items():
                self.lowrank_gradient_dict[key] = self.projector.estimate(
                    key, history, self.round, client=True
                )
        self.round += 1

    def set_parameters(self, model):
        self.model.load_state_dict(model)
        self.old_model_dict = dict(model)

    def set_parameters_lora(self, model):
        """Replace the shared update while retaining the local residual."""
        for key, value in self.model.state_dict().items():
            self.old_model_dict[key] = model[key] + (
                value - self.lowrank_gradient_dict[key]
            )
        self.model.load_state_dict(self.old_model_dict)
