"""Federated learning client (Flower-compatible stub)."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.federated_model import FederatedModel

class BiometricClient:
    def __init__(self, client_id, local_data=None):
        self.client_id = client_id
        self.model = FederatedModel()
        self.local_data = local_data or []

    def get_parameters(self):
        return self.model.get_parameters()

    def set_parameters(self, params):
        self.model.set_parameters(params)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        lr = config.get("lr", 1e-4)
        epochs = config.get("local_epochs", 2)
        if self.local_data:
            X = np.array([d[0] for d in self.local_data])
            y = np.array([d[1] for d in self.local_data])
            for _ in range(epochs):
                self.model.train_step(X, y, lr=lr)
        return self.get_parameters(), len(self.local_data), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        if not self.local_data:
            return 0.0, 0, {}
        correct = sum(
            int(self.model.predict(d[0][:192], d[0][192:]) >= 0.5) == int(d[1])
            for d in self.local_data
        )
        return float(correct) / len(self.local_data), len(self.local_data), {}
