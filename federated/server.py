"""Federated learning server (simple FedAvg)."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.federated_model import FederatedModel

class FederatedServer:
    def __init__(self):
        self.global_model = FederatedModel()

    def aggregate(self, client_params_list):
        """FedAvg: average weights from all clients."""
        agg = [np.zeros_like(p) for p in self.global_model.get_parameters()]
        n = len(client_params_list)
        for params in client_params_list:
            for i, p in enumerate(params):
                agg[i] += p / n
        self.global_model.set_parameters(agg)
        return self.global_model.get_parameters()

    def get_global_parameters(self):
        return self.global_model.get_parameters()
