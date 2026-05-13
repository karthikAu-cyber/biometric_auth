"""
Federated learning model wrapper (Flower-based, optional).
Encapsulates a simple MLP that learns per-user score calibration.
"""
import numpy as np

class FederatedModel:
    """Simple federated-compatible adapter (stub for local training)."""

    def __init__(self, input_dim=192+512):
        self.input_dim = input_dim
        self.weights = np.random.randn(input_dim, 1) * 0.01
        self.bias = np.zeros(1)

    def predict(self, voice_emb, face_emb):
        x = np.concatenate([voice_emb, face_emb])
        logit = x @ self.weights + self.bias
        return float(1 / (1 + np.exp(-logit[0])))

    def get_parameters(self):
        return [self.weights, self.bias]

    def set_parameters(self, params):
        self.weights, self.bias = params[0], params[1]

    def train_step(self, X, y, lr=1e-4):
        for xi, yi in zip(X, y):
            pred = self.predict(xi[:192], xi[192:])
            err  = pred - yi
            grad_w = xi.reshape(-1, 1) * err
            self.weights -= lr * grad_w
            self.bias    -= lr * err
