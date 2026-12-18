"""Classical Baseline Models for Federated Intrusion Detection.
Provides:
1. Logistic Regression (4 weights + 1 bias = 5 parameters)
2. Classical 2-Layer Neural Network / MLP (4 -> 4 -> 1: 25 parameters)
Trained on the exact same 4 PCA features to enable an honest, side-by-side empirical
comparison against the 4-qubit 24-parameter Variational Quantum Circuit (VQC).
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# =====================================================================
# 1. Classical Logistic Regression (5 Parameters)
# =====================================================================
class LogisticRegressionSurrogate:
    """Logistic regression with flat parameter vector [w0, w1, w2, w3, b] (5 params)."""
    def __init__(self, n_features: int = 4):
        self.n_features = n_features
        self.n_params = n_features + 1  # 5 parameters

    def init_weights(self, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.normal(0, 0.05, self.n_params)

    @staticmethod
    def predict_proba(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        w = weights[:4]
        b = weights[4]
        z = np.dot(X, w) + b
        z = np.clip(z, -25.0, 25.0)
        return 1.0 / (1.0 + np.exp(-z))

    def train_local(
        self,
        X: np.ndarray,
        y: np.ndarray,
        initial_weights: np.ndarray,
        epochs: int = 1,
        batch_size: int = 100,
        lr: float = 0.1,
        seed: int = 42
    ) -> np.ndarray:
        weights = initial_weights.copy()
        rng = np.random.default_rng(seed)
        n = len(X)
        for _ in range(epochs):
            indices = rng.permutation(n)
            for start in range(0, n, batch_size):
                b_idx = indices[start:start + batch_size]
                X_b, y_b = X[b_idx], y[b_idx]
                p = self.predict_proba(X_b, weights)
                err = p - y_b
                grad_w = np.dot(X_b.T, err) / len(X_b)
                grad_b = np.mean(err)
                grad = np.append(grad_w, grad_b)
                weights -= lr * grad
        return weights


# =====================================================================
# 2. Classical 2-Layer Neural Network (25 Parameters)
# =====================================================================
class TwoLayerNN:
    """Classical Multilayer Perceptron:
    Input (4) -> Hidden (4 units, Tanh/ReLU) -> Output (1 unit, Sigmoid).
    Parameter budget:
      W1: 4 x 4 = 16 weights
      b1: 4 biases
      W2: 4 x 1 = 4 weights
      b2: 1 bias
    Total parameters = 16 + 4 + 4 + 1 = 25 parameters.
    Matches the 24-parameter budget of the 4-qubit, 2-layer VQC.
    """
    def __init__(self, in_features: int = 4, hidden_units: int = 4):
        self.in_features = in_features
        self.hidden_units = hidden_units
        self.n_params = (in_features * hidden_units + hidden_units) + (hidden_units * 1 + 1)  # 25

    def init_weights(self, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        # Xavier/Glorot initialization
        scale1 = np.sqrt(2.0 / (self.in_features + self.hidden_units))
        scale2 = np.sqrt(2.0 / (self.hidden_units + 1))
        W1 = rng.normal(0, scale1, (self.in_features, self.hidden_units)).ravel()
        b1 = np.zeros(self.hidden_units)
        W2 = rng.normal(0, scale2, (self.hidden_units, 1)).ravel()
        b2 = np.zeros(1)
        return np.concatenate([W1, b1, W2, b2])

    def unpack(self, weights: np.ndarray):
        idx1 = self.in_features * self.hidden_units
        W1 = weights[:idx1].reshape((self.in_features, self.hidden_units))
        idx2 = idx1 + self.hidden_units
        b1 = weights[idx1:idx2]
        idx3 = idx2 + self.hidden_units * 1
        W2 = weights[idx2:idx3].reshape((self.hidden_units, 1))
        b2 = weights[idx3]
        return W1, b1, W2, b2

    def forward(self, X: np.ndarray, weights: np.ndarray):
        W1, b1, W2, b2 = self.unpack(weights)
        z1 = np.dot(X, W1) + b1
        a1 = np.tanh(z1)  # Smooth non-linear activation similar to quantum rotation
        z2 = np.dot(a1, W2).ravel() + b2
        z2 = np.clip(z2, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z2))
        return z1, a1, z2, p

    def predict_proba(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        _, _, _, p = self.forward(X, weights)
        return p

    def train_local(
        self,
        X: np.ndarray,
        y: np.ndarray,
        initial_weights: np.ndarray,
        epochs: int = 1,
        batch_size: int = 100,
        lr: float = 0.1,
        seed: int = 42
    ) -> np.ndarray:
        weights = initial_weights.copy()
        rng = np.random.default_rng(seed)
        n = len(X)
        for _ in range(epochs):
            indices = rng.permutation(n)
            for start in range(0, n, batch_size):
                b_idx = indices[start:start + batch_size]
                X_b, y_b = X[b_idx], y[b_idx]
                W1, b1, W2, b2 = self.unpack(weights)

                # Forward pass
                z1 = np.dot(X_b, W1) + b1
                a1 = np.tanh(z1)
                z2 = np.dot(a1, W2).ravel() + b2
                z2 = np.clip(z2, -25.0, 25.0)
                p = 1.0 / (1.0 + np.exp(-z2))

                # Backward pass (BCE loss gradient)
                m = len(X_b)
                dz2 = (p - y_b) / m  # shape (m,)
                dW2 = np.dot(a1.T, dz2[:, None])  # shape (4, 1)
                db2 = np.sum(dz2)

                da1 = np.dot(dz2[:, None], W2.T)  # shape (m, 4)
                dz1 = da1 * (1.0 - a1**2)  # tanh derivative
                dW1 = np.dot(X_b.T, dz1)  # shape (4, 4)
                db1 = np.sum(dz1, axis=0)

                grad = np.concatenate([dW1.ravel(), db1, dW2.ravel(), np.array([db2])])
                weights -= lr * grad
        return weights


# Helper instance evaluators
def evaluate_classical_suite(Xtr, ytr, Xte, yte):
    """Standard scikit-learn model evaluation suite for reference."""
    models = {
        'Logistic Regression (sklearn)': LogisticRegression(max_iter=1000),
    }
    out = []
    for name, model in models.items():
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        out.append({
            'model': name,
            'accuracy': accuracy_score(yte, pred),
            'f1': f1_score(yte, pred, zero_division=0),
            'precision': precision_score(yte, pred, zero_division=0),
            'recall': recall_score(yte, pred, zero_division=0)
        })
    return out
