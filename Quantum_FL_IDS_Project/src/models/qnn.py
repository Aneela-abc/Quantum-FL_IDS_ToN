"""Variational Quantum Neural Network (QNN) & Quantum Kernel Architectures for IDS.
Implements 100% Quantum / QML models in PennyLane + PyTorch (batched backprop):
1. QVICModel: Proposed 4-Qubit Quantum Variational Intrusion Classifier
   (Dual RY+RZ angle embedding + 3 StronglyEntanglingLayers + 4-qubit Pauli-Z readout)
2. AngleVQCModel: Baseline 4-Qubit AngleEmbedding VQC (2 StronglyEntanglingLayers, 24 params)
3. AmplitudeVQCModel: 4-Qubit AmplitudeEmbedding VQC (16 features in 2^4 Hilbert amplitudes)
4. DataReuploadingQNN: 4-Qubit Data-Reuploading QNN (3 alternating feature + ansatz blocks)
5. QuantumKernelQSVM: 4-Qubit IQP/ZZ-FeatureMap Exact Quantum Kernel Classifier
6. Hybrid8QubitQNN: 8-Qubit Quantum Circuit with trainable projection + StronglyEntanglingLayers
7. QFAS (Quantum Feature Attribution & Selection) via quantum gradient & fidelity sensitivity
8. Noisy Quantum Simulation on `default.mixed` (Depolarizing + T1/T2 Thermal Relaxation)
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import pennylane as qml
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

N_QUBITS = 4
N_LAYERS = 2
N_WEIGHTS = N_QUBITS * N_LAYERS * 3  # 24


def _qml():
    import pennylane as _p
    from pennylane import numpy as _pnp
    return _p, _pnp


# =====================================================================
# 1. Proposed QVIC (4-Qubit Quantum Variational Intrusion Classifier)
# =====================================================================
class QVICModel:
    """Proposed 4-Qubit Quantum Variational Intrusion Classifier (QVIC).
    Uses 3-block Data-Reuploading Dual-Axis (RY + RZ) angle embedding with
    StronglyEntanglingLayers (36 quantum params) and 4-qubit Pauli-Z readout
    (4 scale + 1 bias = 5 readout params; 41 total).
    Also supports exact quantum statevector extraction for QCFI fidelity scoring.
    """

    def __init__(self, n_qubits: int = 4, n_layers: int = 3):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_qparams = n_layers * n_qubits * 3
        self.n_params = self.n_qparams + n_qubits + 1  # 36 + 4 + 1 = 41
        self.dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(self.dev, interface='torch', diff_method='backprop')
        def _exp_circuit(x, qw):
            for b in range(n_layers):
                qml.AngleEmbedding(x, wires=range(n_qubits), rotation='Y')
                qml.AngleEmbedding(x * 0.5, wires=range(n_qubits), rotation='Z')
                qml.StronglyEntanglingLayers(qw[b:b + 1], wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        @qml.qnode(self.dev, interface='torch', diff_method='backprop')
        def _state_circuit(x, qw):
            for b in range(n_layers):
                qml.AngleEmbedding(x, wires=range(n_qubits), rotation='Y')
                qml.AngleEmbedding(x * 0.5, wires=range(n_qubits), rotation='Z')
                qml.StronglyEntanglingLayers(qw[b:b + 1], wires=range(n_qubits))
            return qml.state()

        self.circuit = _exp_circuit
        self.state_circuit = _state_circuit

    def init_weights(self, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        qw = rng.normal(0.0, 0.2, self.n_qparams)
        rw = np.ones(self.n_qubits, dtype=np.float64) * 1.5
        rb = np.zeros(1, dtype=np.float64)
        return np.concatenate([qw, rw, rb]).astype(np.float64)

    def _forward_logits(self, X_t: torch.Tensor, flat_t: torch.Tensor) -> torch.Tensor:
        qw = flat_t[:self.n_qparams].reshape(self.n_layers, self.n_qubits, 3)
        rw = flat_t[self.n_qparams:self.n_qparams + self.n_qubits]
        rb = flat_t[-1]
        exp_vals = torch.stack(self.circuit(X_t, qw), dim=-1).float()
        return torch.matmul(exp_vals, rw.float()) + rb.float()

    def predict_proba(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            w_t = torch.tensor(weights, dtype=torch.float32)
            logits = self._forward_logits(X_t, w_t)
            return torch.sigmoid(logits).cpu().numpy().astype(np.float64)

    def loss_on(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            y_t = torch.tensor(y, dtype=torch.float32)
            w_t = torch.tensor(weights, dtype=torch.float32)
            logits = self._forward_logits(X_t, w_t)
            return float(nn.functional.binary_cross_entropy_with_logits(logits, y_t).item())

    def get_probe_states(self, X_probe: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Returns complex quantum statevectors (M, 2^n) for QCFI fidelity checks."""
        with torch.no_grad():
            X_t = torch.tensor(X_probe, dtype=torch.float32)
            qw = torch.tensor(weights[:self.n_qparams], dtype=torch.float32).reshape(self.n_layers, self.n_qubits, 3)
            states = self.state_circuit(X_t, qw)
            return states.cpu().numpy()

    def train_local(
        self, X: np.ndarray, y: np.ndarray, initial_weights: np.ndarray,
        epochs: int = 4, batch_size: int = 128, lr: float = 0.08, seed: int = 42
    ) -> np.ndarray:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        w_t = torch.tensor(initial_weights, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([w_t], lr=lr)
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32)
        n = len(X_np)
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb = torch.tensor(X_np[idx], dtype=torch.float32)
                yb = torch.tensor(y_np[idx], dtype=torch.float32)
                opt.zero_grad()
                logits = self._forward_logits(xb, w_t)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, yb)
                loss.backward()
                opt.step()
        return w_t.detach().cpu().numpy().astype(np.float64)


# =====================================================================
# 2. Baseline 4-Qubit AngleEmbedding VQC (24 Quantum Parameters)
# =====================================================================
class AngleVQCModel:
    """Baseline 4-Qubit AngleEmbedding VQC (2 StronglyEntanglingLayers = 24 params)."""

    def __init__(self, n_qubits: int = 4, n_layers: int = 2):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_params = n_layers * n_qubits * 3
        self.dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(self.dev, interface='torch', diff_method='backprop')
        def _circuit(x, qw):
            qml.AngleEmbedding(x, wires=range(n_qubits), rotation='Y')
            qml.StronglyEntanglingLayers(qw, wires=range(n_qubits))
            return qml.expval(qml.PauliZ(0))

        self.circuit = _circuit

    def init_weights(self, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.normal(0.0, 0.2, self.n_params).astype(np.float64)

    def predict_proba(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            qw = torch.tensor(weights, dtype=torch.float32).reshape(self.n_layers, self.n_qubits, 3)
            z0 = self.circuit(X_t, qw).float()
            probs = (1.0 - z0) / 2.0
            return torch.clamp(probs, 1e-6, 1.0 - 1e-6).cpu().numpy().astype(np.float64)

    def loss_on(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        p = np.clip(self.predict_proba(X, weights), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def train_local(
        self, X: np.ndarray, y: np.ndarray, initial_weights: np.ndarray,
        epochs: int = 4, batch_size: int = 128, lr: float = 0.08, seed: int = 42
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        w_t = torch.tensor(initial_weights, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([w_t], lr=lr)
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32)
        n = len(X_np)
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb = torch.tensor(X_np[idx], dtype=torch.float32)
                yb = torch.tensor(y_np[idx], dtype=torch.float32)
                opt.zero_grad()
                qw = w_t.reshape(self.n_layers, self.n_qubits, 3)
                z0 = self.circuit(xb, qw).float()
                probs = torch.clamp((1.0 - z0) / 2.0, 1e-6, 1.0 - 1e-6)
                loss = nn.functional.binary_cross_entropy(probs, yb)
                loss.backward()
                opt.step()
        return w_t.detach().cpu().numpy().astype(np.float64)


# =====================================================================
# 3. 4-Qubit AmplitudeEmbedding VQC (16 features -> 2^4 Hilbert space)
# =====================================================================
class AmplitudeVQCModel:
    """4-Qubit AmplitudeEmbedding VQC encoding 16 features in 2^4 quantum amplitudes."""

    def __init__(self, n_qubits: int = 4, n_layers: int = 3):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_qparams = n_layers * n_qubits * 3
        self.n_params = self.n_qparams + n_qubits + 1
        self.dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(self.dev, interface='torch', diff_method='backprop')
        def _circuit(x16, qw):
            qml.AmplitudeEmbedding(features=x16, wires=range(n_qubits), pad_with=0.0, normalize=True)
            qml.StronglyEntanglingLayers(qw, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.circuit = _circuit

    def init_weights(self, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        qw = rng.normal(0.0, 0.2, self.n_qparams)
        rw = np.ones(self.n_qubits, dtype=np.float64) * 2.0
        rb = np.zeros(1, dtype=np.float64)
        return np.concatenate([qw, rw, rb]).astype(np.float64)

    def _forward_logits(self, X_t: torch.Tensor, flat_t: torch.Tensor) -> torch.Tensor:
        qw = flat_t[:self.n_qparams].reshape(self.n_layers, self.n_qubits, 3)
        rw = flat_t[self.n_qparams:self.n_qparams + self.n_qubits]
        rb = flat_t[-1]
        exp_vals = torch.stack(self.circuit(X_t, qw), dim=-1).float()
        return torch.matmul(exp_vals, rw.float()) + rb.float()

    def predict_proba(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            w_t = torch.tensor(weights, dtype=torch.float32)
            return torch.sigmoid(self._forward_logits(X_t, w_t)).cpu().numpy().astype(np.float64)

    def loss_on(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            y_t = torch.tensor(y, dtype=torch.float32)
            w_t = torch.tensor(weights, dtype=torch.float32)
            return float(nn.functional.binary_cross_entropy_with_logits(self._forward_logits(X_t, w_t), y_t).item())

    def train_local(
        self, X: np.ndarray, y: np.ndarray, initial_weights: np.ndarray,
        epochs: int = 4, batch_size: int = 128, lr: float = 0.08, seed: int = 42
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        w_t = torch.tensor(initial_weights, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([w_t], lr=lr)
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32)
        n = len(X_np)
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb = torch.tensor(X_np[idx], dtype=torch.float32)
                yb = torch.tensor(y_np[idx], dtype=torch.float32)
                opt.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(self._forward_logits(xb, w_t), yb)
                loss.backward()
                opt.step()
        return w_t.detach().cpu().numpy().astype(np.float64)


# =====================================================================
# 4. 4-Qubit Data-Reuploading Quantum Neural Network
# =====================================================================
class DataReuploadingQNN:
    """4-Qubit Data-Reuploading Quantum Classifier (3 alternating encode+entangle blocks)."""

    def __init__(self, n_qubits: int = 4, n_blocks: int = 3):
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.n_qparams = n_blocks * n_qubits * 3
        self.n_params = self.n_qparams + n_qubits + 1
        self.dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(self.dev, interface='torch', diff_method='backprop')
        def _circuit(x, qw):
            for b in range(n_blocks):
                qml.AngleEmbedding(x, wires=range(n_qubits), rotation='Y')
                qml.StronglyEntanglingLayers(qw[b:b + 1], wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.circuit = _circuit

    def init_weights(self, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        qw = rng.normal(0.0, 0.2, self.n_qparams)
        rw = np.ones(self.n_qubits, dtype=np.float64) * 1.5
        rb = np.zeros(1, dtype=np.float64)
        return np.concatenate([qw, rw, rb]).astype(np.float64)

    def _forward_logits(self, X_t: torch.Tensor, flat_t: torch.Tensor) -> torch.Tensor:
        qw = flat_t[:self.n_qparams].reshape(self.n_blocks, self.n_qubits, 3)
        rw = flat_t[self.n_qparams:self.n_qparams + self.n_qubits]
        rb = flat_t[-1]
        exp_vals = torch.stack(self.circuit(X_t, qw), dim=-1).float()
        return torch.matmul(exp_vals, rw.float()) + rb.float()

    def predict_proba(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            w_t = torch.tensor(weights, dtype=torch.float32)
            return torch.sigmoid(self._forward_logits(X_t, w_t)).cpu().numpy().astype(np.float64)

    def loss_on(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            y_t = torch.tensor(y, dtype=torch.float32)
            w_t = torch.tensor(weights, dtype=torch.float32)
            return float(nn.functional.binary_cross_entropy_with_logits(self._forward_logits(X_t, w_t), y_t).item())

    def train_local(
        self, X: np.ndarray, y: np.ndarray, initial_weights: np.ndarray,
        epochs: int = 4, batch_size: int = 128, lr: float = 0.08, seed: int = 42
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        w_t = torch.tensor(initial_weights, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([w_t], lr=lr)
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32)
        n = len(X_np)
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb = torch.tensor(X_np[idx], dtype=torch.float32)
                yb = torch.tensor(y_np[idx], dtype=torch.float32)
                opt.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(self._forward_logits(xb, w_t), yb)
                loss.backward()
                opt.step()
        return w_t.detach().cpu().numpy().astype(np.float64)


# =====================================================================
# 5. 4-Qubit IQP / ZZ-FeatureMap Quantum Kernel Classifier (QSVM)
# =====================================================================
class QuantumKernelQSVM:
    """4-Qubit ZZ/IQP Quantum Feature-Map Kernel Classifier (K_ij = |<psi(x_i)|psi(x_j)>|^2)."""

    def __init__(self, n_qubits: int = 4, n_repeats: int = 2, C: float = 2.0):
        self.n_qubits = n_qubits
        self.n_repeats = n_repeats
        self.dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(self.dev, interface='torch')
        def _feature_state(x):
            qml.IQPEmbedding(x, wires=range(n_qubits), n_repeats=n_repeats)
            return qml.state()

        self.feature_state = _feature_state
        self.svm = SVC(kernel='precomputed', C=C, probability=True, random_state=42)
        self._train_states = None

    def _embed(self, X: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            return self.feature_state(X_t)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self._train_states = self._embed(X_train)
        K_tr = (torch.abs(self._train_states @ self._train_states.conj().T) ** 2).cpu().numpy()
        self.svm.fit(K_tr, y_train)
        return self

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        test_states = self._embed(X_test)
        K_te = (torch.abs(test_states @ self._train_states.conj().T) ** 2).cpu().numpy()
        return self.svm.predict_proba(K_te)[:, 1]


# =====================================================================
# 6. 8-Qubit Trainable Hybrid QNN
# =====================================================================
N_QUBITS_HYBRID = 8
N_LAYERS_HYBRID = 2
N_WEIGHTS_HYBRID_QUANTUM = N_QUBITS_HYBRID * N_LAYERS_HYBRID * 3  # 48


class Hybrid8QubitQNN:
    """8-Qubit Variational Quantum Classifier (AngleEmbedding + 2 StronglyEntanglingLayers = 48 quantum params)
    plus optional trainable linear quantum-angle encoder for full feature space.
    """

    def __init__(self, in_features: int = 8, n_qubits: int = 8, n_layers: int = 2):
        self.in_features = in_features
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_qparams = n_layers * n_qubits * 3  # 48
        self.n_proj = (in_features * n_qubits + n_qubits) if in_features != n_qubits else 0
        self.n_params = self.n_proj + self.n_qparams + 2 + 1  # projection + 48 qparams + 2 readout + bias
        self.dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(self.dev, interface='torch', diff_method='backprop')
        def _circuit(angles, qw):
            qml.AngleEmbedding(angles, wires=range(n_qubits), rotation='Y')
            qml.StronglyEntanglingLayers(qw, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1))]

        self.circuit = _circuit

    def init_weights(self, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        parts = []
        if self.n_proj > 0:
            scale = np.sqrt(2.0 / (self.in_features + self.n_qubits))
            W = rng.normal(0.0, scale, (self.in_features, self.n_qubits)).ravel()
            b = np.zeros(self.n_qubits)
            parts.extend([W, b])
        parts.append(rng.normal(0.0, 0.2, self.n_qparams))
        parts.append(np.array([1.5, 1.5, 0.0], dtype=np.float64))
        return np.concatenate(parts).astype(np.float64)

    def _forward_logits(self, X_t: torch.Tensor, flat_t: torch.Tensor) -> torch.Tensor:
        pos = 0
        if self.n_proj > 0:
            w_end = self.in_features * self.n_qubits
            W = flat_t[pos:pos + w_end].reshape(self.in_features, self.n_qubits)
            pos += w_end
            b = flat_t[pos:pos + self.n_qubits]
            pos += self.n_qubits
            angles = np.pi * torch.tanh((torch.matmul(X_t, W.float()) + b.float()) / 2.0)
        else:
            angles = X_t
        qw = flat_t[pos:pos + self.n_qparams].reshape(self.n_layers, self.n_qubits, 3)
        pos += self.n_qparams
        rw = flat_t[pos:pos + 2].float()
        rb = flat_t[pos + 2].float()
        exp_vals = torch.stack(self.circuit(angles, qw), dim=-1).float()
        return torch.matmul(exp_vals, rw) + rb

    def predict_proba(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            w_t = torch.tensor(weights, dtype=torch.float32)
            return torch.sigmoid(self._forward_logits(X_t, w_t)).cpu().numpy().astype(np.float64)

    def loss_on(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            y_t = torch.tensor(y, dtype=torch.float32)
            w_t = torch.tensor(weights, dtype=torch.float32)
            return float(nn.functional.binary_cross_entropy_with_logits(self._forward_logits(X_t, w_t), y_t).item())

    def train_local(
        self, X: np.ndarray, y: np.ndarray, initial_weights: np.ndarray,
        epochs: int = 4, batch_size: int = 128, lr: float = 0.06, seed: int = 42
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        w_t = torch.tensor(initial_weights, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([w_t], lr=lr)
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32)
        n = len(X_np)
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb = torch.tensor(X_np[idx], dtype=torch.float32)
                yb = torch.tensor(y_np[idx], dtype=torch.float32)
                opt.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(self._forward_logits(xb, w_t), yb)
                loss.backward()
                opt.step()
        return w_t.detach().cpu().numpy().astype(np.float64)


# =====================================================================
# 7. QFAS: Quantum Feature Attribution & Selection
# =====================================================================
def compute_qfas_feature_importance(Z_train: np.ndarray, y_train: np.ndarray, feature_names: list[str], seed: int = 42):
    """Computes Quantum Feature Attribution & Selection (QFAS) scores.
    Each feature j is encoded into a single-qubit quantum state |psi(x_j)> = Ry(pi*tanh(x_j/2))|0>.
    Measures:
      1. Quantum State Trace Distance / Fidelity Separability between Normal (0) and Attack (1) ensembles:
         D_Q(j) = 1 - |<psi_0(j) | psi_1(j)>|^2 using real Pauli expectation vectors (sin(theta), cos(theta))
      2. Variational Qubit Pauli-Z Gradient Sensitivity |d<Z>/dx_j| under a 1-qubit RY-RZ probe circuit.
    Returns sorted DataFrame of all features with their quantum attribution scores.
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    idx_sub = rng.choice(len(Z_train), size=min(1200, len(Z_train)), replace=False)
    Z_sub = Z_train[idx_sub]
    y_sub = y_train[idx_sub]

    dev1 = qml.device('default.qubit', wires=1)

    @qml.qnode(dev1, interface='torch', diff_method='backprop')
    def single_qubit_probe(theta, phi):
        qml.RY(theta, wires=0)
        qml.RZ(phi, wires=0)
        return qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(0))

    angles = np.pi * np.tanh(Z_sub / 2.0)
    mask0 = y_sub == 0
    mask1 = y_sub == 1

    rows = []
    for j in range(Z_sub.shape[1]):
        th = torch.tensor(angles[:, j], dtype=torch.float32, requires_grad=True)
        phi = torch.zeros_like(th)
        ez, ex = single_qubit_probe(th, phi)
        # Quantum sensitivity |d<Z>/dtheta|
        grad_z = torch.autograd.grad(ez.sum(), th)[0]
        sensitivity = float(torch.mean(torch.abs(grad_z)).item())

        # Mean Bloch vector separation between Normal and Attack quantum states
        ez_np = ez.detach().numpy()
        ex_np = ex.detach().numpy()
        mz0, mx0 = float(np.mean(ez_np[mask0])), float(np.mean(ex_np[mask0]))
        mz1, mx1 = float(np.mean(ez_np[mask1])), float(np.mean(ex_np[mask1]))
        # Hilbert-Schmidt / Bloch distance between mean class states
        bloch_sep = float(np.sqrt((mz0 - mz1) ** 2 + (mx0 - mx1) ** 2) / 2.0)
        qfas_score = 0.8 * bloch_sep + 0.2 * (bloch_sep * sensitivity)

        clean_name = feature_names[j].replace('num__', '').replace('cat__', '')
        rows.append({
            'feature_index': j,
            'feature_name': clean_name,
            'bloch_separability': bloch_sep,
            'quantum_grad_sensitivity': sensitivity,
            'qfas_importance': qfas_score,
        })

    df_qfas = pd.DataFrame(rows).sort_values('qfas_importance', ascending=False).reset_index(drop=True)
    return df_qfas


# =====================================================================
# 8. Noisy Quantum Simulation (default.mixed: Depolarizing + T1/T2)
# =====================================================================
def make_noisy_qnode(p_depol: float = 0.0, t1: float = 50e-6, t2: float = 30e-6, gate_time: float = 1e-7, n_layers: int = 3):
    """4-qubit QVIC circuit on PennyLane's `default.mixed` density-matrix simulator."""
    dev = qml.device('default.mixed', wires=N_QUBITS)

    @qml.qnode(dev)
    def noisy_circuit(x, q_weights):
        shaped = np.asarray(q_weights, dtype=float).reshape(n_layers, N_QUBITS, 3)
        if n_layers != 3:
            # AngleVQCModel embeds features once before the variational layers
            qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation='Y')
            for wire in range(N_QUBITS):
                if p_depol > 0.0:
                    qml.DepolarizingChannel(p_depol, wires=wire)
                if t1 > 0.0 and t2 > 0.0:
                    qml.ThermalRelaxationError(0.0, t1, t2, gate_time, wires=wire)

        for layer in range(n_layers):
            if n_layers == 3:
                # QVICModel re-uploads dual-axis features per block
                qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation='Y')
                qml.AngleEmbedding(x * 0.5, wires=range(N_QUBITS), rotation='Z')
                for wire in range(N_QUBITS):
                    if p_depol > 0.0:
                        qml.DepolarizingChannel(p_depol, wires=wire)
                    if t1 > 0.0 and t2 > 0.0:
                        qml.ThermalRelaxationError(0.0, t1, t2, gate_time, wires=wire)

            for wire in range(N_QUBITS):
                rot = shaped[layer, wire]
                qml.Rot(rot[0], rot[1], rot[2], wires=wire)
                if p_depol > 0.0:
                    qml.DepolarizingChannel(p_depol, wires=wire)
                if t1 > 0.0 and t2 > 0.0:
                    qml.ThermalRelaxationError(0.0, t1, t2, gate_time, wires=wire)
            r_step = 1 if n_layers == 3 else (layer + 1)
            for wire in range(N_QUBITS):
                target = (wire + r_step) % N_QUBITS
                qml.CNOT(wires=[wire, target])
                if p_depol > 0.0:
                    qml.DepolarizingChannel(min(0.75, p_depol * 2.0), wires=target)
                if t1 > 0.0 and t2 > 0.0:
                    qml.ThermalRelaxationError(0.0, t1, t2, gate_time * 2.0, wires=target)

        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    return noisy_circuit


def evaluate_under_noise(X, y, weights, p_depol: float = 0.0, t1: float = 50e-6, t2: float = 30e-6):
    """Evaluates trained QVIC or 2-layer AngleVQC genuinely on `default.mixed` without hardcoded decay."""
    w = np.asarray(weights, dtype=float)
    if len(w) == 41:
        n_layers = 3
        qw = w[:36]
        rw = w[36:40]
        rb = w[40]
        circuit = make_noisy_qnode(p_depol=p_depol, t1=t1, t2=t2, n_layers=n_layers)
        exp_vals = np.array([circuit(x, qw) for x in X], dtype=float)
        logits = exp_vals @ rw + rb
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    else:
        n_layers = 2
        circuit = make_noisy_qnode(p_depol=p_depol, t1=t1, t2=t2, n_layers=n_layers)
        exp_vals = np.array([circuit(x, w[:24]) for x in X], dtype=float)
        probs = (1.0 - exp_vals[:, 0]) / 2.0
    preds = (probs > 0.5).astype(int)
    return float(accuracy_score(y, preds)), float(f1_score(y, preds, zero_division=0))


# =====================================================================
# Backward-compatible functional exports for existing scripts/tests
# =====================================================================
_compat_angle = AngleVQCModel(n_qubits=4, n_layers=2)


def make_qnode():
    return _compat_angle.circuit


def predict_proba(X, weights):
    return _compat_angle.predict_proba(X, weights)


def train_local(X, y, initial_weights, epochs=2, batch_size=100, lr=0.1, seed=42):
    return _compat_angle.train_local(X, y, initial_weights, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)


def make_amplitude_qnode():
    return AmplitudeVQCModel(n_qubits=4, n_layers=2).circuit


class TrainableHybridQNN(Hybrid8QubitQNN):
    def __init__(self, in_features: int = 41, n_qubits: int = 8):
        super().__init__(in_features=in_features, n_qubits=n_qubits, n_layers=2)
