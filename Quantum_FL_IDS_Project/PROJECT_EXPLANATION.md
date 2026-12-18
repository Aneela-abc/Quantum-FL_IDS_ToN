# Complete Project Technical Explanation & Architecture Guide

## 1. Context and Problem Statement
In multi-organizational environments (e.g., banking consortia, healthcare federations, defense agencies), cyber-threat landscapes necessitate collaborative intrusion detection. However, sharing raw network packet flows introduces catastrophic privacy breaches: exposing internal IP topology, proprietary payload details, host behavioral signatures, and organizational connection logs.

Centralized model training violates zero-trust principles and strict privacy regulations (GDPR, HIPAA). Consequently, we employ **Horizontal Federated Learning (HFL)** to keep raw traffic data strictly confined inside local perimeter enclaves, while transmitting only abstract model parameters to a central aggregator.

---

## 2. Dataset Pipeline & Quantum Feature Representation
- **Dataset**: The NSL-KDD intrusion detection dataset, featuring 41 operational attributes spanning continuous flow metrics (bytes, duration, counts) and categorical protocol characteristics (`protocol_type`, `service`, `flag`).
- **Binary Target**: Normal traffic is assigned label $y = 0$; all malicious attack variants (DoS, Probe, R2L, U2R) are consolidated into label $y = 1$.
- **Preprocessing**:
  1. *One-Hot Encoding*: Categorical fields are transformed into sparse orthonormal binary vectors.
  2. *StandardScaler*: Continuous flow metrics are zero-mean unit-variance normalized ($\mu = 0, \sigma = 1$).
  3. *Principal Component Analysis (PCA)*: Compresses the multi-dimensional feature space into the $d = 4$ most dominant orthogonal variance vectors.
  4. *Angle Embedding Non-Linear Mapping*: Maps the unbounded principal components $\mathbf{z} \in \mathbb{R}^4$ into bounded quantum rotation angles $\boldsymbol{\theta} \in (-\pi, \pi)$ via:
     $$\theta_i = \pi \cdot \tanh\left(\frac{z_i}{2}\right), \quad i \in \{0, 1, 2, 3\}$$

---

## 3. Quantum Edge Architecture: 4-Qubit Variational QNN
Implemented via **PennyLane** (`default.qubit` simulator):
- **Qubit Allocation**: Exactly 4 qubits, with feature $\theta_i$ mapped to qubit $q_i$.
- **Quantum Feature Map**: Angle embedding applying Pauli-$Y$ rotations:
  $$|\psi_0\rangle = \bigotimes_{i=0}^3 R_y(\theta_i) |0\rangle^{\otimes 4}$$
- **Variational Ansatz (`StronglyEntanglingLayers`)**:
  - Arranged in $L = 2$ repeating entangling layers.
  - Each layer performs general single-qubit rotations parameterized by 3 Euler angles $(\alpha, \beta, \gamma)$:
    $$U(\omega) = R_z(\gamma) R_y(\beta) R_z(\alpha)$$
    Yielding $4 \text{ qubits} \times 3 \text{ params} = 12 \text{ params/layer}$.
  - Entanglement is introduced via a ring topology of circular CNOT gates (qubit 0 $\to$ 1, 1 $\to$ 2, 2 $\to$ 3, 3 $\to$ 0).
  - Total trainable weights: $2 \text{ layers} \times 12 = 24 \text{ parameters}$.
- **Measurement and Inference**:
  - The expectation value of the Pauli-$Z$ operator on the readout qubit ($q_0$) is measured:
    $$\langle \sigma_z^{(0)} \rangle = \langle \psi(\mathbf{x}, \mathbf{w}) | \sigma_z \otimes I^{\otimes 3} | \psi(\mathbf{x}, \mathbf{w}) \rangle \in [-1, 1]$$
  - Converted into an attack posterior probability:
    $$P(\text{Attack} \mid \mathbf{x}, \mathbf{w}) = \frac{1 - \langle \sigma_z^{(0)} \rangle}{2} \in [0, 1]$$

---

## 4. Local Optimization
- Clients update local parameters using the **Adam Optimizer** ($lr = 0.1$, batch size = 100) across local epochs:
  $$\mathcal{L}(\mathbf{w}) = \frac{1}{B} \sum_{k=1}^B \left( P(\text{Attack} \mid \mathbf{x}_k, \mathbf{w}) - y_k \right)^2$$
- Quantum gradients $\nabla_{\mathbf{w}} \mathcal{L}$ are computed analytically via the **Parameter-Shift Rule**:
  $$\frac{\partial f}{\partial \theta} = \frac{f(\theta + s) - f(\theta - s)}{2 \sin(s)}, \quad s = \frac{\pi}{2}$$

---

## 5. Hybrid Post-Quantum Cryptographic Transport (Addressing Evaluator Feedback)
To address the requirement that *"the PQC layer in communication is not clear and visible... ensure you keep corresponding PQC algo/protocol for every communication part and keep it hybrid"*:

Every communication link operates a dual-layered **Hybrid Defense-in-Depth** mechanism:
### A. Uplink Channel (Client $\rightarrow$ Server: Local Model Update)
- **Key Establishment**: Hybrid KEM combining **X25519** (Classical Diffie-Hellman) and **ML-KEM-768** (NIST FIPS 203 Module Lattice Key Encapsulation).
  $$SS_{\text{hybrid}} = SS_{\text{X25519}} \mathbin{\Vert} SS_{\text{ML-KEM-768}}$$
- **Key Derivation Function (KDF)**:
  $$K_{\text{session}} = \text{HKDF-SHA256}(SS_{\text{hybrid}}, \text{info}=b\text{"QFL-IDS-HYBRID-SESSION-v1"})$$
- **Authentication & Non-Repudiation**: Dual digital signature (**Ed25519 + ML-DSA-65**, NIST FIPS 204) verifying the authentic identity of the client.
- **Payload AEAD Encryption**: **AES-256-GCM** with 12-byte cryptographically secure random Nonce and Authenticated Associated Data (`AAD_UPLINK`).
  - 24 float32 weights = 96 bytes.
  - Nonce (12 B) + Ciphertext (96 B) + Tag (16 B) = **124 bytes total payload**.

### B. Downlink Channel (Server $\rightarrow$ Clients: Global Model Broadcast)
- Encrypted via AES-256-GCM with `AAD_DOWNLINK`.
- Signed by the Server's hybrid key pair (**Ed25519 + ML-DSA-65**) to guarantee model integrity and eliminate rogue parameter injection.

---

## 6. Threat Modeling & Robust Byzantine Aggregation
Federated systems are susceptible to adversarial tampering:
1. **Label Flipping Attack**: Client 0 flips target labels ($y \to 1-y$), poisoning gradients from within.
2. **10× Weight Scaling Attack**: Client 0 multiplies parameter updates by 10 ($\mathbf{w}_{\text{bad}} = 10 \cdot \mathbf{w}$), attempting to skew the server's global average.

### Defense Mechanisms:
- **FedAvg**:
  $$\mathbf{W}^{(r+1)} = \sum_{k=1}^K \frac{n_k}{N} \mathbf{w}_k^{(r)}$$
  *Result*: Vulnerable. Under 10× scaling, global accuracy collapses from 89.5% to **83.1%**.
- **Coordinate-wise Median**:
  $$W_j^{(r+1)} = \text{median}\left( \{ w_{1,j}^{(r)}, w_{2,j}^{(r)}, \dots, w_{K,j}^{(r)} \} \right)$$
  *Result*: Robust. Completely rejects extreme outliers. Sustains **89.6%** accuracy.
- **Trimmed Mean ($\beta = 1$)**:
  Sorts client updates per coordinate, strips the highest and lowest values, and averages the inner set.
  *Result*: Robust. Achieves **89.6%** accuracy under the 10× scaling attack.
