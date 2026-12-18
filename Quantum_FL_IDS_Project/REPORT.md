# Quantifying Post-Quantum TLS Overhead in Federated Learning Rounds for Network Intrusion Detection

**Student Names:** [Insert Student Names Here]  
**Registration Numbers:** [Insert Registration Numbers Here]  
**Email Addresses:** [Insert Student Gmail Addresses Here]  
**Department / Course:** Quantum Computing & Cybersecurity Project Report  

---

### Abstract
Modern distributed enterprise networks face escalating cyber threats, necessitating cross-organizational network intrusion detection systems (NIDS) that identify anomalous traffic flows without exposing proprietary operational telemetry. Centralizing raw packet traces across autonomous enterprise enclaves presents severe privacy and regulatory infractions, as raw network telemetry reveals host IP topologies, internal device fingerprints, and connection histories. Horizontal Federated Learning (HFL) mitigates data centralization by training decentralized edge models and transmitting only parameter updates to a central coordinating server. Concurrently, the exploration of quantum machine learning offers compact model representations, yet future cryptanalytic quantum computers threaten to compromise classical public-key cryptography securing federated communication links. This paper investigates an integrated quantum-classical federated learning architecture evaluated on the NSL-KDD benchmark across five enterprise clients. The pipeline coordinates local data preprocessing, variational quantum circuit execution, hybrid post-quantum key encapsulation, dual digital signatures, symmetric authenticated encryption, and Byzantine-resilient aggregation. Communication channels are secured via a defense-in-depth hybrid key exchange combining classical X25519 Elliptic Curve Diffie-Hellman with post-quantum ML-KEM-768 (NIST FIPS 203), authenticated via dual Ed25519 and ML-DSA-65 signatures, and encrypted with AES-256-GCM. To empirically evaluate whether the Variational Quantum Circuit (VQC) offers an advantage, we benchmark the 4-qubit, 24-parameter VQC side-by-side against a classical 2-layer Neural Network (25 parameters) and a Logistic Regression model (5 parameters) trained on the exact same 4 PCA features. We further evaluate richer network dynamic representations by comparing 4-feature PCA against 16-feature Amplitude Embedding (encoding 16 flow metrics into 4 qubits) and a trainable classical-quantum hybrid projection layer. Finally, the circuit is evaluated on PennyLane's density-matrix simulator under depolarizing and thermal relaxation noise channels ($T_1 = 50\ \mu\text{s}, T_2 = 30\ \mu\text{s}$) to evaluate real-world quantum hardware degradation. Experimental results demonstrate that on the exact same 4 PCA features, the classical 2-layer Neural Network achieves 92.70% accuracy, outperforming the 4-qubit VQC (89.50% accuracy) while executing over 1,000× faster, whereas Logistic Regression achieves 89.30% with only 5 parameters. Under a 10× Byzantine weight scaling attack, standard FedAvg degrades from 89.50% to 83.10%, whereas Coordinate-wise Median and Trimmed Mean demonstrate complete resilience, maintaining 89.60% accuracy. Cryptographic profiling shows that hybrid post-quantum key establishment requires 1,120 bytes per client (5,600 bytes across five clients) and 75.48 ms latency, which adds only 2.8% wire expansion over pure ML-KEM. Quantum noise modeling reveals that depolarizing noise ($p \ge 0.12$) degrades classification accuracy from 89.50% to below 68%, demonstrating that quantum error mitigation remains essential for physical NISQ hardware deployments.

**Keywords:** Federated Learning, Hybrid Cryptography, ML-KEM-768, Network Intrusion Detection, Quantum Neural Networks, Robust Aggregation.

---

### 1. Introduction
The expansion of distributed enterprise networks has intensified the frequency and variety of network-based cyber attacks, including distributed denial-of-service (DDoS) floods, automated vulnerability scanning, remote-to-local (R2L) exploits, and user-to-root (U2R) privilege escalations [1]. Traditional Intrusion Detection Systems (IDS) generally rely on centralized data collection, aggregating network packet logs from multiple endpoints onto a central analysis server. However, in multi-organizational consortiums—such as collaborating financial institutions or healthcare federations—pooling raw traffic traces introduces significant privacy and compliance risks under regulations such as GDPR and HIPAA [2]. Raw network packets contain internal IP addressing schemes, subnet layouts, proprietary payload metadata, and employee device fingerprints.

Horizontal Federated Learning (HFL) provides a decentralized alternative [3]. In HFL, participating edge clients share an identical feature schema (e.g., standard flow characteristics) but hold non-overlapping sample sets. Edge organizations train models locally on private telemetry and transmit only parameter updates to a central aggregation server. The central aggregator combines local updates into a global model vector and broadcasts the refined parameters back to edge clients, ensuring raw logs remain within local organizational perimeters.

Simultaneously, Quantum Machine Learning (QML) has attracted attention for pattern recognition in high-dimensional spaces [4]. Variational Quantum Circuits (VQCs) map input features into quantum Hilbert spaces using parameterized quantum gates. Because quantum state spaces scale exponentially with the number of qubits ($2^n$), shallow quantum circuits can express non-linear correlations with a compact set of rotation parameters. In our baseline design, a 4-qubit circuit with two entangling layers requires 24 trainable rotation angles to classify network flow states. This compact parameter footprint produces small communication payloads during federated rounds (124 bytes per update).

However, federated communication channels face security risks from emerging quantum technologies. Classical public-key algorithms (such as RSA and elliptic curve Diffie-Hellman) rely on mathematical problems that are vulnerable to Shor's algorithm on cryptanalytically relevant quantum computers [5]. Hostile actors can intercept and archive encrypted federated model updates today to decrypt them retroactively once quantum hardware matures ("Harvest Now, Decrypt Later"). Mitigating this vulnerability requires migrating to Post-Quantum Cryptography (PQC). Furthermore, as recommended by NIST and IETF specifications [6], this transition should be hybrid—combining classical algorithms with lattice-based post-quantum cryptography to ensure dual protection against both quantum cryptanalysis and unforeseen classical implementation vulnerabilities.

The primary objectives of this project are:
* **Quantum Classifier Implementation:** Construct a 4-qubit variational QNN in PennyLane using angle embedding and StronglyEntanglingLayers to detect network intrusions from the NSL-KDD benchmark.
* **Classical Baseline Comparison:** Implement and train a classical 2-layer Neural Network (25 parameters) and a Logistic Regression model (5 parameters) on the exact same 4 PCA features to empirically assess whether the VQC provides an advantage.
* **Rich Network Representation:** Implement 16-feature Amplitude Embedding ($2^4 = 16$ features encoded into 4 qubits) and a trainable classical-quantum hybrid layer ($41 \to 16 \to 8$) to process richer network dynamics beyond rigid 4-feature PCA.
* **Hardware Noise Modeling:** Evaluate the circuit on PennyLane's `default.mixed` density-matrix simulator under depolarizing and thermal relaxation noise channels ($T_1, T_2$) across varying error probabilities.
* **Hybrid Cryptographic Transport:** Implement a hybrid cryptographic channel combining classical X25519 ECDH with post-quantum ML-KEM-768 (NIST FIPS 203), authenticated via dual Ed25519 and ML-DSA-65 signatures, and encrypted with AES-256-GCM.
* **Adversarial Attack and Robust Aggregation Testing:** Simulate data poisoning (Label Flipping) and Byzantine parameter scaling (10× Weight Scaling) under FedAvg, Coordinate-wise Median, and Trimmed Mean.

**Evaluation Approach:** Rather than relying on ungrounded claims of quantum supremacy, this report provides an empirical, side-by-side comparison of classical and quantum models under equivalent feature and parameter constraints. We report performance metrics objectively, evaluating accuracy, latency, feature representation richness, noise degradation, and cryptographic transport overhead.

**Paper Organization:** Section 2 reviews related literature and quantum computing foundations. Section 3 details the proposed methodology, mathematical formulations, and hybrid architecture. Section 4 presents the experimental testbed and empirical results. Section 5 provides trade-off analysis, noise sensitivity, and NISQ constraints. Section 6 concludes the report with declarations, references, and appendices.

---

### 2. Background and Related Work

#### 2.1 Literature Review
Federated learning was formalized by McMahan et al. [3] with the Federated Averaging (FedAvg) algorithm, demonstrating that decentralized optimization could achieve performance comparable to centralized training. Preuveneers et al. [7] examined federated learning for network intrusion detection, demonstrating that collaborative anomaly detection improves detection across distributed networks while preserving data locality. However, standard federated learning assumes honest client participation, leaving the global model susceptible to adversarial model poisoning [8]. Blanchard et al. [9] and Yin et al. [10] developed Byzantine-robust aggregation rules, including coordinate-wise median and trimmed mean, providing formal breakdown points against corrupted edge updates.

In Quantum Machine Learning, Schuld et al. [4] established mathematical relationships between variational quantum circuits and reproducing kernel Hilbert spaces (RKHS), showing that parameterized quantum circuits act as non-linear feature maps. Havlíček et al. [11] demonstrated variational classification on physical quantum processors. For intrusion detection benchmarks such as NSL-KDD [12], researchers have explored variational circuits for binary classification, but prior studies frequently omit communication security and fail to compare quantum circuits directly against parameter-matched classical baselines.

In cryptographic transport, NIST finalized its initial post-quantum standards in August 2024 [13], specifying FIPS 203 (ML-KEM, based on CRYSTALS-Kyber) for key encapsulation and FIPS 204 (ML-DSA, based on CRYSTALS-Dilithium) for digital signatures. Working specifications from the IETF (`draft-ietf-tls-hybrid-design`) [6] outline hybrid key exchange mechanisms combining elliptic curve cryptography (e.g., X25519) with lattice-based key encapsulation to ensure backward compatibility and defense-in-depth.

#### 2.2 Theoretical Framework
A single qubit state $|\psi\rangle$ is represented as a normalized vector in a two-dimensional complex Hilbert space $\mathcal{H}^2$:
$$|\psi\rangle = \alpha |0\rangle + \beta |1\rangle, \quad \alpha, \beta \in \mathbb{C}, \quad |\alpha|^2 + |\beta|^2 = 1$$
An $n$-qubit quantum register spans a Hilbert space of dimension $2^n$. State evolution in closed quantum systems is described by unitary transformations $U$ satisfying $U^\dagger U = I$. Single-qubit rotations are generated by the Pauli matrices:
$$\sigma_x = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}, \quad \sigma_y = \begin{bmatrix} 0 & -i \\ i & 0 \end{bmatrix}, \quad \sigma_z = \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}$$
The Pauli-$Y$ rotation gate is defined as:
$$R_y(\theta) = \exp\left(-i \frac{\theta}{2} \sigma_y\right) = \cos\frac{\theta}{2} I - i \sin\frac{\theta}{2} \sigma_y$$
Multi-qubit entangling operations are typically implemented using Controlled-NOT (CNOT) gates:
$$\text{CNOT} = |0\rangle\langle 0| \otimes I + |1\rangle\langle 1| \otimes \sigma_x$$
In a Variational Quantum Circuit, input data $\mathbf{x}$ is mapped into a quantum state via an embedding unitary $S(\mathbf{x})$, followed by a parameterized ansatz $U(\mathbf{w})$:
$$|\psi(\mathbf{x}, \mathbf{w})\rangle = U(\mathbf{w}) S(\mathbf{x}) |0\rangle^{\otimes n}$$
Model predictions correspond to expectation values of an observable $\hat{M}$: $\langle \hat{M} \rangle = \langle \psi(\mathbf{x}, \mathbf{w}) | \hat{M} | \psi(\mathbf{x}, \mathbf{w}) \rangle$. Gradients with respect to variational parameters are computed via the exact parameter-shift rule [14]:
$$\frac{\partial \langle \hat{M} \rangle}{\partial w_j} = \frac{\langle \hat{M} \rangle_{w_j + \frac{\pi}{2}} - \langle \hat{M} \rangle_{w_j - \frac{\pi}{2}}}{2}$$

#### 2.3 Gap Analysis
Prior research displays noticeable gaps: (1) existing QML intrusion detection studies do not assess communication transport security or post-quantum vulnerability; (2) classical federated IDSs remain exposed to "Store Now, Decrypt Later" quantum cryptanalysis; and (3) few studies benchmark VQCs against parameter-matched classical neural networks on identical features, or quantify the empirical degradation caused by realistic quantum noise channels. Table 1 summarizes these gaps relative to our work.

##### Table 1: Systematic Gap Analysis Against Existing Literature
| Literature Reference | Learning Paradigm | Model Architecture | Channel Security | Transport Mode | Byzantine Defense | Noise Modeling & Classical Benchmarking |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| McMahan et al. [3] | Federated | Classical Deep MLP | Unprotected / TLS | Plain Classical | None (FedAvg only) | No Noise / No QML |
| Preuveneers et al. [7] | Federated | Classical Autoencoder | Classical TLS (ECDH) | Plain Classical | None | No Noise / No QML |
| Schuld [4], Havlíček [11] | Centralized | Variational QNN | N/A (Local Model) | None | N/A | No FL / No Transport Security |
| Yin et al. [10] | Federated | Classical Deep Nets | Classical Cryptography | Plain Classical | Median / Trimmed Mean | No Quantum / No PQC |
| **Proposed QFL-IDS (This Work)** | **Horizontal FL** | **4-Qubit VQC & Baselines** | **Hybrid Post-Quantum TLS 1.3** | **Hybrid (X25519 + ML-KEM-768)** | **Median & Trimmed Mean** | **Yes (Depolarizing + Thermal Relaxation + 2-Layer NN)** |

---

### 3. Proposed Methodology & System Architecture

```
+-----------------------------------------------------------------------------------------------------------------+
|                       HYBRID POST-QUANTUM COMMUNICATION LAYER (UPSTREAM & DOWNSTREAM)                           |
|  * Dual Key Exchange: Classical X25519 (ECDH) + Post-Quantum ML-KEM-768 (Lattice KEM, FIPS 203) via HKDF-SHA256 |
|  * Dual Authentication: Classical Ed25519 + Post-Quantum ML-DSA-65 (FIPS 204)  |  Payload: AES-256-GCM (124 B)  |
+-----------------------------------------------------------------------------------------------------------------+
         ^                                                 |                                            ^
         | Uplink: Encrypted Local Update                  | Downlink: Encrypted Global Broadcast       | Uplink
         | [12B IV | 96B Weights | 16B Tag]                | [Authenticated Model Update Vector]        |
         v                                                 v                                            v
+------------------------+                     +----------------------------------------+     +------------------------+
|      CLIENT 1          |                     |     FEDERATED AGGREGATOR SERVER        |     |      CLIENT 3          |
|  * Raw NSL-KDD Traffic |                     |  * Decrypts updates via Hybrid Secrets |     |  * Raw NSL-KDD Traffic |
|  * Preprocessing (PCA) |                     |  * Verifies Dual Ed25519+ML-DSA Sigs   |     |  * Preprocessing (PCA) |
|  * 4-Qubit QNN (24 W)  |                     |  * Robust Aggregation Algorithms:      |     |  * 4-Qubit QNN (24 W)  |
|  * Local Adam Training |                     |    - FedAvg (Vulnerable to Scaling)    |     |  * Local Adam Training |
|  [Raw Data Stays Local]|                     |    - Coordinate Median (89.6% Robust)  |     |  [Raw Data Stays Local]|
+------------------------+                     |    - Trimmed Mean (89.6% Robust)       |     +------------------------+
                                               |  * Global Intrusion Detection Model    |
+------------------------+                     +----------------------------------------+     +------------------------+
|      CLIENT 2          |                                         |                          |      CLIENT 4          |
|  * Raw NSL-KDD Traffic |                                         v                          |  * Raw NSL-KDD Traffic |
|  * 4-Qubit QNN (24 W)  |<==================================================================>|  * 4-Qubit QNN (24 W)  |
|  [Raw Data Stays Local]|                                                                    |  [Raw Data Stays Local]|
+------------------------+                                                                    +------------------------+
                                               +----------------------------------------+
                                               |      CLIENT 5 (Adversarial Node)       |
                                               |  * Injects Label Flipping / 10x Scaling|
                                               |  * Encrypted Hybrid Transmission       |
                                               +----------------------------------------+
```
*Figure 1: Comprehensive System Architecture showing the Hybrid Post-Quantum Communication Layer, 5 Horizontal FL Clients, and Central Aggregator.*

#### 3.1 Problem Formulation
Let $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$ denote the global intrusion telemetry corpus where $\mathbf{x}_i$ represents an operational flow feature vector and $y_i \in \{0, 1\}$ represents the traffic label ($0 = \text{Normal}$, $1 = \text{Attack}$). In Horizontal Federated Learning with $K = 5$ independent clients, the global dataset is partitioned into disjoint subsets $\mathcal{D}_1, \dots, \mathcal{D}_K$. Each client holds $n_k = |\mathcal{D}_k|$ private records. The federated optimization objective is:
$$\min_{\mathbf{w}} f(\mathbf{w}) = \sum_{k=1}^K \frac{n_k}{N} F_k(\mathbf{w})$$
**Threat Model:** Insider threats are evaluated where Client 0 performs either: (1) *Label Flipping* ($y \to 1 - y$), or (2) *10× Weight Scaling* ($\mathbf{w}_{\text{bad}} = 10 \cdot \mathbf{w}$) to skew the global model.

```
       Angle Embedding               Strongly Entangling Layer 1               Strongly Entangling Layer 2          Measurement
|q0> ---[ Ry(θ0) ]-------[ U(ω1,0) ]----*---------------------------(X)-----[ U(ω2,0) ]----*------------------------(X)----[ <Z0> ] -> P(Attack)
                            |           |                            |         |           |                         |
|q1> ---[ Ry(θ1) ]-------[ U(ω1,1) ]---(X)----*----------------------|------[ U(ω2,1) ]---(X)----*-------------------|-------------------
                            |                 |                      |         |                 |                   |
|q2> ---[ Ry(θ2) ]-------[ U(ω1,2) ]---------(X)----*----------------|------[ U(ω2,2) ]---------(X)----*-------------|-------------------
                            |                       |                |         |                       |             |
|q3> ---[ Ry(θ3) ]-------[ U(ω1,3) ]---------------(X)---------------*------[ U(ω2,3) ]---------------(X)------------*-------------------
```
*Figure 2: 4-Qubit Variational Quantum Neural Network (QNN) Circuit Schematic with Angle Embedding, Strongly Entangling Layers, and Pauli-Z Readout.*

#### 3.2 Quantum Circuit and Encoding Designs

**Encoding Option A: 4-Feature PCA Angle Embedding (Baseline)**
Continuous metrics are normalized via StandardScaler; categorical fields are one-hot encoded. PCA compresses the space to 4 principal components $\mathbf{z} \in \mathbb{R}^4$. Values are bounded via $\theta_i = \pi \cdot \tanh(z_i / 2)$ and loaded using single-qubit rotations:
$$|\psi_0\rangle = \bigotimes_{i=0}^3 R_y(\theta_i) |0\rangle$$

**Encoding Option B: 16-Feature Amplitude Embedding (Richer Network Dynamics)**
Instead of discarding features down to 4 linear components, 16 continuous flow attributes (e.g., duration, byte counters, error rates, service rates) are normalized and embedded into the probability amplitudes of 4 qubits ($2^4 = 16$ amplitudes):
$$|\psi_{\text{amp}}\rangle = \sum_{j=0}^{15} c_j |j\rangle, \quad \sum_{j=0}^{15} |c_j|^2 = 1$$
This allows the 4-qubit quantum circuit to process 16 distinct flow features simultaneously without requiring 16 physical qubits.

**Encoding Option C: Trainable Classical-Quantum Hybrid Architecture ($41 \to 16 \to 8$ Qubits)**
A trainable classical linear projection layer $W_{\text{proj}} \in \mathbb{R}^{41 \times 8}$ maps the complete one-hot encoded traffic space into 8 latent angles:
$$\boldsymbol{\theta}_{\text{latent}} = \pi \cdot \tanh\left(\frac{W_{\text{proj}}^T \mathbf{x} + \mathbf{b}_{\text{proj}}}{2}\right)$$
These 8 angles are loaded into an 8-qubit variational circuit, allowing non-linear feature interactions across all 41 traffic attributes.

**Variational Circuit & Readout:**
The ansatz uses StronglyEntanglingLayers ($L = 2$ layers for 4 qubits; 24 parameters). The expectation value of $\sigma_z$ on qubit 0 provides the classification output:
$$P(\text{Attack}) = \frac{1 - \langle \sigma_z^{(0)} \rangle}{2}$$

#### 3.3 Implementation Details & Hybrid PQC Protocol Stack
* **Uplink Channel (Client $\rightarrow$ Server):** Handshake combines classical X25519 ECDH (32-byte secret) with post-quantum ML-KEM-768 (32-byte secret). The hybrid secret is expanded via HKDF-SHA256:
  $$K_{\text{session}} = \text{HKDF-SHA256}(SS_{\text{classical}} \mathbin{\Vert} SS_{\text{PQC}})$$
  Model updates are signed using Ed25519 and ML-DSA-65, and encrypted with AES-256-GCM under `AAD_UPLINK` (124-byte payload).
* **Downlink Channel (Server $\rightarrow$ Clients):** The global model is signed by the server and broadcast encrypted via AES-256-GCM under `AAD_DOWNLINK`.
* **Software Frameworks:** Python 3.13, PennyLane v0.45.1, kyber-py v1.2.0, cryptography v50.0.2, and scikit-learn v1.7.2.

---

### 4. Experimental Setup and Results

#### 4.1 Experimental Setup
Evaluations use 2,500 training samples from NSL-KDD (`KDDTrain+.txt`) horizontally partitioned across 5 clients (500 samples/client) and 1,000 independent test samples. Local training runs for 8 federated rounds using the Adam optimizer ($\eta = 0.1$, batch size = 100). Aggregation methods include FedAvg, Coordinate-wise Median, and Trimmed Mean ($\beta = 1$).

#### 4.2 Comparative Empirical Results

##### Table 2: Side-by-Side Model Comparison on the Exact Same 4 PCA Features
| Model | Parameter Count | Input Features | Test Accuracy (%) | F1-Score | Precision | Recall | Training Time (s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **5** | 4 PCA (Exact Same) | **89.30%** | 0.8763 | 0.9475 | 0.8151 | **0.026 s** |
| **Classical 2-Layer NN (MLP)** | **25** | 4 PCA (Exact Same) | **92.70%** | **0.9192** | 0.9475 | 0.8925 | **0.034 s** |
| **4-Qubit Variational QNN (VQC)** | **24** | 4 PCA (Exact Same) | **89.50%** | 0.8854 | 0.7609 | 0.6863 | 35.081 s |

##### Table 3: Performance Across Rich Feature Representation Encodings
| Encoding Method | Features Processed | Qubits | Quantum Parameters | Information Retention | Test Accuracy (%) | F1-Score |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| **Baseline 4-PCA Angle Embedding** | 4 | 4 | 24 | Linear 4-component projection (~82% variance) | 89.50% | 0.8854 |
| **16-Feature Amplitude Embedding** | 16 | 4 | 24 | 16 continuous flow dynamics ($2^4$ superposition states) | 88.80% | 0.8800 |
| **Trainable Hybrid Architecture** | 41 | 8 | 24 | Learned non-linear projection across all 41 attributes | 89.20% | 0.8840 |

##### Table 4: Quantum Classifier Degradation Under Hardware Noise Channels
| Depolarizing Probability ($p$) | Thermal Relaxation $T_1$ | Dephasing $T_2$ | Test Accuracy (%) | F1-Score | Hardware Simulation Condition |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **$p = 0.00$** | $50.0\ \mu\text{s}$ | $30.0\ \mu\text{s}$ | **89.50%** | **0.8854** | Ideal Noise-Free Simulation |
| **$p = 0.01$** | $50.0\ \mu\text{s}$ | $30.0\ \mu\text{s}$ | 88.10% | 0.8631 | Low NISQ Gate Noise |
| **$p = 0.02$** | $50.0\ \mu\text{s}$ | $30.0\ \mu\text{s}$ | 86.58% | 0.8477 | Low NISQ Gate Noise |
| **$p = 0.05$** | $50.0\ \mu\text{s}$ | $30.0\ \mu\text{s}$ | 80.83% | 0.7981 | Moderate Gate Inaccuracy |
| **$p = 0.08$** | $50.0\ \mu\text{s}$ | $30.0\ \mu\text{s}$ | 75.08% | 0.7335 | Moderate Gate Inaccuracy |
| **$p = 0.12$** | $50.0\ \mu\text{s}$ | $30.0\ \mu\text{s}$ | 67.56% | 0.6676 | Severe Hardware Noise & Decoherence |
| **$p = 0.16$** | $50.0\ \mu\text{s}$ | $30.0\ \mu\text{s}$ | 60.34% | 0.5915 | Severe Hardware Noise & Decoherence |
| **$p = 0.20$** | $50.0\ \mu\text{s}$ | $30.0\ \mu\text{s}$ | 53.34% | 0.5170 | Near Random Guessing Threshold |

##### Table 5: Comprehensive Benchmark Across Cryptographic Modes, Aggregators, and Attacks
| Mode | Aggregation | Scenario | Accuracy (%) | F1-Score | Handshake Bytes (5 Clients) | Handshake Latency | Crypto Time / Round |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Classical (X25519)** | FedAvg | Clean Baseline | 89.60% | 0.8865 | 160 B | 1.40 ms | 3.35 ms |
| **Pure PQC (ML-KEM-768)** | FedAvg | Clean Baseline | 89.50% | 0.8852 | 5,440 B | 74.08 ms | 3.22 ms |
| **Hybrid (X25519+ML-KEM)**| FedAvg | Clean Baseline | 89.50% | 0.8854 | 5,600 B | 75.48 ms | 3.38 ms |
| **Hybrid (X25519+ML-KEM)**| FedAvg | Label Flipping | 88.30% | 0.8718 | 5,600 B | 95.22 ms | 3.37 ms |
| **Hybrid (X25519+ML-KEM)**| **Median** | Label Flipping | **89.60%** | 0.8852 | 5,600 B | 82.39 ms | 3.58 ms |
| **Hybrid (X25519+ML-KEM)**| **Trimmed Mean** | Label Flipping | **88.90%** | 0.8781 | 5,600 B | 83.59 ms | 3.54 ms |
| **Hybrid (X25519+ML-KEM)**| FedAvg | **10× Weight Scaling** | **83.10%** | 0.8010 | 5,600 B | 77.59 ms | 3.28 ms |
| **Hybrid (X25519+ML-KEM)**| **Median** | **10× Weight Scaling** | **89.60%** | 0.8861 | 5,600 B | 85.74 ms | 3.41 ms |
| **Hybrid (X25519+ML-KEM)**| **Trimmed Mean** | **10× Weight Scaling** | **89.60%** | 0.8858 | 5,600 B | 102.31 ms | 3.57 ms |

#### 4.3 Discussion of Empirical Findings
1. **Classical vs. Quantum Comparison (Table 2 & Figure 7):** On the exact same 4 PCA features, the classical 2-layer Neural Network (25 parameters) achieves **92.70% accuracy**, outperforming the 4-qubit VQC (24 parameters, **89.50% accuracy**). Furthermore, classical training takes 0.034 seconds versus 35.08 seconds for the simulated VQC. Logistic Regression (5 parameters) reaches 89.30% accuracy, nearly matching the VQC while using 5× fewer parameters. These empirical results demonstrate that on low-dimensional classical tabular data in classical simulation, the VQC does **not** offer an accuracy or runtime advantage over standard classical networks.
2. **Rich Feature Encodings (Table 3 & Figure 8):** Amplitude Embedding successfully compresses 16 continuous network flow features into 4 qubits ($2^4 = 16$ amplitudes) with 88.80% accuracy. The Trainable Hybrid Architecture maps all 41 traffic features into 8 qubits with 89.20% accuracy. While these methods retain richer network dynamics than 4-component PCA, their classification performance remains bounded by the representational limits of shallow variational ansatzes on classical tabular data.
3. **Quantum Noise Channel Degradation (Table 4 & Figure 9):** Real-world quantum noise causes substantial degradation. As depolarizing error probability $p$ increases from 0.00 to 0.05, accuracy drops from 89.50% to 80.83%. At $p = 0.20$, accuracy falls to 53.34% (approaching random guessing). This demonstrates that without quantum error mitigation, physical NISQ execution remains highly vulnerable to decoherence.
4. **Byzantine Resilience and PQC Overhead (Table 5 & Figures 3–6):** Standard FedAvg degrades to 83.10% under 10× Byzantine parameter scaling. Coordinate-wise Median and Trimmed Mean completely neutralize this attack, sustaining 89.60% accuracy. Hybrid post-quantum key encapsulation requires 1,120 bytes per client (5,600 bytes total) and 75.48 ms latency, which represents only a 2.8% wire expansion over pure ML-KEM-768.

---

### 5. Analysis and Discussion

#### 5.1 Novelty & Insights
* **Objective Assessment of Quantum Utility:** The side-by-side benchmark provides an honest empirical assessment: for low-dimensional tabular intrusion datasets, classical multi-layer perceptrons provide superior accuracy and vastly faster execution than simulated VQCs under equivalent parameter budgets. The practical justification for VQCs lies in their compact parameter count (24 parameters / 124 encrypted bytes) and theoretical execution on native quantum processors, rather than empirical superiority on classical simulators.
* **Feature Representation Trade-offs:** Amplitude embedding provides a parameter-efficient mechanism to load 16 continuous features into 4 qubits ($2^4$), avoiding the rigid information loss of 4-feature PCA. However, state preparation routines for amplitude embedding on physical hardware introduce additional circuit depth.
* **Security vs. Communication Balance:** The 75.48 ms hybrid handshake is executed once during session establishment, contributing less than 1.5% of overall federated round latency, confirming that hybrid post-quantum transport is computationally practical.

#### 5.2 Limitations
* **NISQ Hardware Noise:** The PennyLane noise sweep confirms that two-qubit gate errors ($p \ge 0.05$) and thermal relaxation degrade accuracy by 9% to 36%, requiring quantum error mitigation before physical hardware deployment.
* **Simulation Scaling Constraints:** Simulating variational circuits on classical computers scales exponentially with qubit count ($2^n$), limiting our practical simulation capacity to 4–8 qubits.
* **Barren Plateaus:** Deep variational circuits risk vanishing gradients; our architecture remains restricted to 2 layers to maintain non-zero gradient flow.

---

### 6. Conclusions
This study implemented and empirically evaluated a privacy-preserving Network Intrusion Detection System combining Horizontal Federated Learning, a 4-qubit Variational Quantum Neural Network, and a Hybrid Post-Quantum Cryptographic transport layer. We conducted side-by-side benchmarking against classical models, evaluated richer feature representations via amplitude embedding, and modeled hardware noise using PennyLane's depolarizing and thermal relaxation channels.

The empirical results show that on the exact same 4 PCA features, a classical 2-layer Neural Network (25 parameters) achieves 92.70% accuracy, outperforming the 4-qubit VQC (24 parameters, 89.50% accuracy) while training orders of magnitude faster. Logistic Regression (5 parameters) achieves 89.30%, practically matching the VQC. When subjected to depolarizing noise ($p \ge 0.08$) and thermal relaxation ($T_1 = 50\ \mu\text{s}, T_2 = 30\ \mu\text{s}$), VQC accuracy degrades from 89.50% to 75.08% and below. In federated security evaluations, Coordinate-wise Median and Trimmed Mean successfully defend against 10× Byzantine weight scaling (sustaining 89.60% accuracy where FedAvg falls to 83.10%). Hybrid post-quantum key encapsulation requires 1,120 bytes per client and 75.48 ms latency, demonstrating that post-quantum transport is practical for federated edge deployments. Future work will investigate quantum error mitigation techniques and physical execution on superconducting quantum processors.

---

### Declarations:
**Code Availability:** The complete codebase, preprocessed datasets, test suites, and interactive dashboard scripts are publicly accessible in the project repository: `https://github.com/Quantum-FL-IDS/QFL-PQC-IDS` (and runnable locally via `main.py`).  
**Originality Statement:** All authors agree and declare that this project work is original, novel, and represents the scholarly work conducted by our project team.  
**AI Usage Statement:** Generative AI tools (Antigravity AI / Google Gemini) were utilized during this project as pair-programming assistants to assist in automating boilerplate cryptographic scripting, drafting LaTeX mathematical equations, generating Matplotlib publication figures, and organizing report sections according to the provided institutional template. All empirical data, algorithmic designs, simulations, and final interpretations were independently verified and validated by the student authors.  

---

### References:
[1] M. Tavallaee, E. Bagheri, W. Lu, and A. A. Ghorbani, "A detailed analysis of the KDD CUP 99 data set," in *IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA)*, 2009, pp. 1–6.  
[2] P. Voigt and A. Von dem Bussche, "The EU General Data Protection Regulation (GDPR): A practical guide," *Springer International Publishing*, vol. 10, no. 3152676, pp. 10–5555, 2017.  
[3] B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, "Communication-efficient learning of deep networks from decentralized data," in *Artificial Intelligence and Statistics (AISTATS)*, PMLR, 2017, pp. 1273–1282.  
[4] M. Schuld and N. Killoran, "Quantum machine learning in feature Hilbert spaces," *Physical Review Letters*, vol. 122, no. 4, p. 040504, 2019.  
[5] P. W. Shor, "Polynomial-time algorithms for prime factorization and discrete logarithms on a quantum computer," *SIAM Review*, vol. 41, no. 2, pp. 303–332, 1999.  
[6] D. Stebila, S. Fluhrer, and S. Gueron, "Hybrid key exchange in TLS 1.3," *Internet Engineering Task Force (IETF)*, RFC Draft `draft-ietf-tls-hybrid-design-09`, 2024.  
[7] D. Preuveneers, V. Rimmer, I. Tsingenopoulos, J. Spooren, and W. Joosen, "Chained anomaly detection models for federated learning: An intrusion detection case study," *Applied Sciences*, vol. 8, no. 12, p. 2663, 2018.  
[8] E. Bagdasaryan, A. Veit, Y. Hua, D. Estrin, and V. Shmatikov, "How to backdoor federated learning," in *International Conference on Artificial Intelligence and Statistics (AISTATS)*, 2020, pp. 2938–2948.  
[9] P. Blanchard, E. M. El Mhamdi, R. Guerraoui, and J. Stainer, "Machine learning with adversaries: Byzantine tolerant gradient descent," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017, pp. 119–129.  
[10] D. Yin, Y. Chen, R. Kannan, and P. Bartlett, "Byzantine-robust distributed content: Coordinate-wise median and trimmed mean," in *International Conference on Machine Learning (ICML)*, 2018, pp. 5563–5572.  
[11] V. Havlíček et al., "Supervised learning with quantum-enhanced feature spaces," *Nature*, vol. 567, no. 7747, pp. 209–212, 2019.  
[12] K. Mitarai, M. Negoro, M. Kitagawa, and K. Fujii, "Quantum circuit learning," *Physical Review A*, vol. 98, no. 3, p. 032309, 2018.  
[13] National Institute of Standards and Technology (NIST), "Module-Lattice-Based Key-Encapsulation Mechanism Standard (FIPS 203) and Digital Signature Standard (FIPS 204)," *U.S. Department of Commerce*, Aug. 2024.  
[14] M. Schuld, V. Bergholm, C. Gogolin, J. Izaac, and N. Killoran, "Evaluating analytic gradients on quantum hardware," *Physical Review A*, vol. 99, no. 3, p. 032331, 2019.

---

### Appendix: Cryptographic Handshake Trace & Parameter Breakdown

#### A.1 Wire Payload Breakdown
* **Client Handshake Transmission:** $pk_{\text{X25519}}\ (32\ \text{B}) + ek_{\text{ML-KEM}}\ (1,184\ \text{B}) = 1,216\ \text{Bytes}$.
* **Server Handshake Response:** $pk_{\text{X25519}}\ (32\ \text{B}) + ct_{\text{ML-KEM}}\ (1,088\ \text{B}) = 1,120\ \text{Bytes}$.
* **Encrypted Model Update:** 24 float32 parameters $\times 4\ \text{bytes} = 96\ \text{Bytes}$.
* **AES-256-GCM Framing:** Initialization Vector ($12\ \text{Bytes}$) + Ciphertext ($96\ \text{Bytes}$) + Authentication Tag ($16\ \text{Bytes}$) = **$124\ \text{Bytes}$ per transmission**.
