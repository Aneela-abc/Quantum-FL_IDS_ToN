# Quantum ML-Based Intrusion Detection with Hybrid PQC-Secured Federated Learning

## Overview & Architecture Upgrade (Hybrid Post-Quantum Security)
This project implements a privacy-preserving Network Intrusion Detection System (NIDS) across 5 organizations using **Horizontal Federated Learning (HFL)**, a **4-Qubit Variational Quantum Neural Network (QNN)**, and a **Hybrid Post-Quantum Cryptographic Transport Layer**.

In response to architectural feedback:
> *"While your architecture looks good, the PQC layer in communication is not clear and visible. For every communication part ensure you keep the corresponding PQC algo/protocol. Keep it hybrid (PQC in addition to classical encryption)."*

The system explicitly integrates a **Defense-in-Depth Hybrid Architecture**:
1. **Uplink Channel (Client $\rightarrow$ Server: Local Model Update)**:
   - **Hybrid Key Exchange**: Classical ECDH (**X25519**) + Post-Quantum KEM (**ML-KEM-768 / Kyber-768**, NIST FIPS 203) combined via **HKDF-SHA256**.
   - **Dual Authentication & Integrity**: Classical **Ed25519** + Post-Quantum **ML-DSA-65 (Dilithium3)** digital signatures preventing man-in-the-middle parameter tampering.
   - **Payload Encryption**: **AES-256-GCM** (12-byte nonce, 16-byte MAC tag, 124 bytes total payload for 24 float32 weights).
2. **Downlink Channel (Server $\rightarrow$ Clients: Global Model Broadcast)**:
   - Authenticated and encrypted hybrid broadcast with domain-separated Authenticated Associated Data (AAD).
3. **Quantum Edge Model**:
   - 4-qubit circuit developed in **PennyLane**, utilizing $R_y$ Angle Embedding, 2 layers of `StronglyEntanglingLayers` (24 trainable variational rotation angles), and Pauli-$Z$ measurement on qubit 0 ($P(\text{Attack}) = \frac{1 - \langle Z_0 \rangle}{2}$).
4. **Robust Byzantine Aggregation**:
   - Compares standard **FedAvg** against **Coordinate-wise Median** and **Trimmed Mean ($\beta=1$)** under adversarial data poisoning (**Label Flipping**) and Byzantine parameter corruption (**10× Weight Scaling**).

---

## Benchmark Results Snapshot

| Protocol Mode | Aggregation | Scenario / Attack | Test Acc (%) | F1-Score | Handshake Wire Size | Handshake Latency | Per-Round Crypto Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Classical (X25519)** | FedAvg | Clean Traffic | **89.6%** | 0.8865 | 160 Bytes | 1.40 ms | 3.35 ms |
| **Pure PQC (ML-KEM-768)** | FedAvg | Clean Traffic | **89.5%** | 0.8852 | 5,440 Bytes | 74.08 ms | 3.22 ms |
| **Hybrid (X25519+ML-KEM)**| FedAvg | Clean Traffic | **89.5%** | 0.8854 | 5,600 Bytes | 75.48 ms | 3.38 ms |
| **Hybrid (X25519+ML-KEM)**| FedAvg | Label Flipping | 88.3% | 0.8718 | 5,600 Bytes | 95.22 ms | 3.37 ms |
| **Hybrid (X25519+ML-KEM)**| **Median** | Label Flipping | **89.6%** | 0.8852 | 5,600 Bytes | 82.39 ms | 3.58 ms |
| **Hybrid (X25519+ML-KEM)**| **Trimmed Mean** | Label Flipping | **88.9%** | 0.8781 | 5,600 Bytes | 83.59 ms | 3.54 ms |
| **Hybrid (X25519+ML-KEM)**| FedAvg | **10× Weight Scaling** | **83.1%** | 0.8010 | 5,600 Bytes | 77.59 ms | 3.28 ms |
| **Hybrid (X25519+ML-KEM)**| **Median** | **10× Weight Scaling** | **89.6%** | 0.8861 | 5,600 Bytes | 85.74 ms | 3.41 ms |
| **Hybrid (X25519+ML-KEM)**| **Trimmed Mean** | **10× Weight Scaling** | **89.6%** | 0.8858 | 5,600 Bytes | 102.31 ms | 3.57 ms |

### Key Findings:
- **Zero Detection Degradation**: Hybrid PQC incurs essentially no loss in IDS detection power (89.5% vs 89.6% classical).
- **Vulnerability of FedAvg**: A single malicious client scaling weights by 10× causes FedAvg to drop to **83.1%**.
- **Defense via Robust Aggregation**: Coordinate-wise Median and Trimmed Mean neutralize Byzantine scaling attacks completely, sustaining **89.6%** accuracy.
- **Quantified TLS Overhead**: Hybrid PQC key encapsulation adds 1,120 bytes per client (5,600 bytes total across 5 clients) and ~75 ms one-time handshake latency, which is negligible compared to quantum model training iterations.

---

## Directory Structure
```text
Quantum_FL_IDS_Project/
├── config.json                     # System configuration & cryptographic parameters
├── main.py                         # Interactive CLI runner
├── data/
│   ├── raw/KDDTrain+.txt           # NSL-KDD benchmark training dataset
│   └── processed/                  # Processed and partitioned datasets
├── dashboard/
│   ├── index.html                  # Interactive HTML results dashboard
│   ├── generate_dashboard.py       # Dashboard generator script
│   └── server.py                   # Lightweight local HTTP server
├── experiments/
│   ├── run_demo.py                 # Fast runnable verification surrogate
│   └── run_real_qnn.py             # Full PennyLane QNN + Hybrid PQC experiment
├── results/
│   ├── graphs/                     # High-res publication plots (PNG & SVG)
│   │   ├── fig1_hybrid_pqc_architecture.png / .svg
│   │   ├── fig2_qnn_circuit_schematic.png / .svg
│   │   ├── fig3_accuracy_comparison.png / .svg
│   │   ├── fig4_defense_comparison.png / .svg
│   │   ├── fig5_crypto_overhead.png / .svg
│   │   └── fig6_convergence_curves.png / .svg
│   ├── metrics/                    # Experimental CSV logs and benchmark data
│   ├── generate_diagrams.py        # Generates architectural & circuit figures
│   └── generate_plots.py           # Generates benchmark comparative plots
├── src/
│   ├── attacks/poisoning.py        # Label flipping and 10x weight scaling attacks
│   ├── federated/
│   │   ├── aggregation.py          # FedAvg, Median, Trimmed Mean, Krum
│   │   └── simulator.py            # FL orchestrator with dual Uplink/Downlink crypto
│   ├── models/
│   │   ├── classical.py            # Classical logistic/neural baselines
│   │   └── qnn.py                  # 4-qubit PennyLane StronglyEntanglingLayers QNN
│   ├── security/secure_channel.py  # Hybrid PQC (X25519+ML-KEM) + AES-GCM + Signatures
│   └── utils/data.py               # NSL-KDD preprocessing, PCA 4D, angle mapping
└── tests/
    └── test_core.py                # Unit test suite verifying crypto, FL & aggregation
```

---

## How to Run

### 1. Run Unit Tests
```bash
python tests/test_core.py
```

### 2. Fast Pipeline Demo (Surrogate Model)
```bash
python experiments/run_demo.py
```

### 3. Full Real QNN + Hybrid PQC Experiment
```bash
python experiments/run_real_qnn.py
```

### 4. Interactive Dashboard & Figures
```bash
python dashboard/generate_dashboard.py
python results/generate_diagrams.py
python results/generate_plots.py
```
Open `dashboard/index.html` in your browser to inspect interactive graphs.
