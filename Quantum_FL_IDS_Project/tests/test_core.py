import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from src.federated.aggregation import fedavg, coordinate_median, trimmed_mean
from src.federated.research_aggregation import qtra_aggregate, qpas_select_clients, qcfi_quantum_fidelity_scores
from src.models.qnn import QVICModel
from src.security.secure_channel import (
    classical_x25519_session,
    mlkem768_session,
    hybrid_session,
    encrypt_client_update,
    decrypt_client_update,
    encrypt_server_broadcast,
    decrypt_server_broadcast,
    HybridSigner,
)


def main():
    # 1. Robust Aggregation & QTRA
    W = [np.ones(24), np.ones(24) * 2, np.ones(24) * 100, np.ones(24) * 2.1, np.ones(24) * 1.9]
    assert coordinate_median(W)[0] == 2
    assert trimmed_mean(W, 1)[0] < 3
    assert fedavg(W)[0] > 20
    qtra_res, diag = qtra_aggregate(W, integrity_scores=[0.95, 0.96, 0.05, 0.94, 0.95])
    assert qtra_res[0] < 3.0 and diag['client_weights'][2] < 0.05

    # 2. QPAS Selection
    rng = np.random.default_rng(42)
    sel, probs = qpas_select_clients(np.array([0.05, 0.9, 0.92, 0.88, 0.91]), k_select=3, rng=rng)
    assert len(sel) == 3 and probs[0] < probs[1]

    # 3. QCFI Quantum State Fidelity + QVIC forward
    qvic = QVICModel()
    gw = qvic.init_weights(seed=42)
    X_probe = rng.normal(0, 0.5, size=(12, 4))
    w_benign = gw + 0.05
    w_mal = gw + 2.5
    qcfi_out = qcfi_quantum_fidelity_scores(qvic, [w_mal, w_benign, w_benign + 0.01], gw, X_probe)
    assert qcfi_out['integrity_scores'][0] < qcfi_out['integrity_scores'][1]

    # 4. Classical, ML-KEM-768, and Hybrid Sessions
    c_key, _, c_bytes = classical_x25519_session()
    assert len(c_key) == 32 and c_bytes == 32
    p_key, _, p_bytes = mlkem768_session()
    assert len(p_key) == 32 and p_bytes == 1088
    h_key, _, h_bytes = hybrid_session()
    assert len(h_key) == 32 and h_bytes == 1120

    # 5. AES-256-GCM Uplink / Downlink (24 and 41 weights)
    w24 = np.arange(24, dtype=float)
    p_up = encrypt_client_update(w24, h_key)
    assert np.allclose(w24, decrypt_client_update(p_up, h_key, n_weights=24))
    assert len(p_up) == 124
    p_down = encrypt_server_broadcast(w24, h_key)
    assert np.allclose(w24, decrypt_server_broadcast(p_down, h_key, n_weights=24))

    w41 = np.arange(41, dtype=float)
    p41 = encrypt_client_update(w41, h_key)
    assert np.allclose(w41, decrypt_client_update(p41, h_key, n_weights=41))

    # 6. Real Ed25519 + ML-DSA-65 Hybrid Digital Signatures
    signer = HybridSigner()
    sig = signer.sign(p_up)
    assert signer.verify(p_up, sig)
    assert not signer.verify(p_up + b'tampered', sig)

    print('All core quantum, FL, and PQC tests passed.')


if __name__ == '__main__':
    main()
