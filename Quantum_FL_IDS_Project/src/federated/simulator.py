"""Quantum Federated Learning Orchestrator with Hybrid PQC Secure Channel,
QCFI Quantum Fidelity Scoring, QPAS Adaptive Client Selection, and QTRA Aggregation.
"""
from __future__ import annotations
import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from .aggregation import fedavg, coordinate_median, trimmed_mean
from .research_aggregation import qcfi_quantum_fidelity_scores, qtra_aggregate, qpas_select_clients
from ..attacks.poisoning import scale_weights
from ..security.secure_channel import (
    create_session,
    encrypt_client_update, decrypt_client_update,
    encrypt_server_broadcast, decrypt_server_broadcast,
    HybridSigner,
)


def run_federated(
    clients,
    Xtest,
    ytest,
    train_fn,
    predict_fn,
    rounds: int = 8,
    aggregation: str = 'fedavg',
    attack: str | None = None,
    seed: int = 42,
    mode: str = 'hybrid',
    initial_weights: np.ndarray | None = None,
    loss_fn=None,
    qvic_model=None,
    X_probe: np.ndarray | None = None,
    selection_mode: str = 'all',
    k_select: int | None = None,
    attack_client: int = 0,
    scale_factor: float = 10.0,
    use_signatures: bool = True,
):
    """Runs federated quantum training across clients with PQC-encrypted channels."""
    rng = np.random.default_rng(seed)
    n_clients = len(clients)
    global_w = np.asarray(initial_weights, dtype=np.float64).copy() if initial_weights is not None else rng.normal(0, 0.1, 24)
    n_weights = len(global_w)

    keys = []
    hs_ms = 0.0
    hs_bytes = 0
    client_signers = [HybridSigner() for _ in clients] if use_signatures else []
    server_signer = HybridSigner() if use_signatures else None

    for _ in clients:
        key, t, b = create_session(mode)
        keys.append(key)
        hs_ms += t
        hs_bytes += b

    trust_ema = np.ones(n_clients, dtype=float)
    history = []
    qcfi_logs = []
    qtra_weight_logs = []
    qpas_logs = []

    for r in range(1, rounds + 1):
        crypto_ms = 0.0

        # Client selection (all, random, or QPAS)
        if selection_mode == 'all' or k_select is None or k_select >= n_clients:
            selected_cids = list(range(n_clients))
            sel_probs = np.ones(n_clients, dtype=float) / n_clients
        elif selection_mode == 'random':
            sel_probs = np.ones(n_clients, dtype=float) / n_clients
            selected_cids = sorted(rng.choice(n_clients, size=k_select, replace=False).tolist())
        elif selection_mode == 'qpas':
            selected_cids, sel_probs = qpas_select_clients(trust_ema, k_select=k_select, rng=rng, beta=6.0)
        else:
            raise ValueError(f"Unknown selection_mode: {selection_mode}")

        for cid in range(n_clients):
            qpas_logs.append({
                'round': r,
                'client': f'Client {cid}',
                'cid': cid,
                'selection_prob': float(sel_probs[cid]),
                'selected': int(cid in selected_cids),
                'trust_ema': float(trust_ema[cid]),
            })

        # Downlink broadcast
        t_down = time.perf_counter()
        received_global = {}
        for cid in selected_cids:
            p_down = encrypt_server_broadcast(global_w, keys[cid])
            if use_signatures:
                sig_down = server_signer.sign(p_down)
                if not server_signer.verify(p_down, sig_down):
                    raise RuntimeError('Server downlink signature verification failed')
            received_global[cid] = decrypt_server_broadcast(p_down, keys[cid], n_weights=n_weights)
        crypto_ms += (time.perf_counter() - t_down) * 1000

        # Local client training + Uplink encryption
        selected_weights = []
        selected_deltas = []
        selected_sizes = []
        for cid in selected_cids:
            Xc, yc = clients[cid]
            local_y = yc.copy()
            if attack == 'label_flip' and cid == attack_client:
                local_y = 1 - local_y

            w_local = train_fn(Xc, local_y, received_global[cid].copy(), seed=seed + r * 17 + cid)
            delta = w_local - global_w
            if attack == 'scale10' and cid == attack_client:
                delta = scale_weights(delta, scale_factor)
                w_local = global_w + delta

            t_up = time.perf_counter()
            payload = encrypt_client_update(w_local, keys[cid])
            if use_signatures:
                sig_up = client_signers[cid].sign(payload)
                if not client_signers[cid].verify(payload, sig_up):
                    raise RuntimeError(f'Client {cid} uplink signature verification failed')
            recovered_w = decrypt_client_update(payload, keys[cid], n_weights=n_weights)
            crypto_ms += (time.perf_counter() - t_up) * 1000

            selected_weights.append(recovered_w)
            selected_deltas.append(recovered_w - global_w)
            selected_sizes.append(len(Xc))

        # QCFI Quantum State Fidelity Scoring (if qvic_model & X_probe provided)
        integrity_scores = None
        if qvic_model is not None and X_probe is not None and len(selected_weights) >= 2:
            diag_qcfi = qcfi_quantum_fidelity_scores(qvic_model, selected_weights, global_w, X_probe)
            integrity_scores = diag_qcfi['integrity_scores']
            for idx_pos, cid in enumerate(selected_cids):
                score = integrity_scores[idx_pos]
                trust_ema[cid] = 0.4 * trust_ema[cid] + 0.6 * score
                qcfi_logs.append({
                    'round': r,
                    'client': f'Client {cid}',
                    'cid': cid,
                    'role': 'Malicious' if (attack and cid == attack_client) else 'Benign',
                    'attack': attack or 'clean',
                    'state_fidelity': diag_qcfi['state_fidelities'][idx_pos],
                    'cosine_alignment': diag_qcfi['cosine_alignments'][idx_pos],
                    'norm_ratio': diag_qcfi['norm_ratios'][idx_pos],
                    'integrity_score': score,
                })

        # Aggregation
        if aggregation == 'fedavg':
            agg_delta = fedavg(selected_deltas, selected_sizes)
            global_w = global_w + agg_delta
            agg_weights = (np.asarray(selected_sizes, dtype=float) / np.sum(selected_sizes)).tolist()
        elif aggregation == 'median':
            agg_delta = coordinate_median(selected_deltas)
            global_w = global_w + agg_delta
            agg_weights = [1.0 / len(selected_cids)] * len(selected_cids)
        elif aggregation == 'trimmed':
            trim_k = 1 if len(selected_deltas) >= 3 else 0
            agg_delta = trimmed_mean(selected_deltas, trim=trim_k) if trim_k > 0 else fedavg(selected_deltas, selected_sizes)
            global_w = global_w + agg_delta
            agg_weights = [1.0 / len(selected_cids)] * len(selected_cids)
        elif aggregation == 'qtra':
            agg_delta, diag_qtra = qtra_aggregate(selected_deltas, integrity_scores=integrity_scores)
            global_w = global_w + agg_delta
            agg_weights = diag_qtra['client_weights']
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")

        for idx_pos, cid in enumerate(selected_cids):
            qtra_weight_logs.append({
                'round': r,
                'client': f'Client {cid}',
                'cid': cid,
                'role': 'Malicious' if (attack and cid == attack_client) else 'Benign',
                'aggregation': aggregation,
                'attack': attack or 'clean',
                'weight': float(agg_weights[idx_pos]),
            })

        p = predict_fn(Xtest, global_w)
        pred = (p > 0.5).astype(int)
        if loss_fn is not None:
            val_loss = float(loss_fn(Xtest, ytest, global_w))
        else:
            pc = np.clip(p, 1e-6, 1.0 - 1e-6)
            val_loss = float(-np.mean(ytest * np.log(pc) + (1 - ytest) * np.log(1 - pc)))

        history.append({
            'round': r,
            'accuracy': float(accuracy_score(ytest, pred)),
            'f1': float(f1_score(ytest, pred, zero_division=0)),
            'precision': float(precision_score(ytest, pred, zero_division=0)),
            'recall': float(recall_score(ytest, pred, zero_division=0)),
            'auc': float(roc_auc_score(ytest, p)) if len(np.unique(ytest)) == 2 else 0.5,
            'loss': val_loss,
            'crypto_ms': crypto_ms,
        })

    return global_w, history, {
        'handshake_ms': hs_ms,
        'handshake_bytes': hs_bytes,
        'mode': mode,
        'qcfi_logs': qcfi_logs,
        'qtra_weight_logs': qtra_weight_logs,
        'qpas_logs': qpas_logs,
    }
