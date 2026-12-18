"""Real PennyLane QNN + Horizontal FL experiment with Hybrid PQC transport.
Place NSL-KDD KDDTrain+.txt in data/raw/ then run this script.
Supports: 'hybrid' (X25519 + ML-KEM-768), 'pqc' (ML-KEM-768), and 'classical' (X25519).
"""
from pathlib import Path
import sys, json, time
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.utils.data import load_nsl_kdd, preprocess, horizontal_partition
from src.models.qnn import train_local, predict_proba
from src.federated.aggregation import fedavg, coordinate_median, trimmed_mean
from src.attacks.poisoning import scale_weights
from src.security.secure_channel import (
    create_session,
    encrypt_client_update, decrypt_client_update,
    encrypt_server_broadcast, decrypt_server_broadcast
)

def run(attack='clean', aggregation='fedavg', mode='hybrid'):
    cfg = json.loads((ROOT / 'config.json').read_text())
    data_path = ROOT / 'data/raw/KDDTrain+.txt'
    if not data_path.exists():
        raise FileNotFoundError(f"NSL-KDD dataset not found at {data_path}. Please place KDDTrain+.txt there.")
        
    X, y = load_nsl_kdd(data_path)
    Xtr, Xte, ytr, yte, *_ = preprocess(X, y, n_components=cfg.get('n_qubits', 4), seed=cfg['seed'])
    
    # 2500 training samples (500 per client) and 1000 test samples as specified
    Xtr, ytr = Xtr[:2500], ytr[:2500]
    Xte, yte = Xte[:1000], yte[:1000]
    clients = horizontal_partition(Xtr, ytr, cfg['n_clients'], cfg['seed'])
    
    rng = np.random.default_rng(cfg['seed'])
    gw = rng.normal(0, 0.05, cfg.get('trainable_parameters', 24))
    
    sessions = []
    hs_ms = 0.0
    hs_bytes = 0
    for _ in clients:
        k, t, b = create_session(mode)
        sessions.append(k)
        hs_ms += t
        hs_bytes += b

    history = []
    total_crypto_ms = 0.0
    for rnd in range(cfg['federated_rounds']):
        updates = []
        sizes = []
        round_crypto_ms = 0.0

        # Downlink: Server encrypts and broadcasts global model to each client
        t_down = time.perf_counter()
        received_gw = []
        for cid in range(len(clients)):
            p_down = encrypt_server_broadcast(gw, sessions[cid])
            w_down = decrypt_server_broadcast(p_down, sessions[cid])
            received_gw.append(w_down)
        round_crypto_ms += (time.perf_counter() - t_down) * 1000

        # Uplink: Clients train locally and send encrypted updates
        for cid, (xc, yc) in enumerate(clients):
            yy = 1 - yc if attack == 'label_flip' and cid == cfg['attack_client'] else yc
            w = train_local(
                xc, yy, received_gw[cid].copy(),
                epochs=cfg['local_epochs'],
                batch_size=cfg['batch_size'],
                lr=cfg['learning_rate'],
                seed=cfg['seed'] + rnd + cid
            )
            if attack == 'scale10' and cid == cfg['attack_client']:
                w = scale_weights(w, cfg['scale_attack_factor'])
            
            t_up = time.perf_counter()
            payload = encrypt_client_update(w, sessions[cid])
            recovered_w = decrypt_client_update(payload, sessions[cid])
            round_crypto_ms += (time.perf_counter() - t_up) * 1000
            
            updates.append(recovered_w)
            sizes.append(len(xc))

        total_crypto_ms += round_crypto_ms

        # Server-side Robust Aggregation
        if aggregation == 'fedavg':
            gw = fedavg(updates, sizes)
        elif aggregation == 'median':
            gw = coordinate_median(updates)
        elif aggregation == 'trimmed':
            gw = trimmed_mean(updates, 1)
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")

        p = predict_proba(Xte, gw)
        pred = (p > 0.5).astype(int)
        history.append({
            'round': rnd + 1,
            'accuracy': float(accuracy_score(yte, pred)),
            'f1': float(f1_score(yte, pred, zero_division=0)),
            'crypto_ms': round_crypto_ms
        })
        print(f"Round {rnd+1}/{cfg['federated_rounds']} [{mode.upper()} - {aggregation} - {attack}]: Acc={history[-1]['accuracy']*100:.2f}%, F1={history[-1]['f1']:.4f}")

    pred = (predict_proba(Xte, gw) > 0.5).astype(int)
    final = {
        'mode': mode.upper(),
        'aggregation': aggregation,
        'attack': attack,
        'accuracy': float(accuracy_score(yte, pred)),
        'f1': float(f1_score(yte, pred, zero_division=0)),
        'precision': float(precision_score(yte, pred, zero_division=0)),
        'recall': float(recall_score(yte, pred, zero_division=0)),
        'handshake_bytes': hs_bytes,
        'handshake_ms': round(hs_ms, 2),
        'avg_crypto_ms_per_round': round(total_crypto_ms / cfg['federated_rounds'], 2)
    }
    return final, history

if __name__ == '__main__':
    rows = []
    scenarios = [
        ('clean', 'fedavg', 'hybrid'),
        ('label_flip', 'fedavg', 'hybrid'),
        ('label_flip', 'median', 'hybrid'),
        ('label_flip', 'trimmed', 'hybrid'),
        ('scale10', 'fedavg', 'hybrid'),
        ('scale10', 'median', 'hybrid'),
        ('scale10', 'trimmed', 'hybrid')
    ]
    for attack, agg, mode in scenarios:
        final, h = run(attack=attack, aggregation=agg, mode=mode)
        rows.append(final)
        pd.DataFrame(h).to_csv(ROOT / f'results/metrics/history_{mode}_{attack}_{agg}.csv', index=False)
    
    out_csv = ROOT / 'results/metrics/real_qnn_results.csv'
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("\nSaved full experimental benchmark to", out_csv)
