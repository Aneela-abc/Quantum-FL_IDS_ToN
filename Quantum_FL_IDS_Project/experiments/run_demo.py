"""Fast runnable verification using a classical 24-parameter surrogate.
Verifies preprocessing, FL, attacks, robust aggregation, and Hybrid PQC AES-GCM plumbing.
"""
from pathlib import Path
import sys, json, time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.utils.data import make_demo_ids, preprocess, horizontal_partition
from src.federated.aggregation import fedavg, coordinate_median, trimmed_mean
from src.attacks.poisoning import scale_weights
from src.security.secure_channel import (
    create_session,
    encrypt_client_update, decrypt_client_update,
    encrypt_server_broadcast, decrypt_server_broadcast
)

def feats(X):
    return np.stack([X, np.sin(X), np.cos(X), X**2, np.tanh(X), np.ones_like(X)], axis=2)

def prob(X, w):
    z = (feats(X) * w.reshape(1, 4, 6)).sum(axis=(1, 2)) / 8.0
    return 1 / (1 + np.exp(-np.clip(z, -20, 20)))

def train(X, y, w, epochs=4, lr=0.08):
    F = feats(X); W = w.reshape(4, 6).copy()
    for _ in range(epochs):
        p = prob(X, W.ravel())
        err = (p - y)[:, None, None]
        g = (err * F).mean(axis=0)
        W -= lr * g
    return W.ravel()

def run(attack=None, agg='fedavg', mode='hybrid'):
    X, y = make_demo_ids()
    Xtr, Xte, ytr, yte, *_ = preprocess(X, y)
    clients = horizontal_partition(Xtr, ytr, 5)
    rng = np.random.default_rng(42)
    gw = rng.normal(0, 0.03, 24)
    
    # Establish sessions using specified cryptographic mode
    sessions = []
    hs_ms = 0.0
    hs_bytes = 0
    for _ in clients:
        k, t, b = create_session(mode)
        sessions.append(k)
        hs_ms += t
        hs_bytes += b

    hist = []
    for r in range(8):
        upd = []
        sizes = []
        # Downlink: server broadcasts global model
        received_gw = []
        for i in range(len(clients)):
            p_down = encrypt_server_broadcast(gw, sessions[i])
            received_gw.append(decrypt_server_broadcast(p_down, sessions[i]))

        # Uplink: clients train and send encrypted updates
        for i, (xc, yc) in enumerate(clients):
            yy = 1 - yc if attack == 'label_flip' and i == 0 else yc
            w = train(xc, yy, received_gw[i])
            if attack == 'scale10' and i == 0:
                w = scale_weights(w, 10)
            payload = encrypt_client_update(w, sessions[i])
            w2 = decrypt_client_update(payload, sessions[i])
            upd.append(w2)
            sizes.append(len(xc))

        gw = {'fedavg': lambda: fedavg(upd, sizes),
              'median': lambda: coordinate_median(upd),
              'trimmed': lambda: trimmed_mean(upd, 1)}[agg]()
        pred = (prob(Xte, gw) > 0.5).astype(int)
        hist.append({
            'round': r + 1,
            'accuracy': accuracy_score(yte, pred),
            'f1': f1_score(yte, pred)
        })
    return hist, hs_ms, hs_bytes

if __name__ == '__main__':
    out = []
    scenarios = [
        ('clean', 'fedavg', 'hybrid'),
        ('label_flip', 'fedavg', 'hybrid'),
        ('label_flip', 'median', 'hybrid'),
        ('label_flip', 'trimmed', 'hybrid'),
        ('scale10', 'fedavg', 'hybrid'),
        ('scale10', 'median', 'hybrid'),
        ('scale10', 'trimmed', 'hybrid'),
    ]
    for attack, agg, mode in scenarios:
        att_param = None if attack == 'clean' else attack
        h, hs_ms, hs_bytes = run(att_param, agg, mode=mode)
        last = h[-1]
        out.append({
            'mode': mode.upper(),
            'aggregation': agg,
            'attack': attack,
            'test_acc': round(last['accuracy'] * 100, 2),
            'f1': round(last['f1'], 4),
            'hs_ms': round(hs_ms, 2),
            'hs_bytes': hs_bytes
        })
    p = ROOT / 'results/metrics/demo_results.csv'
    df_out = pd.DataFrame(out)
    df_out.to_csv(p, index=False)
    print(df_out.to_string(index=False))
    print('\nSaved', p)
