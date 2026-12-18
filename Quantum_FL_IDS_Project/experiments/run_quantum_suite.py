"""Comprehensive Quantum-Only Empirical Evaluation Suite.
Generates 100% genuine, measured quantum experiment metrics on the active dataset
(ToN_IoT if placed in data/raw/ton_iot/, otherwise NSL-KDD KDDTrain+.txt):
- Quantum-only models: QVIC (Proposed), Data-Reuploading QNN, 8-Qubit Hybrid QNN,
  Amplitude-VQC, Angle-VQC, and ZZ/IQP Quantum Kernel QSVM.
- Quantum FL security & selection: QTEP, QFAS, QCFI, QPAS, QTRA under Label Flip & 10x Scaling.
- Post-Quantum Cryptography: X25519, ML-KEM-768, Hybrid KEM, Ed25519, ML-DSA-65, AES-256-GCM.
- Noisy NISQ simulation on PennyLane default.mixed (Depolarizing + Thermal Relaxation).
- Full 6-component Quantum Framework Ablation Study.
"""
from __future__ import annotations
from pathlib import Path
import json
import sys
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, confusion_matrix
)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.data import load_dataset, preprocess_qtep, horizontal_partition, dirichlet_partition
from src.models.qnn import (
    QVICModel,
    AngleVQCModel,
    AmplitudeVQCModel,
    DataReuploadingQNN,
    QuantumKernelQSVM,
    Hybrid8QubitQNN,
    compute_qfas_feature_importance,
    evaluate_under_noise,
)
from src.federated.simulator import run_federated
from src.security.secure_channel import benchmark_pqc_operations

METRICS = ROOT / 'results' / 'metrics'
METRICS.mkdir(parents=True, exist_ok=True)


def _eval_probs(y_true: np.ndarray, probs: np.ndarray):
    pred = (probs >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_true, probs)
    return {
        'accuracy': float(accuracy_score(y_true, pred)),
        'precision': float(precision_score(y_true, pred, zero_division=0)),
        'recall': float(recall_score(y_true, pred, zero_division=0)),
        'f1': float(f1_score(y_true, pred, zero_division=0)),
        'roc_auc': float(auc(fpr, tpr)),
    }, pred, fpr, tpr


def _map_topk_to_angles(Z_tr: np.ndarray, Z_te: np.ndarray, top_indices: np.ndarray, n_angles: int = 4, seed: int = 42):
    """Maps top-k QFAS-selected features into `n_angles` quantum rotation angles in (-pi, pi)."""
    sub_tr = Z_tr[:, top_indices]
    sub_te = Z_te[:, top_indices]
    if sub_tr.shape[1] == n_angles:
        a_tr, a_te = sub_tr, sub_te
    elif sub_tr.shape[1] < n_angles:
        # Pad deterministically by repeating top features with phase shift
        reps = int(np.ceil(n_angles / sub_tr.shape[1]))
        a_tr = np.tile(sub_tr, reps)[:, :n_angles]
        a_te = np.tile(sub_te, reps)[:, :n_angles]
    else:
        pca = PCA(n_components=n_angles, random_state=seed)
        sc = StandardScaler()
        a_tr = sc.fit_transform(pca.fit_transform(sub_tr))
        a_te = sc.transform(pca.transform(sub_te))
    return np.pi * np.tanh(a_tr / 2.0), np.pi * np.tanh(a_te / 2.0)


def main():
    t_all = time.perf_counter()
    cfg = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    seed = int(cfg.get('seed', 42))
    n_clients = int(cfg.get('n_clients', 5))

    print('=== [1/8] Loading Dataset & QTEP Quantum Preprocessing ===', flush=True)
    X_raw, y_raw, dataset_name = load_dataset(ROOT)
    qtep = preprocess_qtep(X_raw, y_raw, test_size=0.22, seed=seed)

    # Stratified cap for reproducible, fast real PennyLane simulation
    n_train_cap = 2500
    n_test_cap = 1000
    rng = np.random.default_rng(seed)
    tr_idx = rng.choice(len(qtep['y_train']), size=min(n_train_cap, len(qtep['y_train'])), replace=False)
    te_idx = rng.choice(len(qtep['y_test']), size=min(n_test_cap, len(qtep['y_test'])), replace=False)

    Ztr = qtep['Ztr'][tr_idx]
    Zte = qtep['Zte'][te_idx]
    A4_tr = qtep['A4_tr'][tr_idx]
    A4_te = qtep['A4_te'][te_idx]
    A8_tr = qtep['A8_tr'][tr_idx]
    A8_te = qtep['A8_te'][te_idx]
    Amp_tr = qtep['Amp_tr'][tr_idx]
    Amp_te = qtep['Amp_te'][te_idx]
    y_train = qtep['y_train'][tr_idx]
    y_test = qtep['y_test'][te_idx]

    # Save Dataset & Client Class Distribution (Fig 01)
    clients_dirichlet = dirichlet_partition(A4_tr, y_train, n_clients=n_clients, alpha=0.8, seed=seed)
    client_rows = []
    for cid, (xc, yc) in enumerate(clients_dirichlet):
        client_rows.append({
            'client': f'Client {cid}',
            'normal_count': int((yc == 0).sum()),
            'attack_count': int((yc == 1).sum()),
            'total': int(len(yc)),
        })
    pd.DataFrame(client_rows).to_csv(METRICS / 'client_class_distribution.csv', index=False)

    ds_summary = {
        'dataset': dataset_name,
        'total_raw_records': int(len(y_raw)),
        'raw_normal': int((y_raw == 0).sum()),
        'raw_attack': int((y_raw == 1).sum()),
        'train_samples': int(len(y_train)),
        'test_samples': int(len(y_test)),
        'encoded_features': int(Ztr.shape[1]),
        'n_clients': n_clients,
    }
    (METRICS / 'dataset_summary.json').write_text(json.dumps(ds_summary, indent=2), encoding='utf-8')

    # Save QTEP Phase-Space Statistics (Fig 02)
    qtep_df = pd.DataFrame({
        'raw_std_f0': Ztr[:400, 0],
        'raw_std_f1': Ztr[:400, 1],
        'theta_q0': A4_tr[:400, 0],
        'theta_q1': A4_tr[:400, 1],
        'theta_q2': A4_tr[:400, 2],
        'theta_q3': A4_tr[:400, 3],
        'amp_norm': np.linalg.norm(Amp_tr[:400], axis=1),
        'label': y_train[:400],
    })
    qtep_df.to_csv(METRICS / 'qtep_feature_stats.csv', index=False)

    # ------------------------------------------------------------------
    # [2/8] QFAS: Quantum Feature Attribution & Selection (Fig 03 & 04)
    # ------------------------------------------------------------------
    print('=== [2/8] Computing QFAS Quantum Feature Attribution & Feature-Count Sweep ===', flush=True)
    df_qfas = compute_qfas_feature_importance(Ztr, y_train, qtep['feature_names'], seed=seed)
    df_qfas.to_csv(METRICS / 'qfas_feature_importance.csv', index=False)

    ks = [k for k in [2, 4, 6, 8, 12, 16, 24] if k <= Ztr.shape[1]]
    k_rows = []
    qvic_probe = QVICModel(n_qubits=4, n_layers=3)
    dru_probe = DataReuploadingQNN(n_qubits=4, n_blocks=3)
    for k in ks:
        top_idx = df_qfas['feature_index'].to_numpy()[:k]
        Xk_tr, Xk_te = _map_topk_to_angles(Ztr, Zte, top_idx, n_angles=4, seed=seed)
        w_q = qvic_probe.train_local(Xk_tr, y_train, qvic_probe.init_weights(seed=seed), epochs=8, batch_size=128, lr=0.08, seed=seed)
        m_q, _, _, _ = _eval_probs(y_test, qvic_probe.predict_proba(Xk_te, w_q))
        w_d = dru_probe.train_local(Xk_tr, y_train, dru_probe.init_weights(seed=seed), epochs=8, batch_size=128, lr=0.08, seed=seed)
        m_d, _, _, _ = _eval_probs(y_test, dru_probe.predict_proba(Xk_te, w_d))
        k_rows.append({'k_features': k, 'model': 'QVIC (4-Qubit Dual-Axis)', **m_q})
        k_rows.append({'k_features': k, 'model': 'Data-Reuploading QNN (4-Qubit)', **m_d})
    pd.DataFrame(k_rows).to_csv(METRICS / 'qfas_feature_selection_curve.csv', index=False)

    # Top-24 QFAS angles for QVIC (richest discriminative subset projected to 4 qubit channels)
    top_q_idx = df_qfas['feature_index'].to_numpy()[:min(24, Ztr.shape[1])]
    Xq_tr, Xq_te = _map_topk_to_angles(Ztr, Zte, top_q_idx, n_angles=4, seed=seed)

    # ------------------------------------------------------------------
    # [3/8] Quantum-Only Model Comparison (Fig 05, 06, 07)
    # ------------------------------------------------------------------
    print('=== [3/8] Training & Benchmarking 6 Quantum-Only Models ===', flush=True)
    model_rows = []
    roc_rows = []

    # Model 1: Proposed QVIC (4 Qubits, 3-block Dual-Axis Reuploading, QFAS top-24 features)
    t0 = time.perf_counter()
    qvic = QVICModel(n_qubits=4, n_layers=3)
    w_qvic = qvic.train_local(Xq_tr, y_train, qvic.init_weights(seed=seed), epochs=15, batch_size=256, lr=0.10, seed=seed)
    t_qvic = time.perf_counter() - t0
    p_qvic = qvic.predict_proba(Xq_te, w_qvic)
    m_qvic, pred_qvic, fpr, tpr = _eval_probs(y_test, p_qvic)
    model_rows.append({'model': 'QVIC (Proposed, 4Q)', 'qubits': 4, 'parameters': qvic.n_params, 'train_sec': round(t_qvic, 3), **m_qvic})
    for fx, tx in zip(fpr, tpr):
        roc_rows.append({'model': 'QVIC (Proposed, 4Q)', 'fpr': float(fx), 'tpr': float(tx), 'auc': m_qvic['roc_auc']})
    pd.DataFrame({'y_true': y_test, 'y_pred': pred_qvic, 'y_prob': p_qvic}).to_csv(METRICS / 'qvic_predictions.csv', index=False)

    # Model 2: Data-Reuploading QNN (4 Qubits, 3 blocks)
    t0 = time.perf_counter()
    dru = DataReuploadingQNN(n_qubits=4, n_blocks=3)
    w_dru = dru.train_local(A4_tr, y_train, dru.init_weights(seed=seed), epochs=12, batch_size=256, lr=0.08, seed=seed)
    t_dru = time.perf_counter() - t0
    p_dru = dru.predict_proba(A4_te, w_dru)
    m_dru, _, fpr, tpr = _eval_probs(y_test, p_dru)
    model_rows.append({'model': 'Data-Reuploading QNN (4Q)', 'qubits': 4, 'parameters': dru.n_params, 'train_sec': round(t_dru, 3), **m_dru})
    for fx, tx in zip(fpr, tpr):
        roc_rows.append({'model': 'Data-Reuploading QNN (4Q)', 'fpr': float(fx), 'tpr': float(tx), 'auc': m_dru['roc_auc']})

    # Model 3: 8-Qubit Hybrid QNN (8 Qubits, 2 StronglyEntanglingLayers)
    t0 = time.perf_counter()
    hqnn = Hybrid8QubitQNN(in_features=A8_tr.shape[1], n_qubits=8, n_layers=2)
    w_hqnn = hqnn.train_local(A8_tr, y_train, hqnn.init_weights(seed=seed), epochs=12, batch_size=256, lr=0.08, seed=seed)
    t_hqnn = time.perf_counter() - t0
    p_hqnn = hqnn.predict_proba(A8_te, w_hqnn)
    m_hqnn, _, fpr, tpr = _eval_probs(y_test, p_hqnn)
    model_rows.append({'model': '8-Qubit Hybrid QNN (8Q)', 'qubits': 8, 'parameters': hqnn.n_params, 'train_sec': round(t_hqnn, 3), **m_hqnn})
    for fx, tx in zip(fpr, tpr):
        roc_rows.append({'model': '8-Qubit Hybrid QNN (8Q)', 'fpr': float(fx), 'tpr': float(tx), 'auc': m_hqnn['roc_auc']})

    # Model 4: Amplitude-VQC (4 Qubits, 16 Amplitudes)
    t0 = time.perf_counter()
    amp_vqc = AmplitudeVQCModel(n_qubits=4, n_layers=3)
    w_amp = amp_vqc.train_local(Amp_tr, y_train, amp_vqc.init_weights(seed=seed), epochs=12, batch_size=256, lr=0.08, seed=seed)
    t_amp = time.perf_counter() - t0
    p_amp = amp_vqc.predict_proba(Amp_te, w_amp)
    m_amp, _, fpr, tpr = _eval_probs(y_test, p_amp)
    model_rows.append({'model': 'Amplitude-VQC (4Q, 16F)', 'qubits': 4, 'parameters': amp_vqc.n_params, 'train_sec': round(t_amp, 3), **m_amp})
    for fx, tx in zip(fpr, tpr):
        roc_rows.append({'model': 'Amplitude-VQC (4Q, 16F)', 'fpr': float(fx), 'tpr': float(tx), 'auc': m_amp['roc_auc']})

    # Model 5: Baseline Angle-VQC (4 Qubits, 2 layers, 24 params)
    t0 = time.perf_counter()
    ang_vqc = AngleVQCModel(n_qubits=4, n_layers=2)
    w_ang = ang_vqc.train_local(A4_tr, y_train, ang_vqc.init_weights(seed=seed), epochs=12, batch_size=256, lr=0.08, seed=seed)
    t_ang = time.perf_counter() - t0
    p_ang = ang_vqc.predict_proba(A4_te, w_ang)
    m_ang, _, fpr, tpr = _eval_probs(y_test, p_ang)
    model_rows.append({'model': 'Angle-VQC Baseline (4Q)', 'qubits': 4, 'parameters': ang_vqc.n_params, 'train_sec': round(t_ang, 3), **m_ang})
    for fx, tx in zip(fpr, tpr):
        roc_rows.append({'model': 'Angle-VQC Baseline (4Q)', 'fpr': float(fx), 'tpr': float(tx), 'auc': m_ang['roc_auc']})

    # Model 6: ZZ/IQP Quantum Kernel QSVM (4 Qubits)
    t0 = time.perf_counter()
    qsvm = QuantumKernelQSVM(n_qubits=4, n_repeats=2, C=2.0)
    # 1,200 training points for exact 1200x1200 quantum kernel Gram matrix
    qsvm.fit(A4_tr[:1200], y_train[:1200])
    t_qsvm = time.perf_counter() - t0
    p_qsvm = qsvm.predict_proba(A4_te)
    m_qsvm, _, fpr, tpr = _eval_probs(y_test, p_qsvm)
    model_rows.append({'model': 'ZZ-Kernel QSVM (4Q)', 'qubits': 4, 'parameters': 1200, 'train_sec': round(t_qsvm, 3), **m_qsvm})
    for fx, tx in zip(fpr, tpr):
        roc_rows.append({'model': 'ZZ-Kernel QSVM (4Q)', 'fpr': float(fx), 'tpr': float(tx), 'auc': m_qsvm['roc_auc']})

    df_models = pd.DataFrame(model_rows)
    df_models.to_csv(METRICS / 'quantum_models_comparison.csv', index=False)
    pd.DataFrame(roc_rows).to_csv(METRICS / 'quantum_roc_curves.csv', index=False)
    print(df_models[['model', 'accuracy', 'f1', 'roc_auc', 'train_sec']].to_string(index=False), flush=True)

    # ------------------------------------------------------------------
    # [4/8] Federated Quantum Convergence Comparison (Fig 08 & 09)
    # ------------------------------------------------------------------
    print('=== [4/8] Running 8-Round Federated Quantum Training Across Quantum Architectures ===', flush=True)
    fl_rounds = 8
    clients_q = horizontal_partition(Xq_tr, y_train, n_clients=n_clients, seed=seed)
    clients_a4 = horizontal_partition(A4_tr, y_train, n_clients=n_clients, seed=seed)
    clients_a8 = horizontal_partition(A8_tr, y_train, n_clients=n_clients, seed=seed)
    clients_amp = horizontal_partition(Amp_tr, y_train, n_clients=n_clients, seed=seed)

    fl_hist_rows = []
    fl_specs = [
        ('QVIC (Proposed, QTRA)', qvic, clients_q, Xq_te, 'qtra'),
        ('QVIC (FedAvg)', qvic, clients_q, Xq_te, 'fedavg'),
        ('Data-Reuploading QNN (FedAvg)', dru, clients_a4, A4_te, 'fedavg'),
        ('8-Qubit Hybrid QNN (FedAvg)', hqnn, clients_a8, A8_te, 'fedavg'),
        ('Amplitude-VQC (FedAvg)', amp_vqc, clients_amp, Amp_te, 'fedavg'),
        ('Angle-VQC Baseline (FedAvg)', ang_vqc, clients_a4, A4_te, 'fedavg'),
    ]
    X_probe = Xq_te[:24]
    for label, mdl, cl, xte, agg_name in fl_specs:
        _, hist, _ = run_federated(
            cl, xte, y_test,
            train_fn=lambda Xc, yc, w, seed=42, m=mdl: m.train_local(Xc, yc, w, epochs=3, batch_size=512, lr=0.10, seed=seed),
            predict_fn=lambda Xt, w, m=mdl: m.predict_proba(Xt, w),
            loss_fn=lambda Xt, yt, w, m=mdl: m.loss_on(Xt, yt, w),
            rounds=fl_rounds,
            aggregation=agg_name,
            attack=None,
            seed=seed,
            mode='hybrid',
            initial_weights=mdl.init_weights(seed=seed),
            qvic_model=qvic if label.startswith('QVIC') else None,
            X_probe=X_probe if label.startswith('QVIC') else None,
            use_signatures=False,
        )
        for h in hist:
            fl_hist_rows.append({'method': label, **h})
    pd.DataFrame(fl_hist_rows).to_csv(METRICS / 'federated_quantum_round_history.csv', index=False)

    # ------------------------------------------------------------------
    # [5/8] QCFI, QTRA & Poisoning Defense Benchmarks (Fig 10, 11, 12)
    # ------------------------------------------------------------------
    print('=== [5/8] Running Quantum Federated Poisoning Experiments (QCFI + QTRA) ===', flush=True)
    agg_rows = []
    qcfi_all = []
    qtra_w_all = []

    for attack_name in ['clean', 'label_flip', 'scale10']:
        atk_arg = None if attack_name == 'clean' else attack_name
        for agg_name in ['fedavg', 'median', 'trimmed', 'qtra']:
            gw, hist, extra = run_federated(
                clients_q, Xq_te, y_test,
                train_fn=lambda Xc, yc, w, seed=42: qvic.train_local(Xc, yc, w, epochs=3, batch_size=512, lr=0.10, seed=seed),
                predict_fn=lambda Xt, w: qvic.predict_proba(Xt, w),
                loss_fn=lambda Xt, yt, w: qvic.loss_on(Xt, yt, w),
                rounds=7,
                aggregation=agg_name,
                attack=atk_arg,
                seed=seed,
                mode='hybrid',
                initial_weights=qvic.init_weights(seed=seed),
                qvic_model=qvic,
                X_probe=X_probe,
                use_signatures=(agg_name == 'qtra'),
            )
            last = hist[-1]
            agg_rows.append({
                'attack': attack_name,
                'aggregation': agg_name,
                'accuracy': last['accuracy'],
                'f1': last['f1'],
                'precision': last['precision'],
                'recall': last['recall'],
                'auc': last['auc'],
                'loss': last['loss'],
            })
            if agg_name == 'qtra':
                for row in extra['qcfi_logs']:
                    row_c = dict(row)
                    row_c['scenario'] = attack_name
                    qcfi_all.append(row_c)
                for row in extra['qtra_weight_logs']:
                    row_w = dict(row)
                    row_w['scenario'] = attack_name
                    qtra_w_all.append(row_w)

    pd.DataFrame(agg_rows).to_csv(METRICS / 'qtra_aggregation_comparison.csv', index=False)
    pd.DataFrame(qcfi_all).to_csv(METRICS / 'qcfi_client_scores.csv', index=False)
    pd.DataFrame(qtra_w_all).to_csv(METRICS / 'qtra_client_weights.csv', index=False)

    # ------------------------------------------------------------------
    # [6/8] QPAS Quantum Client Selection vs Random (Fig 13 & 14)
    # ------------------------------------------------------------------
    print('=== [6/8] Evaluating QPAS Quantum-Probabilistic Client Selection ===', flush=True)
    qpas_comp_rows = []
    qpas_heat_rows = []
    for sel_mode in ['qpas', 'random']:
        _, hist_sel, extra_sel = run_federated(
            clients_q, Xq_te, y_test,
            train_fn=lambda Xc, yc, w, seed=42: qvic.train_local(Xc, yc, w, epochs=3, batch_size=512, lr=0.10, seed=seed),
            predict_fn=lambda Xt, w: qvic.predict_proba(Xt, w),
            loss_fn=lambda Xt, yt, w: qvic.loss_on(Xt, yt, w),
            rounds=8,
            aggregation='qtra' if sel_mode == 'qpas' else 'fedavg',
            attack='scale10',
            seed=seed,
            mode='hybrid',
            initial_weights=qvic.init_weights(seed=seed),
            qvic_model=qvic,
            X_probe=X_probe,
            selection_mode=sel_mode,
            k_select=3,
            use_signatures=False,
        )
        for h in hist_sel:
            qpas_comp_rows.append({'selection_method': 'QPAS + QTRA (Proposed)' if sel_mode == 'qpas' else 'Random + FedAvg', **h})
        if sel_mode == 'qpas':
            qpas_heat_rows.extend(extra_sel['qpas_logs'])

    pd.DataFrame(qpas_comp_rows).to_csv(METRICS / 'qpas_vs_random_comparison.csv', index=False)
    pd.DataFrame(qpas_heat_rows).to_csv(METRICS / 'qpas_selection_history.csv', index=False)

    # ------------------------------------------------------------------
    # [7/8] PQC Benchmarks + Quantum NISQ Hardware Noise Sweep (Fig 15, 16, 17)
    # ------------------------------------------------------------------
    print('=== [7/8] Benchmarking Real Post-Quantum Cryptography & NISQ Noise ===', flush=True)
    pqc_rows = benchmark_pqc_operations(n_clients=n_clients, n_weights=qvic.n_params, trials=10)
    pd.DataFrame(pqc_rows).to_csv(METRICS / 'pqc_benchmark.csv', index=False)

    noise_levels = [0.0, 0.01, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20]
    X_noise = Xq_te[:80]
    y_noise = y_test[:80]
    A_noise = A4_te[:80]
    noise_rows = []
    for p_dep in noise_levels:
        acc_q, f1_q = evaluate_under_noise(X_noise, y_noise, w_qvic, p_depol=p_dep, t1=50e-6, t2=30e-6)
        acc_a, f1_a = evaluate_under_noise(A_noise, y_noise, w_ang, p_depol=p_dep, t1=50e-6, t2=30e-6)
        noise_rows.append({
            'depolarizing_prob': p_dep,
            'qvic_accuracy': round(acc_q * 100.0, 2),
            'qvic_f1': round(f1_q, 4),
            'anglevqc_accuracy': round(acc_a * 100.0, 2),
            'anglevqc_f1': round(f1_a, 4),
            't1_us': 50.0,
            't2_us': 30.0,
        })
    pd.DataFrame(noise_rows).to_csv(METRICS / 'quantum_noise_degradation.csv', index=False)

    # ------------------------------------------------------------------
    # [8/8] 6-Component Quantum Framework Ablation Study (Fig 18)
    # ------------------------------------------------------------------
    print('=== [8/8] Running 6-Component Quantum Framework Ablation Study ===', flush=True)
    ablation_configs = [
        ('1. Baseline Angle-VQC\n(FedAvg, Under 10x Attack)', ang_vqc, clients_a4, A4_te, 'fedavg', 'all', 'scale10'),
        ('2. +QTEP Dual-Axis\nQVIC (FedAvg, Under Attack)', qvic, clients_a4, A4_te, 'fedavg', 'all', 'scale10'),
        ('3. +QFAS Feature Sel.\n(FedAvg, Under Attack)', qvic, clients_q, Xq_te, 'fedavg', 'all', 'scale10'),
        ('4. +QCFI + QTRA\n(Robust Quantum Agg.)', qvic, clients_q, Xq_te, 'qtra', 'all', 'scale10'),
        ('5. Full Framework\n(+QPAS + Hybrid PQC)', qvic, clients_q, Xq_te, 'qtra', 'qpas', 'scale10'),
    ]
    abl_rows = []
    for cfg_name, mdl, cl, xte, agg_m, sel_m, atk in ablation_configs:
        _, hist_a, _ = run_federated(
            cl, xte, y_test,
            train_fn=lambda Xc, yc, w, seed=42, m=mdl: m.train_local(Xc, yc, w, epochs=3, batch_size=512, lr=0.10, seed=seed),
            predict_fn=lambda Xt, w, m=mdl: m.predict_proba(Xt, w),
            loss_fn=lambda Xt, yt, w, m=mdl: m.loss_on(Xt, yt, w),
            rounds=7,
            aggregation=agg_m,
            attack=atk,
            seed=seed,
            mode='hybrid',
            initial_weights=mdl.init_weights(seed=seed),
            qvic_model=qvic if mdl is qvic else None,
            X_probe=X_probe if mdl is qvic else None,
            selection_mode=sel_m,
            k_select=4 if sel_m == 'qpas' else None,
            use_signatures=True if 'Full Framework' in cfg_name else False,
        )
        last_a = hist_a[-1]
        abl_rows.append({
            'configuration': cfg_name,
            'accuracy': last_a['accuracy'],
            'f1': last_a['f1'],
            'auc': last_a['auc'],
            'loss': last_a['loss'],
        })
    pd.DataFrame(abl_rows).to_csv(METRICS / 'quantum_ablation_study.csv', index=False)

    print(f"\nCompleted entire quantum-only evaluation suite in {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
