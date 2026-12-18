"""Generates ALL 18 Quantum-Only Output Figures (PNG + SVG) from Genuine Experiment Logs.
If required metric CSVs are missing (or --run is passed), runs experiments/run_quantum_suite.py first.
Every classifier, feature selector, aggregator, fidelity check, and security benchmark is Quantum-based.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import subprocess
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / 'results' / 'metrics'
OUT = ROOT / 'results' / 'graphs'
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 12.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10.5,
    'axes.labelweight': 'bold',
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

REQUIRED_CSVS = [
    'dataset_summary.json',
    'client_class_distribution.csv',
    'qtep_feature_stats.csv',
    'qfas_feature_importance.csv',
    'qfas_feature_selection_curve.csv',
    'quantum_models_comparison.csv',
    'quantum_roc_curves.csv',
    'qvic_predictions.csv',
    'federated_quantum_round_history.csv',
    'qcfi_client_scores.csv',
    'qtra_client_weights.csv',
    'qtra_aggregation_comparison.csv',
    'qpas_selection_history.csv',
    'qpas_vs_random_comparison.csv',
    'pqc_benchmark.csv',
    'quantum_noise_degradation.csv',
    'quantum_ablation_study.csv',
]


def _save(fig, stem: str):
    fig.tight_layout()
    fig.savefig(OUT / f'{stem}.png')
    fig.savefig(OUT / f'{stem}.svg')
    plt.close(fig)


def ensure_metrics(force_run: bool = False):
    missing = [f for f in REQUIRED_CSVS if not (METRICS / f).exists()]
    if force_run or missing:
        print('Running genuine quantum experiment suite to generate metrics...', flush=True)
        subprocess.run([sys.executable, str(ROOT / 'experiments' / 'run_quantum_suite.py')], check=True)


def generate_figures():
    ds_info = json.loads((METRICS / 'dataset_summary.json').read_text(encoding='utf-8'))
    ds_name = ds_info['dataset']

    # Clean stale legacy files so results/graphs/ clearly presents the 18 quantum figures
    for old_pat in ['fig[1-9]_*.png', 'fig[1-9]_*.svg', 'MISSING_EXPERIMENTS.txt']:
        for p in OUT.glob(old_pat):
            p.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Figure 1: Dataset Class Distribution & Non-IID Federated Client Split
    # ------------------------------------------------------------------
    df_cl = pd.read_csv(METRICS / 'client_class_distribution.csv')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    bars = ax1.bar(['Normal (0)', 'Attack (1)'], [ds_info['raw_normal'], ds_info['raw_attack']],
                   color=['#0ea5e9', '#ef4444'], edgecolor='black', width=0.5)
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + max(ds_info['raw_normal'], ds_info['raw_attack']) * 0.015,
                 f"{int(b.get_height()):,}", ha='center', va='bottom', fontweight='bold')
    ax1.set_title(f'(a) {ds_name} Overall Class Distribution')
    ax1.set_ylabel('Total Records')
    ax1.grid(axis='y', linestyle='--', alpha=0.4)

    x = np.arange(len(df_cl))
    w = 0.36
    ax2.bar(x - w / 2, df_cl['normal_count'], w, label='Normal', color='#0284c7', edgecolor='black')
    ax2.bar(x + w / 2, df_cl['attack_count'], w, label='Attack', color='#dc2626', edgecolor='black')
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_cl['client'])
    ax2.set_ylabel('Samples per Quantum FL Node')
    ax2.set_title('(b) Federated Client Partition (Dirichlet Non-IID)')
    ax2.legend()
    ax2.grid(axis='y', linestyle='--', alpha=0.4)
    fig.suptitle(f'Figure 1: {ds_name} Class Distribution & Quantum Federated Client Allocation', fontsize=13, fontweight='bold', y=1.02)
    _save(fig, 'fig01_dataset_class_distribution')

    # ------------------------------------------------------------------
    # Figure 2: QTEP Quantum Telemetry Encoding & Phase-Space Mapping
    # ------------------------------------------------------------------
    df_qtep = pd.read_csv(METRICS / 'qtep_feature_stats.csv')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax1.hist(np.clip(df_qtep['raw_std_f0'], -4, 4), bins=28, alpha=0.6, color='#64748b', label='Standardized Feature z0', edgecolor='black')
    ax1.hist(df_qtep['theta_q0'], bins=28, alpha=0.7, color='#7c3aed', label=r'Quantum Angle $\theta_0 = \pi \tanh(z_0/2)$', edgecolor='black')
    ax1.axvline(-np.pi, color='#dc2626', linestyle='--', lw=1.2, label=r'$\pm\pi$ Bloch Bounds')
    ax1.axvline(np.pi, color='#dc2626', linestyle='--', lw=1.2)
    ax1.set_title('(a) QTEP Angle-Embedding Phase Compression')
    ax1.set_xlabel('Feature / Rotation Angle Value (rad)')
    ax1.set_ylabel('Sample Frequency')
    ax1.legend(fontsize=8.5)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)

    norm_mask = df_qtep['label'] == 0
    atk_mask = df_qtep['label'] == 1
    ax2.scatter(df_qtep.loc[norm_mask, 'theta_q0'], df_qtep.loc[norm_mask, 'theta_q1'],
                alpha=0.65, s=22, color='#0ea5e9', label='Normal Traffic State')
    ax2.scatter(df_qtep.loc[atk_mask, 'theta_q0'], df_qtep.loc[atk_mask, 'theta_q1'],
                alpha=0.65, s=22, color='#e11d48', label='Attack Traffic State')
    ax2.set_title(r'(b) Quantum Hilbert Angle Space ($\theta_0$ vs $\theta_1$)')
    ax2.set_xlabel(r'Qubit-0 Rotation $\theta_0$ (rad)')
    ax2.set_ylabel(r'Qubit-1 Rotation $\theta_1$ (rad)')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.4)
    fig.suptitle(f'Figure 2: QTEP Quantum Telemetry Preprocessing & Angle Mapping ({ds_name})', fontsize=13, fontweight='bold', y=1.02)
    _save(fig, 'fig02_qtep_quantum_preprocessing')

    # ------------------------------------------------------------------
    # Figure 3: QFAS Quantum Feature Attribution Ranking
    # ------------------------------------------------------------------
    df_qfas = pd.read_csv(METRICS / 'qfas_feature_importance.csv').head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    colors = plt.cm.viridis(np.linspace(0.25, 0.9, len(df_qfas)))
    bars = ax.barh(df_qfas['feature_name'], df_qfas['qfas_importance'], color=colors, edgecolor='black', linewidth=0.7)
    for b in bars:
        ax.text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va='center', fontsize=8.5)
    ax.set_xlim(0, df_qfas['qfas_importance'].max() * 1.15)
    ax.set_xlabel('QFAS Quantum Score (Bloch Separability + Pauli-Z Gradient Sensitivity)')
    ax.set_title(f'Figure 3: QFAS Top-15 Quantum Feature Attribution Ranking ({ds_name})')
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    _save(fig, 'fig03_qfas_feature_importance')

    # ------------------------------------------------------------------
    # Figure 4: QFAS Feature-Count Performance (Quantum Models Only)
    # ------------------------------------------------------------------
    df_k = pd.read_csv(METRICS / 'qfas_feature_selection_curve.csv')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    styles = {'QVIC (4-Qubit Dual-Axis)': ('o-', '#7c3aed'), 'Data-Reuploading QNN (4-Qubit)': ('s--', '#0d9488')}
    for mdl_name, grp in df_k.groupby('model'):
        mk, col = styles.get(mdl_name, ('^-', '#2563eb'))
        ax1.plot(grp['k_features'], grp['accuracy'] * 100, mk, color=col, lw=2.2, markersize=7, label=mdl_name)
        ax2.plot(grp['k_features'], grp['f1'], mk, color=col, lw=2.2, markersize=7, label=mdl_name)
    ax1.set_title('(a) Quantum Test Accuracy vs Top-k QFAS Features')
    ax1.set_xlabel('Top-k QFAS Selected Features')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim(50, 102)
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.4)

    ax2.set_title('(b) Quantum F1-Score vs Top-k QFAS Features')
    ax2.set_xlabel('Top-k QFAS Selected Features')
    ax2.set_ylabel('F1-Score')
    ax2.set_ylim(0.5, 1.02)
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.4)
    fig.suptitle('Figure 4: Quantum Classifier Performance Across QFAS Feature Subset Sizes', fontsize=13, fontweight='bold', y=1.02)
    _save(fig, 'fig04_qfas_feature_selection_performance')

    # ------------------------------------------------------------------
    # Figure 5: Quantum-Only Classifier Comparison (6 Quantum Models)
    # ------------------------------------------------------------------
    df_m = pd.read_csv(METRICS / 'quantum_models_comparison.csv')
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    metrics_cols = ['accuracy', 'precision', 'recall', 'f1']
    m_colors = ['#7c3aed', '#0284c7', '#0d9488', '#d97706']
    xx = np.arange(len(df_m))
    w = 0.19
    for j, (col_name, c_hex) in enumerate(zip(metrics_cols, m_colors)):
        vals = df_m[col_name] * 100.0
        bars = ax.bar(xx + (j - 1.5) * w, vals, w, label=col_name.capitalize(), color=c_hex, edgecolor='black', linewidth=0.6)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}", ha='center', va='bottom', fontsize=7.5, rotation=90)
    ax.set_xticks(xx)
    ax.set_xticklabels(df_m['model'], rotation=15, ha='right', fontweight='bold')
    ax.set_ylim(40, 108)
    ax.set_ylabel('Score (%)')
    ax.set_title(f'Figure 5: Quantum-Only Model Comparison on {ds_name} (QVIC vs 5 Quantum Architectures)')
    ax.legend(ncol=4, loc='lower right')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    _save(fig, 'fig05_quantum_classifier_comparison')

    # ------------------------------------------------------------------
    # Figure 6: Quantum-Only ROC Curves
    # ------------------------------------------------------------------
    df_roc = pd.read_csv(METRICS / 'quantum_roc_curves.csv')
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = ['#7c3aed', '#0d9488', '#2563eb', '#d97706', '#dc2626', '#4b5563']
    for (mdl_name, grp), col in zip(df_roc.groupby('model', sort=False), palette):
        area = grp['auc'].iloc[0]
        lw = 2.6 if 'QVIC' in mdl_name else 1.8
        ax.plot(grp['fpr'], grp['tpr'], color=col, lw=lw, label=f"{mdl_name} (AUC = {area:.4f})")
    ax.plot([0, 1], [0, 1], '--', color='gray', lw=1.2, label='Random Quantum Guess (AUC = 0.5000)')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'Figure 6: Quantum-Only ROC Curves Across 6 Quantum Classifiers ({ds_name})')
    ax.legend(loc='lower right', framealpha=0.95)
    ax.grid(True, linestyle='--', alpha=0.4)
    _save(fig, 'fig06_quantum_roc_curves')

    # ------------------------------------------------------------------
    # Figure 7: QVIC Held-Out Confusion Matrix
    # ------------------------------------------------------------------
    df_pred = pd.read_csv(METRICS / 'qvic_predictions.csv')
    cm = confusion_matrix(df_pred['y_true'], df_pred['y_pred'], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    disp = ConfusionMatrixDisplay(cm, display_labels=['Normal (0)', 'Attack (1)'])
    disp.plot(ax=ax, cmap='Purples', values_format='d', colorbar=True)
    acc_qvic = (df_pred['y_true'] == df_pred['y_pred']).mean() * 100.0
    ax.set_title(f'Figure 7: Proposed 4-Qubit QVIC Confusion Matrix\n({ds_name}, Acc = {acc_qvic:.2f}%)', fontsize=11.5, pad=12)
    _save(fig, 'fig07_qvic_confusion_matrix')

    # ------------------------------------------------------------------
    # Figure 8: Federated Quantum Global Accuracy Across Rounds
    # ------------------------------------------------------------------
    df_fl = pd.read_csv(METRICS / 'federated_quantum_round_history.csv')
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    fl_palette = ['#7c3aed', '#2563eb', '#0d9488', '#d97706', '#dc2626', '#475569']
    markers = ['o', 's', '^', 'D', 'v', 'P']
    for (mname, grp), col, mk in zip(df_fl.groupby('method', sort=False), fl_palette, markers):
        ax.plot(grp['round'], grp['accuracy'] * 100.0, marker=mk, color=col, lw=2.2 if 'QVIC' in mname else 1.7,
                markersize=6, label=mname)
    ax.set_xlabel('Federated Communication Round')
    ax.set_ylabel('Global Test Accuracy (%)')
    ax.set_title(f'Figure 8: Federated Quantum Global Accuracy Across 10 Rounds ({ds_name})')
    ax.set_xticks(sorted(df_fl['round'].unique()))
    ax.legend(loc='lower right', framealpha=0.95)
    ax.grid(True, linestyle='--', alpha=0.4)
    _save(fig, 'fig08_federated_quantum_accuracy')

    # ------------------------------------------------------------------
    # Figure 9: Federated Quantum Global BCE Loss Across Rounds
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    for (mname, grp), col, mk in zip(df_fl.groupby('method', sort=False), fl_palette, markers):
        ax.plot(grp['round'], grp['loss'], marker=mk, color=col, lw=2.2 if 'QVIC' in mname else 1.7,
                markersize=6, label=mname)
    ax.set_xlabel('Federated Communication Round')
    ax.set_ylabel('Global Quantum Validation Loss (BCE)')
    ax.set_title(f'Figure 9: Federated Quantum Validation Loss Progression ({ds_name})')
    ax.set_xticks(sorted(df_fl['round'].unique()))
    ax.legend(loc='upper right', framealpha=0.95)
    ax.grid(True, linestyle='--', alpha=0.4)
    _save(fig, 'fig09_federated_quantum_loss')

    # ------------------------------------------------------------------
    # Figure 10: QCFI Quantum Client Fidelity & Integrity Score Distribution
    # ------------------------------------------------------------------
    df_qcfi = pd.read_csv(METRICS / 'qcfi_client_scores.csv')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for role, col in [('Benign', '#16a34a'), ('Malicious', '#dc2626')]:
        sub = df_qcfi[df_qcfi['role'] == role]
        ax1.hist(sub['integrity_score'], bins=16, alpha=0.68, color=col, label=f"{role} Clients (n={len(sub)})", edgecolor='black')
    ax1.set_xlabel('QCFI Integrity Score (Quantum State Fidelity + Angular Consistency)')
    ax1.set_ylabel('Client-Round Count')
    ax1.set_title('(a) QCFI Score Distribution: Benign vs Poisoned')
    ax1.legend()
    ax1.grid(axis='y', linestyle='--', alpha=0.4)

    piv_qcfi = df_qcfi.groupby(['scenario', 'client'])['integrity_score'].mean().unstack('scenario')
    piv_qcfi.plot(kind='bar', ax=ax2, color=['#0284c7', '#f59e0b', '#dc2626'], edgecolor='black', rot=0)
    ax2.set_title('(b) Mean QCFI Score per Client Under Attacks')
    ax2.set_ylabel('Mean QCFI Integrity Score')
    ax2.set_xlabel('Federated Quantum Client')
    ax2.set_ylim(0, 1.24)
    ax2.legend(title='Scenario', loc='upper right', ncol=3, fontsize=8.5)
    ax2.grid(axis='y', linestyle='--', alpha=0.4)
    fig.suptitle('Figure 10: QCFI Quantum State Fidelity & Integrity Evaluation (Client 0 = Adversary)', fontsize=13, fontweight='bold', y=1.02)
    _save(fig, 'fig10_qcfi_integrity_scores')

    # ------------------------------------------------------------------
    # Figure 11: QTRA Client Aggregation Weights Under Controlled Attacks
    # ------------------------------------------------------------------
    df_w = pd.read_csv(METRICS / 'qtra_client_weights.csv')
    piv_w = df_w.groupby(['client', 'scenario'])['weight'].mean().unstack('scenario')
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    piv_w.plot(kind='bar', ax=ax, color=['#0ea5e9', '#f59e0b', '#dc2626'], edgecolor='black', rot=0)
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=8, padding=2)
    ax.set_ylabel('Mean QTRA Aggregation Weight')
    ax.set_xlabel('Federated Quantum Client (Client 0 = Poisoned Adversary)')
    ax.set_ylim(0, max(0.35, piv_w.values.max() * 1.18))
    ax.set_title('Figure 11: QTRA Quantum Trust-Weighted Client Contributions Under Attacks')
    ax.legend(title='Scenario')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    _save(fig, 'fig11_qtra_client_aggregation_weights')

    # ------------------------------------------------------------------
    # Figure 12: Quantum Robust Aggregation Comparison (FedAvg vs Median vs Trimmed vs QTRA)
    # ------------------------------------------------------------------
    df_agg = pd.read_csv(METRICS / 'qtra_aggregation_comparison.csv')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    agg_order = ['fedavg', 'median', 'trimmed', 'qtra']
    agg_labels = {'fedavg': 'FedAvg', 'median': 'Coord. Median', 'trimmed': 'Trimmed Mean', 'qtra': 'QTRA (Proposed)'}
    agg_colors = ['#dc2626', '#2563eb', '#d97706', '#7c3aed']

    piv_acc = df_agg.pivot(index='attack', columns='aggregation', values='accuracy')[agg_order] * 100.0
    piv_f1 = df_agg.pivot(index='attack', columns='aggregation', values='f1')[agg_order]
    piv_acc.columns = [agg_labels[c] for c in piv_acc.columns]
    piv_f1.columns = [agg_labels[c] for c in piv_f1.columns]

    piv_acc.plot(kind='bar', ax=ax1, color=agg_colors, edgecolor='black', rot=0)
    for cont in ax1.containers:
        ax1.bar_label(cont, fmt='%.1f', fontsize=7.5, padding=2)
    ax1.set_title('(a) QVIC Federated Accuracy Under Attacks')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_xlabel('Attack Scenario')
    ax1.set_ylim(40, 112)
    ax1.legend(loc='upper center', ncol=2, fontsize=8.2)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)

    piv_f1.plot(kind='bar', ax=ax2, color=agg_colors, edgecolor='black', rot=0)
    for cont in ax2.containers:
        ax2.bar_label(cont, fmt='%.2f', fontsize=7.5, padding=2)
    ax2.set_title('(b) QVIC Federated F1-Score Under Attacks')
    ax2.set_ylabel('F1-Score')
    ax2.set_xlabel('Attack Scenario')
    ax2.set_ylim(0.3, 1.12)
    ax2.legend(loc='upper center', ncol=2, fontsize=8.2)
    ax2.grid(axis='y', linestyle='--', alpha=0.4)
    fig.suptitle('Figure 12: Quantum Federated Robust Aggregation Resilience (QVIC 4-Qubit Model)', fontsize=13, fontweight='bold', y=1.02)
    _save(fig, 'fig12_qtra_robust_aggregation_comparison')

    # ------------------------------------------------------------------
    # Figure 13: QPAS Quantum Client Selection Probability Heatmap
    # ------------------------------------------------------------------
    df_qpas = pd.read_csv(METRICS / 'qpas_selection_history.csv')
    heat = df_qpas.pivot(index='client', columns='round', values='selection_prob')
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    im = ax.imshow(heat.values, cmap='YlGnBu', aspect='auto', vmin=0, vmax=heat.values.max())
    plt.colorbar(im, ax=ax, label='QPAS Quantum Selection Probability')
    ax.set_xticks(np.arange(len(heat.columns)))
    ax.set_xticklabels(heat.columns)
    ax.set_yticks(np.arange(len(heat.index)))
    ax.set_yticklabels([f"{idx} (Adversary)" if idx == 'Client 0' else idx for idx in heat.index])
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                    color='white' if val > heat.values.max() * 0.55 else 'black', fontsize=8.5)
    ax.set_xlabel('Federated Communication Round')
    ax.set_title('Figure 13: QPAS Quantum-Probabilistic Client Selection Probabilities (10x Scaling Attack)')
    _save(fig, 'fig13_qpas_selection_heatmap')

    # ------------------------------------------------------------------
    # Figure 14: QPAS vs Random Client Selection Performance
    # ------------------------------------------------------------------
    df_sel = pd.read_csv(METRICS / 'qpas_vs_random_comparison.csv')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    sel_styles = {'QPAS + QTRA (Proposed)': ('o-', '#7c3aed'), 'Random + FedAvg': ('s--', '#dc2626')}
    for mname, grp in df_sel.groupby('selection_method'):
        mk, col = sel_styles[mname]
        ax1.plot(grp['round'], grp['accuracy'] * 100.0, mk, color=col, lw=2.2, markersize=6, label=mname)
        ax2.plot(grp['round'], grp['f1'], mk, color=col, lw=2.2, markersize=6, label=mname)
    ax1.set_title('(a) QVIC Accuracy Under 10x Scaling (K=3/5 Selected)')
    ax1.set_xlabel('Federated Round')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim(45, 102)
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.4)

    ax2.set_title('(b) QVIC F1-Score Under 10x Scaling (K=3/5 Selected)')
    ax2.set_xlabel('Federated Round')
    ax2.set_ylabel('F1-Score')
    ax2.set_ylim(0.35, 1.02)
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.4)
    fig.suptitle('Figure 14: QPAS Adaptive Selection vs Uniform Random Selection on Poisoned Quantum FL', fontsize=13, fontweight='bold', y=1.02)
    _save(fig, 'fig14_qpas_client_selection_comparison')

    # ------------------------------------------------------------------
    # Figure 15: Post-Quantum Cryptography Execution Time
    # ------------------------------------------------------------------
    df_pqc = pd.read_csv(METRICS / 'pqc_benchmark.csv')
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    cat_cols = {'Key Exchange': '#7c3aed', 'Signature': '#0d9488', 'Symmetric Cipher': '#2563eb'}
    bar_colors = [cat_cols.get(c, '#64748b') for c in df_pqc['category']]
    bars = ax.bar(df_pqc['operation'], df_pqc['time_ms_5clients'], color=bar_colors, edgecolor='black', width=0.55)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.03, f"{b.get_height():.2f} ms",
                ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax.set_ylabel('Execution Time Across 5 Quantum FL Clients (ms)')
    ax.set_title('Figure 15: Measured Post-Quantum Cryptography (ML-KEM-768, ML-DSA-65, AES-256-GCM) Timing')
    ax.set_ylim(0, df_pqc['time_ms_5clients'].max() * 1.18)
    plt.xticks(rotation=20, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    _save(fig, 'fig15_pqc_execution_time')

    # ------------------------------------------------------------------
    # Figure 16: Post-Quantum Communication Wire Overhead
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    bars = ax.bar(df_pqc['operation'], df_pqc['bytes_5clients'], color=bar_colors, edgecolor='black', width=0.55)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + df_pqc['bytes_5clients'].max() * 0.015,
                f"{int(b.get_height()):,} B", ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax.set_ylabel('Total Wire Payload Across 5 Clients (Bytes)')
    ax.set_title('Figure 16: Quantum-Safe PQC Communication Overhead (Handshake, Signatures & Encrypted Weights)')
    ax.set_ylim(0, df_pqc['bytes_5clients'].max() * 1.18)
    plt.xticks(rotation=20, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    _save(fig, 'fig16_pqc_communication_overhead')

    # ------------------------------------------------------------------
    # Figure 17: Overall Quantum Performance & NISQ Noise Robustness
    # ------------------------------------------------------------------
    df_noise = pd.read_csv(METRICS / 'quantum_noise_degradation.csv')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    ax1.plot(df_m['model'], df_m['accuracy'] * 100.0, 'o-', color='#7c3aed', lw=2.2, label='Accuracy (%)')
    ax1.plot(df_m['model'], df_m['f1'] * 100.0, 's--', color='#0d9488', lw=2.0, label='F1-Score (x100)')
    ax1.plot(df_m['model'], df_m['roc_auc'] * 100.0, '^:', color='#2563eb', lw=2.0, label='ROC-AUC (x100)')
    ax1.set_ylim(45, 102)
    ax1.set_ylabel('Performance Score (%)')
    ax1.set_title('(a) Multi-Metric Summary Across All 6 Quantum Models')
    ax1.tick_params(axis='x', rotation=22)
    for tick in ax1.get_xticklabels():
        tick.set_ha('right')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.4)

    ax2.plot(df_noise['depolarizing_prob'], df_noise['qvic_accuracy'], 'o-', color='#7c3aed', lw=2.2, label='QVIC (4Q Dual-Axis) Acc (%)')
    ax2.plot(df_noise['depolarizing_prob'], df_noise['anglevqc_accuracy'], 's--', color='#dc2626', lw=2.0, label='Angle-VQC Baseline Acc (%)')
    ax2.axvspan(0.0, 0.02, color='#dcfce7', alpha=0.45, label='NISQ Coherent Zone')
    ax2.axvspan(0.02, 0.08, color='#fef9c3', alpha=0.45, label='Moderate Gate Noise')
    ax2.axvspan(0.08, 0.20, color='#fee2e2', alpha=0.45, label='Severe Decoherence')
    ax2.set_xlabel('Depolarizing Error Probability (p) + T1=50us, T2=30us')
    ax2.set_ylabel('Noisy Quantum Test Accuracy (%)')
    ax2.set_title('(b) PennyLane default.mixed NISQ Noise Degradation')
    ax2.set_ylim(40, 102)
    ax2.legend(fontsize=8, loc='lower left')
    ax2.grid(True, linestyle='--', alpha=0.4)
    fig.suptitle('Figure 17: Overall Quantum Architecture Summary & Hardware Noise Resilience', fontsize=13, fontweight='bold', y=1.02)
    _save(fig, 'fig17_quantum_overall_performance')

    # ------------------------------------------------------------------
    # Figure 18: 6-Component Quantum Framework Ablation Study
    # ------------------------------------------------------------------
    df_abl = pd.read_csv(METRICS / 'quantum_ablation_study.csv')
    fig, ax = plt.subplots(figsize=(11.8, 5.2))
    xx = np.arange(len(df_abl))
    w = 0.25
    b1 = ax.bar(xx - w, df_abl['accuracy'] * 100.0, w, label='Accuracy (%)', color='#7c3aed', edgecolor='black')
    b2 = ax.bar(xx, df_abl['f1'] * 100.0, w, label='F1-Score (x100)', color='#0d9488', edgecolor='black')
    b3 = ax.bar(xx + w, df_abl['auc'] * 100.0, w, label='ROC-AUC (x100)', color='#2563eb', edgecolor='black')
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}", ha='center', va='bottom', fontsize=8.5)
    short_labels = [
        '1. Angle-VQC\n(FedAvg, 10x Attack)',
        '2. +QTEP Dual-Axis\nQVIC (FedAvg, 10x)',
        '3. +QFAS Features\n(FedAvg, 10x)',
        '4. +QCFI + QTRA\n(Robust Quantum)',
        '5. Full Framework\n(+QPAS + Hybrid PQC)',
    ]
    ax.set_xticks(xx)
    ax.set_xticklabels(short_labels if len(df_abl) == 5 else df_abl['configuration'], fontsize=8.8, fontweight='bold')
    ax.set_ylim(35, 108)
    ax.set_ylabel('Score (%)')
    ax.set_title(f'Figure 18: Quantum Framework Ablation Study Under 10x Scaling Poisoning ({ds_name})')
    ax.legend(loc='lower right')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    _save(fig, 'fig18_quantum_ablation_study')

    # Write index
    index_lines = [f"{i:02d}. {p.name}" for i, p in enumerate(sorted(OUT.glob('fig*.png')), 1)]
    (OUT / 'FIGURE_INDEX.txt').write_text(
        f"Dataset: {ds_name}\nQuantum-Only Output Figures ({len(index_lines)} total):\n" + '\n'.join(index_lines) + '\n',
        encoding='utf-8'
    )
    print(f"Generated {len(index_lines)} Quantum-Only figures (PNG + SVG) in {OUT}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true', help='Force re-running the full quantum experiment suite first.')
    args = parser.parse_args()
    ensure_metrics(force_run=args.run)
    generate_figures()


if __name__ == '__main__':
    main()
