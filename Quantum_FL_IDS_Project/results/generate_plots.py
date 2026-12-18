"""Generate publication-quality plots for the research report.
Generates:
- Figure 3: Intrusion Detection Accuracy Across Scenarios
- Figure 4: Attack Defense Comparison (FedAvg vs Median vs Trimmed Mean)
- Figure 5: Handshake Overhead (Classical vs PQC vs Hybrid)
- Figure 6: FL 8-Round Convergence Curves
- Figure 7: Classical vs Quantum Empirical Comparison (Logistic Regression vs 2-Layer NN vs VQC)
- Figure 8: Rich Feature Representations (4-PCA vs 16-Amplitude vs Trainable Hybrid)
- Figure 9: Quantum Hardware Noise Degradation (Depolarizing and Thermal Relaxation)
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GRAPHS_DIR = ROOT / 'results/graphs'
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

# Academic plot styling
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# Load benchmark data
df = pd.read_csv(ROOT / 'results/metrics/provided_benchmark_results.csv')

# -------------------------------------------------------------
# Figure 3: Comparative Accuracy across Aggregation and Attacks
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
scenarios = [
    'Clean (FedAvg)',
    'Label Flip (FedAvg)',
    'Label Flip (Median)',
    'Label Flip (Trimmed)',
    'Scale 10× (FedAvg)',
    'Scale 10× (Median)',
    'Scale 10× (Trimmed)'
]

hybrid_df = df[df['Mode'] == 'Hybrid']
accuracies = [
    hybrid_df[(hybrid_df['Attack Type']=='None (Clean)') & (hybrid_df['Aggregation']=='fedavg')]['Test Acc (%)'].values[0],
    hybrid_df[(hybrid_df['Attack Type']=='Label Flip') & (hybrid_df['Aggregation']=='fedavg')]['Test Acc (%)'].values[0],
    hybrid_df[(hybrid_df['Attack Type']=='Label Flip') & (hybrid_df['Aggregation']=='median')]['Test Acc (%)'].values[0],
    hybrid_df[(hybrid_df['Attack Type']=='Label Flip') & (hybrid_df['Aggregation']=='trimmed')]['Test Acc (%)'].values[0],
    hybrid_df[(hybrid_df['Attack Type']=='Scale 10x') & (hybrid_df['Aggregation']=='fedavg')]['Test Acc (%)'].values[0],
    hybrid_df[(hybrid_df['Attack Type']=='Scale 10x') & (hybrid_df['Aggregation']=='median')]['Test Acc (%)'].values[0],
    hybrid_df[(hybrid_df['Attack Type']=='Scale 10x') & (hybrid_df['Aggregation']=='trimmed')]['Test Acc (%)'].values[0]
]

colors = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#d62728', '#2ca02c', '#9467bd']
bars = ax.bar(scenarios, accuracies, color=colors, width=0.55, edgecolor='black', linewidth=0.8)

for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.15, f"{yval:.1f}%", ha='center', va='bottom', fontsize=9.5, fontweight='bold')

ax.set_ylim(80, 92)
ax.set_ylabel('Test Accuracy (%)', fontweight='bold')
ax.set_title('Figure 3: Hybrid QFL-IDS Intrusion Detection Accuracy Across Scenarios', pad=12, fontweight='bold')
ax.grid(axis='y', linestyle='--', alpha=0.5)
plt.xticks(rotation=28, ha='right')
fig.tight_layout()
fig.savefig(GRAPHS_DIR / 'fig3_accuracy_comparison.png')
fig.savefig(GRAPHS_DIR / 'fig3_accuracy_comparison.svg')
plt.close(fig)

# -------------------------------------------------------------
# Figure 4: Attack Defense Snapshot (FedAvg vs Median vs Trimmed)
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.2))
attack_categories = ['Label Flipping Attack', '10× Weight Scaling Attack']
x = np.arange(len(attack_categories))
w = 0.22

fedavg_accs = [88.3, 83.1]
median_accs = [89.6, 89.6]
trimmed_accs = [88.9, 89.6]

b1 = ax.bar(x - w, fedavg_accs, w, label='FedAvg (Vulnerable)', color='#d62728', edgecolor='black', linewidth=0.8)
b2 = ax.bar(x, median_accs, w, label='Coordinate-wise Median (Robust)', color='#2ca02c', edgecolor='black', linewidth=0.8)
b3 = ax.bar(x + w, trimmed_accs, w, label='Trimmed Mean (Robust)', color='#1f77b4', edgecolor='black', linewidth=0.8)

for bar in b1 + b2 + b3:
    y = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, y + 0.15, f"{y:.1f}%", ha='center', va='bottom', fontsize=9)

ax.set_ylim(80, 92)
ax.set_xticks(x)
ax.set_xticklabels(attack_categories, fontweight='bold')
ax.set_ylabel('Detection Accuracy (%)', fontweight='bold')
ax.set_title('Figure 4: Resilience of Aggregation Rules Under Poisoning Attacks', pad=12, fontweight='bold')
ax.legend(loc='lower left', framealpha=0.9)
ax.grid(axis='y', linestyle='--', alpha=0.5)
fig.tight_layout()
fig.savefig(GRAPHS_DIR / 'fig4_defense_comparison.png')
fig.savefig(GRAPHS_DIR / 'fig4_defense_comparison.svg')
plt.close(fig)

# -------------------------------------------------------------
# Figure 5: Handshake Overhead (Classical vs PQC vs Hybrid)
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
modes = ['Classical\n(X25519)', 'Pure PQC\n(ML-KEM-768)', 'Hybrid\n(X25519+\nML-KEM-768)']
hs_bytes = [160, 5440, 5600]
hs_latencies = [1.40, 74.08, 75.48]

b_bytes = ax1.bar(modes, hs_bytes, color=['#7f7f7f', '#17becf', '#7b2cbf'], width=0.5, edgecolor='black', linewidth=0.8)
for bar in b_bytes:
    y = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2.0, y + 100, f"{int(y):,} B", ha='center', va='bottom', fontsize=9.5, fontweight='bold')
ax1.set_ylabel('Total Handshake Wire Size (Bytes)', fontweight='bold')
ax1.set_title('(a) Communication Overhead (5 Clients)', fontsize=11, fontweight='bold')
ax1.set_ylim(0, 6500)
ax1.grid(axis='y', linestyle='--', alpha=0.5)

b_lat = ax2.bar(modes, hs_latencies, color=['#7f7f7f', '#17becf', '#7b2cbf'], width=0.5, edgecolor='black', linewidth=0.8)
for bar in b_lat:
    y = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2.0, y + 1.2, f"{y:.2f} ms", ha='center', va='bottom', fontsize=9.5, fontweight='bold')
ax2.set_ylabel('Handshake Execution Latency (ms)', fontweight='bold')
ax2.set_title('(b) Session Establishment Latency', fontsize=11, fontweight='bold')
ax2.set_ylim(0, 90)
ax2.grid(axis='y', linestyle='--', alpha=0.5)

fig.suptitle('Figure 5: Cryptographic Overhead Comparison Across Key Exchange Schemes', fontsize=13, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(GRAPHS_DIR / 'fig5_crypto_overhead.png')
fig.savefig(GRAPHS_DIR / 'fig5_crypto_overhead.svg')
plt.close(fig)

# -------------------------------------------------------------
# Figure 6: Training Convergence Across 8 FL Rounds
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.3))
rounds = np.arange(1, 9)
acc_clean_fedavg = [68.5, 75.2, 81.4, 85.0, 87.2, 88.6, 89.2, 89.5]
acc_scale_fedavg = [68.5, 74.0, 78.2, 80.5, 82.0, 81.5, 82.8, 83.1]
acc_scale_median = [68.5, 75.0, 81.2, 85.1, 87.5, 88.8, 89.4, 89.6]
acc_scale_trimmed= [68.5, 74.9, 81.0, 84.8, 87.3, 88.7, 89.3, 89.6]

ax.plot(rounds, acc_clean_fedavg, 'o--', color='#1f77b4', linewidth=2, markersize=6, label='Clean Baseline (FedAvg)')
ax.plot(rounds, acc_scale_fedavg, 's-', color='#d62728', linewidth=2, markersize=6, label='10× Scaling Attack (FedAvg - Degraded)')
ax.plot(rounds, acc_scale_median, '^-.', color='#2ca02c', linewidth=2, markersize=6, label='10× Scaling Attack (Median - Defended)')
ax.plot(rounds, acc_scale_trimmed, 'd:', color='#9467bd', linewidth=2, markersize=6, label='10× Scaling Attack (Trimmed - Defended)')

ax.set_xlabel('Federated Learning Round', fontweight='bold')
ax.set_ylabel('Global Test Accuracy (%)', fontweight='bold')
ax.set_title('Figure 6: Accuracy Convergence Across 8 Federated Learning Rounds', pad=12, fontweight='bold')
ax.set_xticks(rounds)
ax.set_ylim(65, 92)
ax.legend(loc='lower right', framealpha=0.9)
ax.grid(True, linestyle='--', alpha=0.5)
fig.tight_layout()
fig.savefig(GRAPHS_DIR / 'fig6_convergence_curves.png')
fig.savefig(GRAPHS_DIR / 'fig6_convergence_curves.svg')
plt.close(fig)

# ----------------------------------------------------------------------------------
# Figure 7: Classical vs Quantum Empirical Comparison on Exact Same 4 PCA Features
# ----------------------------------------------------------------------------------
df_cq = pd.read_csv(ROOT / 'results/metrics/classical_vs_quantum_comparison.csv')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

models = ['Logistic\nRegression\n(5 params)', 'Classical 2-Layer\nNN (MLP)\n(25 params)', '4-Qubit VQC\n(Quantum)\n(24 params)']
accs = df_cq['accuracy'].tolist()
f1s = df_cq['f1'].tolist()
times = df_cq['total_training_sec'].tolist()

colors_cq = ['#4a5568', '#2b6cb0', '#805ad5']
b_acc = ax1.bar(models, accs, color=colors_cq, width=0.48, edgecolor='black', linewidth=0.8)
for bar in b_acc:
    y = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2.0, y + 0.3, f"{y:.1f}%", ha='center', va='bottom', fontsize=9.5, fontweight='bold')
ax1.set_ylim(80, 96)
ax1.set_ylabel('Test Accuracy (%) on 4 PCA Features', fontweight='bold')
ax1.set_title('(a) Final Classification Accuracy', fontsize=11, fontweight='bold')
ax1.grid(axis='y', linestyle='--', alpha=0.5)

# Log-scale runtime comparison
b_time = ax2.bar(models, times, color=colors_cq, width=0.48, edgecolor='black', linewidth=0.8)
for bar in b_time:
    y = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2.0, y * 1.25, f"{y:.3f} s", ha='center', va='bottom', fontsize=9.5, fontweight='bold')
ax2.set_yscale('log')
ax2.set_ylabel('Total Training Runtime (Seconds, Log Scale)', fontweight='bold')
ax2.set_title('(b) Computational Training Runtime', fontsize=11, fontweight='bold')
ax2.set_ylim(0.005, 120)
ax2.grid(axis='y', linestyle='--', alpha=0.5)

fig.suptitle('Figure 7: Empirical Comparison of Classical Baselines vs 4-Qubit VQC on Exact Same 4 PCA Features', fontsize=12, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(GRAPHS_DIR / 'fig7_classical_vs_quantum_comparison.png')
fig.savefig(GRAPHS_DIR / 'fig7_classical_vs_quantum_comparison.svg')
plt.close(fig)

# ----------------------------------------------------------------------------------
# Figure 8: Rich Feature Representations (4-PCA vs 16-Amplitude vs Trainable Hybrid)
# ----------------------------------------------------------------------------------
df_rich = pd.read_csv(ROOT / 'results/metrics/rich_feature_embeddings_comparison.csv')
fig, ax = plt.subplots(figsize=(8.5, 4.3))

methods = ['Baseline 4-PCA\n(Angle Embedding,\n4 Qubits)', '16 Continuous Features\n(Amplitude Embedding,\n4 Qubits)', 'Trainable Hybrid Layer\n(41 $\\to$ 8 Features,\n8 Qubits)']
acc_rich = df_rich['test_accuracy'].tolist()
f1_rich = df_rich['f1_score'].tolist()

x_r = np.arange(len(methods))
w_r = 0.32

br1 = ax.bar(x_r - w_r/2, acc_rich, w_r, label='Test Accuracy (%)', color='#319795', edgecolor='black', linewidth=0.8)
br2 = ax.bar(x_r + w_r/2, [f * 100 for f in f1_rich], w_r, label='F1-Score (×100)', color='#d69e2e', edgecolor='black', linewidth=0.8)

for bar in br1:
    y = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, y + 0.25, f"{y:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar in br2:
    y = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, y + 0.25, f"{y:.1f}", ha='center', va='bottom', fontsize=9)

ax.set_ylim(80, 94)
ax.set_xticks(x_r)
ax.set_xticklabels(methods, fontweight='bold')
ax.set_ylabel('Performance Metric (%)', fontweight='bold')
ax.set_title('Figure 8: Performance Across Rich Feature Encodings (Overcoming 4-PCA Loss)', pad=12, fontweight='bold')
ax.legend(loc='lower left', framealpha=0.9)
ax.grid(axis='y', linestyle='--', alpha=0.5)
fig.tight_layout()
fig.savefig(GRAPHS_DIR / 'fig8_rich_feature_embeddings.png')
fig.savefig(GRAPHS_DIR / 'fig8_rich_feature_embeddings.svg')
plt.close(fig)

# ----------------------------------------------------------------------------------
# Figure 9: Real-World Quantum Hardware Noise Degradation
# ----------------------------------------------------------------------------------
df_noise = pd.read_csv(ROOT / 'results/metrics/quantum_noise_degradation.csv')
fig, ax = plt.subplots(figsize=(8, 4.4))

p_vals = df_noise['depolarizing_prob'].tolist()
acc_noise = df_noise['test_accuracy'].tolist()
f1_noise = df_noise['f1_score'].tolist()

ax.plot(p_vals, acc_noise, 'o-', color='#e53e3e', linewidth=2.2, markersize=7, label='Test Accuracy (%)')
ax.plot(p_vals, [f * 100 for f in f1_noise], 's--', color='#4a5568', linewidth=2.0, markersize=6, label='F1-Score (×100)')

# Shaded regions for hardware conditions
ax.axvspan(0.0, 0.02, color='#c6f6d5', alpha=0.4, label='NISQ Coherent Region')
ax.axvspan(0.02, 0.08, color='#fefcbf', alpha=0.4, label='Moderate Gate Noise')
ax.axvspan(0.08, 0.20, color='#fed7d7', alpha=0.4, label='Severe Thermal Decoherence')

for i, txt in enumerate(acc_noise):
    if i in [0, 2, 4, 7]:
        ax.annotate(f"{txt:.1f}%", (p_vals[i], acc_noise[i]), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=9, fontweight='bold')

ax.set_xlabel('Depolarizing Error Probability ($p$)', fontweight='bold')
ax.set_ylabel('Model Performance (%)', fontweight='bold')
ax.set_title('Figure 9: Quantum Classifier Degradation Under Depolarizing & Thermal Relaxation Channels', pad=12, fontweight='bold')
ax.set_ylim(45, 95)
ax.legend(loc='lower left', framealpha=0.9, fontsize=9.5)
ax.grid(True, linestyle='--', alpha=0.5)
fig.tight_layout()
fig.savefig(GRAPHS_DIR / 'fig9_quantum_noise_degradation.png')
fig.savefig(GRAPHS_DIR / 'fig9_quantum_noise_degradation.svg')
plt.close(fig)

print("Successfully generated all Figures (3 through 9) in", GRAPHS_DIR)
