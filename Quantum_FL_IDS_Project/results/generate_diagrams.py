"""Generate publication-quality diagrams for the Architecture and Quantum Circuit.
Saves Figure 1 and Figure 2 to results/graphs/ in PNG and SVG formats.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parents[1]
GRAPHS_DIR = ROOT / 'results/graphs'
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------------
# Figure 1: Comprehensive Hybrid PQC Federated Learning Architecture
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 9.5))
ax.set_xlim(0, 140)
ax.set_ylim(0, 95)
ax.axis('off')

# Background canvas
canvas = patches.Rectangle((0, 0), 140, 95, facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=1.5, zorder=0)
ax.add_patch(canvas)

# Title Header
ax.text(70, 91.5, "Hybrid Post-Quantum Federated Learning Architecture for Network Intrusion Detection", 
        ha='center', va='center', fontsize=14, fontweight='bold', color='#0f172a')
ax.text(70, 89, "Dual-Defense Security Model: Classical (X25519 + Ed25519) + Post-Quantum (ML-KEM-768 + ML-DSA-65) + AES-256-GCM", 
        ha='center', va='center', fontsize=10.5, color='#475569', style='italic')

# Top Protocol Stack Box (Visible Hybrid Communication Layer)
pqc_banner = patches.FancyBboxPatch((15, 76), 110, 10.5, boxstyle="round,pad=0.6,rounding_size=1.5",
                                    facecolor='#f3e8ff', edgecolor='#7e22ce', linewidth=1.8, zorder=2)
ax.add_patch(pqc_banner)
ax.text(70, 84, "HYBRID POST-QUANTUM COMMUNICATION LAYER (UPSTREAM & DOWNSTREAM)", 
        ha='center', va='center', fontsize=11, fontweight='bold', color='#581c87')
ax.text(70, 80.5, "• Dual Key Exchange: X25519 (ECDH) + ML-KEM-768 (Lattice KEM, FIPS 203) combined via HKDF-SHA256\n• Dual Authentication: Ed25519 + ML-DSA-65 (FIPS 204)  |  Payload Cipher: AES-256-GCM (12-byte Nonce, 16-byte MAC)",
        ha='center', va='center', fontsize=9.2, color='#3b0764', multialignment='center')

# Left Side: Client 1 and Client 2
def draw_client_box(ax, x, y, title, data_info):
    box = patches.FancyBboxPatch((x, y), 28, 26, boxstyle="round,pad=0.5,rounding_size=1.2",
                                facecolor='#ffffff', edgecolor='#0284c7', linewidth=1.4, zorder=2)
    ax.add_patch(box)
    ax.text(x+14, y+23.8, title, ha='center', va='center', fontsize=11, fontweight='bold', color='#0369a1')
    
    steps = [
        ("Raw Network Traffic", "#f1f5f9", "#475569"),
        ("Preprocessing (One-Hot, Scaler, PCA)", "#e0f2fe", "#0369a1"),
        ("4-Qubit QNN (StronglyEntangling)", "#ede9fe", "#6d28d9"),
        ("Local Weights (24 Params)", "#dcfce7", "#15803d")
    ]
    cur_y = y + 19.5
    for s_txt, bg, fg in steps:
        s_box = patches.FancyBboxPatch((x+1.5, cur_y-1.8), 25, 3.2, boxstyle="round,pad=0.2,rounding_size=0.6",
                                       facecolor=bg, edgecolor=fg, linewidth=0.8, zorder=3)
        ax.add_patch(s_box)
        ax.text(x+14, cur_y-0.2, s_txt, ha='center', va='center', fontsize=8.2, fontweight='bold', color=fg)
        cur_y -= 4.4
    
    badge = patches.FancyBboxPatch((x+3.5, y+1.2), 21, 2.4, boxstyle="round,pad=0.2,rounding_size=0.5",
                                  facecolor='#fee2e2', edgecolor='#ef4444', linewidth=0.8, zorder=3)
    ax.add_patch(badge)
    ax.text(x+14, y+2.4, "Raw Data Stays Local", ha='center', va='center', fontsize=8, fontweight='bold', color='#b91c1c')

draw_client_box(ax, 5, 45, "Client 1 (Org A)", "")
draw_client_box(ax, 5, 14, "Client 2 (Org B)", "")

# Right Side: Client 3 and Client 4
draw_client_box(ax, 107, 45, "Client 3 (Org C)", "")
draw_client_box(ax, 107, 14, "Client 4 (Org D)", "")

# Bottom Middle: Client 5
def draw_client5_box(ax, x, y):
    box = patches.FancyBboxPatch((x, y), 38, 20, boxstyle="round,pad=0.5,rounding_size=1.2",
                                facecolor='#ffffff', edgecolor='#0284c7', linewidth=1.4, zorder=2)
    ax.add_patch(box)
    ax.text(x+19, y+18, "Client 5 (Org E / Adversarial Simulator)", ha='center', va='center', fontsize=10.5, fontweight='bold', color='#0369a1')
    ax.text(x+19, y+13.5, "NSL-KDD Traffic  ➔  PCA 4D  ➔  4-Qubit QNN (24 Params)", ha='center', va='center', fontsize=8.5, color='#334155')
    ax.text(x+19, y+9.5, "Poisoning Injector: [Label Flip] or [10× Weight Scaling]", ha='center', va='center', fontsize=8.2, fontweight='bold', color='#dc2626')
    ax.text(x+19, y+4.5, "Raw Data Stays Local (Zero Exfiltration)", ha='center', va='center', fontsize=8, fontweight='bold', color='#15803d')

draw_client5_box(ax, 51, 3)

# Center Box: Federated Aggregator / Server
srv_box = patches.FancyBboxPatch((42, 28), 56, 44, boxstyle="round,pad=0.7,rounding_size=1.5",
                                facecolor='#ffffff', edgecolor='#1e40af', linewidth=2.0, zorder=2)
ax.add_patch(srv_box)
ax.text(70, 69, "FEDERATED AGGREGATOR SERVER", ha='center', va='center', fontsize=12.5, fontweight='bold', color='#1e3a8a')
ax.text(70, 66.2, "Decryption via Session Keys + Dual Signature Verification", ha='center', va='center', fontsize=8.8, color='#475569')

# Aggregation Rules Inside Server
agg_box = patches.Rectangle((45, 47), 50, 16.5, facecolor='#f8fafc', edgecolor='#94a3b8', linewidth=1, linestyle='--', zorder=3)
ax.add_patch(agg_box)
ax.text(70, 61.5, "Robust Aggregation Algorithms", ha='center', va='center', fontsize=10, fontweight='bold', color='#0f172a')

# 3 Aggregator Buttons
btn_fed = patches.FancyBboxPatch((47, 49), 14, 9.5, boxstyle="round,pad=0.3", facecolor='#fee2e2', edgecolor='#ef4444', linewidth=1, zorder=4)
ax.add_patch(btn_fed)
ax.text(54, 55.5, "FedAvg\n(Standard)", ha='center', va='center', fontsize=8, fontweight='bold', color='#991b1b')
ax.text(54, 51.2, "Drops to 83.1%", ha='center', va='center', fontsize=7.2, color='#b91c1c')

btn_med = patches.FancyBboxPatch((63, 49), 14, 9.5, boxstyle="round,pad=0.3", facecolor='#dcfce7', edgecolor='#22c55e', linewidth=1, zorder=4)
ax.add_patch(btn_med)
ax.text(70, 55.5, "Median\n(Robust)", ha='center', va='center', fontsize=8, fontweight='bold', color='#166534')
ax.text(70, 51.2, "Maintains 89.6%", ha='center', va='center', fontsize=7.2, color='#15803d')

btn_trm = patches.FancyBboxPatch((79, 49), 14, 9.5, boxstyle="round,pad=0.3", facecolor='#f3e8ff', edgecolor='#a855f7', linewidth=1, zorder=4)
ax.add_patch(btn_trm)
ax.text(86, 55.5, "Trimmed\nMean (trim=1)", ha='center', va='center', fontsize=8, fontweight='bold', color='#6b21a8')
ax.text(86, 51.2, "Maintains 89.6%", ha='center', va='center', fontsize=7.2, color='#7e22ce')

# Global Model Container
gm_box = patches.FancyBboxPatch((46, 31), 48, 12, boxstyle="round,pad=0.4,rounding_size=1",
                               facecolor='#e0f2fe', edgecolor='#0284c7', linewidth=1.2, zorder=3)
ax.add_patch(gm_box)
ax.text(70, 40, "GLOBAL INTRUSION DETECTION MODEL", ha='center', va='center', fontsize=10, fontweight='bold', color='#0369a1')
ax.text(70, 35.8, "Aggregated 24 QNN Parameters  |  Accuracy: 89.5% (Clean) / 89.6% (Defended)", 
        ha='center', va='center', fontsize=8, color='#0c4a6e')
ax.text(70, 32.8, "Broadcasts back to clients via Authenticated Hybrid TLS Downlink", 
        ha='center', va='center', fontsize=7.5, style='italic', color='#0369a1')

# Communication Arrows & Labels (Uplink & Downlink)
# Client 1 <-> Server
ax.annotate('', xy=(42, 60), xytext=(33, 60), arrowprops=dict(arrowstyle="->", color='#7e22ce', lw=2.2, mutation_scale=15))
ax.annotate('', xy=(33, 56), xytext=(42, 56), arrowprops=dict(arrowstyle="->", color='#0284c7', lw=1.8, mutation_scale=15))
ax.text(37.5, 62.5, "Uplink (Encrypted Update)", ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#7e22ce')
ax.text(37.5, 53.5, "Downlink (Broadcast)", ha='center', va='top', fontsize=7.2, fontweight='bold', color='#0284c7')

# Client 2 <-> Server
ax.annotate('', xy=(42, 36), xytext=(33, 26), arrowprops=dict(arrowstyle="->", color='#7e22ce', lw=2.2, mutation_scale=15))
ax.annotate('', xy=(33, 23), xytext=(42, 33), arrowprops=dict(arrowstyle="->", color='#0284c7', lw=1.8, mutation_scale=15))

# Client 3 <-> Server
ax.annotate('', xy=(98, 60), xytext=(107, 60), arrowprops=dict(arrowstyle="->", color='#7e22ce', lw=2.2, mutation_scale=15))
ax.annotate('', xy=(107, 56), xytext=(98, 56), arrowprops=dict(arrowstyle="->", color='#0284c7', lw=1.8, mutation_scale=15))
ax.text(102.5, 62.5, "Uplink (Encrypted Update)", ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#7e22ce')
ax.text(102.5, 53.5, "Downlink (Broadcast)", ha='center', va='top', fontsize=7.2, fontweight='bold', color='#0284c7')

# Client 4 <-> Server
ax.annotate('', xy=(98, 36), xytext=(107, 26), arrowprops=dict(arrowstyle="->", color='#7e22ce', lw=2.2, mutation_scale=15))
ax.annotate('', xy=(107, 23), xytext=(98, 33), arrowprops=dict(arrowstyle="->", color='#0284c7', lw=1.8, mutation_scale=15))

# Client 5 <-> Server
ax.annotate('', xy=(66, 28), xytext=(66, 23), arrowprops=dict(arrowstyle="->", color='#7e22ce', lw=2.2, mutation_scale=15))
ax.annotate('', xy=(74, 23), xytext=(74, 28), arrowprops=dict(arrowstyle="->", color='#0284c7', lw=1.8, mutation_scale=15))
ax.text(59, 25.5, "Uplink", ha='center', va='center', fontsize=7.5, fontweight='bold', color='#7e22ce')
ax.text(81, 25.5, "Downlink", ha='center', va='center', fontsize=7.5, fontweight='bold', color='#0284c7')

fig.tight_layout()
fig.savefig(GRAPHS_DIR / 'fig1_hybrid_pqc_architecture.png')
fig.savefig(GRAPHS_DIR / 'fig1_hybrid_pqc_architecture.svg')
plt.close(fig)

# -------------------------------------------------------------------------
# Figure 2: 4-Qubit Quantum Neural Network Circuit Architecture
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 5.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 45)
ax.axis('off')

# Circuit title
ax.text(50, 42.5, "Figure 2: 4-Qubit Variational Quantum Neural Network (QNN) Classifier", 
        ha='center', va='center', fontsize=13, fontweight='bold', color='#0f172a')
ax.text(50, 39.5, "AngleEmbedding Ry(θ) + 2× StronglyEntanglingLayers (24 Learnable Weights) + Pauli-Z0 Measurement", 
        ha='center', va='center', fontsize=9.5, color='#475569', style='italic')

qubit_ys = [32, 24, 16, 8]
qubit_labels = [r'$|q_0\rangle$', r'$|q_1\rangle$', r'$|q_2\rangle$', r'$|q_3\rangle$']

# Draw Qubit Wires
for i, y in enumerate(qubit_ys):
    ax.plot([5, 95], [y, y], color='#334155', lw=1.8, zorder=1)
    ax.text(2, y, qubit_labels[i], ha='center', va='center', fontsize=12, fontweight='bold', color='#0f172a')

# Section 1: Angle Embedding (Classical to Quantum Feature Map)
emb_box = patches.Rectangle((10, 4), 16, 32, facecolor='#f0fdf4', edgecolor='#16a34a', linewidth=1.2, linestyle=':', zorder=2)
ax.add_patch(emb_box)
ax.text(18, 37.5, "Angle Embedding", ha='center', va='center', fontsize=9, fontweight='bold', color='#15803d')
feature_angles = [r'$R_y(\theta_0)$', r'$R_y(\theta_1)$', r'$R_y(\theta_2)$', r'$R_y(\theta_3)$']
for i, y in enumerate(qubit_ys):
    gate = patches.FancyBboxPatch((13, y-2.5), 10, 5, boxstyle="round,pad=0.2", facecolor='#bbf7d0', edgecolor='#16a34a', linewidth=1.2, zorder=3)
    ax.add_patch(gate)
    ax.text(18, y, feature_angles[i], ha='center', va='center', fontsize=9, fontweight='bold', color='#166534')

# Section 2: Layer 1 StronglyEntanglingLayers (12 Weights)
l1_box = patches.Rectangle((30, 4), 26, 32, facecolor='#faf5ff', edgecolor='#9333ea', linewidth=1.2, linestyle=':', zorder=2)
ax.add_patch(l1_box)
ax.text(43, 37.5, "Strongly Entangling Layer 1 (12 Params)", ha='center', va='center', fontsize=9, fontweight='bold', color='#7e22ce')

# Rotations Layer 1
for i, y in enumerate(qubit_ys):
    gate = patches.FancyBboxPatch((32, y-2.5), 10, 5, boxstyle="round,pad=0.2", facecolor='#e9d5ff', edgecolor='#9333ea', linewidth=1.2, zorder=3)
    ax.add_patch(gate)
    ax.text(37, y, rf"$U(\mathbf{{\omega}}_{{1,{i}}})$", ha='center', va='center', fontsize=8.2, fontweight='bold', color='#6b21a8')

# CNOT ring 1
cnot_pairs_1 = [(32, 24), (24, 16), (16, 8), (8, 32)]
cnot_xs_1 = [45, 47.5, 50, 52.5]
for (y_ctrl, y_tgt), x_pos in zip(cnot_pairs_1, cnot_xs_1):
    ax.plot([x_pos, x_pos], [y_ctrl, y_tgt], color='#7e22ce', lw=1.5, zorder=4)
    ax.plot(x_pos, y_ctrl, 'o', color='#7e22ce', markersize=6, zorder=5)
    circle = patches.Circle((x_pos, y_tgt), 1.8, facecolor='#ffffff', edgecolor='#7e22ce', lw=1.5, zorder=5)
    ax.add_patch(circle)
    ax.plot([x_pos-1.2, x_pos+1.2], [y_tgt, y_tgt], color='#7e22ce', lw=1.5, zorder=6)
    ax.plot([x_pos, x_pos], [y_tgt-1.2, y_tgt+1.2], color='#7e22ce', lw=1.5, zorder=6)

# Section 3: Layer 2 StronglyEntanglingLayers (12 Weights)
l2_box = patches.Rectangle((58, 4), 26, 32, facecolor='#faf5ff', edgecolor='#9333ea', linewidth=1.2, linestyle=':', zorder=2)
ax.add_patch(l2_box)
ax.text(71, 37.5, "Strongly Entangling Layer 2 (12 Params)", ha='center', va='center', fontsize=9, fontweight='bold', color='#7e22ce')

# Rotations Layer 2
for i, y in enumerate(qubit_ys):
    gate = patches.FancyBboxPatch((60, y-2.5), 10, 5, boxstyle="round,pad=0.2", facecolor='#e9d5ff', edgecolor='#9333ea', linewidth=1.2, zorder=3)
    ax.add_patch(gate)
    ax.text(65, y, rf"$U(\mathbf{{\omega}}_{{2,{i}}})$", ha='center', va='center', fontsize=8.2, fontweight='bold', color='#6b21a8')

# CNOT ring 2
cnot_pairs_2 = [(32, 24), (24, 16), (16, 8), (8, 32)]
cnot_xs_2 = [73, 75.5, 78, 80.5]
for (y_ctrl, y_tgt), x_pos in zip(cnot_pairs_2, cnot_xs_2):
    ax.plot([x_pos, x_pos], [y_ctrl, y_tgt], color='#7e22ce', lw=1.5, zorder=4)
    ax.plot(x_pos, y_ctrl, 'o', color='#7e22ce', markersize=6, zorder=5)
    circle = patches.Circle((x_pos, y_tgt), 1.8, facecolor='#ffffff', edgecolor='#7e22ce', lw=1.5, zorder=5)
    ax.add_patch(circle)
    ax.plot([x_pos-1.2, x_pos+1.2], [y_tgt, y_tgt], color='#7e22ce', lw=1.5, zorder=6)
    ax.plot([x_pos, x_pos], [y_tgt-1.2, y_tgt+1.2], color='#7e22ce', lw=1.5, zorder=6)

# Section 4: Measurement on Qubit 0
m_box = patches.FancyBboxPatch((86, 29.5), 8, 5, boxstyle="round,pad=0.2", facecolor='#fef08a', edgecolor='#ca8a04', linewidth=1.4, zorder=3)
ax.add_patch(m_box)
ax.text(90, 32, r"$\langle \sigma_z^{(0)} \rangle$", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#854d0e')

# Probability Formula Callout
ax.text(90, 24, r"$P(\text{Attack}) = \frac{1 - \langle \sigma_z^{(0)} \rangle}{2}$", 
        ha='center', va='center', fontsize=10, fontweight='bold', color='#1e3a8a',
        bbox=dict(boxstyle="round,pad=0.4", facecolor='#eff6ff', edgecolor='#3b82f6', lw=1))

fig.tight_layout()
fig.savefig(GRAPHS_DIR / 'fig2_qnn_circuit_schematic.png')
fig.savefig(GRAPHS_DIR / 'fig2_qnn_circuit_schematic.svg')
plt.close(fig)

print("Generated Figure 1 and Figure 2 in", GRAPHS_DIR)
