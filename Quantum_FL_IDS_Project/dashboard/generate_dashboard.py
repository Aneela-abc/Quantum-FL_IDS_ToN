"""Generates the Quantum-Only Research Dashboard (dashboard/index.html) from measured CSVs
and embeds the full 18-figure quantum results gallery.
"""
from __future__ import annotations
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / 'results' / 'metrics'
GRAPHS = ROOT / 'results' / 'graphs'


def main():
    ds_info = json.loads((METRICS / 'dataset_summary.json').read_text(encoding='utf-8'))
    df_models = pd.read_csv(METRICS / 'quantum_models_comparison.csv')
    df_agg = pd.read_csv(METRICS / 'qtra_aggregation_comparison.csv')
    df_pqc = pd.read_csv(METRICS / 'pqc_benchmark.csv')
    df_noise = pd.read_csv(METRICS / 'quantum_noise_degradation.csv')
    df_abl = pd.read_csv(METRICS / 'quantum_ablation_study.csv')

    qvic_row = df_models[df_models['model'].str.contains('QVIC')].iloc[0]
    best_other = df_models[~df_models['model'].str.contains('QVIC')].sort_values('accuracy', ascending=False).iloc[0]
    scale_fedavg = df_agg[(df_agg['attack'] == 'scale10') & (df_agg['aggregation'] == 'fedavg')].iloc[0]
    scale_qtra = df_agg[(df_agg['attack'] == 'scale10') & (df_agg['aggregation'] == 'qtra')].iloc[0]

    rows_models = []
    for _, r in df_models.iterrows():
        rows_models.append(f"""<tr>
          <td><b>{r['model']}</b></td>
          <td class="num">{int(r['qubits'])}</td>
          <td class="num">{int(r['parameters'])}</td>
          <td class="num"><b>{r['accuracy']*100:.2f}%</b></td>
          <td class="num">{r['precision']:.4f}</td>
          <td class="num">{r['recall']:.4f}</td>
          <td class="num">{r['f1']:.4f}</td>
          <td class="num">{r['roc_auc']:.4f}</td>
          <td class="num">{r['train_sec']:.2f} s</td>
        </tr>""")

    rows_agg = []
    for _, r in df_agg.iterrows():
        badge = 'clean' if r['attack'] == 'clean' else ('danger' if r['aggregation'] == 'fedavg' else 'safe')
        rows_agg.append(f"""<tr>
          <td><span class="status {badge}">{r['attack']}</span></td>
          <td><b>{str(r['aggregation']).upper()}</b></td>
          <td class="num"><b>{r['accuracy']*100:.2f}%</b></td>
          <td class="num">{r['f1']:.4f}</td>
          <td class="num">{r['auc']:.4f}</td>
          <td class="num">{r['loss']:.4f}</td>
        </tr>""")

    rows_pqc = []
    for _, r in df_pqc.iterrows():
        rows_pqc.append(f"""<tr>
          <td><b>{r['operation']}</b></td>
          <td>{r['category']}</td>
          <td class="num">{r['time_ms_per_client']:.3f} ms</td>
          <td class="num">{r['time_ms_5clients']:.3f} ms</td>
          <td class="num">{int(r['bytes_per_client']):,} B</td>
          <td class="num">{int(r['bytes_5clients']):,} B</td>
        </tr>""")

    fig_files = sorted(GRAPHS.glob('fig*.png'))
    gallery_cards = []
    for fp in fig_files:
        rel = f"../results/graphs/{fp.name}"
        gallery_cards.append(f"""<div class="figcard">
          <div class="figname">{fp.stem.replace('_', ' ').title()}</div>
          <a href="{rel}" target="_blank"><img src="{rel}" alt="{fp.name}" loading="lazy"></a>
        </div>""")

    payload = {
        'models': df_models['model'].tolist(),
        'acc': [round(x * 100, 2) for x in df_models['accuracy'].tolist()],
        'f1': [round(x * 100, 2) for x in df_models['f1'].tolist()],
        'auc': [round(x * 100, 2) for x in df_models['roc_auc'].tolist()],
        'noise_p': df_noise['depolarizing_prob'].tolist(),
        'noise_qvic': df_noise['qvic_accuracy'].tolist(),
        'noise_ang': df_noise['anglevqc_accuracy'].tolist(),
        'pqc_ops': df_pqc['operation'].tolist(),
        'pqc_bytes': df_pqc['bytes_5clients'].tolist(),
        'abl_cfg': [c.replace('\n', ' ') for c in df_abl['configuration'].tolist()],
        'abl_acc': [round(x * 100, 2) for x in df_abl['accuracy'].tolist()],
    }

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Quantum-Only FL-IDS | 18-Figure Research Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
:root{{--bg:#f1f5f9;--card:#fff;--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--purple:#7c3aed;--teal:#0d9488;--red:#dc2626;--green:#16a34a;--shadow:0 4px 16px rgba(0,0,0,0.06)}}
*{{box-sizing:border-box}} body{{margin:0;font-family:Inter,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--ink)}}
.top{{background:#0f172a;color:#fff;padding:30px 0 58px}}
.wrap{{max-width:1280px;margin:auto;padding:0 24px}}
.eyebrow{{font-size:12px;letter-spacing:.1em;text-transform:uppercase;font-weight:700;color:#a78bfa}}
h1{{font-size:27px;margin:8px 0}} .sub{{font-size:14px;color:#cbd5e1;line-height:1.5;max-width:960px}}
.main{{margin-top:-36px;padding-bottom:60px}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}
.card,.panel{{background:var(--card);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow)}}
.card{{padding:16px 18px}} .lab{{font-size:11px;color:var(--muted);font-weight:700;text-transform:uppercase}}
.k{{font-size:28px;font-weight:800;margin:6px 0 2px}} .k.purple{{color:var(--purple)}} .k.teal{{color:var(--teal)}} .k.red{{color:var(--red)}} .k.green{{color:var(--green)}}
.meta{{font-size:12px;color:var(--muted)}}
.panel{{padding:20px;margin-top:16px}} .panel h2{{font-size:17px;margin:0 0 4px}} .desc{{color:var(--muted);font-size:12.5px;margin-bottom:14px}}
.charts{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}} .chartbox{{height:310px;position:relative}}
.tablewrap{{overflow:auto;border:1px solid var(--line);border-radius:8px}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}} th{{background:#f8fafc;color:#475569;font-size:11px;text-transform:uppercase;padding:10px 12px;text-align:left}}
td{{padding:10px 12px;border-top:1px solid var(--line)}} .num{{font-variant-numeric:tabular-nums}}
.status{{display:inline-flex;padding:3px 8px;border-radius:999px;font-size:10.5px;font-weight:700}}
.status.clean{{background:#eff6ff;color:#1d4ed8}} .status.safe{{background:#f0fdf4;color:#15803d}} .status.danger{{background:#fef2f2;color:#b91c1c}}
.gallery{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}
.figcard{{border:1px solid var(--line);border-radius:10px;padding:10px;background:#fff}}
.figcard img{{width:100%;height:auto;border-radius:6px;display:block}}
.figname{{font-size:12px;font-weight:700;margin-bottom:8px;color:#334155}}
@media(max-width:980px){{.cards,.charts,.gallery{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<header class="top"><div class="wrap">
<div class="eyebrow">Quantum-Only Federated Intrusion Detection • {ds_info['dataset']}</div>
<h1>Quantum FL-IDS: QVIC, QFAS, QCFI, QPAS, QTRA &amp; Hybrid PQC Dashboard</h1>
<div class="sub">100% Quantum-Only benchmarking across 6 PennyLane quantum architectures, real ML-KEM-768 + ML-DSA-65 + AES-256-GCM cryptography, default.mixed NISQ noise channels, and all 18 generated publication figures.</div>
</div></header>

<main class="wrap main">
<section class="cards">
  <div class="card"><div class="lab">Proposed QVIC Accuracy</div><div class="k purple">{qvic_row['accuracy']*100:.2f}%</div><div class="meta">ROC-AUC: {qvic_row['roc_auc']:.4f} | 4 Qubits</div></div>
  <div class="card"><div class="lab">Best Other Quantum Model</div><div class="k teal">{best_other['accuracy']*100:.2f}%</div><div class="meta">{best_other['model']}</div></div>
  <div class="card"><div class="lab">FedAvg Under 10x Scaling</div><div class="k red">{scale_fedavg['accuracy']*100:.2f}%</div><div class="meta">F1: {scale_fedavg['f1']:.4f} (Vulnerable)</div></div>
  <div class="card"><div class="lab">QTRA Quantum Recovery</div><div class="k green">{scale_qtra['accuracy']*100:.2f}%</div><div class="meta">F1: {scale_qtra['f1']:.4f} (QCFI-Weighted)</div></div>
</section>

<section class="panel">
  <h2>1. Quantum-Only Model Comparison ({ds_info['dataset']})</h2>
  <div class="desc">All 6 models are trained and evaluated on the same stratified train/test split using PennyLane.</div>
  <div class="tablewrap"><table>
    <thead><tr><th>Quantum Model</th><th>Qubits</th><th>Params</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>ROC-AUC</th><th>Train Time</th></tr></thead>
    <tbody>{''.join(rows_models)}</tbody>
  </table></div>
</section>

<section class="charts">
  <div class="panel"><h2>Quantum Model Accuracy &amp; ROC-AUC (%)</h2><div class="chartbox"><canvas id="qChart"></canvas></div></div>
  <div class="panel"><h2>NISQ Noise Degradation (default.mixed)</h2><div class="chartbox"><canvas id="nChart"></canvas></div></div>
</section>

<section class="charts">
  <div class="panel"><h2>6-Component Quantum Ablation (10x Attack)</h2><div class="chartbox"><canvas id="aChart"></canvas></div></div>
  <div class="panel"><h2>PQC Wire Overhead (5 Clients)</h2><div class="chartbox"><canvas id="pChart"></canvas></div></div>
</section>

<section class="panel">
  <h2>2. Quantum Federated Aggregation Resilience (QVIC 4-Qubit)</h2>
  <div class="tablewrap"><table>
    <thead><tr><th>Attack</th><th>Aggregator</th><th>Accuracy</th><th>F1-Score</th><th>ROC-AUC</th><th>Val Loss</th></tr></thead>
    <tbody>{''.join(rows_agg)}</tbody>
  </table></div>
</section>

<section class="panel">
  <h2>3. Measured Post-Quantum Cryptography (FIPS 203 &amp; FIPS 204)</h2>
  <div class="tablewrap"><table>
    <thead><tr><th>Operation</th><th>Category</th><th>Time / Client</th><th>Time (5 Clients)</th><th>Bytes / Client</th><th>Bytes (5 Clients)</th></tr></thead>
    <tbody>{''.join(rows_pqc)}</tbody>
  </table></div>
</section>

<section class="panel">
  <h2>4. All 18 Quantum Output Figures (results/graphs/)</h2>
  <div class="desc">Click any figure to open full-resolution PNG.</div>
  <div class="gallery">{''.join(gallery_cards)}</div>
</section>
</main>

<script>
const D = {json.dumps(payload)};
new Chart(document.getElementById('qChart'), {{
  type:'bar',
  data:{{labels:D.models, datasets:[
    {{label:'Accuracy (%)', data:D.acc, backgroundColor:'#7c3aed', borderRadius:5}},
    {{label:'ROC-AUC (x100)', data:D.auc, backgroundColor:'#0d9488', borderRadius:5}}
  ]}},
  options:{{maintainAspectRatio:false, scales:{{y:{{min:50, max:100}}}}}}
}});
new Chart(document.getElementById('nChart'), {{
  type:'line',
  data:{{labels:D.noise_p.map(p=>'p='+p), datasets:[
    {{label:'QVIC (4Q)', data:D.noise_qvic, borderColor:'#7c3aed', tension:0.2}},
    {{label:'Angle-VQC (4Q)', data:D.noise_ang, borderColor:'#dc2626', borderDash:[5,5], tension:0.2}}
  ]}},
  options:{{maintainAspectRatio:false, scales:{{y:{{min:40, max:100}}}}}}
}});
new Chart(document.getElementById('aChart'), {{
  type:'bar',
  data:{{labels:D.abl_cfg, datasets:[{{label:'Accuracy (%)', data:D.abl_acc, backgroundColor:'#2563eb', borderRadius:5}}]}},
  options:{{maintainAspectRatio:false, scales:{{y:{{min:40, max:100}}}}}}
}});
new Chart(document.getElementById('pChart'), {{
  type:'bar',
  data:{{labels:D.pqc_ops, datasets:[{{label:'Bytes (5 Clients)', data:D.pqc_bytes, backgroundColor:'#0d9488', borderRadius:5}}]}},
  options:{{maintainAspectRatio:false}}
}});
</script>
</body></html>"""

    out = ROOT / 'dashboard' / 'index.html'
    out.write_text(html, encoding='utf-8')
    print('Updated Quantum-Only dashboard at', out)


if __name__ == '__main__':
    main()
