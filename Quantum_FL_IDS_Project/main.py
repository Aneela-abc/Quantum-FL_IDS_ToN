from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

print('=' * 68)
print(' QUANTUM-ONLY FEDERATED LEARNING - NETWORK INTRUSION DETECTION')
print('=' * 68)
print('1) Run Full Quantum-Only Suite & Generate All 18 Quantum Figures')
print('2) Regenerate All 18 Quantum Figures from Saved Metrics')
print('3) Start Interactive Quantum Dashboard (http://localhost:8000)')
print('4) Run Core Quantum, FL, and PQC Unit Tests')
print('=' * 68)

choice = input('Enter choice (1-4): ').strip()

if choice == '1':
    subprocess.run([sys.executable, str(ROOT / 'generate_all_18_figures.py'), '--run'], check=True)
    subprocess.run([sys.executable, str(ROOT / 'dashboard' / 'generate_dashboard.py')], check=True)
    print('\nDone! All 18 quantum figures and dashboard updated.')
elif choice == '2':
    subprocess.run([sys.executable, str(ROOT / 'generate_all_18_figures.py')], check=True)
    subprocess.run([sys.executable, str(ROOT / 'dashboard' / 'generate_dashboard.py')], check=True)
elif choice == '3':
    subprocess.run([sys.executable, str(ROOT / 'dashboard' / 'generate_dashboard.py')], check=True)
    subprocess.run([sys.executable, str(ROOT / 'dashboard' / 'server.py')], check=False)
elif choice == '4':
    subprocess.run([sys.executable, str(ROOT / 'tests' / 'test_core.py')], check=True)
else:
    print('Invalid choice. Please enter 1, 2, 3, or 4.')
