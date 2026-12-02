#!/usr/bin/env python3
"""Run every chapter lab in textbook order, followed by supplemental examples and NumPy appendix."""
from pathlib import Path
import json, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]
chapters = json.loads((ROOT / 'labs/index.json').read_text())
for script in [ch['script'] for ch in chapters] + ['code/logic_foundations.py', 'code/bayesian_networks.py', 'code/learning_theory.py', 'code/mdp.py', 'code/universal_approximation.py', 'code/audit_geometry.py', 'code/appendix_numpy.py']:
    print(f'Running {script}', flush=True)
    subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)
print('All 15 chapter labs, the logic, Bayesian-network, learning-theory, MDP approximation and geometric examples, and the NumPy appendix passed.')
