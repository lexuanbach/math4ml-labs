#!/usr/bin/env python3
"""Run every chapter lab in textbook order, followed by the NumPy appendix."""
from pathlib import Path
import json, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]
chapters = json.loads((ROOT / 'labs/index.json').read_text())
for script in [ch['script'] for ch in chapters] + ['code/appendix_numpy.py']:
    print(f'Running {script}', flush=True)
    subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)
print('All 15 chapter labs and the NumPy appendix passed.')
