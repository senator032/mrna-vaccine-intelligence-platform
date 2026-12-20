import os
from pathlib import Path
import subprocess
import sys

os.chdir(Path(__file__).resolve().parent)
os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('OMP_NUM_THREADS', '4')
for stage in ['risk_model', 'eda', 'attention', 'rag_index', 'report_generator', 'dashboard', 'portfolio', 'verify_pdf']:
    subprocess.run([sys.executable, f'src/{stage}.py'], check=True)
subprocess.run([sys.executable, '-m', 'unittest', 'discover'], check=True)
