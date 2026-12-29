"""Folders of the package, and one thread per process so that the trainings can be repeated exactly."""
import os
import sys

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
NETWORKS = os.path.join(RESULTS, "networks")
LEFT_OUT = os.path.join(RESULTS, "left_out")
TABLES = os.path.join(RESULTS, "tables")
FIGURES = os.path.join(RESULTS, "figures")
sys.path.insert(0, ROOT)
for _folder in (NETWORKS, LEFT_OUT, TABLES, FIGURES):
    os.makedirs(_folder, exist_ok=True)
