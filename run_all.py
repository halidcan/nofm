"""Runs the complete calculation from data/model_inputs.json to the tables and figures.

python run_all.py            trains the networks again, about 1 to 1.5 h on one core
python run_all.py --stored   uses the stored networks, a few minutes
"""
import os
import subprocess
import sys

STEPS = ["2_model_inputs", "3_train_networks", "4_leave_out", "5_evaluate", "6_propagation_study", "7_tables", "8_figures",
         "9_check", "11_sif_check", "12_grain_values", "13_branch_inputs", "14_monotonic_life"]
folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")
for step in STEPS:
    if "--stored" in sys.argv and step in ("3_train_networks", "4_leave_out"):
        continue
    print("\n" + step, flush=True)
    subprocess.run([sys.executable, os.path.join(folder, step + ".py")], check=True)
