"""
scripts/reproduce_all.py
==========================
Runs every script needed to reproduce all results reported in the paper
(Simulations 1-2, Experiments A-G, and the real-data case study), in order.

Run:  python scripts/reproduce_all.py
Takes a few minutes on a laptop CPU. Results land under results/.
"""
import subprocess
import sys
import os

HERE = os.path.dirname(__file__)
SCRIPTS = [
    "run_simulations.py",
    "run_experiments.py",
    "run_real_data_case_study.py",
]

if __name__ == "__main__":
    for script in SCRIPTS:
        path = os.path.join(HERE, script)
        print(f"\n{'#'*70}\n# Running {script}\n{'#'*70}\n")
        result = subprocess.run([sys.executable, path])
        if result.returncode != 0:
            print(f"\n{script} exited with code {result.returncode}; stopping.")
            sys.exit(result.returncode)
    print("\nAll scripts completed successfully. See results/ for CSVs and figures.")
