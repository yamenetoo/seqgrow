"""
scripts/run_simulations.py
============================
Reproduces Simulations 1-2 from Section 5 of the paper: exact p-value
calibration under the global null (verifying Proposition 1), and
sensitivity of power/FDR to the number of true units (a further check
on Theorem 1's guarantee).

Run:  python scripts/run_simulations.py
Output: results/simulations/*.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from seqgrow import relu, add_one_variable_pvalue, make_synthetic_dataset, grow, evaluate

OUTDIR = os.path.join(os.path.dirname(__file__), "..", "results", "simulations")
os.makedirs(OUTDIR, exist_ok=True)


def simulation_1(n_trials=2000, sample_sizes=(100, 400, 1600), seed=123):
    """Verify Proposition 1: p_k ~ Uniform(0,1) exactly under the global
    null, at any sample size N."""
    print("=" * 70, "\nSimulation 1: p-value calibration under global null\n", "=" * 70)
    rng = np.random.default_rng(seed)
    rows = []
    for N in sample_sizes:
        pvals = []
        for _ in range(n_trials):
            X = rng.normal(size=(N, 5))
            y = rng.normal(size=N)  # pure noise, no relationship to X
            half = N // 2
            Xtr, Xte = X[:half], X[half:]
            ytr, yte = y[:half], y[half:]
            Xd_tr = np.ones((half, 1))
            Xd_te = np.ones((N - half, 1))
            w = rng.normal(size=5)
            b = rng.normal() * 0.3
            zt = relu(Xtr @ w + b)
            zv = relu(Xte @ w + b)
            p = add_one_variable_pvalue(Xd_tr, Xd_te, zt, zv, ytr, yte)
            pvals.append(p)
        pvals = np.array(pvals)
        ks_stat, ks_p = stats.kstest(pvals, "uniform")
        frac_below_05 = float(np.mean(pvals < 0.05))
        rows.append(dict(N=N, mean_p=pvals.mean(), frac_below_05=frac_below_05, ks_pvalue=ks_p))
        print(f"  N={N:5d}: mean(p)={pvals.mean():.3f} (expect 0.5)  "
              f"frac(p<0.05)={frac_below_05:.3f} (expect 0.05)  KS-test p-value={ks_p:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/simulation_1_calibration.csv", index=False)
    return df


def simulation_2(K_true_values=(1, 3, 6, 10, 15), K_null=50, n_trials=15, alpha=0.10, seed=200):
    """Sensitivity of SeqGrow's power/FDR to the number of true units
    competing for the same LORD wealth budget."""
    print("\n" + "=" * 70, "\nSimulation 2: sensitivity to number of true units\n", "=" * 70)
    rows = []
    for K_true in K_true_values:
        powers, fdrs = [], []
        for i in range(n_trials):
            sd = seed + i
            ds = make_synthetic_dataset(seed=sd, K_true=K_true, K_null=K_null)
            X_tr, X_te = ds.X[ds.train_idx], ds.X[ds.test_idx]
            y_tr, y_te = ds.y[ds.train_idx], ds.y[ds.test_idx]
            admitted = grow(X_tr, X_te, y_tr, y_te, ds.cand_w, ds.cand_b,
                             procedure="seqgrow", alpha=alpha)
            res = evaluate(admitted, ds.is_true, ds.K_true)
            powers.append(res["power"])
            fdrs.append(res["fdr"])
        rows.append(dict(K_true=K_true, power_mean=np.mean(powers), fdr_mean=np.mean(fdrs)))
        print(f"  K_true={K_true:3d}: mean power={np.mean(powers):.3f}  mean FDR={np.mean(fdrs):.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/simulation_2_K_true_sensitivity.csv", index=False)
    return df


if __name__ == "__main__":
    simulation_1()
    simulation_2()
    print(f"\nAll results saved to {OUTDIR}/")
