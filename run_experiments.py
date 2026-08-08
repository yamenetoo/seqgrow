"""
scripts/run_experiments.py
===========================
Reproduces Experiments A-G from Section 6 of the paper (the scenario-driven
stress tests): sanity checks, stream-length sweep, alpha calibration,
effect-size sweep, adversarial leakage test, order sensitivity, and the
Bonferroni baseline comparison.

Run:  python scripts/run_experiments.py
Output: results/experiments/*.csv and *.png
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from seqgrow import make_synthetic_dataset, grow, evaluate

OUTDIR = os.path.join(os.path.dirname(__file__), "..", "results", "experiments")
os.makedirs(OUTDIR, exist_ok=True)


def run_trial(seed, dataset_kwargs, alpha_target=0.10, procedures=("naive", "seqgrow")):
    ds = make_synthetic_dataset(seed=seed, **dataset_kwargs)
    X_tr, X_te = ds.X[ds.train_idx], ds.X[ds.test_idx]
    y_tr, y_te = ds.y[ds.train_idx], ds.y[ds.test_idx]
    out = {}
    for proc in procedures:
        admitted = grow(X_tr, X_te, y_tr, y_te, ds.cand_w, ds.cand_b,
                         procedure=proc, alpha=alpha_target)
        out[proc] = evaluate(admitted, ds.is_true, ds.K_true)
    return out


def aggregate(seeds, dataset_kwargs, alpha_target=0.10, procedures=("naive", "seqgrow")):
    rows = []
    for sd in seeds:
        res = run_trial(sd, dataset_kwargs, alpha_target, procedures)
        for proc in procedures:
            rows.append(dict(seed=sd, procedure=proc, **res[proc]))
    return pd.DataFrame(rows)


def experiment_a():
    print("=" * 70, "\nExperiment A: sanity checks\n", "=" * 70)
    df1 = aggregate(range(2000, 2020), dict(K_true=0, K_null=50))
    admit_rate = df1.groupby("procedure")["n_false_admitted"].mean() / 50
    print("(a1) All-null stream: mean fraction falsely admitted:")
    print(admit_rate.to_string())

    df2 = aggregate(range(2000, 2020), dict(K_true=10, K_null=0))
    print("\n(a2) All-true stream: mean power:")
    print(df2.groupby("procedure")["power"].mean().to_string())


def experiment_b():
    print("\n" + "=" * 70, "\nExperiment B: stream-length sweep\n", "=" * 70)
    k_null_values = [5, 10, 25, 50, 100, 200, 300]
    rows = []
    for k_null in k_null_values:
        df = aggregate(range(3000, 3015), dict(K_true=3, K_null=k_null))
        summ = df.groupby("procedure")["fdr"].agg(["mean", "std"])
        for proc in summ.index:
            rows.append(dict(K_null=k_null, procedure=proc,
                              fdr_mean=summ.loc[proc, "mean"], fdr_std=summ.loc[proc, "std"]))
        print(f"  K_null={k_null:4d}: " + "  ".join(
            f"{p}_FDR={summ.loc[p,'mean']:.3f}" for p in summ.index))

    df_b = pd.DataFrame(rows)
    df_b.to_csv(f"{OUTDIR}/experiment_B.csv", index=False)

    plt.figure(figsize=(6, 4))
    for proc, marker in [("naive", "o"), ("seqgrow", "s")]:
        sub = df_b[df_b.procedure == proc]
        plt.errorbar(sub.K_null, sub.fdr_mean, yerr=sub.fdr_std, marker=marker, label=proc, capsize=3)
    plt.axhline(0.10, color="gray", linestyle="--", label="target alpha=0.10")
    plt.xlabel("Number of null candidates (K_null)"); plt.ylabel("Empirical FDR")
    plt.title("FDR vs. stream length"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{OUTDIR}/experiment_B.png", dpi=130); plt.close()


def experiment_c():
    print("\n" + "=" * 70, "\nExperiment C: alpha calibration\n", "=" * 70)
    rows = []
    for a in [0.05, 0.10, 0.20, 0.30]:
        df = aggregate(range(4000, 4020), dict(K_true=3, K_null=50), alpha_target=a,
                        procedures=("seqgrow",))
        m, s = df.fdr.mean(), df.fdr.std()
        rows.append(dict(alpha_target=a, fdr_mean=m, fdr_std=s))
        print(f"  alpha={a:.2f} -> empirical FDR = {m:.3f} (+/- {s:.3f})")
    pd.DataFrame(rows).to_csv(f"{OUTDIR}/experiment_C.csv", index=False)


def experiment_d():
    print("\n" + "=" * 70, "\nExperiment D: effect-size sweep\n", "=" * 70)
    rows = []
    for nsd in [0.25, 0.5, 1.0, 2.0, 3.0]:
        df = aggregate(range(5000, 5015), dict(K_true=3, K_null=50, noise_sd=nsd))
        for proc in ["naive", "seqgrow"]:
            sub = df[df.procedure == proc]
            rows.append(dict(noise_sd=nsd, procedure=proc,
                              power_mean=sub.power.mean(), fdr_mean=sub.fdr.mean()))
        print(f"  noise_sd={nsd:.2f}: " + "  ".join(
            f"{p}_power={df[df.procedure==p].power.mean():.2f},FDR={df[df.procedure==p].fdr.mean():.2f}"
            for p in ["naive", "seqgrow"]))
    pd.DataFrame(rows).to_csv(f"{OUTDIR}/experiment_D.csv", index=False)


def experiment_e():
    print("\n" + "=" * 70, "\nExperiment E: adversarial leakage\n", "=" * 70)
    rows = []
    for lk in [0.0, 0.1, 0.25, 0.5, 1.0]:
        df = aggregate(range(6000, 6015), dict(K_true=3, K_null=50, leakage=lk))
        for proc in ["naive", "seqgrow"]:
            sub = df[df.procedure == proc]
            rows.append(dict(leakage=lk, procedure=proc, fdr_mean=sub.fdr.mean()))
        print(f"  leakage={lk:.2f}: " + "  ".join(
            f"{p}_FDR={df[df.procedure==p].fdr.mean():.3f}" for p in ["naive", "seqgrow"]))
    pd.DataFrame(rows).to_csv(f"{OUTDIR}/experiment_E.csv", index=False)


def experiment_f():
    print("\n" + "=" * 70, "\nExperiment F: stream-order sensitivity\n", "=" * 70)
    ds = make_synthetic_dataset(seed=7777, K_true=3, K_null=50)
    rows = []
    for order_seed in range(25):
        rng = np.random.default_rng(order_seed)
        perm = rng.permutation(len(ds.is_true))
        cand_w, cand_b, is_true = ds.cand_w[perm], ds.cand_b[perm], ds.is_true[perm]
        X_tr, X_te = ds.X[ds.train_idx], ds.X[ds.test_idx]
        y_tr, y_te = ds.y[ds.train_idx], ds.y[ds.test_idx]
        admitted = grow(X_tr, X_te, y_tr, y_te, cand_w, cand_b, procedure="seqgrow")
        res = evaluate(admitted, is_true, ds.K_true)
        rows.append(dict(order_seed=order_seed, **res))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/experiment_F.csv", index=False)
    print(f"  power: mean={df.power.mean():.3f} std={df.power.std():.3f} "
          f"range=({df.power.min():.2f},{df.power.max():.2f})")
    print(f"  FDR:   mean={df.fdr.mean():.3f} std={df.fdr.std():.3f} "
          f"range=({df.fdr.min():.2f},{df.fdr.max():.2f})")


def experiment_g():
    print("\n" + "=" * 70, "\nExperiment G: vs. Bonferroni\n", "=" * 70)
    df = aggregate(range(8000, 8030), dict(K_true=3, K_null=50),
                    procedures=("naive", "seqgrow", "bonferroni"))
    summ = df.groupby("procedure")[["power", "fdr"]].mean()
    print(summ.to_string())
    df.to_csv(f"{OUTDIR}/experiment_G.csv", index=False)


if __name__ == "__main__":
    experiment_a()
    experiment_b()
    experiment_c()
    experiment_d()
    experiment_e()
    experiment_f()
    experiment_g()
    print(f"\nAll results saved to {OUTDIR}/")
