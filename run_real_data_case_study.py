"""
scripts/run_real_data_case_study.py
=====================================
Reproduces the real-data case study from Section 7 of the paper: SeqGrow
vs. naive growth applied to the diabetes-progression benchmark of Efron,
Hastie, Johnstone & Tibshirani (2004), under 5-fold nested cross-validation.

Run:  python scripts/run_real_data_case_study.py
Output: results/real_data/*.csv and *.png
Requires: scikit-learn (for the bundled diabetes dataset)
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from seqgrow import relu, grow, load_diabetes_dataset

OUTDIR = os.path.join(os.path.dirname(__file__), "..", "results", "real_data")
os.makedirs(OUTDIR, exist_ok=True)

M_CANDIDATES = 60
ALPHA_TARGET = 0.10
SEED = 0


def main():
    rng = np.random.default_rng(SEED)
    X_raw, y, feat_names = load_diabetes_dataset()
    N, D = X_raw.shape
    print(f"Diabetes dataset: N={N} patients, D={D} baseline variables: {feat_names}")

    cand_w = rng.normal(size=(M_CANDIDATES, D))
    cand_b = rng.normal(size=M_CANDIDATES) * 0.3
    order = rng.permutation(M_CANDIDATES)
    cand_w, cand_b = cand_w[order], cand_b[order]

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []

    for fold, (fit_idx, eval_idx) in enumerate(kf.split(X_raw)):
        X_fit, y_fit = X_raw[fit_idx], y[fit_idx]
        X_eval, y_eval = X_raw[eval_idx], y[eval_idx]

        perm = rng.permutation(len(fit_idx))
        half = len(perm) // 2
        gtr, gte = perm[:half], perm[half:]
        Xg_tr, yg_tr = X_fit[gtr], y_fit[gtr]
        Xg_te, yg_te = X_fit[gte], y_fit[gte]

        for proc in ("naive", "seqgrow"):
            admitted = grow(Xg_tr, Xg_te, yg_tr, yg_te, cand_w, cand_b,
                             procedure=proc, alpha=ALPHA_TARGET)

            if admitted:
                Z_fit = np.column_stack(
                    [np.ones(len(fit_idx))]
                    + [relu(X_fit @ cand_w[k] + cand_b[k]) for k in admitted]
                )
                Z_eval = np.column_stack(
                    [np.ones(len(eval_idx))]
                    + [relu(X_eval @ cand_w[k] + cand_b[k]) for k in admitted]
                )
                beta_final, _, _, _ = np.linalg.lstsq(Z_fit, y_fit, rcond=None)
                pred = Z_eval @ beta_final
            else:
                pred = np.full(len(eval_idx), y_fit.mean())

            ss_res = np.sum((y_eval - pred) ** 2)
            ss_tot = np.sum((y_eval - y_eval.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot
            rows.append(dict(fold=fold, procedure=proc, n_admitted=len(admitted), r2=r2))

    df = pd.DataFrame(rows)
    print("\nPer-fold results:")
    print(df.to_string(index=False))
    print("\nSummary (mean over 5 folds):")
    print(df.groupby("procedure")[["n_admitted", "r2"]].agg(["mean", "std"]).to_string())
    df.to_csv(f"{OUTDIR}/real_data_results.csv", index=False)

    # Reference: plain linear regression, no hidden units
    lin_r2 = []
    for fit_idx, eval_idx in kf.split(X_raw):
        Xf = np.column_stack([np.ones(len(fit_idx)), X_raw[fit_idx]])
        Xe = np.column_stack([np.ones(len(eval_idx)), X_raw[eval_idx]])
        beta, _, _, _ = np.linalg.lstsq(Xf, y[fit_idx], rcond=None)
        pred = Xe @ beta
        ss_res = np.sum((y[eval_idx] - pred) ** 2)
        ss_tot = np.sum((y[eval_idx] - y[eval_idx].mean()) ** 2)
        lin_r2.append(1 - ss_res / ss_tot)
    lin_r2_mean = float(np.mean(lin_r2))
    print(f"\nPlain linear regression (10 raw covariates): "
          f"mean R^2 = {lin_r2_mean:.3f} (+/- {np.std(lin_r2):.3f})")

    # Bar chart, matching Figure 12 in the paper
    pivot = df.pivot(index="fold", columns="procedure", values="r2")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(pivot))
    width = 0.35
    ax.bar(x - width / 2, pivot["naive"], width, label="Naive", color="#00549f")
    ax.bar(x + width / 2, pivot["seqgrow"], width, label="SeqGrow", color="#e69138")
    ax.axhline(lin_r2_mean, color="gray", linestyle="--",
               label=f"plain linear regression (R²={lin_r2_mean:.3f})")
    ax.set_xticks(x); ax.set_xticklabels([f"Fold {i}" for i in pivot.index])
    ax.set_ylabel("Out-of-sample $R^2$")
    ax.set_title("Real-data case study: diabetes progression")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/real_data_r2_by_fold.png", dpi=130)
    plt.close()

    print(f"\nAll results saved to {OUTDIR}/")


if __name__ == "__main__":
    main()
