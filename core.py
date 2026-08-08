"""
seqgrow.core
============
Core statistical machinery underlying the SeqGrow paper:
  - relu(): activation for candidate ReLU hidden units
  - add_one_variable_pvalue(): honest, sample-split score/Wald-type test
  - LORD: online false-discovery-rate control (Javanmard & Montanari, 2018)
  - grow(): the generic candidate-admission loop shared by every procedure
    (naive fixed-alpha, SeqGrow/LORD, Bonferroni)

This module has NO side effects (no I/O, no plotting) so it can be imported
by scripts, tests, or notebooks without pulling in matplotlib/pandas.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def relu(z: np.ndarray) -> np.ndarray:
    """Rectified linear unit activation."""
    return np.maximum(z, 0.0)


def add_one_variable_pvalue(
    Xd_train: np.ndarray,
    Xd_test: np.ndarray,
    z_train: np.ndarray,
    z_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> float:
    """Honest (sample-split) p-value for whether candidate feature z improves
    the fit, given the currently-admitted design matrix.

    Coefficients for the currently admitted set are fit on the TRAIN fold
    only; the candidate's incremental contribution is tested only on the
    disjoint TEST fold's out-of-sample residual. This is exactly (not
    asymptotically) valid under Gaussian errors -- see Proposition 1 in the
    paper.

    Parameters
    ----------
    Xd_train, Xd_test : design matrices (intercept + currently admitted
        units) evaluated on the train/test folds respectively.
    z_train, z_test : the new candidate feature evaluated on the same folds.
    y_train, y_test : responses on the same folds.

    Returns
    -------
    p_value : float in [0, 1]. Returns 1.0 for degenerate candidates
        (e.g. a ReLU feature that is constant/zero on the test fold).
    """
    if np.std(z_test) < 1e-10 or np.std(z_train) < 1e-10:
        return 1.0

    beta_hat, _, _, _ = np.linalg.lstsq(Xd_train, y_train, rcond=None)
    resid_test = y_test - Xd_test @ beta_hat

    X_simple = np.column_stack([np.ones(len(z_test)), z_test])
    try:
        beta2, _, _, _ = np.linalg.lstsq(X_simple, resid_test, rcond=None)
        resid2 = resid_test - X_simple @ beta2
        n, p = X_simple.shape
        dof = n - p
        if dof <= 0:
            return 1.0
        sigma2 = np.sum(resid2**2) / dof
        XtX_inv = np.linalg.inv(X_simple.T @ X_simple)
        se = np.sqrt(sigma2 * XtX_inv[-1, -1])
        t_stat = beta2[-1] / se if se > 0 else 0.0
        return float(2 * (1 - stats.t.cdf(np.abs(t_stat), dof)))
    except np.linalg.LinAlgError:
        return 1.0


def _gamma(j: int) -> float:
    """LORD discount sequence; sums to exactly 1 (Basel identity)."""
    return 6.0 / (np.pi**2 * j**2) if j >= 1 else 0.0


class LORD:
    """Online false-discovery-rate control (Javanmard & Montanari, 2018,
    "Online rules for control of false discovery rate and false discovery
    exceedance", Annals of Statistics).

    Usage
    -----
    >>> lord = LORD(alpha=0.10)
    >>> for p_value in stream_of_pvalues:
    ...     alpha_i = lord.next_alpha()
    ...     accept = p_value < alpha_i
    ...     lord.register(accept)
    """

    def __init__(self, alpha: float = 0.10, w0_frac: float = 0.5):
        self.alpha = alpha
        self.w0 = alpha * w0_frac
        self.rejection_times: list[int] = []
        self.i = 0

    def next_alpha(self) -> float:
        self.i += 1
        i = self.i
        a_i = _gamma(i) * self.w0
        if self.rejection_times:
            tau1 = self.rejection_times[0]
            a_i += (self.alpha - self.w0) * _gamma(i - tau1)
            for tau_j in self.rejection_times[1:]:
                a_i += self.alpha * _gamma(i - tau_j)
        return a_i

    def register(self, rejected: bool) -> None:
        if rejected:
            self.rejection_times.append(self.i)


def grow(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    cand_w: np.ndarray,
    cand_b: np.ndarray,
    procedure: str = "seqgrow",
    alpha: float = 0.10,
) -> list[int]:
    """Run one candidate-admission procedure over a stream of ReLU
    candidates, returning the list of admitted candidate indices.

    Parameters
    ----------
    X_train, X_test : (n, d) input matrices for the growth train/test folds.
    y_train, y_test : (n,) responses for the same folds.
    cand_w : (M, d) candidate incoming-weight vectors, in arrival order.
    cand_b : (M,) candidate biases, in arrival order.
    procedure : one of {"naive", "seqgrow", "bonferroni"}.
    alpha : target level (per-test level for "naive"; target FDR for
        "seqgrow"; family-wise budget for "bonferroni", using alpha/M).

    Returns
    -------
    admitted : list of indices (into cand_w/cand_b) that were admitted,
        in admission order.
    """
    M = len(cand_w)
    Xd_tr = np.ones((len(X_train), 1))
    Xd_te = np.ones((len(X_test), 1))
    admitted: list[int] = []

    lord = LORD(alpha=alpha) if procedure == "seqgrow" else None
    bonf_alpha = alpha / M if procedure == "bonferroni" else None

    for k in range(M):
        w_k, b_k = cand_w[k], cand_b[k]
        zt = relu(X_train @ w_k + b_k)
        zv = relu(X_test @ w_k + b_k)
        p = add_one_variable_pvalue(Xd_tr, Xd_te, zt, zv, y_train, y_test)

        if procedure == "naive":
            accept = p < alpha
        elif procedure == "bonferroni":
            accept = p < bonf_alpha
        elif procedure == "seqgrow":
            a_i = lord.next_alpha()
            accept = p < a_i
            lord.register(accept)
        else:
            raise ValueError(f"unknown procedure: {procedure!r}")

        if accept:
            Xd_tr = np.column_stack([Xd_tr, zt])
            Xd_te = np.column_stack([Xd_te, zv])
            admitted.append(k)

    return admitted
