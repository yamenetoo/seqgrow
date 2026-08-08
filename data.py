"""
seqgrow.data
============
Synthetic data generators with known ground truth, used throughout the
paper's experiments and simulations. Each candidate is a ReLU feature
z_k(x) = relu(w_k . x + b_k); "true" candidates have weight vectors
supported on the "relevant" input dimensions the true signal depends on,
and "null" candidates are supported on disjoint "irrelevant" dimensions,
making them exactly independent of the true signal by construction unless
`leakage > 0` is used to deliberately violate this (see Experiment E in
the paper).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import relu


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    cand_w: np.ndarray
    cand_b: np.ndarray
    is_true: np.ndarray
    train_idx: np.ndarray
    test_idx: np.ndarray
    K_true: int


def make_synthetic_dataset(
    seed: int,
    N: int = 800,
    D_relevant: int = 3,
    D_irrelevant: int = 12,
    K_true: int = 3,
    K_null: int = 47,
    noise_sd: float = 0.5,
    true_coef: np.ndarray | None = None,
    leakage: float = 0.0,
) -> Dataset:
    """Generate one synthetic dataset with a known sparse ground truth.

    Parameters
    ----------
    leakage : in [0, 1]. If > 0, null candidates' weight vectors get an
        `leakage`-scaled random component on the RELEVANT dimensions too,
        deliberately violating the clean-independence construction used
        by default (leakage=0). See Experiment E in the paper.
    """
    rng = np.random.default_rng(seed)
    D = D_relevant + D_irrelevant
    X = rng.normal(size=(N, D))

    if true_coef is None:
        true_coef = (
            np.array([3.0, -2.0, 1.5])[:K_true]
            if K_true <= 3
            else rng.normal(size=K_true) * 2.0
        )

    true_w = np.zeros((K_true, D))
    true_w[:, :D_relevant] = rng.normal(size=(K_true, min(D_relevant, D)))
    true_b = rng.normal(size=K_true) * 0.3

    if K_true > 0:
        Z_true = np.stack(
            [relu(X @ true_w[k] + true_b[k]) for k in range(K_true)], axis=1
        )
        y = 1.0 + Z_true @ true_coef + noise_sd * rng.normal(size=N)
    else:
        y = 1.0 + noise_sd * rng.normal(size=N)

    null_w = np.zeros((K_null, D))
    null_w[:, D_relevant:] = rng.normal(size=(K_null, D_irrelevant))
    if leakage > 0:
        null_w[:, :D_relevant] += leakage * rng.normal(size=(K_null, D_relevant))
    null_b = rng.normal(size=K_null) * 0.3

    cand_w = np.vstack([true_w, null_w])
    cand_b = np.concatenate([true_b, null_b])
    is_true = np.array([True] * K_true + [False] * K_null)

    order = rng.permutation(len(is_true))
    cand_w, cand_b, is_true = cand_w[order], cand_b[order], is_true[order]

    idx = rng.permutation(N)
    train_idx, test_idx = idx[: N // 2], idx[N // 2 :]

    return Dataset(
        X=X, y=y, cand_w=cand_w, cand_b=cand_b, is_true=is_true,
        train_idx=train_idx, test_idx=test_idx, K_true=K_true,
    )


def load_diabetes_dataset():
    """Load the real diabetes-progression benchmark (Efron, Hastie,
    Johnstone & Tibshirani, 2004, "Least Angle Regression", Annals of
    Statistics), bundled with scikit-learn. Returns (X, y, feature_names).
    """
    from sklearn.datasets import load_diabetes

    data = load_diabetes()
    X = data.data
    y = (data.target - data.target.mean()) / data.target.std()
    return X, y, list(data.feature_names)
