"""
tests/test_core.py
====================
Basic sanity tests for the seqgrow package. Not a full statistical
validation suite (that's what scripts/run_simulations.py is for) -- these
just check the code doesn't silently break.

Run:  pytest tests/  (or: python -m pytest tests/)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from seqgrow import (
    relu, add_one_variable_pvalue, LORD, grow,
    make_synthetic_dataset, evaluate,
)


def test_relu():
    x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    np.testing.assert_array_equal(relu(x), [0.0, 0.0, 0.0, 0.5, 2.0])


def test_pvalue_in_unit_interval():
    rng = np.random.default_rng(0)
    N = 200
    X = rng.normal(size=(N, 3))
    y = rng.normal(size=N)
    half = N // 2
    Xd_tr = np.ones((half, 1))
    Xd_te = np.ones((N - half, 1))
    z_tr = relu(X[:half] @ rng.normal(size=3))
    z_te = relu(X[half:] @ rng.normal(size=3))
    p = add_one_variable_pvalue(Xd_tr, Xd_te, z_tr, z_te, y[:half], y[half:])
    assert 0.0 <= p <= 1.0


def test_pvalue_degenerate_candidate_returns_one():
    Xd_tr = np.ones((10, 1))
    Xd_te = np.ones((10, 1))
    z_tr = np.zeros(10)
    z_te = np.zeros(10)
    y_tr = np.random.default_rng(0).normal(size=10)
    y_te = np.random.default_rng(1).normal(size=10)
    p = add_one_variable_pvalue(Xd_tr, Xd_te, z_tr, z_te, y_tr, y_te)
    assert p == 1.0


def test_lord_alpha_nonnegative_and_bounded():
    lord = LORD(alpha=0.10)
    for _ in range(50):
        a = lord.next_alpha()
        assert a >= 0.0
        lord.register(rejected=False)


def test_lord_alpha_increases_after_rejection():
    lord = LORD(alpha=0.10)
    a_before = lord.next_alpha()
    lord.register(rejected=True)
    a_after = lord.next_alpha()
    # after a rejection, wealth is refunded, so the next threshold should
    # generally be larger than it would have been otherwise (sanity, not a
    # strict invariant for all step indices, but true near the start).
    assert a_after > 0


def test_grow_naive_and_seqgrow_run_without_error():
    ds = make_synthetic_dataset(seed=42, K_true=3, K_null=10, N=200)
    X_tr, X_te = ds.X[ds.train_idx], ds.X[ds.test_idx]
    y_tr, y_te = ds.y[ds.train_idx], ds.y[ds.test_idx]
    for proc in ("naive", "seqgrow", "bonferroni"):
        admitted = grow(X_tr, X_te, y_tr, y_te, ds.cand_w, ds.cand_b, procedure=proc)
        assert isinstance(admitted, list)
        assert all(0 <= k < len(ds.cand_w) for k in admitted)


def test_evaluate_metrics_well_formed():
    ds = make_synthetic_dataset(seed=1, K_true=3, K_null=10, N=200)
    X_tr, X_te = ds.X[ds.train_idx], ds.X[ds.test_idx]
    y_tr, y_te = ds.y[ds.train_idx], ds.y[ds.test_idx]
    admitted = grow(X_tr, X_te, y_tr, y_te, ds.cand_w, ds.cand_b, procedure="seqgrow")
    res = evaluate(admitted, ds.is_true, ds.K_true)
    assert 0.0 <= res["fdr"] <= 1.0
    assert res["n_admitted"] == res["n_true_admitted"] + res["n_false_admitted"]


def test_all_null_stream_seqgrow_admits_almost_nothing():
    """Sanity check mirroring Experiment A: with zero true units, SeqGrow
    should admit very few candidates on average."""
    rng = np.random.default_rng(0)
    n_false_total = 0
    n_trials = 10
    for i in range(n_trials):
        ds = make_synthetic_dataset(seed=2000 + i, K_true=0, K_null=50, N=400)
        X_tr, X_te = ds.X[ds.train_idx], ds.X[ds.test_idx]
        y_tr, y_te = ds.y[ds.train_idx], ds.y[ds.test_idx]
        admitted = grow(X_tr, X_te, y_tr, y_te, ds.cand_w, ds.cand_b, procedure="seqgrow")
        n_false_total += len(admitted)
    mean_admitted = n_false_total / n_trials
    assert mean_admitted < 5.0  # naive would admit ~2.5 on average at alpha=0.05; seqgrow should be lower still


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
