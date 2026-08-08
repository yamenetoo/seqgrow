"""
seqgrow.metrics
===============
Evaluation metrics computed from an admitted candidate set against the
known ground truth (synthetic experiments only -- real data has no ground
truth to check against, see scripts/run_real_data_case_study.py).
"""
from __future__ import annotations

import numpy as np


def evaluate(admitted: list[int], is_true: np.ndarray, K_true: int) -> dict:
    """Compute power and empirical FDR for an admitted candidate set.

    Parameters
    ----------
    admitted : indices of admitted candidates (as returned by seqgrow.core.grow).
    is_true : boolean array, same indexing as candidates, True iff candidate
        is part of the true generative process.
    K_true : total number of true candidates in the stream (denominator for power).

    Returns
    -------
    dict with keys: n_admitted, n_true_admitted, n_false_admitted, power, fdr.
    """
    admitted = np.asarray(admitted, dtype=int)
    if len(admitted) == 0:
        n_true = n_false = 0
    else:
        flags = is_true[admitted]
        n_true = int(flags.sum())
        n_false = int((~flags).sum())
    n_adm = n_true + n_false
    return dict(
        n_admitted=n_adm,
        n_true_admitted=n_true,
        n_false_admitted=n_false,
        power=(n_true / K_true) if K_true > 0 else float("nan"),
        fdr=(n_false / n_adm) if n_adm > 0 else 0.0,
    )
