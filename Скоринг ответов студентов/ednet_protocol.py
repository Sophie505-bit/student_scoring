"""Shared, student-grouped EdNet features and tie-aware metrics.

Every difficulty estimate for a training student uses other training students.
Validation/test rows use only the students in the corresponding fit set.
"""

import numpy as np


def auc_midrank(y, probability):
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(probability, dtype=np.float64)
    positives = int(y.sum())
    negatives = len(y) - positives
    if not positives or not negatives:
        return None
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    _, starts, counts = np.unique(sorted_p, return_index=True, return_counts=True)
    ranks = np.empty(len(y), dtype=np.float64)
    ranks[order] = np.repeat(starts + (counts + 1) / 2, counts)
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2)
                 / (positives * negatives))


def _difficulty(question_index, target, reference, query, smoothing):
    n = np.bincount(question_index[reference], minlength=question_index.max() + 1)
    s = np.bincount(question_index[reference], weights=target[reference],
                    minlength=len(n))
    global_prior = float(target[reference].mean())
    return (s[question_index[query]] + smoothing * global_prior) / (
        n[question_index[query]] + smoothing)


def crossfit_question_difficulty(data, fit, folds=5, seed=2026, smoothing=20):
    """Return one feature per row with student-grouped out-of-fold fit values."""
    fit = np.asarray(fit, dtype=bool)
    if not fit.any() or (~fit).sum() == 0:
        raise ValueError("fit and held-out rows must both be nonempty")
    target = np.asarray(data["target"], dtype=np.float64)
    user = np.asarray(data["user"])
    _, question_index = np.unique(data["question"], return_inverse=True)
    train_users = np.unique(user[fit])
    if len(train_users) < 2:
        raise ValueError("at least two fit students are required")
    order = np.random.default_rng(seed).permutation(train_users)
    user_fold = {u: i % min(folds, len(order)) for i, u in enumerate(order)}
    result = np.empty(len(target), dtype=np.float32)
    for fold in range(min(folds, len(order))):
        query = fit & np.isin(user, [u for u, f in user_fold.items() if f == fold])
        reference = fit & ~query
        if query.any():
            result[query] = _difficulty(question_index, target, reference, query,
                                         smoothing)
    result[~fit] = _difficulty(question_index, target, fit, ~fit, smoothing)
    return result
