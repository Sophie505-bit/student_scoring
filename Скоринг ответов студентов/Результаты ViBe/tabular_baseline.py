"""Sparse logistic baseline on precisely the ViBe sequence-experiment cohort/split."""

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".deps"))
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from ednet_protocol import auc_midrank


def metrics(y, p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(y, np.float64)
    return {"logloss": float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()),
            "brier": float(np.mean((p - y) ** 2)),
            "auc": auc_midrank(y, p)}


def main(with_video=False, with_cross_course=False):
    assert not with_cross_course or with_video, "Cross-course comparison keeps the video control fixed"
    source = Path(__file__).parent / "grouped_sequence_inputs.npz"
    out = ROOT / "work" / "vibe_audit" / (
        "tabular_cross_full_seed42" if with_cross_course else
        "tabular_video_full_seed42" if with_video else "tabular_full_seed42")
    out.mkdir(parents=True, exist_ok=True)
    with open(source, "rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    with np.load(source) as data:
        arrays = {name: data[name] for name in data.files}
    all_users = np.unique(arrays["user"])
    np.random.default_rng(42).shuffle(all_users)
    train_users = all_users[:int(.6 * len(all_users))]
    valid_users = all_users[int(.6 * len(all_users)):int(.8 * len(all_users))]
    test_users = all_users[int(.8 * len(all_users)):]
    split = {"train": np.flatnonzero(np.isin(arrays["user"], train_users)),
             "valid": np.flatnonzero(np.isin(arrays["user"], valid_users)),
             "test": np.flatnonzero(np.isin(arrays["user"], test_users))}
    print("split", {key: len(value) for key, value in split.items()}, flush=True)
    y = arrays["target"].astype(np.float64)
    count = arrays["prior_answers"].astype(np.float64)
    correct = arrays["prior_correct"].astype(np.float64)
    numeric = np.column_stack((np.log1p(count), (correct + 1) / (count + 2)))
    if with_video:
        is_video = arrays["kind_mixed"] == 2
        values = arrays["values_mixed"]
        video_steps = is_video.sum(axis=1)
        seconds = (np.expm1(values[:, :, 2]) * is_video).sum(axis=1)
        recent_gap = np.min(np.where(is_video, values[:, :, 5], np.inf), axis=1)
        recent_gap[~np.isfinite(recent_gap)] = 0
        numeric = np.column_stack((numeric, np.log1p(video_steps),
                                   np.log1p(seconds), recent_gap))
    cross_hash = None
    if with_cross_course:
        cross_path = Path(__file__).parent / "Межкурсовая история" / "cross_course_features.npz"
        with open(cross_path, "rb") as fh:
            cross_hash = hashlib.file_digest(fh, "sha256").hexdigest()
        with np.load(cross_path) as file:
            cross = {key: file[key] for key in file.files}
        for key in ("user", "offering", "course", "question", "target", "target_day"):
            assert np.array_equal(cross[key], arrays[key]), key
        other_count = cross["prior_other_answers"].astype(np.float64)
        other_correct = cross["prior_other_correct"].astype(np.float64)
        other_courses = cross["prior_other_courses"].astype(np.float64)
        numeric = np.column_stack((numeric, np.log1p(other_count),
                                   (other_correct + 1) / (other_count + 2),
                                   np.log1p(other_courses)))
    mean = numeric[split["train"]].mean(0)
    std = numeric[split["train"]].std(0)
    std[std < 1e-8] = 1
    numeric = (numeric - mean) / std
    n = len(y)
    q_n = int(arrays["question"].max()) + 1
    c_n = int(arrays["course"].max()) + 1
    dense_cols = 1 + numeric.shape[1]
    rows = np.tile(np.arange(n), dense_cols + 2)
    cols = np.concatenate(([np.full(n, i, np.int32) for i in range(dense_cols)] +
                           [dense_cols + arrays["question"].astype(np.int64),
                            dense_cols + q_n + arrays["course"].astype(np.int64)]))
    data_values = np.concatenate(([np.ones(n)] +
                                  [numeric[:, i] for i in range(numeric.shape[1])] +
                                  [np.ones(n), np.ones(n)]))
    X = sparse.coo_matrix((data_values, (rows, cols)), shape=(n, dense_cols + q_n + c_n)).tocsr()
    X.sort_indices()

    def fit(C):
        x_train, y_train = X[split["train"]], y[split["train"]]
        regularizer = np.full(X.shape[1], 1 / C, np.float64)
        regularizer[0] = 0  # intercept

        def objective(coef):
            logits = x_train @ coef
            p = expit(logits)
            loss = np.logaddexp(0, logits).sum() - y_train @ logits
            loss += .5 * np.dot(regularizer * coef, coef)
            grad = np.asarray(x_train.T @ (p - y_train)).ravel() + regularizer * coef
            return loss, grad

        answer = minimize(objective, np.zeros(X.shape[1]), method="L-BFGS-B",
                          jac=True, options={"maxiter": 600, "ftol": 1e-9})
        return answer.x, {"success": bool(answer.success), "message": str(answer.message),
                          "iterations": int(answer.nit), "gradient_inf": float(np.abs(answer.jac).max())}

    trials = []
    for C in (0.1, 1.0, 10.0):
        coef, convergence = fit(C)
        p_valid = expit(X[split["valid"]] @ coef)
        score = metrics(y[split["valid"]], p_valid)["logloss"]
        trials.append((score, C, coef, convergence))
        print("C", C, "validation", score, convergence, flush=True)
    validation, selected_C, coef, convergence = min(trials, key=lambda x: x[0])
    p_test = expit(X[split["test"]] @ coef)
    result = {"model": "sparse_logistic_answer_history_question_course" +
              ("_video" if with_video else "") + ("_cross_course" if with_cross_course else ""),
              "selected_C": selected_C, "validation_logloss": validation,
              "test_targets": len(p_test), "test_students": len(test_users),
              **metrics(y[split["test"]], p_test)}
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with gzip.open(out / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row_index", "user_id", "offering_id", "question_id",
                    "target_day", "target", "probability"])
        for ix, p in zip(split["test"], p_test):
            w.writerow((int(ix), int(arrays["user"][ix]), int(arrays["offering"][ix]),
                        int(arrays["question"][ix]), float(arrays["target_day"][ix]),
                        int(y[ix]), float(p)))
    protocol = {"source_sha256": digest, "split_seed": 42,
                "split": {key: {"targets": len(indices),
                                "students": len(np.unique(arrays["user"][indices]))}
                          for key, indices in split.items()},
                "features": (["past_answer_count", "past_correct_rate"] +
                             (["video_steps", "video_seconds", "latest_video_gap"] if with_video else []) +
                             (["safe_prior_other_course_answers", "safe_prior_other_course_correct_rate",
                               "safe_prior_other_courses"] if with_cross_course else []) +
                             ["target_question_id", "target_course_id"]),
                "cross_course_features_sha256": cross_hash,
                "cross_course_time_rule": "latest possible other-course event < earliest possible target" if with_cross_course else None,
                "feature_timing": "all past-answer features strictly before target; question and course known at target",
                "validation_C": [0.1, 1.0, 10.0],
                "selected_C": selected_C, "convergence": convergence,
                "numpy_version": np.__version__, "scipy_version": scipy.__version__}
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("tested", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-video", action="store_true")
    parser.add_argument("--with-cross-course", action="store_true")
    args = parser.parse_args()
    main(args.with_video, args.with_cross_course)
