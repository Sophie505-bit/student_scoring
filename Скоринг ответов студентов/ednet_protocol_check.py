"""Small invariance checks for the shared EdNet evaluation protocol."""

import numpy as np

from ednet_protocol import auc_midrank, crossfit_question_difficulty


def run():
    assert auc_midrank([0, 1], [0.5, 0.5]) == 0.5
    assert auc_midrank([0, 1, 0, 1], [0.1, 0.2, 0.2, 0.2]) == 0.75
    data = {"user": np.array(["a", "a", "b", "b", "c", "c", "d", "d"]),
            "question": np.array(["q", "r", "q", "r", "q", "r", "q", "r"]),
            "target": np.array([1, 0, 0, 1, 1, 1, 0, 0])}
    fit = np.array([True] * 6 + [False] * 2)
    original = crossfit_question_difficulty(data, fit, folds=3)
    changed = {**data, "target": data["target"].copy()}
    changed["target"][0] ^= 1
    revised = crossfit_question_difficulty(changed, fit, folds=3)
    # Changing a student's labels cannot change that student's difficulty input.
    assert np.array_equal(original[:2], revised[:2])
    changed = {**data, "target": data["target"].copy()}
    changed["target"][-2:] ^= 1
    assert np.array_equal(original, crossfit_question_difficulty(changed, fit, folds=3))
    print("tie-aware AUC and student-grouped target encoding: passed")


if __name__ == "__main__":
    run()
