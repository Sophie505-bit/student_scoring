"""Paired student bootstrap of ViBe sequence models versus the tabular baseline."""

import csv
import gzip
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".deps"))
import numpy as np

tabular = Path(__file__).parent / "Табличный контроль" / "predictions.csv.gz"
tabular_video = Path(__file__).parent / "Табличный контроль с видео" / "predictions.csv.gz"
sequence = Path(__file__).parent / "Последовательные модели" / "predictions.csv.gz"
output = Path(__file__).parent / "paired_contrasts.csv"


def read(path, group=None):
    result = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if group is not None and (row["mode"], row["backbone"]) != group:
                continue
            ix = int(row["row_index"])
            assert ix not in result, (path, ix)
            result[ix] = (int(row["user_id"]), int(row["offering_id"]),
                          int(row["question_id"]), float(row["target_day"]),
                          int(row["target"]), float(row["probability"]))
    return result


reference = read(tabular)
video_reference = read(tabular_video)
contrasts = []
candidates = [("tabular_video", video_reference, "tabular_answer_history", reference)]
if sequence.exists():
    for mode in ("answer", "mixed"):
        for backbone in ("gru", "perseus_bert"):
            name = mode + "/" + backbone
            data = read(sequence, (mode, backbone))
            candidates.append((name, data, "tabular_answer_history", reference))
            candidates.append((name, data, "tabular_video", video_reference))
for candidate_name, candidate, reference_name, reference in candidates:
        assert candidate.keys() == reference.keys()
        ix = sorted(reference)
        a = np.array([candidate[i] for i in ix])
        b = np.array([reference[i] for i in ix])
        assert np.array_equal(a[:, :3], b[:, :3])
        assert np.allclose(a[:, 3], b[:, 3], atol=1e-10)
        assert np.array_equal(a[:, 4], b[:, 4])
        y = a[:, 4]
        pa = np.clip(a[:, 5], 1e-6, 1 - 1e-6)
        pb = np.clip(b[:, 5], 1e-6, 1 - 1e-6)
        loss_a = -(y * np.log(pa) + (1 - y) * np.log1p(-pa))
        loss_b = -(y * np.log(pb) + (1 - y) * np.log1p(-pb))
        diff = loss_a - loss_b
        students, inverse = np.unique(a[:, 0], return_inverse=True)
        sums = np.bincount(inverse, weights=diff)
        counts = np.bincount(inverse)
        boot = np.random.default_rng(2026).integers(len(students), size=(2000, len(students)))
        boot_diff = sums[boot].sum(1) / counts[boot].sum(1)
        contrasts.append({"candidate": candidate_name,
                          "reference": reference_name,
                          "delta_logloss": float(diff.mean()),
                          "ci_low": float(np.quantile(boot_diff, .025)),
                          "ci_high": float(np.quantile(boot_diff, .975)),
                          "test_targets": len(ix), "test_students": len(students)})
with open(output, "w", encoding="utf-8", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(contrasts[0]))
    writer.writeheader()
    writer.writerows(contrasts)
print(output)
for row in contrasts:
    print(row)
