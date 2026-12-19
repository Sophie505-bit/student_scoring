"""Prepare leakage-safe, fixed MoocRadar RQ2 inputs for PyTorch GRU in Colab."""

import json
import sys
from pathlib import Path

import numpy as np

from moocradar_rq2_experiment import build_targets, make_matrix, task_prior, user_split

SEEDS = (42, 43, 44, 45, 46)


def sequence_array(rows, variant):
    values = np.zeros((len(rows), 20, 4), dtype=np.float32)
    lengths = np.zeros(len(rows), dtype=np.int16)
    for i, row in enumerate(rows):
        # ordered_tail is newest first. GRU receives oldest first, with real events as a prefix.
        events = row[f"sequence_last20_{variant}"][::-1]
        lengths[i] = max(1, len(events))
        for j, (correct, log_gap, same_course) in enumerate(events):
            values[i, j] = correct, log_gap, same_course, 1.0
    return values, lengths


def run(problem_path, sequence_path, output_path):
    rows, _, selection = build_targets(problem_path, sequence_path)
    if not selection["selected_targets"]:
        raise ValueError("no eligible targets after selection")
    target = np.asarray([r["target"] for r in rows], dtype=np.float32)
    payload = {"target": target,
               "user_id": np.asarray([r["user_id"] for r in rows]),
               "time": np.asarray([r["time"] for r in rows]),
               "problem_id": np.asarray([r["problem_id"] for r in rows]),
               "course_id": np.asarray([r["course_id"] for r in rows])}
    for variant in ("same", "all"):
        payload[f"seq_{variant}"], payload[f"len_{variant}"] = sequence_array(rows, variant)
    for seed in SEEDS:
        train = user_split(rows, seed)
        prior, _ = task_prior(rows, train)
        payload[f"train_{seed}"] = train
        for variant in ("same", "all"):
            payload[f"base_{variant}_{seed}"] = make_matrix(rows, train, prior, variant).astype(np.float32)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    metadata = {"seeds": SEEDS, "selection": selection, "rows": len(rows),
                "shape_seq_all": payload["seq_all"].shape,
                "shape_seq_same": payload["seq_same"].shape,
                "protocol": "Same targets/user splits as moocradar_rq2_stability.py. Base features calculated separately per split from training users. Strictly earlier histories, max 20 events, oldest-to-newest. Fourth event field is presence mask. No target-label leakage."}
    output_path.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return output_path


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    run(*sys.argv[1:])
