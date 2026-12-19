"""Merge the two leakage-safe EdNet history streams into one time sequence.

Input is the audited EdNet NPZ with submit_time and mixed_time. Historical
timestamp ties are ordered deterministically: submit before other action.
No event at or after the target opening time is included.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


MAX_EVENTS = 40


def build(input_path, output_path, audit_path):
    with np.load(input_path) as archive:
        data = {name: archive[name] for name in archive.files}
    n = len(data["target"])
    submit_dim = data["submit"].shape[2] + 1
    other_dim = data["mixed"].shape[2] + 1
    kind = np.zeros((n, MAX_EVENTS), np.uint8)
    submit = np.zeros((n, MAX_EVENTS, submit_dim), np.float32)
    other = np.zeros((n, MAX_EVENTS, other_dim), np.float32)
    time = np.zeros((n, MAX_EVENTS), np.int64)
    length = np.zeros(n, np.int16)
    tie_targets = tie_events = 0
    for i in range(n):
        target_time = int(data["time"][i])
        entries = []
        for j in range(int(data["submit_len"][i])):
            t = int(data["submit_time"][i, j])
            assert 0 < t < target_time
            entries.append((t, 1, j))
        for j in range(int(data["mixed_len"][i])):
            t = int(data["mixed_time"][i, j])
            assert 0 < t < target_time
            entries.append((t, 2, j))
        entries.sort(key=lambda x: (x[0], x[1], x[2]))
        assert 0 < len(entries) <= MAX_EVENTS
        counts = Counter(e[0] for e in entries)
        tied = sum(v for v in counts.values() if v > 1)
        tie_targets += bool(tied)
        tie_events += tied
        length[i] = len(entries)
        for k, (t, category, j) in enumerate(entries):
            kind[i, k] = category
            time[i, k] = t
            gap = np.log1p((target_time - t) / 1000) / 20
            if category == 1:
                submit[i, k, :-1] = data["submit"][i, j]
                submit[i, k, -1] = gap
            else:
                other[i, k, :-1] = data["mixed"][i, j]
                other[i, k, -1] = gap
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, kind=kind, submit=submit, other=other,
                        event_time=time, length=length,
                        user=data["user"], target_time=data["time"],
                        question=data["question"], part=data["part"],
                        target=data["target"], prior_answers=data["prior_answers"],
                        prior_right=data["prior_right"])
    audit = {"targets": n, "users": int(len(np.unique(data["user"]))),
             "max_events": MAX_EVENTS, "submit_feature_dim": submit_dim,
             "other_feature_dim": other_dim,
             "targets_with_history_timestamp_ties": int(tie_targets),
             "event_appearances_at_tied_timestamps": int(tie_events),
             "tie_order": "timestamp, then submit before other, then original within-type order",
             "all_events_strictly_before_target": True}
    Path(audit_path).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    build(*sys.argv[1:4])

