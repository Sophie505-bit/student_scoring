"""Verify target labels and Asia/Shanghai -> UTC timestamps against raw MOOCCubeX records."""

import csv
import gzip
import io
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def run(archive_path, output_path):
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open("first_attempts.csv") as file:
            targets = {(r["user_id"], r["task_id"]): (int(r["target"]), int(r["time_us"]))
                       for r in csv.DictReader(io.TextIOWrapper(file, encoding="utf-8"))}
        seen = set()
        matched = wrong_label = wrong_time = wrong_attempt = duplicates = 0
        with gzip.open(archive.open("problem.jsonl.gz"), "rt", encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                key = (row["user_id"], row["problem_id"])
                if key not in targets:
                    continue
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                matched += 1
                label, time_us = targets[key]
                wrong_label += int(int(row["is_correct"]) != label)
                wrong_attempt += int(int(row["attempts"]) != 1)
                dt = datetime.fromisoformat(row["submit_time"]).replace(
                    tzinfo=ZoneInfo("Asia/Shanghai"))
                wrong_time += int(round(dt.timestamp() * 1_000_000) != time_us)
    report = {"target_rows": len(targets), "matched_raw_pairs": matched,
              "missing_pairs": len(targets) - matched, "duplicate_raw_pairs": duplicates,
              "wrong_label": wrong_label, "attempts_not_one": wrong_attempt,
              "wrong_utc_microseconds_assuming_Asia_Shanghai": wrong_time,
              "rule": "Treat raw naive submit_time as Asia/Shanghai and compare with UTC Unix microseconds."}
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(*sys.argv[1:3])
