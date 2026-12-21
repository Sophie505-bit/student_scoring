"""Conservative, label-safe prior other-course answers for the fixed ViBe cohort."""

import bisect
import csv
import gzip
import hashlib
import json
import sys
from calendar import monthrange
from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".deps"))
import numpy as np

HERE = Path(__file__).parent
RAW = ROOT / "work" / "vibe_audit"
RAW.mkdir(parents=True, exist_ok=True)
DATASET = "vicharanashala-org/Verified_Active_Learning_at_Scale_Learner_Activity_Data_from_an_AI-Driven_Engagement_Platform"
SOURCE_SHA256 = {
    "offerings.csv.gz": "934AA721145BD7605E21700BF5E7FF130D38E99A366F64BD5DBCE9128C4BA05C",
    "quiz_question_scores.csv.gz": "534F0B689931EED6A6B5D8EA848F29255B9770E13BCF3B332FB6D578B4AB8F94",
}


def source_file(name):
    path = RAW / name
    if not path.exists():
        urlretrieve(f"https://huggingface.co/datasets/{DATASET}/resolve/main/data/{name}", path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    assert actual == SOURCE_SHA256[name], (name, actual)
    return path


def number(value, prefix):
    assert value.startswith(prefix)
    return int(value[len(prefix):])


def main():
    with np.load(HERE / "grouped_sequence_inputs.npz") as file:
        target = {key: file[key] for key in file.files}
    n = len(target["target"])
    users = set(map(int, np.unique(target["user"])))
    with gzip.open(source_file("offerings.csv.gz"), "rt", encoding="utf-8-sig", newline="") as fh:
        offerings = {number(row["offering_id"], "O"): row for row in csv.DictReader(fh)}
    bounds = {}
    course = {}
    for oid, row in offerings.items():
        year, month = map(int, row["start_month"].split("-"))
        bounds[oid] = (date(year, month, 1).toordinal(),
                       date(year, month, monthrange(year, month)[1]).toordinal())
        course[oid] = number(row["course_id"], "C")
    assert all(course[int(oid)] == int(cid) for oid, cid in zip(target["offering"], target["course"]))

    by_user = defaultdict(list)
    rows_total = rows_selected = 0
    with gzip.open(source_file("quiz_question_scores.csv.gz"), "rt", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            rows_total += 1
            if not row["person_id"].startswith("U"):
                continue
            uid = number(row["person_id"], "U")
            if uid not in users:
                continue
            # A partial score is neither a correct nor an incorrect binary answer.
            if row["status"] not in ("CORRECT", "INCORRECT"):
                continue
            oid = number(row["offering_id"], "O")
            latest_possible = bounds[oid][1] + float(row["submitted_day"])
            by_user[uid].append((latest_possible, course[oid],
                                 int(row["status"] == "CORRECT"), oid,
                                 float(row["submitted_day"]), row["status"]))
            rows_selected += 1
    print("source rows", rows_total, "selected user rows", rows_selected, flush=True)

    histories = {}
    for uid, events in by_user.items():
        for target_course in {int(target["course"][i]) for i in np.flatnonzero(target["user"] == uid)}:
            earlier_other = sorted((e for e in events if e[1] != target_course), key=lambda e: e[0])
            times = [e[0] for e in earlier_other]
            correct_prefix = [0]
            course_prefix = [0]
            seen = set()
            for event in earlier_other:
                correct_prefix.append(correct_prefix[-1] + event[2])
                seen.add(event[1])
                course_prefix.append(len(seen))
            histories[(uid, target_course)] = (times, correct_prefix, course_prefix, earlier_other)

    prior_count = np.empty(n, np.int32)
    prior_correct = np.empty(n, np.int32)
    prior_courses = np.empty(n, np.int16)
    example = None
    for i in range(n):
        uid = int(target["user"][i])
        oid = int(target["offering"][i])
        cid = int(target["course"][i])
        earliest_target = bounds[oid][0] + float(target["target_day"][i])
        times, correct_prefix, course_prefix, events = histories[(uid, cid)]
        k = bisect.bisect_left(times, earliest_target)
        prior_count[i] = k
        prior_correct[i] = correct_prefix[k]
        prior_courses[i] = course_prefix[k]
        if example is None and k > 0:
            last = events[k - 1]
            example = {"user": uid, "target_offering": oid, "target_course": cid,
                       "target_question": int(target["question"][i]),
                       "target_day": float(target["target_day"][i]),
                       "target_earliest_ordinal": earliest_target,
                       "other_course_prior_answers": k,
                       "last_safe_other_event": {"offering": last[3], "course": last[1],
                                                 "relative_day": last[4], "status": last[5],
                                                 "latest_possible_ordinal": last[0]}}
    assert (prior_count > 0).all(), "Cohort promised at least one provably prior other-course answer"
    assert np.all(prior_correct <= prior_count)
    assert np.all(prior_courses >= 1)
    out = HERE / "Межкурсовая история"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "cross_course_features.npz",
                        user=target["user"], offering=target["offering"],
                        course=target["course"], question=target["question"],
                        target_day=target["target_day"], target=target["target"],
                        prior_other_answers=prior_count,
                        prior_other_correct=prior_correct,
                        prior_other_courses=prior_courses)
    summary = {"targets": n, "students": len(users), "source_rows": rows_total,
               "selected_user_rows": rows_selected,
               "with_safe_other_course_answer": int((prior_count > 0).sum()),
               "median_other_answers": float(np.median(prior_count)),
               "p90_other_answers": float(np.quantile(prior_count, .9)),
               "max_other_answers": int(prior_count.max()),
               "median_other_courses": float(np.median(prior_courses)),
               "time_rule": "latest possible other-course timestamp < earliest possible target timestamp",
               "example": example}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
