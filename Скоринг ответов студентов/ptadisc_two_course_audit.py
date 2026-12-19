"""Audit strict cross-course histories in two original PTADisc response logs.

Usage: python ptadisc_two_course_audit.py course_a.csv course_b.csv result.json
The course names are derived from the parent directory names if available.
"""

import collections
import csv
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path


VALID_TARGET_STATUSES = {"ACCEPTED", "WRONG_ANSWER", "PARTIAL_ACCEPTED"}


def read_course(path: Path, course: str):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"submission_id", "user_id", "create_at", "problem_set_problem_id", "status"}
    missing = required - set(rows[0] if rows else [])
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    for row in rows:
        row["_course"] = course
        row["_time"] = datetime.fromisoformat(row["create_at"])
    return rows


def main(path_a: Path, path_b: Path, output: Path, course_a: str, course_b: str):
    rows_a = read_course(path_a, course_a)
    rows_b = read_course(path_b, course_b)
    raw_columns = [c for c in rows_a[0] if not c.startswith("_")]
    row_keys_a = {tuple(r[c] for c in raw_columns) for r in rows_a}
    row_keys_b = {tuple(r[c] for c in raw_columns) for r in rows_b}
    submissions_a = {r["submission_id"] for r in rows_a}
    submissions_b = {r["submission_id"] for r in rows_b}
    items_a = {r["problem_set_problem_id"] for r in rows_a}
    items_b = {r["problem_set_problem_id"] for r in rows_b}
    users_a = {r["user_id"] for r in rows_a}
    users_b = {r["user_id"] for r in rows_b}
    shared = users_a & users_b
    ambiguous_submissions = submissions_a & submissions_b
    clean_a = [r for r in rows_a if r["submission_id"] not in ambiguous_submissions]
    clean_b = [r for r in rows_b if r["submission_id"] not in ambiguous_submissions]
    clean_users_a = {r["user_id"] for r in clean_a}
    clean_users_b = {r["user_id"] for r in clean_b}
    clean_shared_users = clean_users_a & clean_users_b
    by_user = collections.defaultdict(list)
    for row in itertools.chain(clean_a, clean_b):
        if row["user_id"] in clean_shared_users:
            by_user[row["user_id"]].append(row)

    target_counts = collections.Counter()
    shared_submission_lengths = []
    example = None
    for user_id, history in by_user.items():
        history.sort(key=lambda r: (r["_time"], r["_course"], r["submission_id"]))
        seen_submission = set()
        seen_item = set()
        past_courses = set()
        past_rows = 0
        for time, block_iter in itertools.groupby(history, key=lambda r: r["_time"]):
            block = list(block_iter)
            for row in block:
                if row["status"] not in VALID_TARGET_STATUSES:
                    continue
                item_key = row["problem_set_problem_id"]
                if item_key in seen_item:
                    continue
                course = row["_course"]
                other = course_b if course == course_a else course_a
                target_counts[f"{course}:all_valid_first"] += 1
                if past_rows >= 20:
                    target_counts[f"{course}:after_20_prior_rows"] += 1
                    if other in past_courses:
                        target_counts[f"{course}:after_20_prior_rows_with_other_course"] += 1
                if len(seen_submission) >= 20:
                    target_counts[f"{course}:after_20_prior_submissions"] += 1
                    if other in past_courses:
                        target_counts[f"{course}:after_20_prior_submissions_with_other_course"] += 1
                        if example is None:
                            example = {
                                "user_id": user_id,
                                "target_time": time.isoformat(sep=" "),
                                "target_course": course,
                                "target_item": row["problem_set_problem_id"],
                                "target": int(row["status"] == "ACCEPTED"),
                                "prior_submissions": len(seen_submission),
                                "prior_rows": past_rows,
                                "prior_courses": sorted(past_courses),
                            }
            for row in block:
                seen_submission.add(row["submission_id"])
                seen_item.add(row["problem_set_problem_id"])
                past_courses.add(row["_course"])
            past_rows += len(block)
        shared_submission_lengths.append(len(seen_submission))

    result = {
        "course_a": course_a,
        "course_b": course_b,
        "rows": {course_a: len(rows_a), course_b: len(rows_b)},
        "users": {course_a: len(users_a), course_b: len(users_b)},
        "shared_users": len(shared),
        "exact_shared_rows": len(row_keys_a & row_keys_b),
        "rows_unique_to_course_a": len(row_keys_a - row_keys_b),
        "rows_unique_to_course_b": len(row_keys_b - row_keys_a),
        "shared_submission_ids": len(submissions_a & submissions_b),
        "rows_excluded_due_to_ambiguous_submission": {
            course_a: len(rows_a) - len(clean_a),
            course_b: len(rows_b) - len(clean_b),
        },
        "submission_ids": {course_a: len(submissions_a), course_b: len(submissions_b)},
        "shared_item_ids": len(items_a & items_b),
        "item_ids": {course_a: len(items_a), course_b: len(items_b)},
        "shared_user_fraction_of_course_a": len(shared) / len(users_a) if users_a else None,
        "shared_user_fraction_of_course_b": len(shared) / len(users_b) if users_b else None,
        "users_with_unambiguous_submissions_in_both_courses": len(clean_shared_users),
        "shared_user_breakdown_after_excluding_common_submissions": {
            "unique_to_a_only": len(shared & clean_users_a - clean_users_b),
            "unique_to_b_only": len(shared & clean_users_b - clean_users_a),
            "no_unique_submissions": len(shared - clean_users_a - clean_users_b),
        },
        "clean_shared_users_with_at_least_21_combined_submissions": sum(n >= 21 for n in shared_submission_lengths),
        "max_clean_combined_submissions_for_shared_user": max(shared_submission_lengths, default=0),
        "clean_target_counts": dict(target_counts),
        "clean_example_after_20_prior_submissions_with_other_course": example,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if len(sys.argv) not in {4, 6}:
        raise SystemExit("usage: script.py course_a.csv course_b.csv result.json [course_a course_b]")
    first, second, result_path = map(Path, sys.argv[1:4])
    first_name = sys.argv[4] if len(sys.argv) == 6 else first.parent.name
    second_name = sys.argv[5] if len(sys.argv) == 6 else second.parent.name
    main(first, second, result_path, first_name, second_name)
