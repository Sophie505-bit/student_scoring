"""Audit one original PTADisc response_log.csv without using derived KT tables."""

import collections
import csv
import json
import sys
from datetime import datetime
from pathlib import Path


def main(source: Path, destination: Path) -> None:
    rows = []
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        for line_no, row in enumerate(reader, 2):
            row["_line"] = line_no
            rows.append(row)

    by_user = collections.defaultdict(list)
    status = collections.Counter()
    problem_types = collections.Counter()
    scores = collections.Counter()
    status_score = collections.defaultdict(collections.Counter)
    missing = collections.Counter()
    invalid_time = 0
    for row in rows:
        for field in columns:
            if not row.get(field):
                missing[field] += 1
        status[row.get("status", "")] += 1
        problem_types[row.get("problem_type", "")] += 1
        scores[row.get("score", "")] += 1
        status_score[row.get("status", "")][row.get("score", "")] += 1
        try:
            row["_time"] = datetime.fromisoformat(row["create_at"])
        except (ValueError, KeyError):
            row["_time"] = None
            invalid_time += 1
        by_user[row.get("user_id", "")].append(row)

    duplicate_rows = len(rows) - len({tuple(row.get(c, "") for c in columns) for row in rows})
    submission_counts = collections.Counter(row["submission_id"] for row in rows)
    submission_sizes = sorted(submission_counts.values())
    submission_users = collections.defaultdict(set)
    submission_times = collections.defaultdict(set)
    for row in rows:
        submission_users[row["submission_id"]].add(row["user_id"])
        submission_times[row["submission_id"]].add(row["create_at"])
    user_lengths = sorted(len(user_rows) for user_rows in by_user.values())
    user_submission_lengths = sorted(
        len({r["submission_id"] for r in user_rows}) for user_rows in by_user.values()
    )
    positive = {"ACCEPTED"}
    eligible_strict_20 = 0
    first_eligible_strict_20 = 0
    first_eligible_strict_20_unambiguous_binary = 0
    first_eligible_strict_20_by_status = collections.Counter()
    rows_after_20_prior_submissions = 0
    first_rows_after_20_prior_submissions = 0
    users_with_eligible_rows_after_20_submissions = set()
    first_attempt_rows = 0
    tied_rows = 0
    reordered_users = 0
    repeated_user_item = 0
    timestamp_groups_with_multiple_submissions = 0
    example = None

    for user_id, user_rows in by_user.items():
        valid = [r for r in user_rows if r["_time"] is not None]
        if any(a["_time"] > b["_time"] for a, b in zip(valid, valid[1:])):
            reordered_users += 1
        valid.sort(key=lambda r: (r["_time"], r["_line"]))
        seen_items = set()
        seen_submissions = set()
        prior_count = 0
        prior_events = []
        for time, group_iter in __import__("itertools").groupby(valid, lambda r: r["_time"]):
            group = list(group_iter)
            if len({r["submission_id"] for r in group}) > 1:
                timestamp_groups_with_multiple_submissions += 1
            if len(group) > 1:
                tied_rows += len(group)
            for row in group:
                item = row["problem_set_problem_id"]
                is_first = item not in seen_items
                if not is_first:
                    repeated_user_item += 1
                else:
                    first_attempt_rows += 1
                if prior_count >= 20:
                    eligible_strict_20 += 1
                    if is_first:
                        first_eligible_strict_20 += 1
                        first_eligible_strict_20_by_status[row["status"]] += 1
                        if row["status"] in {"ACCEPTED", "WRONG_ANSWER"}:
                            first_eligible_strict_20_unambiguous_binary += 1
                        if example is None and prior_events:
                            example = {
                                "user_id": user_id,
                                "time": time.isoformat(sep=" "),
                                "target": int(row["status"] in positive),
                                "target_item": item,
                                "previous_events_count": len(prior_events),
                                "previous_events_first_3": prior_events[:3],
                                "previous_events_last_3": prior_events[-3:],
                            }
                if len(seen_submissions) >= 20:
                    rows_after_20_prior_submissions += 1
                    users_with_eligible_rows_after_20_submissions.add(user_id)
                    if is_first:
                        first_rows_after_20_prior_submissions += 1
            for row in group:
                seen_items.add(row["problem_set_problem_id"])
                seen_submissions.add(row["submission_id"])
                prior_events.append({
                    "time": time.isoformat(sep=" "),
                    "event_type": "response",
                    "item_id": row["problem_set_problem_id"],
                    "status": row["status"],
                    "score": row["score"],
                })
            prior_count += len(group)

    result = {
        "source": str(source),
        "columns": columns,
        "rows": len(rows),
        "users": len(by_user),
        "items": len({r["problem_set_problem_id"] for r in rows}),
        "submission_ids": len(submission_counts),
        "submission_ids_with_multiple_rows": sum(n > 1 for n in submission_counts.values()),
        "rows_in_multiple_row_submissions": sum(n for n in submission_counts.values() if n > 1),
        "submission_size_rows": {
            "min": submission_sizes[0],
            "median": submission_sizes[len(submission_sizes) // 2],
            "max": submission_sizes[-1],
        },
        "submission_ids_with_multiple_users": sum(len(v) > 1 for v in submission_users.values()),
        "submission_ids_with_multiple_timestamps": sum(len(v) > 1 for v in submission_times.values()),
        "exact_duplicate_rows": duplicate_rows,
        "missing_by_field": dict(missing),
        "invalid_time_rows": invalid_time,
        "status_counts": dict(status),
        "problem_type_counts": dict(problem_types),
        "score_counts": dict(scores),
        "status_by_score": {k: dict(v) for k, v in status_score.items()},
        "user_history_length": {
            "min": user_lengths[0],
            "median": user_lengths[len(user_lengths) // 2],
            "max": user_lengths[-1],
            "users_with_at_least_21_rows": sum(n >= 21 for n in user_lengths),
        },
        "user_submission_length": {
            "min": user_submission_lengths[0],
            "median": user_submission_lengths[len(user_submission_lengths) // 2],
            "max": user_submission_lengths[-1],
            "users_with_at_least_21_submissions": sum(n >= 21 for n in user_submission_lengths),
        },
        "users_with_unsorted_source_time": reordered_users,
        "rows_with_same_user_and_time_as_another_row": tied_rows,
        "user_timestamp_groups_with_multiple_submissions": timestamp_groups_with_multiple_submissions,
        "repeated_user_item_rows": repeated_user_item,
        "first_user_item_rows": first_attempt_rows,
        "rows_with_at_least_20_strict_earlier_rows": eligible_strict_20,
        "first_user_item_rows_with_at_least_20_strict_earlier_rows": first_eligible_strict_20,
        "first_user_item_rows_after_20_prior_rows_accepted_or_wrong": first_eligible_strict_20_unambiguous_binary,
        "first_user_item_rows_after_20_prior_rows_by_status": dict(first_eligible_strict_20_by_status),
        "rows_with_at_least_20_strict_earlier_submissions": rows_after_20_prior_submissions,
        "first_user_item_rows_with_at_least_20_strict_earlier_submissions": first_rows_after_20_prior_submissions,
        "users_with_eligible_rows_after_20_submissions": len(users_with_eligible_rows_after_20_submissions),
        "example": example,
    }
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
