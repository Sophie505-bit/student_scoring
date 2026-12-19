"""Audit the two original MOOC-Radar JSON files downloaded from the author link.

Usage: python moocradar_original_audit.py problem.json student-problem-fine.json
The script writes only an aggregate report next to itself; source files stay put.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def main(problem_path: Path, sequence_path: Path) -> None:
    problem_rows = [json.loads(line) for line in problem_path.open(encoding="utf-8") if line.strip()]
    courses = {str(row["problem_id"]): row.get("course_id") for row in problem_rows}
    with sequence_path.open(encoding="utf-8") as source:
        users = json.load(source)

    problem_keys = Counter(key for row in problem_rows for key in row)
    event_keys = Counter()
    attempts = Counter()
    labels = Counter()
    lengths = []
    missing_course = missing_time = wrong_order = tied_times = ambiguous_same_time_problem = 0
    missing_score = 0
    repeated_problem = first_attempt_targets = eligible_20 = eligible_cross = 0
    eligible_first_20 = eligible_first_cross = 0
    users_with_multiple_courses = users_with_20 = 0
    course_event_counts = Counter()
    sample = None
    all_users = set()

    for obj in users:
        seq = obj.get("seq", [])
        lengths.append(len(seq))
        has_strict_20 = False
        for event in seq:
            event_keys.update(event.keys())
            attempts[str(event.get("attempts"))] += 1
            labels[str(event.get("is_correct"))] += 1
            if not event.get("submit_time"):
                missing_time += 1
            if event.get("score") is None:
                missing_score += 1
            if event.get("problem_id") not in courses:
                missing_course += 1
            all_users.add(event.get("user_id"))
        if any(seq[i].get("submit_time", "") > seq[i + 1].get("submit_time", "") for i in range(len(seq) - 1)):
            wrong_order += 1

        ordered = sorted((e for e in seq if e.get("submit_time")), key=lambda e: (e["submit_time"], str(e.get("log_id"))))
        seen_problems = set()
        prior_courses = Counter()
        previous = []
        user_courses = {courses.get(e.get("problem_id")) for e in ordered} - {None}
        if len(user_courses) > 1:
            users_with_multiple_courses += 1
        pos = 0
        while pos < len(ordered):
            end = pos + 1
            time = ordered[pos]["submit_time"]
            while end < len(ordered) and ordered[end]["submit_time"] == time:
                end += 1
            batch = ordered[pos:end]
            batch_pids = Counter(e.get("problem_id") for e in batch)
            if len(batch) > 1:
                tied_times += len(batch)
            for event in batch:
                pid = event.get("problem_id")
                if batch_pids[pid] > 1:
                    ambiguous_same_time_problem += 1
                course = courses.get(pid)
                label = event.get("is_correct")
                if course is not None:
                    course_event_counts[str(course)] += 1
                first = pid not in seen_problems and batch_pids[pid] == 1 and event.get("attempts") == 1
                if pid in seen_problems:
                    repeated_problem += 1
                good = label in (0, 1) and course is not None and first
                if good:
                    first_attempt_targets += 1
                if len(previous) >= 20 and label in (0, 1) and course is not None:
                    has_strict_20 = True
                    eligible_20 += 1
                    if any(c != course for c in prior_courses):
                        eligible_cross += 1
                    if good:
                        eligible_first_20 += 1
                        if any(c != course for c in prior_courses):
                            eligible_first_cross += 1
                            if sample is None:
                                sample = {
                                    "user_id": event.get("user_id"),
                                    "time": time,
                                    "course_id": course,
                                    "problem_id": pid,
                                    "target": label,
                                    "previous_event_count": len(previous),
                                    "previous_events": [
                                        {
                                            "time": e.get("submit_time"),
                                            "problem_id": e.get("problem_id"),
                                            "course_id": courses.get(e.get("problem_id")),
                                            "is_correct": e.get("is_correct"),
                                        }
                                        for e in previous
                                    ],
                                }
            for event in batch:
                pid = event.get("problem_id")
                seen_problems.add(pid)
                previous.append(event)
                course = courses.get(pid)
                if course is not None:
                    prior_courses[course] += 1
            pos = end
        if has_strict_20:
            users_with_20 += 1

    result = {
        "problem_rows": len(problem_rows),
        "problem_fields": dict(problem_keys),
        "sequence_objects": len(users),
        "unique_user_ids": len(all_users),
        "answer_events": sum(lengths),
        "sequence_length_median": statistics.median(lengths),
        "sequence_length_max": max(lengths, default=0),
        "users_with_at_least_20_previous_on_some_target": users_with_20,
        "users_with_multiple_courses": users_with_multiple_courses,
        "courses_in_problem_metadata": len({c for c in courses.values() if c is not None}),
        "course_event_counts": dict(course_event_counts),
        "event_fields": dict(event_keys),
        "attempt_values": dict(attempts),
        "label_values": dict(labels),
        "events_missing_course": missing_course,
        "events_missing_time": missing_time,
        "events_missing_score": missing_score,
        "users_with_out_of_order_sequence": wrong_order,
        "events_in_timestamp_ties": tied_times,
        "events_with_same_user_problem_and_timestamp": ambiguous_same_time_problem,
        "subsequent_repeated_user_problem_events": repeated_problem,
        "first_attempt_targets": first_attempt_targets,
        "targets_with_20_previous_events": eligible_20,
        "targets_with_20_previous_and_prior_other_course": eligible_cross,
        "first_attempt_targets_with_20_previous": eligible_first_20,
        "first_attempt_targets_with_20_previous_and_prior_other_course": eligible_first_cross,
        "sample": sample,
    }
    out = Path(__file__).with_name("moocradar_original_audit.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("sample", "course_event_counts")}, ensure_ascii=False, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python moocradar_original_audit.py problem.json student-problem-fine.json")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
