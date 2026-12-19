"""Stream two original PTADisc CSV logs into a compact SQLite submission audit.

No raw CSV is saved. A row limit produces a pilot only; a full pass still
transfers the complete source files over the network.
"""

import collections
import csv
import io
import itertools
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

REPO = "whning0513/PTADisc"
VALID = {"ACCEPTED", "WRONG_ANSWER", "PARTIAL_ACCEPTED"}
REQUIRED = {"submission_id", "user_id", "create_at", "problem_set_problem_id", "status"}


@contextmanager
def csv_source(source, token=None):
    """Yield a DictReader from a local path or an authenticated Hub URL."""
    if str(source).startswith(("https://", "http://")):
        import requests

        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with requests.get(source, headers=headers, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            if "html" in response.headers.get("Content-Type", "").lower():
                raise RuntimeError("Received HTML instead of CSV; check Hub access/token")
            response.raw.decode_content = True
            with io.TextIOWrapper(response.raw, encoding="utf-8-sig", newline="") as handle:
                yield csv.DictReader(handle)
    else:
        with Path(source).open(encoding="utf-8-sig", newline="") as handle:
            yield csv.DictReader(handle)


def hub_url(relative_path):
    return f"https://huggingface.co/datasets/{REPO}/resolve/main/{quote(relative_path, safe='/')}"


def initialize(connection):
    connection.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS submissions (
            course TEXT NOT NULL,
            submission_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            create_at TEXT NOT NULL,
            n_rows INTEGER NOT NULL,
            n_valid INTEGER NOT NULL,
            n_correct INTEGER NOT NULL,
            inconsistent INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (course, submission_id)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS ix_user_time
            ON submissions (user_id, create_at, submission_id);
        CREATE INDEX IF NOT EXISTS ix_submission_id
            ON submissions (submission_id);
    """)


UPSERT = """
INSERT INTO submissions
    (course, submission_id, user_id, create_at, n_rows, n_valid, n_correct)
VALUES (?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(course, submission_id) DO UPDATE SET
    n_rows = n_rows + excluded.n_rows,
    n_valid = n_valid + excluded.n_valid,
    n_correct = n_correct + excluded.n_correct,
    inconsistent = inconsistent OR
        (submissions.user_id <> excluded.user_id OR submissions.create_at <> excluded.create_at)
"""


def ingest(connection, source, course, token=None, max_rows=None):
    stats = collections.Counter()
    batch = []
    with csv_source(source, token) as reader:
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{course}: missing columns {sorted(missing)}")
        for row in reader:
            if max_rows is not None and stats["rows"] >= max_rows:
                break
            stats["rows"] += 1
            stats[f"status:{row['status']}"] += 1
            if stats["rows"] % 250000 == 0:
                print(f"{course}: прочитано {stats['rows']:,} строк", flush=True)
            batch.append((
                course, row["submission_id"], row["user_id"], row["create_at"],
                1, int(row["status"] in VALID), int(row["status"] == "ACCEPTED"),
            ))
            if len(batch) >= 5000:
                connection.executemany(UPSERT, batch)
                connection.commit()
                batch.clear()
        if batch:
            connection.executemany(UPSERT, batch)
            connection.commit()
    return dict(stats)


def scalar(connection, sql):
    return connection.execute(sql).fetchone()[0]


def summarize(connection, course_a, course_b):
    connection.executescript("""
        DROP TABLE IF EXISTS shared_ids;
        CREATE TEMP TABLE shared_ids AS
            SELECT submission_id FROM submissions
            GROUP BY submission_id HAVING COUNT(*) > 1;
        CREATE UNIQUE INDEX ix_shared_id ON shared_ids(submission_id);
        DROP TABLE IF EXISTS clean_users;
        CREATE TEMP TABLE clean_users AS
            SELECT s.user_id
            FROM submissions s LEFT JOIN shared_ids d USING (submission_id)
            WHERE d.submission_id IS NULL
            GROUP BY s.user_id HAVING COUNT(DISTINCT s.course) = 2;
        CREATE UNIQUE INDEX ix_clean_user ON clean_users(user_id);
    """)
    counts = {}
    for course in (course_a, course_b):
        counts[course] = dict(zip(
            ("submissions", "users", "rows", "valid_response_rows"),
            connection.execute("""
                SELECT COUNT(*), COUNT(DISTINCT user_id), SUM(n_rows), SUM(n_valid)
                FROM submissions WHERE course=?
            """, (course,)).fetchone(),
        ))
    shared_users = scalar(connection, """
        SELECT COUNT(*) FROM (
            SELECT user_id FROM submissions
            GROUP BY user_id HAVING COUNT(DISTINCT course) = 2
        )
    """)
    query = """
        SELECT s.user_id, s.course, s.submission_id, s.create_at, s.n_rows, s.n_valid
        FROM submissions s
        JOIN clean_users u USING (user_id)
        LEFT JOIN shared_ids d USING (submission_id)
        WHERE d.submission_id IS NULL
        ORDER BY s.user_id, s.create_at, s.submission_id
    """
    eligible = collections.Counter()
    example = None
    for user_id, rows_iter in itertools.groupby(connection.execute(query), key=lambda r: r[0]):
        history = list(rows_iter)
        prior_submissions = 0
        prior_rows = 0
        prior_courses = set()
        for time, block_iter in itertools.groupby(history, key=lambda r: r[3]):
            block = list(block_iter)
            for _, course, submission_id, _, n_rows, n_valid in block:
                other = course_b if course == course_a else course_a
                if prior_submissions >= 20:
                    eligible[f"{course}:submissions_after_20_prior_submissions"] += 1
                    eligible[f"{course}:valid_rows_after_20_prior_submissions"] += n_valid
                    if other in prior_courses:
                        eligible[f"{course}:submissions_after_20_prior_submissions_with_other_course"] += 1
                        eligible[f"{course}:valid_rows_after_20_prior_submissions_with_other_course"] += n_valid
                        if example is None:
                            example = {"user_id": user_id, "course": course, "time": time,
                                       "submission_id": submission_id,
                                       "prior_submissions": prior_submissions,
                                       "prior_rows": prior_rows,
                                       "prior_courses": sorted(prior_courses)}
            prior_submissions += len(block)
            prior_rows += sum(row[4] for row in block)
            prior_courses.update(row[1] for row in block)
    return {
        "course_counts": counts,
        "users_seen_in_both_source_files": shared_users,
        "submission_ids_seen_in_both_source_files": scalar(connection, "SELECT COUNT(*) FROM shared_ids"),
        "users_with_distinct_submissions_in_both_courses": scalar(connection, "SELECT COUNT(*) FROM clean_users"),
        "inconsistent_submissions_within_course": scalar(connection, "SELECT COUNT(*) FROM submissions WHERE inconsistent=1"),
        "eligible_counts_before_first_attempt_filter": dict(eligible),
        "example": example,
    }


def audit(source_a, source_b, course_a, course_b, database, output, token=None, max_rows=None):
    if course_a == course_b:
        raise ValueError("course names must differ")
    database = Path(database)
    if database.exists():
        raise FileExistsError(f"Database already exists: {database}")
    with sqlite3.connect(database) as connection:
        initialize(connection)
        ingested = {
            course_a: ingest(connection, source_a, course_a, token, max_rows),
            course_b: ingest(connection, source_b, course_b, token, max_rows),
        }
        result = summarize(connection, course_a, course_b)
    result["ingested"] = ingested
    result["max_rows_per_course"] = max_rows
    result["complete_source_scan"] = max_rows is None
    result["interpretation"] = (
        "Complete scan of both source files" if max_rows is None
        else "Pilot prefix only; zero observed overlap does not prove no overlap"
    )
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_a")
    parser.add_argument("source_b")
    parser.add_argument("course_a")
    parser.add_argument("course_b")
    parser.add_argument("database")
    parser.add_argument("output")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()
    result = audit(args.source_a, args.source_b, args.course_a, args.course_b,
                   args.database, args.output, max_rows=args.max_rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))
