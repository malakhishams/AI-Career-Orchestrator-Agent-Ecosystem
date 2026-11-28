import sqlite3
import pandas as pd
from pathlib import Path
import json
from contextlib import closing
from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parents[2]      # project root, not the cwd
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "sprints_learner_db.csv"
DB_PATH = DATA_DIR / "sprints_learner.db"


def build_database(csv_path: Path = CSV_PATH, db_path: Path = DB_PATH) -> None:
    """Load the Sprints learner CSV into SQLite (learners + learner_employers).

    Curriculum mapping: supports the Advisor Agent's progress and salary lookups.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    employers = (
        df[["learner_id", "preferred_employers"]]
        .assign(employer=lambda d: d["preferred_employers"].str.split(","))
        .explode("employer")
        .assign(employer=lambda d: d["employer"].str.strip())
        [["learner_id", "employer"]]
    )
    with sqlite3.connect(str(db_path)) as conn:
        df.drop(columns="preferred_employers").to_sql(
            "learners", conn, if_exists="replace", index=False)
        employers.to_sql(
            "learner_employers", conn, if_exists="replace", index=False)



def _connect_readonly() -> sqlite3.Connection:
    """Open the learner DB read-only so the agent can never modify records."""
    uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _unable_to_verify(reason: str) -> str:
    """Structured fallback required by the acceptance criteria."""
    return json.dumps({"status": "Unable to verify", "reason": reason})


@tool
def query_learner_profile(identifier: str) -> str:
    """Look up a Sprints learner's profile by learner_id (e.g. 'SPR-1013') or exact full name.

    Curriculum mapping: used by the Advisor Agent to answer progress questions
    ("how many modules have I completed?"), salary-expectation questions
    (target salary in EGP), and to read preferred Egyptian employers before
    any placement recommendation is made.

    Returns a JSON string with learner_id, name, bootcamp_track,
    completed_modules, python_assignment_score, target_salary_egp,
    preferred_employers (list) and readiness_status. If the database fails,
    or the learner is not found or ambiguous, returns
    {"status": "Unable to verify", "reason": ...} instead of raising.
    """
    try:
        ident = identifier.strip()
        with closing(_connect_readonly()) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """SELECT learner_id, name, bootcamp_track, completed_modules,
                          python_assignment_score, target_salary_egp, readiness_status
                   FROM learners
                   WHERE learner_id = ? OR LOWER(name) = LOWER(?)""",
                (ident, ident),
            ).fetchall()

            if not rows:
                return _unable_to_verify(f"No learner matches '{ident}'.")
            if len(rows) > 1:
                ids = [r["learner_id"] for r in rows]
                return _unable_to_verify(f"Ambiguous name; use a learner_id: {ids}")

            profile = dict(rows[0])
            profile["preferred_employers"] = [
                r["employer"] for r in conn.execute(
                    "SELECT employer FROM learner_employers WHERE learner_id = ?",
                    (profile["learner_id"],),
                )
            ]
        return json.dumps(profile)
    except Exception as exc:  # DB missing, locked, corrupted, etc.
        return _unable_to_verify(f"Database error: {type(exc).__name__}")

if __name__ == "__main__":
    build_database()
    print(f"Database built at {DB_PATH}")