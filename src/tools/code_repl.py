"""Sandboxed Python execution tool for the Assessor Agent."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from langchain_core.tools import tool

TIMEOUT_SECONDS = 5
MAX_OUTPUT_CHARS = 4000


def _clean_env() -> dict:
    """Minimal environment so submitted code cannot read API keys from os.environ."""
    env = {"PYTHONIOENCODING": "utf-8"}
    if "SYSTEMROOT" in os.environ:      # required for Python to start on Windows
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


def run_python_snippet(code: str, timeout: int = TIMEOUT_SECONDS) -> dict:
    """Execute a Python snippet in an isolated subprocess and capture the result.

    Returns a dict with status ('ok' | 'runtime_error' | 'timeout' |
    'Unable to verify'), stdout, stderr and returncode.
    """
    try:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "submission.py"
            script.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],   # -I = isolated mode
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout, cwd=tmp, env=_clean_env(),
            )
        return {
            "status": "ok" if proc.returncode == 0 else "runtime_error",
            "stdout": proc.stdout[:MAX_OUTPUT_CHARS],
            "stderr": proc.stderr[-MAX_OUTPUT_CHARS:],
            "returncode": proc.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "stdout": "", "returncode": None,
                "stderr": f"Execution exceeded {timeout}s (possible infinite loop)."}
    except Exception as exc:   # the tool itself failed, not the student's code
        return {"status": "Unable to verify",
                "reason": f"Execution tool error: {type(exc).__name__}"}


@tool
def execute_student_code(code: str) -> str:
    """Safely run a learner's submitted Python snippet and return its output or error.

    Curriculum mapping: used by the Assessor Agent when grading Sprints Python
    assignments (functions, loops, data structures). A student's own bug
    (SyntaxError, ZeroDivisionError, timeout) is returned as evidence for
    grading, with status 'runtime_error' or 'timeout'. Only a failure of the
    execution tool itself returns {"status": "Unable to verify"}.
    Returns a JSON string with status, stdout, stderr and returncode.
    """
    return json.dumps(run_python_snippet(code))