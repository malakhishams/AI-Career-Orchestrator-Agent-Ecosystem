"""Command-line entry point for the Sprints Career & Assessment Orchestrator.

Run from the project root:  python -m src.main        (add --quiet to hide the trace)
"""
import argparse
import json
import logging

from langgraph.types import Command

from src.agents.orchestrator import build_graph, run_verbose
from src.tools.db_queries import query_learner_profile
from src.tools.rag_retriever import warm_up

HELP = """Commands:
  /code    submit Python code for grading (you will be prompted)
  /switch  change student
  /help    show this help
  /quit    exit
Anything else is sent as a message, e.g. a course question, 'what is my target
salary?' or 'recommend a placement at Fawry'."""


def pick_student() -> dict:
    """Ask for a learner ID or name and validate it against the learner database."""
    while True:
        ident = input("Learner ID or full name (e.g. SPR-1013): ").strip()
        profile = json.loads(query_learner_profile.invoke(ident))
        if profile.get("status") == "Unable to verify":
            print("  ->", profile["reason"])
            continue
        print(f"Hello {profile['name']} ({profile['learner_id']}, {profile['bootcamp_track']})\n")
        return profile


def read_code_message() -> str:
    """Collect a task line and a multi-line code snippet, ended by a line saying END."""
    task = input("What was the task? (one line, optional): ").strip()
    print("Paste your code, then type END on its own line:")
    lines = []
    while True:
        line = input()
        if line.strip() == "END":
            break
        lines.append(line)
    return f"{task}\n```python\n" + "\n".join(lines) + "\n```"


def handle_pause(graph, snap, config, verbose):
    """While the graph is paused for human approval (HITL), ask the reviewer here."""
    while snap.next:
        payload = snap.tasks[0].interrupts[0].value
        print("\n=== HUMAN APPROVAL REQUIRED ===")
        print(payload["message"])
        print(json.dumps(payload["recommendation"], indent=2))
        approved = input("Approve? (y/n): ").strip().lower().startswith("y")
        note = input("Reviewer note (optional): ").strip()
        resume = Command(resume={"decision": "approved" if approved else "rejected",
                                 "note": note})
        snap = run_verbose(graph, resume, config, verbose)
    return snap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true", help="hide the node/message trace")
    verbose = not parser.parse_args().quiet

    logging.basicConfig(level=logging.WARNING)
    if verbose:
        for name in ("advisor", "assessor"):
            logging.getLogger(name).setLevel(logging.INFO)

    print("Loading (the first start takes a few seconds)...")
    try:
        warm_up()
    except Exception as exc:
        print(f"Warning: curriculum search not ready ({type(exc).__name__}). Continuing.")
    graph = build_graph()
    print(HELP, "\n")
    profile = pick_student()

    while True:
        text = input(f"[{profile['learner_id']}] > ").strip()
        if not text:
            continue
        cmd = text.lower()
        if cmd in ("/quit", "/exit"):
            break
        if cmd == "/help":
            print(HELP)
            continue
        if cmd == "/switch":
            profile = pick_student()
            continue
        if cmd == "/code":
            text = read_code_message()

        config = {"configurable": {"thread_id": f"student-{profile['learner_id']}"}}
        try:
            snap = run_verbose(graph, {"messages": [("user", text)],
                                       "learner_id": profile["learner_id"]}, config, verbose)
            snap = handle_pause(graph, snap, config, verbose)
            print("\n" + snap.values.get("final_answer", "(no answer)") + "\n")
        except Exception as exc:   # never crash the demo: structured fallback instead
            print(json.dumps({"status": "Unable to verify",
                              "reason": f"System error: {type(exc).__name__}"}), "\n")


if __name__ == "__main__":
    main()