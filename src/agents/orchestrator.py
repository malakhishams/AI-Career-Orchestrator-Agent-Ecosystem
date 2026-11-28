"""Orchestrator: a LangGraph StateGraph that routes learner messages to the
Advisor Agent (agentic RAG + learner DB) or the Assessor Agent (code grading).

Curriculum mapping: Sprint 2 orchestrator-worker architecture, shared TypedDict
state, and per-student memory through a MemorySaver checkpointer.
"""
import json
import re
from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from src.agents.advisor_agent import (answer_node, as_text, grade_context_node,
                                      not_found_node, plan_node, retrieve_node,
                                      route_after_grade, route_after_plan)
from src.agents.assessor_agent import grade_submission
from src.llm import get_llm
from src.state import OrchestratorState

CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

ROUTER_PROMPT = (
    "Classify the learner's message. Answer 'assessor' if they want their Python "
    "code run, graded or reviewed. Answer 'advisor' for everything else: course "
    "questions, progress, salary, employers, career guidance, small talk."
)


class IntentDecision(BaseModel):
    """Structured router output."""
    intent: Literal["advisor", "assessor"]


def router_node(state: OrchestratorState) -> dict:
    """Decide which worker handles the latest learner message.

    A fenced code block goes straight to the Assessor (no LLM call needed);
    otherwise the LLM classifies intent. Defaults to the Advisor on any failure.
    """
    text = as_text(state["messages"][-1].content)
    if CODE_BLOCK.search(text):
        return {"intent": "assessor"}
    try:
        decision = get_llm().with_structured_output(IntentDecision).invoke(
            [("system", ROUTER_PROMPT), ("human", text)])
        return {"intent": decision.intent}
    except Exception:
        return {"intent": "advisor"}


def assessor_node(state: OrchestratorState) -> dict:
    """Assessor worker: runs the submitted code and grades it into JSON."""
    text = as_text(state["messages"][-1].content)
    match = CODE_BLOCK.search(text)
    if not match:
        reply = "Please paste your Python code inside a ```python code block so I can run and grade it."
        return {"messages": [AIMessage(content=reply)], "final_answer": reply}
    code = match.group(1)
    task = CODE_BLOCK.sub("", text).strip() or "Review this Python submission."
    grade = grade_submission(task, code)
    reply = json.dumps(grade, indent=2)
    return {"grade": grade, "submitted_code": code,
            "messages": [AIMessage(content=reply)], "final_answer": reply}


def build_graph(checkpointer=None):
    """Assemble and compile the orchestrator graph (MemorySaver by default)."""
    g = StateGraph(OrchestratorState)
    g.add_node("router", router_node)
    g.add_node("plan", plan_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade_context", grade_context_node)
    g.add_node("answer", answer_node)
    g.add_node("not_found", not_found_node)
    g.add_node("assessor", assessor_node)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", lambda s: s["intent"],
                            {"advisor": "plan", "assessor": "assessor"})
    g.add_conditional_edges("plan", route_after_plan,
                            {"retrieve": "retrieve", "answer": "answer"})
    g.add_edge("retrieve", "grade_context")
    g.add_conditional_edges("grade_context", route_after_grade,
                            {"answer": "answer", "retrieve": "retrieve",
                             "not_found": "not_found"})
    g.add_edge("answer", END)
    g.add_edge("not_found", END)
    g.add_edge("assessor", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())