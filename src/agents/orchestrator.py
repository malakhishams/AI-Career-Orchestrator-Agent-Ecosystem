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
from src.llm import get_llm, invoke_with_timeout

from src.agents.advisor_agent import (answer_node, as_text, finalize_placement_node,
                                      grade_context_node, human_approval_node,
                                      not_found_node, plan_node, recommend_node,
                                      retrieve_node, route_after_grade,
                                      route_after_plan, route_after_recommend)

from src.agents.assessor_agent import (CODE_BLOCK, finish_assessment_node, grade_node,
                                       judge_node, prepare_node, route_after_grading,
                                       route_after_judge, route_after_prepare)
from src.llm import get_llm
from src.state import OrchestratorState


PLACEMENT = re.compile(r"placement|place me|recommend.*(job|role|employer|compan)|which compan", re.I)

ROUTER_PROMPT = (
    "Classify the learner's message. Answer 'assessor' if they want their Python "
    "code run, graded or reviewed. Answer 'placement' if they ask for a job or "
    "company placement recommendation. Answer 'advisor' for everything else: course "
    "questions, progress, salary, employers, career guidance, small talk."
)


class IntentDecision(BaseModel):
    """Structured router output."""
    intent: Literal["advisor", "assessor", "placement"]


def router_node(state: OrchestratorState) -> dict:
    """Decide which worker handles the latest learner message.

    A fenced code block goes straight to the Assessor (no LLM call needed);
    otherwise the LLM classifies intent. Defaults to the Advisor on any failure.
    """
    text = as_text(state["messages"][-1].content)
    if CODE_BLOCK.search(text):
        return {"intent": "assessor"}
    if PLACEMENT.search(text):
        return {"intent": "placement"}
    try:
        decision = invoke_with_timeout(get_llm().with_structured_output(IntentDecision),
                               [("system", ROUTER_PROMPT), ("human", text)])
        return {"intent": decision.intent}
    except Exception:
        return {"intent": "advisor"}



def build_graph(checkpointer=None):
    """Assemble and compile the orchestrator graph (MemorySaver by default)."""
    g = StateGraph(OrchestratorState)
    g.add_node("router", router_node)
    g.add_node("plan", plan_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade_context", grade_context_node)
    g.add_node("answer", answer_node)
    g.add_node("not_found", not_found_node)
    g.add_node("prepare", prepare_node)
    g.add_node("grade", grade_node)
    g.add_node("judge", judge_node)
    g.add_node("finish_assessment", finish_assessment_node)
    g.add_node("recommend", recommend_node)
    g.add_node("human_approval", human_approval_node)
    g.add_node("finalize_placement", finalize_placement_node)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", lambda s: s["intent"],
                            {"advisor": "plan", "assessor": "prepare",
                             "placement": "recommend"})
    g.add_conditional_edges("plan", route_after_plan,
                            {"retrieve": "retrieve", "answer": "answer"})
    g.add_edge("retrieve", "grade_context")
    g.add_conditional_edges("grade_context", route_after_grade,
                            {"answer": "answer", "retrieve": "retrieve",
                             "not_found": "not_found"})
    g.add_conditional_edges("prepare", route_after_prepare,
                            {"end": END, "grade": "grade", "finish": "finish_assessment"})
    g.add_conditional_edges("grade", route_after_grading,
                            {"judge": "judge", "finish": "finish_assessment"})
    g.add_conditional_edges("judge", route_after_judge,
                            {"grade": "grade", "finish": "finish_assessment"})
    g.add_edge("finish_assessment", END)
    g.add_conditional_edges("recommend", route_after_recommend,
                            {"end": END, "human_approval": "human_approval",
                             "finalize_placement": "finalize_placement"})
    g.add_edge("human_approval", "finalize_placement")
    g.add_edge("finalize_placement", END)
    g.add_edge("answer", END)
    g.add_edge("not_found", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())