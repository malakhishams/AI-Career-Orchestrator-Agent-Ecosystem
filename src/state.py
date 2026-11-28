"""Global LangGraph state for the Sprints Career & Assessment Orchestrator."""
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

# Placement recommendations to these employers require human approval (HITL).
TIER_1_PARTNERS = {"Fawry"}

MAX_REFINEMENTS = 3   # evaluator-optimizer hard stop
MAX_RAG_RETRIES = 2   # agentic RAG reformulation limit


class OrchestratorState(TypedDict, total=False):
    """Shared state passed between the orchestrator and worker agents.

    Curriculum mapping: `messages` carries the Agentic Protocol schema
    (HumanMessage / AIMessage / ToolMessage) used across Sprint 2.
    """

    # --- conversation (persisted per student via MemorySaver thread_id) ---
    messages: Annotated[list[AnyMessage], add_messages]
    learner_id: Optional[str]
    intent: Optional[Literal["advisor", "assessor", "placement"]]

    # --- Advisor Agent: agentic RAG ---
    search_query: str
    retrieved_context: list[str]
    context_sufficient: bool
    rag_attempts: int

    # --- Assessor Agent: execution + evaluator-optimizer ---
    submitted_code: str
    task: str
    execution_result: dict       # {"stdout": ..., "error": ...}
    grade: dict                  # {"score", "feedback_points", "pass_status"}
    judge_verdict: dict          # {"approved": bool, "critique": str}
    refinement_count: int

    # --- HITL ---
    placement_recommendation: Optional[dict]   # {"employer": ..., "reason": ...}
    human_decision: Optional[str]              # "approved" | "rejected"
    human_note: Optional[str]
    final_answer: str