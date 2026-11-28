# Sprints Multi-Agent AI Career & Assessment Orchestrator

A stateful multi-agent system built with **LangGraph** for the Sprints "Advanced Agentic AI" bootcamp. An orchestrator routes each learner message to a specialist worker:

- **Advisor Agent**: answers curriculum questions with agentic RAG (ChromaDB, with a self-reflection loop) and looks up a learner's progress, EGP target salary and preferred employers in SQLite.
- **Assessor Agent**: runs submitted Python in a sandboxed REPL tool, grades it into strict JSON, and has an LLM-as-a-Judge review the grade (evaluator-optimizer, max 3 refinements).
- **Placement flow**: recommends a placement from the learner database. Recommendations to a **tier-1 partner (Fawry)** pause the graph for **human approval** (HITL).

```
                      learner message
                            |
                        [ router ]
          .-----------------+-------------------.
          v                 v                   v
       advisor           assessor           placement
   plan -> retrieve   prepare (run code)   recommend (SQL rules)
     ^        |            |                   |
     |   grade_context     v             tier-1? --yes--> human_approval (interrupt)
     '--retry--'        grade <--.                |            |
          |                |     | critique       '------> finalize_placement
        answer           judge --'  (max 3)
```

State is shared through one `TypedDict` (`src/state.py`) and persisted **per student** with a `MemorySaver` checkpointer (one `thread_id` per learner).

## Requirements map

| Requirement | Where |
|---|---|
| Ingestion pipeline, 500-token chunks / 50 overlap, ChromaDB | `src/tools/rag_retriever.py` |
| Pydantic prompt templates and output parsers (`score`, `feedback_points`, `pass_status`) | `src/agents/assessor_agent.py` |
| ReAct agent with custom SQL tool (modules, EGP salary, employers) | `src/tools/db_queries.py`, `src/agents/advisor_agent.py` |
| Python REPL tool (stdout / runtime errors captured) | `src/tools/code_repl.py` |
| StateGraph with global `TypedDict`, intent routing | `src/state.py`, `src/agents/orchestrator.py` |
| `MemorySaver` with per-student thread IDs | `src/agents/orchestrator.py`, `src/main.py` |
| Agentic RAG with self-reflection conditional edge | `src/agents/advisor_agent.py` |
| Evaluator-optimizer with LLM-as-a-Judge, halts after 3 refinements | `src/agents/assessor_agent.py`, `notebooks/evaluator_optimizer_loop.ipynb` |
| HITL `interrupt` for tier-1 placements | `src/agents/advisor_agent.py`, `src/main.py` |
| Structured message protocol, traceable verbose logs | `run_verbose` in `src/agents/orchestrator.py` |
| "Unable to verify" fallback on tool failure | SQL, REPL, RAG, grader and answer nodes |

## Setup

Requires Python 3.11+ and a Gemini API key.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file (see `.env.example`):

```
GOOGLE_API_KEY=your_key_here
# optional overrides; check Google AI Studio for current model IDs
# CHAT_MODEL=gemini-2.5-flash or gemini-3.8-flash
# EMBED_MODEL=gemini-embedding-001
```

Build the learner database and the vector index (run once, from the project root):

```bash
python -m src.tools.db_queries     # data/sprints_learner_db.csv -> data/sprints_learner.db
python -m src.tools.rag_retriever  # data/curriculum_docs/ -> data/chroma_db/
```

If you change `EMBED_MODEL`, re-run the second command; vectors from different embedding models cannot be mixed.

## Run

```bash
python -m src.main            # interactive chat with the full node/message trace
python -m src.main --quiet    # hide the trace
```

Pick a learner (for example `SPR-1013`), then try:

- `What is a list comprehension?` (Advisor, agentic RAG)
- `What is my target salary and how many modules have I completed?` (Advisor, SQL)
- `/code` then paste a function and type `END` (Assessor, REPL + judge loop)
- `Recommend a placement at Fawry` (pauses for human approval; answer `y` or `n` in the terminal)
- `/switch` to another learner, which gets an isolated conversation thread

Evaluation notebook: `notebooks/evaluator_optimizer_loop.ipynb` proves the 3-refinement cap with a scripted fake LLM and runs the real judge loop.

## Design decisions

- **LangGraph for all orchestration**: routing, loops, memory and interrupts are graph features; no linear chains are used for dynamic routing.
- **Rules, not an LLM, decide placements**: eligibility (`Ready for Placement`) and the tier-1 check run on database values, so the model never decides who is recommended. The model only phrases answers.
- **Employers normalised into their own table** so the tier-1 check is an exact match, not a substring search.
- **Read-only, parameterised SQL**: the agent cannot modify learner records and the tool is not open to injection.
- **Code runs once per submission**, not once per refinement; only grading and judging repeat.
- **Latency**: the embeddings client and vector store are built once and reused (the first call was about 6 s when rebuilt per query; now about 0.35 to 0.5 s per retrieval).
- **Failure handling**: a tool failure returns `{"status": "Unable to verify", ...}`; if only the judge fails the grade is returned flagged as unreviewed.

## Assumptions and limitations

- **Gemini replaces OpenAI.** The brief lists the OpenAI API; the provider is isolated in `src/llm.py`, so it can be swapped there.
- **Synthetic curriculum.** `data/curriculum_docs/` contains six sample documents written for this project, and the policies in the handbook are fictional. Replace them with real Sprints material and re-run the ingestion step.
- **Learner data.** The provided CSV has 25 rows (the kickoff deck mentions 500); the code works on any size.
- **Pass mark of 60 and the grading rubric are assumptions**; the brief does not define them for student code.
- **The REPL is a subprocess with a timeout and a clean environment, not a hardened sandbox.** Student code could still read files or use the network; production would use a container or restricted runner.
- **Token counting** uses the `cl100k_base` tokenizer, which is approximate for Gemini.
- **LLM-based judging and grading can be wrong.** The human approval step exists for high-stakes placement decisions.
- **Free-tier API limits** (a handful of requests per minute) can slow multi-call flows; enable billing or switch model for heavier use.
- `MemorySaver` is in-memory, so conversations are lost when the process stops; a database-backed checkpointer would persist them.

## Project layout

```
data/            sprints_learner_db.csv, sprints_learner.db, curriculum_docs/, chroma_db/
src/state.py     global TypedDict state and constants
src/llm.py       Gemini chat and embedding factories (single place to change provider)
src/agents/      orchestrator.py, advisor_agent.py, assessor_agent.py
src/tools/       rag_retriever.py, code_repl.py, db_queries.py
src/main.py      command-line entry point
notebooks/       evaluator_optimizer_loop.ipynb
docs/            technical report and final presentation
```