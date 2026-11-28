# Module 10-13: Agents and LangGraph
*Sample curriculum document (fictional, written for the Sprints orchestrator project demo).*

## What is an agent?
An agent is a language model that can decide which tool to call, observe the result, and continue until it can answer. The ReAct pattern alternates Reasoning and Acting: the model thinks, calls a tool such as a SQL query, reads the observation, and repeats. Tools should have clear names and detailed docstrings, because the model reads them to decide when to use each tool.

## LangGraph basics
LangGraph models a workflow as a graph. A **state** object, defined as a `TypedDict`, is shared by all nodes. **Nodes** are functions that read the state and return updates. **Edges** connect nodes, and **conditional edges** choose the next node from the current state, which enables routing and loops. Call `graph.compile()` to get a runnable app.

## Orchestrator-worker architecture
An orchestrator node classifies the user's intent and routes the request to a specialist worker, for example an Advisor Agent for curriculum and career questions and an Assessor Agent for grading code. Workers do the task and return results to the shared state.

## Memory and checkpointing
A checkpointer saves the graph state after each step. `MemorySaver` keeps it in memory; each conversation uses a unique `thread_id` in the config, so one student's conversation never leaks into another's and multi-turn context survives between messages. Production systems use a database-backed checkpointer so state survives restarts.

## Evaluator-optimizer pattern
One node produces an output, such as a grade, and a second "LLM as a judge" node reviews it against an explicit rubric. If the judge rejects it, the critique is fed back and the producer tries again. Always set a maximum number of iterations; the Sprints standard is 3, after which the best result is returned or the case is escalated, to control cost and latency.

## Human-in-the-loop (HITL)
Some decisions are too important to automate. LangGraph's `interrupt` function pauses execution and waits for a human to respond; the graph resumes with `Command(resume=...)` using the same `thread_id`. Interrupts require a checkpointer, because the paused state must be saved. HITL is used for placement recommendations to tier-1 partner companies.

## Reliability
Tools can fail. Catch exceptions and return a structured "Unable to verify" message rather than crashing or inventing an answer. Log messages (human, AI and tool messages) so every decision is traceable.
