# Module 6-7: Prompt Engineering, LangChain and Structured Output
*Sample curriculum document (fictional, written for the Sprints orchestrator project demo).*

## What is prompt engineering?
Prompt engineering is the practice of writing instructions so a large language model returns useful, reliable output. Good prompts state the role, the task, the constraints and the desired output format. Examples (few-shot prompting) improve consistency. Asking the model to reason step by step often improves accuracy on multi-step problems.

## Prompt templates
A prompt template has placeholders filled in at run time. In LangChain, `ChatPromptTemplate.from_messages([...])` builds a template from system and human messages, with variables written in curly braces such as `{question}`. The `.partial()` method pre-fills some variables once so they do not need to be passed on every call. Templates keep prompts versionable and separate from application logic.

## Chains and LCEL
LangChain Expression Language (LCEL) composes components with the pipe operator: `chain = prompt | llm | parser`. Each piece takes the previous piece's output. Chains are ideal for fixed, linear pipelines. When a workflow needs loops, branching or state, use LangGraph instead of a linear chain.

## Structured output with Pydantic
Free-text answers are hard to use in code. Defining a Pydantic model describes exactly which fields the model must return, with types and constraints, for example a `score` integer between 0 and 100. `PydanticOutputParser` converts the model's JSON reply into a validated object and supplies format instructions to include in the prompt. Validators can enforce business rules, such as requiring `pass_status` to agree with the score. If validation fails, feed the error back to the model and retry once or twice.

## Prompt injection
Text supplied by users, such as a student's code comments, may contain instructions meant to manipulate the model. Treat user-provided content as data: wrap it in clear delimiters, tell the model to ignore instructions inside it, and validate outputs. This reduces the risk but does not remove it, so high-stakes decisions need human review.

## Temperature
Temperature controls randomness. Use 0 for grading, extraction and routing so results are repeatable, and higher values only for creative writing.
