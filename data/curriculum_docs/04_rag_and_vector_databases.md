# Module 8-9: Retrieval-Augmented Generation (RAG)
*Sample curriculum document (fictional, written for the Sprints orchestrator project demo).*

## Why RAG?
Language models do not know your private documents and can invent facts. Retrieval-Augmented Generation fixes this by retrieving relevant passages from your own knowledge base and placing them in the prompt, so the model answers from evidence. RAG is cheaper and easier to update than retraining a model: change a document and re-index it.

## The ingestion pipeline
1. **Load** documents (Markdown, text, PDF) with a document loader.
2. **Split** them into chunks. The Sprints standard is 500 tokens per chunk with a 50-token overlap, so a sentence cut at a boundary still appears whole in a neighbouring chunk.
3. **Embed** each chunk: an embedding model turns text into a vector so that similar meanings are close together.
4. **Store** the vectors with metadata, such as the source filename, in a vector database. This course uses ChromaDB.

## Retrieval
At question time, the query is embedded with the same embedding model and the database returns the nearest chunks, usually the top 3 to 5. Using a different embedding model for queries than for documents breaks retrieval, so rebuild the index if you change models. Retrieval should finish within 1000 milliseconds so the orchestrator does not time out.

## Chunking trade-offs
Small chunks are precise but may lose context; large chunks keep context but dilute relevance and cost more tokens. Overlap protects against cutting ideas in half. Record the chunk size and overlap you chose in your report.

## Agentic RAG and self-reflection
Plain RAG retrieves once. Agentic RAG adds a decision step: after retrieval, the agent judges whether the context is sufficient to answer. If not, it reformulates the query, for example by adding keywords or being more specific, and searches again, up to a fixed retry limit. If the context is still insufficient, the agent should say it could not find the answer rather than guess.

## Evaluating a RAG system
Check retrieval quality (are the right chunks returned?), answer faithfulness (does the answer stick to the retrieved text?) and latency. Test with questions that are in the documents and questions that are not.
