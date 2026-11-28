"""RAG: ingest Sprints curriculum into ChromaDB and retrieve context for the Advisor."""
import json
import shutil
import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.llm import get_embeddings
from functools import lru_cache


ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "data" / "curriculum_docs"
CHROMA_DIR = ROOT / "data" / "chroma_db"
COLLECTION = "sprints_curriculum"
CHUNK_TOKENS, OVERLAP_TOKENS = 500, 50


def load_documents(docs_dir: Path = DOCS_DIR):
    """Load markdowm curriculum files, tagging each page with its source file."""
    docs = []
    # just in case someone used different format files [i uesd only md]
    for path in sorted(docs_dir.rglob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs += TextLoader(str(path), encoding="utf-8").load()
        elif path.suffix.lower() == ".pdf":
            docs += PyPDFLoader(str(path)).load()
    for d in docs:
        d.metadata["source"] = Path(d.metadata.get("source", "")).name
    return docs


def ingest(docs_dir: Path = DOCS_DIR, batch_size: int = 50) -> int:
    """Chunk curriculum (500 tokens, 50 overlap) and store embeddings in ChromaDB.

    Curriculum mapping: builds the knowledge base the Advisor Agent searches
    when answering student questions. Rebuilds from scratch to avoid duplicates.
    """
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",    # tokenizer used by OpenAI's GPT-3.5 and GPT-4 models
        chunk_size=CHUNK_TOKENS, chunk_overlap=OVERLAP_TOKENS)
    chunks = splitter.split_documents(load_documents(docs_dir))

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    store = Chroma(collection_name=COLLECTION, embedding_function=get_embeddings(),
                   persist_directory=str(CHROMA_DIR))
    for i in range(0, len(chunks), batch_size):      # batching eases API rate limits
        store.add_documents(chunks[i:i + batch_size])
        time.sleep(1)
    return len(chunks)

@lru_cache(maxsize=1) # to not rebuild each time
def get_vectorstore() -> Chroma:
    """Open the persisted ChromaDB collection."""
    return Chroma(collection_name=COLLECTION, embedding_function=get_embeddings(),
                  persist_directory=str(CHROMA_DIR))


@tool
def search_curriculum(query: str) -> str:
    """Search the attached curriculum for passages relevant to a learner's question.

    Curriculum mapping: used by the Advisor Agent's agentic RAG loop to answer
    questions about bootcamp modules and Python/AI topics. Returns a JSON string
    with a list of {source, text} passages and the retrieval time in ms, or
    {"status": "Unable to verify", "reason": ...} if the vector store fails.
    """
    try:
        start = time.perf_counter()
        results = get_vectorstore().similarity_search(query, k=4)
        elapsed_ms = round((time.perf_counter() - start) * 1000)
        return json.dumps({
            "passages": [{"source": d.metadata.get("source"), "text": d.page_content}
                         for d in results],
            "retrieval_ms": elapsed_ms,
        })
    except Exception as exc:
        return json.dumps({"status": "Unable to verify",
                           "reason": f"Vector store error: {type(exc).__name__}"})


def warm_up() -> None:
    """Build the embedding client and run one query so later retrievals stay fast."""
    get_vectorstore().similarity_search("warm up", k=1)
    

if __name__ == "__main__":
    print(f"Ingested {ingest()} chunks into {CHROMA_DIR}")