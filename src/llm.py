"""Single place to configure the LLM and embedding provider."""
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Check Google AI Studio for current model IDs and override via .env if needed.
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.8-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")


def get_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Chat model shared by the Advisor, Assessor and Judge nodes."""
    return ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=temperature,
                                  max_retries=2, timeout=30)


@lru_cache(maxsize=1)
def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Embedding model used by the ChromaDB ingestion and retriever."""
    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)



import threading


def invoke_with_timeout(runnable, payload, seconds: int = 25):
    """Run an LLM call with a hard time limit; raise TimeoutError instead of hanging."""
    box = {}

    def run():
        try:
            box["out"] = runnable.invoke(payload)
        except Exception as exc:
            box["err"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError(f"LLM call exceeded {seconds}s")
    if "err" in box:
        raise box["err"]
    return box["out"]