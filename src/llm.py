"""Single place to configure the LLM and embedding provider."""
import os
from dotenv import load_dotenv

load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Check Google AI Studio for current model IDs and override via .env if needed.
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")


def get_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Chat model shared by the Advisor, Assessor and Judge nodes."""
    return ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=temperature, max_retries=3)


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Embedding model used by the ChromaDB ingestion and retriever."""
    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)