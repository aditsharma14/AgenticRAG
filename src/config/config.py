"""Configuration for the Agentic RAG system (Groq LLM + HuggingFace embeddings)."""

import os
from pathlib import Path

import certifi
from dotenv import load_dotenv

# Use certifi's up-to-date CA bundle for all HTTPS/TLS calls.
# (Fixes CERTIFICATE_VERIFY_FAILED when the Windows certificate store is missing a root CA.)
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)


def _first_env(*names: str) -> str | None:
    """Return the first non-empty env var among `names`, with stray quotes/spaces removed."""
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip().strip('"').strip("'")
    return None


# Map the names used in your .env to the names the libraries expect.
_KEY_MAP = {
    "GROQ_API_KEY": ("groq_api", "GROQ_API_KEY"),
    "HF_TOKEN": ("hf_token", "HF_TOKEN"),
}
for _target, _sources in _KEY_MAP.items():
    _value = _first_env(*_sources)
    if _value:
        os.environ[_target] = _value

os.environ.setdefault("USER_AGENT", "agentic-rag-demo")


class Config:
    """Central configuration. Change values here (or via env vars), not inside modules."""

    # --- LLM (Groq) ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    # gpt-oss-120b is more reliable at tool calling; set GROQ_MODEL=openai/gpt-oss-20b to go faster/cheaper.
    LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    LLM_TEMPERATURE = 0.0

    # --- Embeddings (HuggingFace, runs locally) ---
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Document processing ---
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50

    # --- Retrieval ---
    TOP_K = 4

    # --- Agent ---
    AGENT_RECURSION_LIMIT = 12  # max agent steps (LLM + tool calls) per question

    # --- Paths ---
    DATA_DIR = PROJECT_ROOT / "data"
    SOURCES_FILE = DATA_DIR / "sources.txt"
    INDEX_DIR = PROJECT_ROOT / "faiss_index"  # cached FAISS index (rebuilt when sources change)

    # Used when data/sources.txt is missing
    DEFAULT_SOURCES = [
        "https://lilianweng.github.io/posts/2023-06-23-agent/",
        "https://lilianweng.github.io/posts/2024-04-12-diffusion-video/",
        "data/attention.pdf",
    ]

    @classmethod
    def validate(cls) -> None:
        if not cls.GROQ_API_KEY:
            raise RuntimeError(
                "Groq API key not found. Add `groq_api=...` (or GROQ_API_KEY=...) to the .env file "
                f"in {PROJECT_ROOT}"
            )

    @classmethod
    def load_sources(cls) -> list[str]:
        """Read sources (URLs or file/folder paths) from data/sources.txt, one per line."""
        if cls.SOURCES_FILE.exists():
            lines = cls.SOURCES_FILE.read_text(encoding="utf-8").splitlines()
            sources = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
            if sources:
                return sources
        return list(cls.DEFAULT_SOURCES)

    @classmethod
    def get_llm(cls):
        """Create the chat model."""
        cls.validate()
        from langchain_groq import ChatGroq

        return ChatGroq(model=cls.LLM_MODEL, temperature=cls.LLM_TEMPERATURE, max_retries=6)
