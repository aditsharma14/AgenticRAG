"""FAISS vector store with local HuggingFace embeddings and an on-disk cache."""

import hashlib
import json
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


def sources_fingerprint(sources: list[str], chunk_size: int, chunk_overlap: int, model: str) -> str:
    """Hash of everything that affects the index. If any of it changes, the index is rebuilt."""
    payload = json.dumps(
        {"sources": sources, "chunk_size": chunk_size, "chunk_overlap": chunk_overlap, "model": model},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class VectorStore:
    """Manages embedding, indexing, caching and retrieval."""

    def __init__(self, embedding_model: str, top_k: int = 4):
        self.embedding = HuggingFaceEmbeddings(model_name=embedding_model)
        self.top_k = top_k
        self.vectorstore: FAISS | None = None

    def create_vectorstore(self, documents: list[Document]) -> None:
        self.vectorstore = FAISS.from_documents(documents, self.embedding)

    # ---------- cache ----------
    def save(self, index_dir: Path, fingerprint: str) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(str(index_dir))
        (index_dir / "fingerprint.txt").write_text(fingerprint, encoding="utf-8")

    def try_load(self, index_dir: Path, fingerprint: str) -> bool:
        """Load the cached index only if it was built from the same sources/settings."""
        fp_file = index_dir / "fingerprint.txt"
        if not fp_file.exists() or fp_file.read_text(encoding="utf-8").strip() != fingerprint:
            return False
        # Safe here: this pickle file was written by this app on this machine.
        # Never load FAISS indexes you downloaded from someone else with this flag.
        self.vectorstore = FAISS.load_local(
            str(index_dir), self.embedding, allow_dangerous_deserialization=True
        )
        return True

    # ---------- retrieval ----------
    def get_retriever(self, k: int | None = None):
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Build or load it first.")
        return self.vectorstore.as_retriever(search_kwargs={"k": k or self.top_k})

    def retrieve(self, query: str, k: int | None = None) -> list[Document]:
        return self.get_retriever(k).invoke(query)

    @property
    def size(self) -> int:
        return self.vectorstore.index.ntotal if self.vectorstore else 0
