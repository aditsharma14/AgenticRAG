"""Load documents from URLs / PDFs / TXT files / PDF folders and split them into chunks."""

from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFDirectoryLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.config import PROJECT_ROOT


class DocumentProcessor:
    """Handles document loading and splitting."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    # ---------- loaders (each one loads exactly the source it is given) ----------
    @staticmethod
    def load_from_url(url: str) -> list[Document]:
        return WebBaseLoader(url).load()

    @staticmethod
    def load_from_pdf(path: Path) -> list[Document]:
        return PyPDFLoader(str(path)).load()

    @staticmethod
    def load_from_pdf_dir(path: Path) -> list[Document]:
        return PyPDFDirectoryLoader(str(path)).load()

    @staticmethod
    def load_from_txt(path: Path) -> list[Document]:
        return TextLoader(str(path), encoding="utf-8").load()

    @staticmethod
    def _resolve(src: str) -> Path:
        path = Path(src)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def load_source(self, src: str) -> list[Document]:
        """Dispatch ONE source to the right loader."""
        if src.startswith(("http://", "https://")):
            return self.load_from_url(src)

        path = self._resolve(src)
        if path.is_dir():
            return self.load_from_pdf_dir(path)
        if path.suffix.lower() == ".pdf" and path.is_file():
            return self.load_from_pdf(path)
        if path.suffix.lower() == ".txt" and path.is_file():
            return self.load_from_txt(path)
        raise ValueError(f"Unsupported or missing source: {src!r} (use a URL, .pdf, .txt or a PDF folder)")

    def load_documents(self, sources: list[str]) -> list[Document]:
        """Load all sources. A failing source is reported and skipped, not fatal."""
        docs: list[Document] = []
        for src in dict.fromkeys(sources):  # de-duplicate, keep order
            try:
                loaded = self.load_source(src)
                for d in loaded:
                    d.metadata.setdefault("source", src)
                docs.extend(loaded)
                print(f"   ✅ {src} → {len(loaded)} document(s)")
            except Exception as e:  # network error, bad path, etc.
                print(f"   ⚠️ Skipped {src}: {type(e).__name__}: {e}")
        if not docs:
            raise RuntimeError("No documents could be loaded from any source.")
        return docs

    def split_documents(self, documents: list[Document]) -> list[Document]:
        return self.splitter.split_documents(documents)

    def process_sources(self, sources: list[str]) -> list[Document]:
        """Load + split."""
        return self.split_documents(self.load_documents(sources))
