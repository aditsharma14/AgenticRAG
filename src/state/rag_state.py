"""State passed between LangGraph nodes."""

from langchain_core.documents import Document
from pydantic import BaseModel, Field


class RAGState(BaseModel):
    """State object for the RAG workflow."""

    question: str
    retrieved_docs: list[Document] = Field(default_factory=list)  # docs the answer may be based on
    tools_used: list[str] = Field(default_factory=list)  # e.g. ["retriever", "wikipedia"]
    answer: str = ""
