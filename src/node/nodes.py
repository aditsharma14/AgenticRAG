"""LangGraph nodes: a retriever node, then a ReAct agent that can search again or use Wikipedia."""

import re

from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError

from src.state.rag_state import RAGState

try:  # LangChain v1
    from langchain.agents import create_agent as _create_agent

    def build_react_agent(llm, tools, system_prompt):
        return _create_agent(llm, tools=tools, system_prompt=system_prompt)

except ImportError:  # older LangGraph
    from langgraph.prebuilt import create_react_agent

    def build_react_agent(llm, tools, system_prompt):
        return create_react_agent(llm, tools=tools, prompt=system_prompt)


SYSTEM_PROMPT = """You are a careful research assistant answering questions about a document collection.

You are given passages already retrieved from the documents.
- If they contain the answer, answer directly from them. Do not call tools.
- If they are not enough, call `search_documents` with a better, more specific query.
- Use `wikipedia` only for general knowledge that is clearly not in the documents.
- Never invent facts. If neither source has the answer, say you don't know.

End your answer with one line: `Source: Documents`, `Source: Wikipedia`, or `Source: Documents + Wikipedia`."""


def format_docs(docs: list[Document], max_chars: int = 1500) -> str:
    parts = []
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("title") or d.metadata.get("source", "unknown")
        page = d.metadata.get("page")
        label = f"{src} (page {page + 1})" if isinstance(page, int) else src
        parts.append(f"[{i}] {label}\n{d.page_content[:max_chars]}")
    return "\n\n".join(parts) if parts else "(no passages retrieved)"


def dedupe_docs(docs: list[Document]) -> list[Document]:
    seen, out = set(), []
    for d in docs:
        key = (d.metadata.get("source"), d.page_content[:200])
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


class RAGNodes:
    """Node functions for the RAG workflow."""

    def __init__(self, retriever, llm, recursion_limit: int = 12):
        self.retriever = retriever
        self.llm = llm
        self.recursion_limit = recursion_limit
        self._agent = None  # built lazily on first question

    # ---------------- node 1: classic retrieval ----------------
    def retrieve_docs(self, state: RAGState) -> dict:
        docs = self.retriever.invoke(state.question)
        return {"retrieved_docs": docs}

    # ---------------- tools ----------------
    def _build_tools(self):
        retriever = self.retriever

        @tool(response_format="content_and_artifact")
        def search_documents(query: str):
            """Search the indexed document collection (blog posts and PDFs) for passages about `query`."""
            docs = retriever.invoke(query)
            return format_docs(docs), docs  # text for the LLM, Document objects kept as artifact

        wiki = WikipediaQueryRun(
            api_wrapper=WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000, lang="en")
        )
        wiki.name = "wikipedia"
        wiki.description = "Look up general knowledge on Wikipedia. Input: a short search query."

        return [search_documents, wiki]

    def _get_agent(self):
        if self._agent is None:
            self._agent = build_react_agent(self.llm, self._build_tools(), SYSTEM_PROMPT)
        return self._agent

    # ---------------- node 2: agent answers ----------------
    def generate_answer(self, state: RAGState) -> dict:
        user_msg = (
            f"Question: {state.question}\n\n"
            f"Passages already retrieved from the documents:\n{format_docs(state.retrieved_docs)}"
        )
        try:
            result = self._get_agent().invoke(
                {"messages": [HumanMessage(content=user_msg)]},
                config={"recursion_limit": self.recursion_limit},
            )
        except GraphRecursionError:
            return {
                "answer": "The agent hit its step limit before finishing. Try a more specific question.",
                "tools_used": ["(step limit reached)"],
            }

        messages = result.get("messages", [])
        tools_used: list[str] = []
        extra_docs: list[Document] = []
        for m in messages:
            if isinstance(m, ToolMessage):
                tools_used.append(m.name)
                if m.name == "search_documents" and isinstance(m.artifact, list):
                    extra_docs.extend(m.artifact)

        final = next(
            (m for m in reversed(messages) if isinstance(m, AIMessage) and m.content and not m.tool_calls),
            None,
        )
        answer = final.content.strip() if final else "Could not generate an answer."
        answer = re.sub(r"【[^】]*】", "", answer)  # gpt-oss sometimes emits 【2†L1-L4】 citation markers

        return {
            "answer": answer,
            "tools_used": list(dict.fromkeys(tools_used)),
            # Show every doc the agent actually saw: the initial ones + any it searched for.
            "retrieved_docs": dedupe_docs(state.retrieved_docs + extra_docs),
        }
