"""Builds the LangGraph workflow: START → retriever → responder (ReAct agent) → END."""

from langgraph.graph import END, START, StateGraph

from src.node.nodes import RAGNodes
from src.state.rag_state import RAGState


class GraphBuilder:
    def __init__(self, retriever, llm, recursion_limit: int = 12):
        self.nodes = RAGNodes(retriever, llm, recursion_limit=recursion_limit)
        self.graph = None

    def build(self):
        builder = StateGraph(RAGState)
        builder.add_node("retriever", self.nodes.retrieve_docs)
        builder.add_node("responder", self.nodes.generate_answer)
        builder.add_edge(START, "retriever")
        builder.add_edge("retriever", "responder")
        builder.add_edge("responder", END)
        self.graph = builder.compile()
        return self.graph

    def run(self, question: str) -> dict:
        if self.graph is None:
            self.build()
        return self.graph.invoke({"question": question})
