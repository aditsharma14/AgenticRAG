"""One place that wires everything together. Used by both main.py and streamlit_app.py."""

from dataclasses import dataclass

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.graph_builder.graph_builder import GraphBuilder
from src.vectorstore.vectorstore import VectorStore, sources_fingerprint


@dataclass
class RAGSystem:
    graph_builder: GraphBuilder
    vector_store: VectorStore
    sources: list[str]
    loaded_from_cache: bool

    def ask(self, question: str) -> dict:
        return self.graph_builder.run(question)


def build_rag_system(sources: list[str] | None = None, force_rebuild: bool = False) -> RAGSystem:
    Config.validate()
    sources = sources or Config.load_sources()
    llm = Config.get_llm()

    vector_store = VectorStore(Config.EMBEDDING_MODEL, top_k=Config.TOP_K)
    fingerprint = sources_fingerprint(
        sources, Config.CHUNK_SIZE, Config.CHUNK_OVERLAP, Config.EMBEDDING_MODEL
    )

    from_cache = (not force_rebuild) and vector_store.try_load(Config.INDEX_DIR, fingerprint)
    if from_cache:
        print(f"⚡ Loaded cached index ({vector_store.size} chunks) from {Config.INDEX_DIR.name}/")
    else:
        print(f"📄 Loading {len(sources)} source(s)...")
        chunks = DocumentProcessor(Config.CHUNK_SIZE, Config.CHUNK_OVERLAP).process_sources(sources)
        print(f"📊 {len(chunks)} chunks → embedding with {Config.EMBEDDING_MODEL} ...")
        vector_store.create_vectorstore(chunks)
        vector_store.save(Config.INDEX_DIR, fingerprint)

    graph_builder = GraphBuilder(
        retriever=vector_store.get_retriever(),
        llm=llm,
        recursion_limit=Config.AGENT_RECURSION_LIMIT,
    )
    graph_builder.build()
    return RAGSystem(graph_builder, vector_store, sources, from_cache)
