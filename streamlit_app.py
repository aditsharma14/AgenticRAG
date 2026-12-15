"""Streamlit UI for the Agentic RAG system.   Run:  streamlit run streamlit_app.py"""

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config.config import Config  # noqa: E402
from src.rag_system import build_rag_system  # noqa: E402

st.set_page_config(page_title="Agentic RAG", page_icon="🔍", layout="centered")


@st.cache_resource(show_spinner=False)
def get_rag(force_rebuild: bool = False):
    # If this raises, Streamlit does NOT cache the failure, so fixing .env + rerun works.
    return build_rag_system(force_rebuild=force_rebuild)


def main():
    st.title("🔍 Agentic RAG")
    st.caption(f"LLM: Groq `{Config.LLM_MODEL}` · Embeddings: `{Config.EMBEDDING_MODEL}`")

    if "history" not in st.session_state:
        st.session_state.history = []

    with st.sidebar:
        st.header("📚 Sources")
        for s in Config.load_sources():
            st.write(f"- {s}")
        st.caption("Edit data/sources.txt, then click Rebuild.")
        if st.button("🔄 Rebuild index"):
            get_rag.clear()
            with st.spinner("Re-indexing documents..."):
                get_rag(force_rebuild=True)
            st.success("Index rebuilt")

    try:
        with st.spinner("Loading documents and models (first run downloads the embedding model)..."):
            rag = get_rag()
    except Exception as e:
        st.error(f"Failed to initialize: {type(e).__name__}: {e}")
        st.stop()

    st.success(
        f"✅ Ready: {rag.vector_store.size} chunks "
        f"({'cached index' if rag.loaded_from_cache else 'freshly indexed'})"
    )

    with st.form("search_form"):
        question = st.text_input("Your question", placeholder="e.g. What is task decomposition?")
        submit = st.form_submit_button("🔍 Ask", use_container_width=True)

    if submit and question.strip():
        with st.spinner("Thinking..."):
            start = time.time()
            try:
                result = rag.ask(question.strip())
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}")
                st.stop()
            elapsed = time.time() - start

        st.session_state.history.append(
            {"question": question, "answer": result["answer"], "time": elapsed}
        )

        st.markdown("### 💡 Answer")
        st.markdown(result["answer"])
        tools = ", ".join(result["tools_used"]) or "none: answered from the retrieved passages"
        st.caption(f"🛠️ Tools used: {tools} · ⏱️ {elapsed:.1f}s")

        with st.expander(f"📄 Passages the agent saw ({len(result['retrieved_docs'])})"):
            for i, doc in enumerate(result["retrieved_docs"], 1):
                src = doc.metadata.get("title") or doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page")
                if isinstance(page, int):
                    src += f" · page {page + 1}"
                st.markdown(f"**[{i}] {src}**")
                st.text(doc.page_content[:400] + ("..." if len(doc.page_content) > 400 else ""))

    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 📜 Recent questions")
        for item in reversed(st.session_state.history[-3:]):
            st.markdown(f"**Q:** {item['question']}")
            st.markdown(f"**A:** {item['answer'][:250]}{'...' if len(item['answer']) > 250 else ''}")
            st.caption(f"{item['time']:.1f}s")


if __name__ == "__main__":
    main()
