# Agentic RAG (LangGraph + Groq + HuggingFace)

`START → retriever → responder (ReAct agent: search_documents / wikipedia) → END`

## Setup (PowerShell)

```powershell
cd C:\MyCode\AgenticRAG
uv venv .venv --python 3.13
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
Copy-Item .env.example .env   # then put your Groq key in .env
```

## Run

```powershell
python main.py                      # example questions + optional chat
python main.py -q "What is task decomposition?"
python main.py --rebuild            # re-index after editing data/sources.txt
streamlit run streamlit_app.py      # web UI
```

Sources live in `data/sources.txt` (URLs, `.pdf`, `.txt`, or a folder of PDFs).
The FAISS index is cached in `faiss_index/` and rebuilt automatically when the sources or chunk settings change.
