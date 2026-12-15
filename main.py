"""Command-line entry point.

    python main.py                 # run example questions, then optional chat
    python main.py --rebuild       # force re-indexing the sources
    python main.py -q "question"   # ask one question and exit
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # emojis on Windows consoles

from src.rag_system import build_rag_system  # noqa: E402

EXAMPLE_QUESTIONS = [
    "What is the concept of agent loop in autonomous agents?",
    "What are the key components of LLM-powered agents?",
    "Explain the concept of diffusion models for video generation.",
    "What is multi-head attention in the Transformer?",
]


def show(result: dict) -> None:
    print(f"\n✅ Answer:\n{result['answer']}")
    print(f"\n🛠️ Tools used: {', '.join(result['tools_used']) or 'none (answered from retrieved docs)'}")
    print("📚 Sources:")
    for src in dict.fromkeys(d.metadata.get("source", "?") for d in result["retrieved_docs"]):
        print(f"   - {src}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG (Groq + HuggingFace)")
    parser.add_argument("-q", "--question", help="ask a single question and exit")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the vector index")
    args = parser.parse_args()

    print("🚀 Initializing Agentic RAG System...")
    rag = build_rag_system(force_rebuild=args.rebuild)
    print("✅ System initialized!\n")

    questions = [args.question] if args.question else EXAMPLE_QUESTIONS
    for q in questions:
        print("=" * 80)
        print(f"❓ {q}")
        show(rag.ask(q))
    print("=" * 80)

    if args.question:
        return
    if input("\nEnter interactive mode? (y/n): ").strip().lower() != "y":
        return
    print("💬 Type 'quit' to exit\n")
    while True:
        q = input("Question: ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            print("👋 Bye!")
            break
        if q:
            show(rag.ask(q))
            print("-" * 80)


if __name__ == "__main__":
    main()
