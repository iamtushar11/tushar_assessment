"""Q1 sample entrypoint — wires the required function calls together.

Examples
--------
    python main.py --ingest                 # build the Chroma index from data/
    python main.py --ask "..."              # answer via BOTH flows
    python main.py --visualize              # write docs/graph.png + print Mermaid
    python main.py                          # ingest (if needed) + run a demo question

Provider is chosen entirely from .env (LLM_PROVIDER=ollama|groq).
"""

from __future__ import annotations

import argparse

from src.config import get_settings
from src.deep_agent import run_deep_agent
from src.graph import run_langgraph
from src.ingest import ingest
from src.vectorstore import index_is_populated
from src.visualize import render

DEMO_QUESTION = "What is the central legal dispute described in these documents?"


def _banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def answer(question: str) -> None:
    """Run a question through both the LangGraph and DeepAgents flows."""
    if not index_is_populated():
        print("No index found — ingesting first.")
        ingest()

    _banner("LangGraph flow (retrieve -> grade -> generate)")
    print(run_langgraph(question))

    _banner("DeepAgents flow")
    print(run_deep_agent(question))


def main() -> None:
    parser = argparse.ArgumentParser(description="Q1 Multi-Agent RAG")
    parser.add_argument("--ingest", action="store_true", help="build/refresh the index")
    parser.add_argument("--rebuild", action="store_true", help="force re-ingest from scratch")
    parser.add_argument("--ask", metavar="QUESTION", help="ask a question via both flows")
    parser.add_argument("--visualize", action="store_true", help="render the LangGraph diagram")
    args = parser.parse_args()

    settings = get_settings()
    print(f"LLM provider: {settings.llm_provider} | embeddings: {settings.embedding_model}")

    ran = False
    if args.ingest or args.rebuild:
        ingest(rebuild=args.rebuild)
        ran = True
    if args.visualize:
        _banner("LangGraph structure")
        render()
        ran = True
    if args.ask:
        answer(args.ask)
        ran = True

    if not ran:
        # Default demo: ingest if needed, then answer a sample question.
        answer(DEMO_QUESTION)


if __name__ == "__main__":
    main()
