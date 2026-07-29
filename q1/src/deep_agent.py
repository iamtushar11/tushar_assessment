"""Minimal DeepAgents flow over the same Chroma index.

DeepAgents wraps a planning-capable agent loop (todo planning + tool use) around
the model. Here it is deliberately small: one retrieval tool and a focused
instruction. It shares the vector store with the LangGraph flow, so no separate
ingestion is needed.
"""

from __future__ import annotations

from langchain_core.tools import tool

from .llm import get_llm
from .vectorstore import get_retriever

_INSTRUCTIONS = """You are a legal research assistant working over a small corpus \
of U.S. court documents.

You MUST answer questions using ONLY the `retrieve_docs` tool. Do not use the \
`task`, `write_todos`, or any file tools — this is a single-step research task.

Procedure for every question:
1. FIRST, call `retrieve_docs` with a focused query. Never answer before you \
have called it at least once.
2. If the results are weak, call `retrieve_docs` again with a refined query.
3. Then write a concise, grounded answer and cite every claim inline as \
[source p.N] using the labels returned by the tool. If the retrieved passages \
do not contain the answer, say so explicitly — do not invent facts."""


@tool
def retrieve_docs(query: str) -> str:
    """Search the legal-document corpus and return the most relevant passages.

    Each passage is prefixed with a [source p.N] citation label.
    """
    docs = get_retriever().invoke(query)
    if not docs:
        return "No relevant passages found."
    blocks = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        blocks.append(f"[{src} p.{page}]\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)


def build_deep_agent():
    """Create the DeepAgents agent bound to our configured LLM."""
    from deepagents import create_deep_agent

    return create_deep_agent(
        model=get_llm(),
        tools=[retrieve_docs],
        system_prompt=_INSTRUCTIONS,
    )


def run_deep_agent(question: str) -> str:
    """Run the DeepAgents agent and return its final answer text."""
    agent = build_deep_agent()
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content
