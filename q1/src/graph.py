"""LangGraph multi-agent RAG pipeline.

Three simple agent roles wired as graph nodes:

    retrieve  -> grade -> generate           (documents look relevant)
    retrieve  -> grade -> rewrite -> retrieve (weak; try a better query, capped)

* Retriever : similarity search over the Chroma index.
* Grader    : an LLM judges whether the chunks actually answer the question.
              If not, it loops back through a query rewrite up to MAX_GRADE_RETRIES
              times — this bounds both latency and Groq API calls.
* Answerer  : synthesises a grounded answer with [source p.N] citations.
"""

from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from .config import get_settings
from .llm import get_llm
from .vectorstore import get_retriever


class RAGState(TypedDict):
    """State threaded through the graph."""

    question: str          # original user question (kept for the final answer)
    query: str             # current (possibly rewritten) retrieval query
    documents: list[Document]
    generation: str
    retries: int


def _format_context(documents: list[Document]) -> str:
    blocks = []
    for d in documents:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        blocks.append(f"[{src} p.{page}]\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
def retrieve(state: RAGState) -> RAGState:
    query = state.get("query") or state["question"]
    docs = get_retriever().invoke(query)
    print(f"  [retrieve] {len(docs)} chunks for query: {query!r}")
    return {**state, "query": query, "documents": docs}


def grade(state: RAGState) -> RAGState:
    """Ask the LLM whether the retrieved chunks are relevant. No state change —
    the routing decision is made in :func:`decide_after_grade`."""
    context = _format_context(state["documents"])
    messages = [
        SystemMessage(
            "You are a relevance grader for a retrieval system. "
            "Decide whether the retrieved context contains information useful "
            "to answer the user's question. Answer with a single word: "
            "'yes' or 'no'."
        ),
        HumanMessage(f"Question: {state['question']}\n\nRetrieved context:\n{context}"),
    ]
    verdict = get_llm().invoke(messages).content.strip().lower()
    relevant = verdict.startswith("y")
    print(f"  [grade] relevant={relevant} (retries={state['retries']})")
    return {**state, "generation": "yes" if relevant else "no"}


def rewrite_query(state: RAGState) -> RAGState:
    """Reformulate the query to improve retrieval, and count the attempt."""
    messages = [
        SystemMessage(
            "Rewrite the user's question into a more effective search query for "
            "a legal-document retrieval system. Return only the rewritten query."
        ),
        HumanMessage(state["question"]),
    ]
    new_query = get_llm().invoke(messages).content.strip()
    print(f"  [rewrite] -> {new_query!r}")
    return {**state, "query": new_query, "retries": state["retries"] + 1}


def generate(state: RAGState) -> RAGState:
    context = _format_context(state["documents"])
    messages = [
        SystemMessage(
            "You are a legal research assistant. Answer the question using ONLY "
            "the provided context. Cite every claim inline as [source p.N] using "
            "the bracketed labels shown with each context block. If the context is "
            "insufficient, say so explicitly rather than inventing an answer."
        ),
        HumanMessage(f"Question: {state['question']}\n\nContext:\n{context}"),
    ]
    answer = get_llm().invoke(messages).content.strip()
    print("  [generate] answer produced")
    return {**state, "generation": answer}


# --------------------------------------------------------------------------- #
# Routing
# --------------------------------------------------------------------------- #
def decide_after_grade(state: RAGState) -> str:
    settings = get_settings()
    if state["generation"] == "yes":
        return "generate"
    if state["retries"] < settings.max_grade_retries:
        return "rewrite"
    print("  [grade] retries exhausted — answering with best available context")
    return "generate"


def build_graph():
    """Compile and return the LangGraph app."""
    builder = StateGraph(RAGState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade", grade)
    builder.add_node("rewrite", rewrite_query)
    builder.add_node("generate", generate)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        decide_after_grade,
        {"generate": "generate", "rewrite": "rewrite"},
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("generate", END)
    return builder.compile()


def run_langgraph(question: str) -> str:
    """Run the pipeline end-to-end and return the grounded answer."""
    app = build_graph()
    final = app.invoke(
        {"question": question, "query": question, "documents": [], "generation": "", "retries": 0}
    )
    return final["generation"]
