"""Render the LangGraph pipeline to a diagram for reference.

Writes a Mermaid PNG when a renderer is available, and always prints the Mermaid
source (which also lives in the README) as a dependency-free fallback.
"""

from __future__ import annotations

from pathlib import Path

from .graph import build_graph

_DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


def render(png_path: Path | None = None) -> str:
    """Return the graph's Mermaid source and, if possible, write a PNG."""
    graph = build_graph().get_graph()
    mermaid = graph.draw_mermaid()

    png_path = png_path or (_DOCS_DIR / "graph.png")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        png_bytes = graph.draw_mermaid_png()
        png_path.write_bytes(png_bytes)
        print(f"Wrote graph diagram to {png_path}")
    except Exception as exc:  # renderer needs network/graphviz; text is enough
        print(f"(PNG render unavailable: {exc}) — Mermaid source below:")

    print(mermaid)
    return mermaid


if __name__ == "__main__":
    render()
