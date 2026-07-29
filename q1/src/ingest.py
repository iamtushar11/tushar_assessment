"""Ingestion pipeline: load PDFs -> chunk -> embed -> persist to Chroma.

Chunking uses ``RecursiveCharacterTextSplitter``. For dense legal prose it is a
good default: it splits on paragraph/sentence boundaries first and only falls
back to hard character cuts, so clauses mostly stay intact. Per-page loading
keeps ``source`` + ``page`` metadata on every chunk, which powers citations in
the answer step. (Semantic chunking is a natural future upgrade.)
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import get_settings
from .vectorstore import get_vectorstore


def _load_documents(data_dir: Path) -> list[Document]:
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    docs: list[Document] = []
    for pdf in pdfs:
        pages = PyPDFLoader(str(pdf)).load()
        for page in pages:
            # Normalise metadata to a clean filename for readable citations.
            page.metadata["source"] = pdf.name
            page.metadata.setdefault("page", page.metadata.get("page", 0))
        docs.extend(pages)
        print(f"  loaded {len(pages):>3} pages from {pdf.name}")
    return docs


def _split(documents: list[Document]) -> list[Document]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def ingest(rebuild: bool = False) -> int:
    """Build the Chroma index from the data PDFs. Returns the chunk count.

    Idempotent: if the collection is already populated and ``rebuild`` is False,
    ingestion is skipped.
    """
    from .vectorstore import index_is_populated

    settings = get_settings()
    store = get_vectorstore()

    if index_is_populated() and not rebuild:
        count = store._collection.count()
        print(f"Index already populated ({count} chunks) — skipping ingest.")
        return count

    if rebuild and index_is_populated():
        print("Rebuilding: clearing existing collection …")
        store.reset_collection()

    data_dir = settings.resolved_data_dir()
    print(f"Loading PDFs from {data_dir} …")
    documents = _load_documents(data_dir)

    chunks = _split(documents)
    print(f"Split into {len(chunks)} chunks — embedding + persisting to Chroma …")
    store.add_documents(chunks)
    print(f"Done. Chroma index at {settings.resolved_chroma_dir()}")
    return len(chunks)


if __name__ == "__main__":
    ingest()
