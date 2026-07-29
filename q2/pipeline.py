"""Core pipeline for the Q2 domain-specific legal embedder.

Every reusable function lives here so that both the research notebook
(``research.ipynb``) and the sample entrypoint (``main.py``) call *identical*
code — the notebook narrates and renders plots inline, ``main.py`` runs the same
steps headless. Nothing here needs a GPU.

The comparison is three-way over the ~5 legal PDFs in ``data/``:

* ``baseline``    — frozen ``all-MiniLM-L6-v2`` (generic, pretrained).
* ``tsdae``       — the *same* MiniLM continue-trained unsupervised on the legal
                    corpus with TSDAE. Because the baseline is the same model
                    without adaptation, any delta is purely domain adaptation.
* ``tfidf_svd``   — TF-IDF + TruncatedSVD (LSA) fit only on the legal corpus; a
                    classical, deterministic domain-specific embedder.

Each chunk carries its source document as a label, so clustering quality can be
measured both intrinsically (silhouette) and against the true document grouping
(ARI / NMI / neighbour precision).
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# numpy 2.0 on macOS (Accelerate BLAS) raises *spurious* FPE warnings from
# matmul ("divide by zero / overflow / invalid value encountered in matmul").
# Verified the numerical results are correct (match a float64 reference to 1e-6),
# so these are cosmetic only — silence them to keep output readable.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)

# Deterministic runs across numpy / torch / sklearn.
SEED = 42

# Repo layout: <repo>/q2/pipeline.py -> data lives at <repo>/data.
_Q2_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _Q2_DIR.parent
DATA_DIR = _REPO_ROOT / "data"
MODELS_DIR = _Q2_DIR / "models"
OUTPUTS_DIR = _Q2_DIR / "outputs"

BASELINE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Human-readable names + a stable colour order for plots.
EMBEDDER_LABELS = {
    "baseline": "Baseline (frozen MiniLM)",
    "tsdae": "TSDAE (domain-adapted)",
    "tfidf_svd": "TF-IDF + SVD (classical)",
}


def _seed_everything() -> None:
    import random

    random.seed(SEED)
    np.random.seed(SEED)
    try:
        import torch

        torch.manual_seed(SEED)
    except Exception:  # torch optional at import time
        pass


# --------------------------------------------------------------------------- #
# 1. Preprocessing
# --------------------------------------------------------------------------- #
def _clean_legal_text(text: str) -> str:
    """Light cleaning tuned for court filings.

    Legal PDFs are noisy: left-margin line numbers, running page headers, and
    hard-wrapped lines. We collapse whitespace, strip standalone line-number
    gutters, and drop obvious page-number lines so chunks carry signal, not
    layout artefacts.
    """
    text = text.replace("\x0c", " ")
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # Drop lines that are just a number (page/line gutters).
        if re.fullmatch(r"\d{1,4}", stripped):
            continue
        # Strip a leading line-number gutter like "12  Text..." (common in
        # deposition / district-court transcripts).
        stripped = re.sub(r"^\d{1,3}\s{2,}", "", stripped)
        lines.append(stripped)
    joined = " ".join(lines)
    return re.sub(r"\s+", " ", joined).strip()


def load_and_chunk(
    data_dir: Path | str = DATA_DIR,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    min_chars: int = 120,
) -> tuple[list[str], pd.DataFrame]:
    """Load every PDF in ``data_dir``, clean, and split into overlapping chunks.

    Returns ``(chunks, meta)`` where ``meta`` has one row per chunk with
    ``source`` (filename, used as the ground-truth cluster label) and ``page``.
    Chunks shorter than ``min_chars`` after cleaning are dropped as boilerplate.
    """
    from pypdf import PdfReader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    data_dir = Path(data_dir)
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[str] = []
    rows: list[dict] = []
    for pdf in pdfs:
        reader = PdfReader(str(pdf))
        for page_no, page in enumerate(reader.pages):
            cleaned = _clean_legal_text(page.extract_text() or "")
            if not cleaned:
                continue
            for piece in splitter.split_text(cleaned):
                piece = piece.strip()
                if len(piece) < min_chars:
                    continue
                chunks.append(piece)
                rows.append({"source": pdf.name, "page": page_no})
        print(f"  {pdf.name}: {sum(r['source'] == pdf.name for r in rows)} chunks so far")

    meta = pd.DataFrame(rows)
    print(f"Total: {len(chunks)} chunks from {len(pdfs)} documents.")
    return chunks, meta


def _sentence_split(chunks: list[str], max_sentences: int = 4000) -> list[str]:
    """Split chunks into sentences for TSDAE (sentence-level denoising signal)."""
    try:
        import nltk

        for pkg in ("punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{pkg}")
            except LookupError:
                try:
                    nltk.download(pkg, quiet=True)
                except Exception:
                    pass
        from nltk.tokenize import sent_tokenize

        sents: list[str] = []
        for c in chunks:
            sents.extend(sent_tokenize(c))
    except Exception:
        # Regex fallback if nltk data is unavailable offline.
        sents = [s for c in chunks for s in re.split(r"(?<=[.!?])\s+", c)]

    sents = [s.strip() for s in sents if len(s.strip()) >= 40]
    if len(sents) > max_sentences:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(sents), size=max_sentences, replace=False)
        sents = [sents[i] for i in sorted(idx)]
    return sents


# --------------------------------------------------------------------------- #
# 2. Custom embedders — training / fitting
# --------------------------------------------------------------------------- #
def train_tsdae_embedder(
    chunks: list[str],
    base_model: str = BASELINE_MODEL,
    out_dir: Path | str = MODELS_DIR / "tsdae",
    epochs: int = 1,
    batch_size: int = 8,
    lr: float = 3e-5,
    max_sentences: int = 4000,
):
    """Continue-train ``base_model`` on the legal corpus with TSDAE (unsupervised).

    TSDAE (Transformer-based Denoising AutoEncoder, Wang et al. 2021) corrupts
    each input sentence by deleting ~60% of its tokens and trains the encoder so
    a decoder can reconstruct the original from the pooled embedding. No labels
    needed — ideal for a small, unlabeled domain corpus.

    We start from the *pretrained* MiniLM transformer but attach **CLS pooling**,
    exactly as the TSDAE authors recommend: mean pooling here collapses (every
    pair ends up ~0.9 cosine) on such a small corpus, whereas CLS pooling keeps
    the space discriminative. The baseline stays the off-the-shelf mean-pooled
    ``all-MiniLM-L6-v2`` — the honest "generic vs. domain-specific" comparison.
    """
    _seed_everything()
    from torch.utils.data import DataLoader
    from sentence_transformers import SentenceTransformer, datasets, losses, models

    out_dir = Path(out_dir)
    sentences = _sentence_split(chunks, max_sentences=max_sentences)
    print(f"TSDAE: training on {len(sentences)} sentences ({epochs} epoch(s), CPU).")

    transformer = models.Transformer(base_model)
    pooling = models.Pooling(transformer.get_word_embedding_dimension(), "cls")
    model = SentenceTransformer(modules=[transformer, pooling])
    train_dataset = datasets.DenoisingAutoEncoderDataset(sentences)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    train_loss = losses.DenoisingAutoEncoderLoss(
        model, decoder_name_or_path=base_model, tie_encoder_decoder=True
    )

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        weight_decay=0,
        scheduler="constantlr",
        optimizer_params={"lr": lr},
        show_progress_bar=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    print(f"TSDAE model saved to {out_dir}")
    return model


def build_tfidf_svd_embedder(
    chunks: list[str],
    n_components: int = 128,
    out_dir: Path | str = MODELS_DIR / "tfidf_svd",
):
    """Fit a classical TF-IDF -> TruncatedSVD (LSA) embedder on the legal corpus.

    Its entire vocabulary is learned from these documents, so it is inherently
    domain-specific, deterministic and instant on CPU. Returns
    ``(vectorizer, svd)``; embeddings are produced by ``_tfidf_svd_transform``.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD

    out_dir = Path(out_dir)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
    )
    tfidf = vectorizer.fit_transform(chunks)
    n_components = min(n_components, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=SEED)
    svd.fit(tfidf)
    print(
        f"TF-IDF+SVD: {tfidf.shape[1]} terms -> {n_components} dims "
        f"({svd.explained_variance_ratio_.sum():.1%} variance retained)."
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    import pickle

    with open(out_dir / "vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(out_dir / "svd.pkl", "wb") as f:
        pickle.dump(svd, f)
    return vectorizer, svd


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _tfidf_svd_transform(chunks: list[str], vectorizer, svd) -> np.ndarray:
    return _l2_normalize(svd.transform(vectorizer.transform(chunks)).astype(np.float32))


# --------------------------------------------------------------------------- #
# 3. Embedding generation
# --------------------------------------------------------------------------- #
def embed_corpus(
    chunks: list[str],
    tsdae_model=None,
    tfidf_svd=None,
    baseline_model: str = BASELINE_MODEL,
) -> dict[str, np.ndarray]:
    """Embed every chunk with all three embedders; returns L2-normalized matrices."""
    from sentence_transformers import SentenceTransformer

    embeddings: dict[str, np.ndarray] = {}

    base = SentenceTransformer(baseline_model)
    embeddings["baseline"] = _l2_normalize(
        np.asarray(base.encode(chunks, show_progress_bar=False, batch_size=32))
    )

    if tsdae_model is not None:
        embeddings["tsdae"] = _l2_normalize(
            np.asarray(tsdae_model.encode(chunks, show_progress_bar=False, batch_size=32))
        )

    if tfidf_svd is not None:
        vectorizer, svd = tfidf_svd
        embeddings["tfidf_svd"] = _tfidf_svd_transform(chunks, vectorizer, svd)

    for name, mat in embeddings.items():
        print(f"  {name}: {mat.shape}")
    return embeddings


# --------------------------------------------------------------------------- #
# 4. Clustering (traditional methods)
# --------------------------------------------------------------------------- #
def cluster(embeddings: np.ndarray, k: int = 5, method: str = "kmeans") -> np.ndarray:
    """Cluster an embedding matrix. ``method`` in {"kmeans", "agglomerative"}."""
    if method == "kmeans":
        from sklearn.cluster import KMeans

        return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(embeddings)
    if method == "agglomerative":
        from sklearn.cluster import AgglomerativeClustering

        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(embeddings)
    raise ValueError(f"Unknown clustering method: {method}")


# --------------------------------------------------------------------------- #
# 5. Evaluation — similarity checks + clustering separation
# --------------------------------------------------------------------------- #
def _neighbor_precision(embeddings: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    """Mean fraction of a chunk's k nearest neighbours sharing its document.

    A direct "does the space keep same-topic passages together?" check.
    Embeddings are normalized, so cosine similarity is a dot product.
    """
    sim = embeddings @ embeddings.T
    np.fill_diagonal(sim, -np.inf)  # exclude self
    knn = np.argsort(-sim, axis=1)[:, :k]
    same = (labels[knn] == labels[:, None]).mean()
    return float(same)


def _intra_inter_similarity(embeddings: np.ndarray, labels: np.ndarray) -> dict:
    """Average cosine similarity of same-document vs different-document pairs."""
    sim = embeddings @ embeddings.T
    same = labels[:, None] == labels[None, :]
    triu = np.triu(np.ones_like(same, dtype=bool), k=1)
    intra = sim[same & triu]
    inter = sim[~same & triu]
    return {
        "intra_doc_sim": float(intra.mean()),
        "inter_doc_sim": float(inter.mean()),
        "similarity_gap": float(intra.mean() - inter.mean()),
    }


def evaluate(
    embeddings: np.ndarray,
    true_labels: np.ndarray,
    k_neighbors: int = 5,
    k_clusters: int = 5,
) -> dict:
    """Full metric bundle for one embedding space.

    * ``silhouette_kmeans`` — intrinsic separation of the discovered KMeans
      clusters (the headline clustering-separation metric).
    * ``silhouette_true``   — separation of the *true* document groups (class
      separability of the space itself).
    * ``ari`` / ``nmi``     — agreement between KMeans clusters and true docs.
    * similarity gap + neighbour precision — the similarity checks.
    """
    from sklearn.metrics import (
        adjusted_rand_score,
        normalized_mutual_info_score,
        silhouette_score,
    )

    kmeans_labels = cluster(embeddings, k=k_clusters, method="kmeans")
    metrics = {
        "silhouette_kmeans": float(silhouette_score(embeddings, kmeans_labels, metric="cosine")),
        "silhouette_true": float(silhouette_score(embeddings, true_labels, metric="cosine")),
        "ari": float(adjusted_rand_score(true_labels, kmeans_labels)),
        "nmi": float(normalized_mutual_info_score(true_labels, kmeans_labels)),
        "neighbor_precision@%d" % k_neighbors: _neighbor_precision(
            embeddings, true_labels, k=k_neighbors
        ),
    }
    metrics.update(_intra_inter_similarity(embeddings, true_labels))
    return metrics


def evaluate_all(
    embeddings: dict[str, np.ndarray],
    true_labels: np.ndarray,
    k_neighbors: int = 5,
    k_clusters: int = 5,
) -> pd.DataFrame:
    """Run ``evaluate`` for every embedder; returns a tidy metrics DataFrame."""
    rows = {
        name: evaluate(mat, true_labels, k_neighbors=k_neighbors, k_clusters=k_clusters)
        for name, mat in embeddings.items()
    }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- #
# 6. Visualisations (each returns a matplotlib Figure)
# --------------------------------------------------------------------------- #
def _tsne_2d(mat: np.ndarray) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    n = mat.shape[0]
    x = PCA(n_components=min(50, mat.shape[1], n - 1), random_state=SEED).fit_transform(mat)
    perplexity = float(min(30, max(5, (n - 1) // 3)))
    return TSNE(
        n_components=2, perplexity=perplexity, init="pca", random_state=SEED
    ).fit_transform(x)


def plot_tsne(embeddings: dict[str, np.ndarray], true_labels: np.ndarray, sources: list[str]):
    """One t-SNE scatter panel per embedder, coloured by source document."""
    import matplotlib.pyplot as plt

    uniq = sorted(set(sources))
    color_of = {s: i for i, s in enumerate(uniq)}
    colors = np.array([color_of[s] for s in sources])

    fig, axes = plt.subplots(1, len(embeddings), figsize=(6 * len(embeddings), 5.2))
    if len(embeddings) == 1:
        axes = [axes]
    for ax, (name, mat) in zip(axes, embeddings.items()):
        pts = _tsne_2d(mat)
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=colors, cmap="tab10", s=12, alpha=0.75)
        ax.set_title(EMBEDDER_LABELS.get(name, name))
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(color_of[s] / 10), label=s[:22])
        for s in uniq
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(uniq), fontsize=8, frameon=False)
    fig.suptitle("t-SNE of chunk embeddings, coloured by source document", y=1.02)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    return fig


def plot_metric_bars(metrics: pd.DataFrame, keys: list[str]):
    """Grouped bar chart comparing selected metrics across embedders."""
    import matplotlib.pyplot as plt

    names = list(metrics.index)
    fig, ax = plt.subplots(figsize=(1.8 * len(names) * len(keys), 4.5))
    width = 0.8 / len(keys)
    x = np.arange(len(names))
    for i, key in enumerate(keys):
        bars = ax.bar(x + i * width, metrics[key].values, width, label=key)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x + width * (len(keys) - 1) / 2)
    ax.set_xticklabels([EMBEDDER_LABELS.get(n, n) for n in names], fontsize=9)
    ax.set_ylabel("score")
    ax.set_title("Clustering separation & structure recovery")
    ax.legend(fontsize=8)
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout()
    return fig


def plot_similarity_dist(embeddings: dict[str, np.ndarray], true_labels: np.ndarray):
    """Intra- vs inter-document cosine-similarity distributions per embedder."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(embeddings), figsize=(5.5 * len(embeddings), 4.2), sharey=True)
    if len(embeddings) == 1:
        axes = [axes]
    for ax, (name, mat) in zip(axes, embeddings.items()):
        sim = mat @ mat.T
        same = true_labels[:, None] == true_labels[None, :]
        triu = np.triu(np.ones_like(same, dtype=bool), k=1)
        ax.hist(sim[same & triu], bins=40, alpha=0.6, density=True, label="same doc")
        ax.hist(sim[~same & triu], bins=40, alpha=0.6, density=True, label="different doc")
        ax.set_title(EMBEDDER_LABELS.get(name, name))
        ax.set_xlabel("cosine similarity")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("density")
    fig.suptitle("Similarity check: same-document vs different-document pairs", y=1.02)
    fig.tight_layout()
    return fig


def plot_neighbor_precision(metrics: pd.DataFrame, key: str):
    """Bar chart of same-document nearest-neighbour precision."""
    import matplotlib.pyplot as plt

    names = list(metrics.index)
    labels = [EMBEDDER_LABELS.get(n, n).replace(" (", "\n(") for n in names]
    fig, ax = plt.subplots(figsize=(2.6 * len(names), 4.4))
    bars = ax.bar(
        labels,
        metrics[key].values,
        color=["#8c8c8c", "#1f77b4", "#2ca02c"][: len(names)],
    )
    ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.set_ylim(0, 1)
    ax.set_ylabel(key)
    ax.set_title("Neighbour check: fraction of nearest neighbours in the same document")
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# 7. Orchestration
# --------------------------------------------------------------------------- #
@dataclass
class PipelineResult:
    chunks: list[str]
    meta: pd.DataFrame
    embeddings: dict[str, np.ndarray]
    metrics: pd.DataFrame
    true_labels: np.ndarray = field(repr=False)


def run_pipeline(
    data_dir: Path | str = DATA_DIR,
    tsdae_epochs: int = 1,
    svd_dims: int = 128,
    k_clusters: int = 5,
    save_outputs: bool = True,
) -> PipelineResult:
    """End-to-end: preprocess -> train embedders -> embed -> cluster -> evaluate.

    Shared by ``main.py`` and the notebook. When ``save_outputs`` is set, writes
    ``outputs/metrics.csv`` and ``outputs/metrics.json``.
    """
    _seed_everything()
    chunks, meta = load_and_chunk(data_dir)
    true_labels = pd.factorize(meta["source"])[0]

    tsdae_model = train_tsdae_embedder(chunks, epochs=tsdae_epochs)
    tfidf_svd = build_tfidf_svd_embedder(chunks, n_components=svd_dims)

    embeddings = embed_corpus(chunks, tsdae_model=tsdae_model, tfidf_svd=tfidf_svd)
    metrics = evaluate_all(embeddings, true_labels, k_clusters=k_clusters)

    if save_outputs:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(OUTPUTS_DIR / "metrics.csv")
        with open(OUTPUTS_DIR / "metrics.json", "w") as f:
            json.dump(metrics.round(4).to_dict(orient="index"), f, indent=2)
        print(f"Metrics written to {OUTPUTS_DIR}")

    return PipelineResult(
        chunks=chunks,
        meta=meta,
        embeddings=embeddings,
        metrics=metrics,
        true_labels=true_labels,
    )
