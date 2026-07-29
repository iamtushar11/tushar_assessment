"""Q2 sample entrypoint — wires the required function calls together.

Runs the full domain-embedder study headless on CPU and writes plots + a metrics
table to ``outputs/``. The research notebook (``research.ipynb``) calls the same
``pipeline`` functions for an interactive, narrated version.

Examples
--------
    python main.py                     # full pipeline (train both embedders + evaluate)
    python main.py --tsdae-epochs 2    # train TSDAE a little longer
    python main.py --svd-dims 64       # shorter classical embeddings
    python main.py --no-plots          # metrics only, skip figures
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")  # headless: save figures, never open a window

import pipeline as pl


def _banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Q2 domain-specific legal embedder")
    parser.add_argument("--tsdae-epochs", type=int, default=1)
    parser.add_argument("--svd-dims", type=int, default=128)
    parser.add_argument("--k-clusters", type=int, default=5)
    parser.add_argument("--no-plots", action="store_true", help="skip figure rendering")
    args = parser.parse_args()

    _banner("1-5. Preprocess -> train embedders -> embed -> cluster -> evaluate")
    result = pl.run_pipeline(
        tsdae_epochs=args.tsdae_epochs,
        svd_dims=args.svd_dims,
        k_clusters=args.k_clusters,
        save_outputs=True,
    )

    _banner("Metrics (higher is better; silhouette/ARI/NMI/precision key)")
    print(result.metrics.round(4).to_string())

    if not args.no_plots:
        _banner("6. Rendering figures -> outputs/")
        pl.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        sources = result.meta["source"].tolist()

        figs = {
            "tsne_by_document.png": pl.plot_tsne(result.embeddings, result.true_labels, sources),
            "separation_metrics.png": pl.plot_metric_bars(
                result.metrics, ["silhouette_kmeans", "ari", "nmi"]
            ),
            "similarity_distributions.png": pl.plot_similarity_dist(
                result.embeddings, result.true_labels
            ),
            "neighbor_precision.png": pl.plot_neighbor_precision(
                result.metrics, "neighbor_precision@5"
            ),
        }
        for fname, fig in figs.items():
            path = pl.OUTPUTS_DIR / fname
            fig.savefig(path, dpi=130, bbox_inches="tight")
            print(f"  wrote {path}")

    _banner("Done")


if __name__ == "__main__":
    main()
