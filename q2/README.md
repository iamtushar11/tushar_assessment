# Q2 — Custom Domain-Specific Embedder for Legal Documents

A small research study that builds a **domain-specific embedder** for the US
securities-litigation PDFs in [`../data/`](../data), then shows it separates the
corpus better than a generic off-the-shelf model using **similarity checks** and
**clustering-separation metrics**.

> Per the assignment, *only the approach is evaluated* and embedding length can be
> short — so the focus here is a clean, honest, reproducible comparison rather
> than a leaderboard number.

## Approach

We compare **three** embedders over the same chunks (higher separation = better):

| # | Embedder | What it is | Why |
|---|----------|-----------|-----|
| 1 | `baseline` | **Frozen** `all-MiniLM-L6-v2` | Generic, pretrained. Also the embedder used in Q1 — the control. |
| 2 | `tsdae` *(headline)* | The **same** MiniLM, continue-trained **unsupervised** on the legal corpus via **TSDAE** | The baseline is this exact model *without* adaptation, so any delta is purely domain adaptation. |
| 3 | `tfidf_svd` | **TF-IDF → TruncatedSVD (LSA)** fit only on the legal corpus | Its whole vocabulary is learned from these documents — inherently domain-specific, deterministic, instant on CPU. A robust classical floor. |

**Why two custom embedders?** TSDAE is the modern, recommended technique for
adapting an encoder to an *unlabeled* domain corpus, and gives the cleanest A/B.
But TSDAE shines with 10k+ sentences; on a ~5-document corpus its gain can be
modest. TF-IDF+SVD is a deterministic classical embedder that reliably captures
domain vocabulary, so the study stands on a strong result regardless. Together
they make the real deliverable a *3-way comparison*, not a single score.

### Pipeline (`pipeline.py`)
1. **Preprocess** — `load_and_chunk`: load PDFs (`pypdf`), light legal cleaning
   (strip line-number gutters / page headers, collapse whitespace), split with
   `RecursiveCharacterTextSplitter` (~600 chars, 100 overlap). Each chunk keeps
   its **source document** as the ground-truth label.
2. **Train embedders** — `train_tsdae_embedder` (denoising auto-encoder,
   1 epoch, CPU) and `build_tfidf_svd_embedder` (TF-IDF 1–2 grams → SVD).
3. **Embed** — `embed_corpus`: all three embedders, L2-normalized.
4. **Cluster** — `cluster`: KMeans (and Agglomerative/Ward) — traditional methods.
5. **Evaluate** — `evaluate` / `evaluate_all`: metrics below.

### Metrics & visualizations (5)
1. **Silhouette (KMeans)** — intrinsic clustering separation *(headline)*.
2. **ARI / NMI** — do KMeans clusters recover the true document grouping?
3. **t-SNE scatter, 3 panels** coloured by source document — visual separation.
4. **Intra- vs inter-document cosine-similarity distributions** — similarity check.
5. **Same-document nearest-neighbour precision@k** — neighbour check.

## How to run

```bash
cd q2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full study, headless — trains both embedders, writes metrics + plots to outputs/
python main.py

# Or explore interactively (same functions, narrated + inline plots)
jupyter notebook research.ipynb
```

Everything runs on **CPU**. First run downloads `all-MiniLM-L6-v2` (~90 MB) and
the NLTK `punkt` tokenizer.

## Files
```
pipeline.py            # all core functions (imported by main.py AND the notebook)
main.py                # sample entrypoint: required function calls, end-to-end
research.ipynb         # sectioned research narrative + inline plots + summary
requirements.txt
resources/references.md  # raw dump of every resource referred
outputs/               # generated metrics.{csv,json} + plot PNGs
models/                # saved TSDAE model + tfidf/svd pickles
```

## Findings

Numbers from an actual run (`outputs/metrics.csv`; 624 chunks, 5 documents). Higher is better except the raw similarity levels:

| embedder | silhouette (KMeans) | silhouette (true docs) | ARI | NMI | neighbour prec@5 | intra−inter sim gap |
|---|---|---|---|---|---|---|
| baseline (generic MiniLM) | 0.151 | 0.052 | 0.241 | 0.360 | 0.780 | 0.077 |
| tsdae (domain-adapted) | 0.177 | 0.003 | 0.153 | 0.252 | 0.685 | 0.005 |
| **tfidf_svd (classical)** | 0.082 | **0.064** | **0.341** | **0.565** | **0.822** | 0.075 |

- **TF-IDF+SVD wins decisively** on every document-structure metric (ARI, NMI,
  neighbour precision, and silhouette against the true documents). Legal filings
  are separable by their specialized vocabulary, which a corpus-fit sparse space
  captures directly. The classical, domain-specific embedder is the right tool at
  this corpus scale.
- **Baseline (generic MiniLM)** is a solid middle — its dense semantic space
  already keeps ~78% of each chunk's nearest neighbours in the same document.
- **TSDAE collapsed.** After adapting on only ~1,700 sentences for one epoch, its
  space is severely **anisotropic**: every pair of chunks sits at ~0.96 cosine
  (intra ≈ inter, gap 0.005), so it *trails the untouched baseline* on ARI / NMI /
  neighbour precision. Tellingly, its **KMeans silhouette is the highest of the
  three (0.177)** — a cautionary result: silhouette on *discovered* clusters can
  look great even when those clusters don't correspond to the real documents (low
  ARI). This is exactly why we cross-check with structure-recovery metrics.

**Bottom line:** on a 5-document corpus the classical domain embedder beats both a
generic transformer and a neural domain-adaptation attempt. TSDAE is the right
*technique* for domain adaptation but needs orders of magnitude more text than
this to pay off — precisely the small-corpus risk we planned around.

### Challenges & model behaviour
- **Tiny corpus (5 docs / ~1.7k sentences).** Far below the data TSDAE needs;
  1 epoch already collapses the representation, and more would only overfit. The
  classical embedder is the reliable floor, as intended.
- **Anisotropy / collapse.** The TSDAE failure mode is visible directly in the
  similarity histograms (same- and different-document curves sit on top of each
  other) and in the near-zero similarity gap.
- **PDF noise.** Court filings carry line-number gutters and running headers;
  without the cleaning step these dominate short chunks and blur clusters.
- **Metrics can disagree.** Silhouette (compactness of discovered clusters) and
  ARI/NMI (agreement with true documents) rank the embedders *differently* here —
  a reminder to report several complementary metrics, which this study does.
