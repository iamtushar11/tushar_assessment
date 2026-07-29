# Raw dump of resources referred

Everything consulted while building the Q2 domain-specific embedder.

## Core method — TSDAE (unsupervised domain adaptation)
- **Paper:** Wang, Reimers, Gurevych (2021), *TSDAE: Using Transformer-based
  Sequential Denoising Auto-Encoder for Unsupervised Sentence Embedding Learning.*
  https://arxiv.org/abs/2104.06979
- **SBERT — Unsupervised Learning / TSDAE:** https://www.sbert.net/examples/unsupervised_learning/TSDAE/README.html
- **SBERT — Domain Adaptation (why TSDAE fits small unlabeled corpora):**
  https://www.sbert.net/examples/domain_adaptation/README.html
- **`DenoisingAutoEncoderLoss` API:** https://www.sbert.net/docs/package_reference/losses.html#denoisingautoencoderloss
- **`DenoisingAutoEncoderDataset` API:** https://www.sbert.net/docs/package_reference/datasets.html

## Baseline model
- **`sentence-transformers/all-MiniLM-L6-v2` model card:**
  https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
  (384-dim, mean pooling; also the embedder used in Q1.)
- **MiniLM paper:** Wang et al. (2020), https://arxiv.org/abs/2002.10957

## Classical embedder — TF-IDF + LSA
- **sklearn `TfidfVectorizer`:** https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- **sklearn `TruncatedSVD` (LSA):** https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html
- **LSA background:** Deerwester et al. (1990), *Indexing by Latent Semantic Analysis.*

## Clustering & evaluation metrics
- **KMeans:** https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
- **Agglomerative (Ward):** https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html
- **Silhouette score:** https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
- **Adjusted Rand Index:** https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html
- **Normalized Mutual Information:** https://scikit-learn.org/stable/modules/generated/sklearn.metrics.normalized_mutual_info_score.html
- **t-SNE:** https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html; van der Maaten & Hinton (2008).

## Preprocessing
- **`RecursiveCharacterTextSplitter`:** https://python.langchain.com/docs/how_to/recursive_text_splitter/
- **pypdf:** https://pypdf.readthedocs.io/
- **NLTK `punkt` sentence tokenizer:** https://www.nltk.org/api/nltk.tokenize.html

## Data
- 5 US securities-litigation PDFs in `../data/` (SCOTUS merits/amicus briefs in
  *Facebook v. Amalgamated Bank* No. 23-980, an SEC complaint, and district-court
  filings). Public court records.
