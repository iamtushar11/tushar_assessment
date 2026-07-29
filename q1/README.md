# Q1 — Multi-Agent RAG Orchestration (LangChain + LangGraph + DeepAgents)

A small, production-lean **multi-agent RAG** workflow over a corpus of U.S. court
documents (securities-fraud briefs and complaints). The same persisted vector
index is queried by two independent agent flows:

1. **LangGraph flow** — an explicit `retrieve → grade → generate` state machine.
2. **DeepAgents flow** — a planning agent that decides for itself when to call a
   retrieval tool.

The generation LLM is **configurable via `.env`**: **Ollama** locally, **Groq**
in production. Only the LLM swaps — embeddings, chunking, and the vector store
are identical in both environments.

---

## Architecture at a glance

```
                 ┌──────────────── shared ────────────────┐
   data/*.pdf ──▶│  ingest → chunk → HF embeddings → Chroma │
                 └────────────────────┬────────────────────┘
                                      │  (one persisted index)
                 ┌────────────────────┴────────────────────┐
                 ▼                                          ▼
         LangGraph flow                             DeepAgents flow
   retrieve → grade → generate                 plan → retrieve_docs tool → answer
```

### Agent roles

| Role | Where | Responsibility |
|------|-------|----------------|
| **Retriever** | `retrieve` node / `retrieve_docs` tool | Similarity search over the Chroma index (top-k), returning chunks tagged with `[source p.N]`. |
| **Grader** | `grade` node | An LLM judges whether the retrieved chunks are actually relevant. If not, it triggers a query rewrite (bounded retry) — this is the "multi-agent" self-correction loop. |
| **Query Rewriter** | `rewrite` node | Reformulates a weak question into a better retrieval query, up to `MAX_GRADE_RETRIES` times. |
| **Answerer** | `generate` node | Synthesises a grounded answer using **only** the retrieved context, with inline `[source p.N]` citations, and refuses to invent facts. |

---

## LangGraph flow

The core pipeline is a `StateGraph` with a bounded self-correction loop:

```mermaid
graph TD;
	__start__([start]):::first
	retrieve(retrieve)
	grade(grade)
	rewrite(rewrite)
	generate(generate)
	__end__([end]):::last
	__start__ --> retrieve;
	retrieve --> grade;
	grade -.->|relevant| generate;
	grade -.->|weak & retries left| rewrite;
	rewrite --> retrieve;
	generate --> __end__;
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

A rendered PNG of the compiled graph lives at [`docs/graph.png`](docs/graph.png)
(generate/refresh it with `python main.py --visualize`).

- **retrieve** pulls the top-k chunks for the current query.
- **grade** asks the LLM "is this context relevant? yes/no".
  - **yes** → **generate**.
  - **no** and retries remain → **rewrite** the query and retrieve again.
  - retries exhausted → **generate** with the best available context (and the
    prompt instructs the model to say so if the context is insufficient).
- The retry cap (`MAX_GRADE_RETRIES`, default 2) bounds latency **and** the
  number of Groq API calls.

## DeepAgents flow

`deepagents.create_deep_agent` wraps a planning loop (todo planning + tool use)
around the same configured LLM. It is given **one tool** — `retrieve_docs`, which
searches the same Chroma index — and a focused instruction to research and cite.
The agent decides on its own when and how often to retrieve before answering. It
shares the vector store with the LangGraph flow, so no separate ingestion is
needed.

> **Model note:** the DeepAgents planning loop needs a reasonably capable,
> tool-calling model. It works well with **Groq `llama-3.3-70b-versatile`** (prod)
> or a mid-size local model (**`llama3.1:8b`+**). Very small models (e.g.
> `llama3.2:1b/3b`) can drive the lightweight LangGraph flow but tend to skip the
> tool call in the heavier DeepAgents loop. The LangGraph flow is the robust,
> low-resource path; DeepAgents showcases autonomous tool use.

---

## Approach & design choices

- **Chunking** — `RecursiveCharacterTextSplitter` (`1000`/`150` overlap). It
  splits on paragraph→sentence→word boundaries first, so legal clauses mostly
  stay intact; per-page loading keeps `source` + `page` metadata on every chunk,
  which powers citations. (Semantic chunking is a natural future upgrade.)
- **Embeddings** — a small open-source model
  (`sentence-transformers/all-MiniLM-L6-v2`) runs **locally in every
  environment**. That means no embedding API, no embedding rate limits, and a
  consistent index regardless of the active LLM. (Groq has no embeddings
  endpoint anyway.)
- **Vector store** — **Chroma**, persisted to disk; a single shared collection.
- **Provider switching** — `LLM_PROVIDER=ollama|groq` selects the generation
  model via a single factory (`src/llm.py`). Nothing else in the code imports a
  provider directly.
- **Rate limiting** — Groq is wrapped with a client-side
  `InMemoryRateLimiter` (`GROQ_REQUESTS_PER_SECOND`) **plus** `max_retries`
  exponential backoff, so free-tier `429`s are throttled and retried rather than
  crashing.

---

## Project layout

```
q1/
├── main.py               # sample entrypoint (ingest / ask / visualize)
├── src/
│   ├── config.py         # .env-backed Settings
│   ├── llm.py            # get_llm(): Ollama | Groq factory + rate limiter
│   ├── embeddings.py     # get_embeddings(): HuggingFace model
│   ├── ingest.py         # load PDFs → chunk → embed → persist
│   ├── vectorstore.py    # Chroma access + retriever
│   ├── graph.py          # LangGraph: retrieve → grade → generate
│   ├── deep_agent.py     # DeepAgents flow + retrieve_docs tool
│   └── visualize.py      # render the graph diagram
├── docs/graph.png        # generated diagram
├── requirements.txt
├── Dockerfile
└── .env.example
```

---

## Running it

### 1. Local (Ollama)

```bash
cd q1
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Ensure Ollama is running and pull a model
ollama pull llama3.1:8b            # recommended for both flows

cp .env.example .env               # defaults to LLM_PROVIDER=ollama
# set OLLAMA_MODEL=llama3.1:8b in .env

python main.py --ingest            # build the Chroma index from ../data/*.pdf
python main.py --ask "What is the central legal dispute in the Facebook securities case?"
python main.py --visualize         # (re)write docs/graph.png
```

### 2. Production (Groq)

```bash
# in .env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
GROQ_MODEL=llama-3.3-70b-versatile

python main.py --ask "Summarise the Section 10(b) allegations, with citations."
```

### 3. Docker

```bash
docker build -t q1-rag q1/
# mount the repo's data dir and pass config via the env file
docker run --rm --env-file q1/.env -v "$PWD/data:/app/data" q1-rag \
  --ask "What relief do the plaintiffs seek?"
```

> For a Dockerised **Ollama** run, point `OLLAMA_BASE_URL` at a reachable Ollama
> host (e.g. `http://host.docker.internal:11434`). For Groq, only `GROQ_API_KEY`
> is needed.

### CLI reference

| Command | Action |
|---------|--------|
| `python main.py --ingest` | Build/refresh the Chroma index (idempotent) |
| `python main.py --rebuild` | Force a clean re-ingest |
| `python main.py --ask "…"` | Answer a question via **both** flows |
| `python main.py --visualize` | Render `docs/graph.png` + print Mermaid |
| `python main.py` | Ingest if needed, then run a demo question |

---

## Configuration reference (`.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_PROVIDER` | `ollama` | `ollama` (local) or `groq` (prod) |
| `OLLAMA_MODEL` / `OLLAMA_BASE_URL` | `llama3.1` / `localhost:11434` | Local model |
| `GROQ_API_KEY` / `GROQ_MODEL` | – / `llama-3.3-70b-versatile` | Prod model |
| `GROQ_REQUESTS_PER_SECOND` / `GROQ_MAX_RETRIES` | `0.5` / `5` | Rate-limit handling |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace embeddings (both envs) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking |
| `RETRIEVER_TOP_K` | `4` | Chunks retrieved per query |
| `MAX_GRADE_RETRIES` | `2` | Grader → rewrite loop cap |
