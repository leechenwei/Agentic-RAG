# Self-Evaluating Agentic RAG

[![tests](https://github.com/leechenwei/Agentic-RAG/actions/workflows/tests.yml/badge.svg)](https://github.com/leechenwei/Agentic-RAG/actions/workflows/tests.yml)

A production-shaped Retrieval-Augmented Generation chatbot **with a built-in
evaluation workflow**. Users curate a golden Q&A dataset alongside their
documents, run regression-style evaluations on demand, and track metric
deltas across configuration changes — so "is the chatbot still accurate?"
stops being a vibe check and becomes a number you can graph.

> **The interview question this answers:** *"How do you make sure the RAG
> stays relevant as you tune chunking, embeddings, prompts, or models?"*
> You curate a golden dataset, you measure Hit@k / MRR / answer keywords / refusals / faithfulness on
> every change, and you persist runs to a history that highlights
> regressions. **This app makes that workflow visible to users.**

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Streamlit UI (app.py)                       │
│  💬 Chat   📚 KB   🎯 Eval Dataset   📊 Run Eval   📈 History    │
└──────────────────┬──────────────────────────────────┬───────────┘
                   │ chat                              │ eval
       ┌───────────▼────────────┐         ┌────────────▼──────────┐
       │   Streaming Agent      │         │   Eval Runner         │
       │   (rag/agent.py)       │         │   (eval/runner.py)    │
       │   Gemini 2.5 Flash     │         │   Hit@k / MRR /       │
       │   tool: retrieve()     │         │   keyword / refusal   │
       └───────────┬────────────┘         └────────────┬──────────┘
                   │                                    │
                   └────────────────┬───────────────────┘
                                    ▼
                  ┌─────────────────────────────────┐
                  │      Retrieval Pipeline         │
                  │   (rag/retriever.py)            │
                  │                                 │
                  │  Dense  ┐                       │
                  │  (Chroma + MiniLM 384-d)        │
                  │         ├─► RRF fuse ─►(Rerank) │
                  │  BM25   ┘   (k=60)     (BGE)    │
                  │  (rag/bm25_store.py)            │
                  │                                 │
                  │   → top-K parent blocks → LLM   │
                  └─────────────────────────────────┘
                                    ▲
                                    │
                  ┌─────────────────┴───────────────┐
                  │   Per-session Chroma (ephemeral) │
                  │   (rag/session.py)               │
                  │   · Parent-child chunking         │
                  │   · Multi-tenant safe             │
                  └─────────────────────────────────┘
```

---

## Features

### Retrieval
- **Hybrid search** — dense vector (ChromaDB + `all-MiniLM-L6-v2`, 384 dims) + BM25 lexical, fused via Reciprocal Rank Fusion (k=60)
- **Cross-encoder reranker (optional)** — `BAAI/bge-reranker-base` re-scores the top-20 candidates jointly with the query. **Off by default:** on the sample corpus it ranks below plain hybrid (see Results), so the default pipeline is Hybrid; the reranker stays one switch away for corpora where it wins
- **Parent-child chunking** — small children for retrieval precision (256 characters, ~64 tokens), larger parents for LLM context (1024 characters, ~256 tokens), via LangChain's `RecursiveCharacterTextSplitter`
- **HNSW index** with cosine similarity for sub-millisecond ANN

### Agentic loop
- Gemini 2.5 Flash with function-calling — the LLM decides when to retrieve, what query to use, whether to retrieve again, and when to answer
- **Non-streaming path** orchestrated by an explicit **LangGraph StateGraph** (`llm → conditional → tools → llm` loop with conditional edges, visualizable, durable-execution-ready)
- **Streaming chat path** uses direct Gemini SDK with peek-then-stream — per-token streaming wants direct SDK control that LangGraph's stream API doesn't yet give without a ChatModel adapter. Same tool, same trace shape, different engine.
- Multi-step retrieval with query rewriting and honest refusal

### Self-evaluation (the differentiator)
- **User-curated golden dataset** — add Q&A pairs in the UI, JSON export/import for portability
- **Metrics** — Hit@k, Mean Reciprocal Rank, keyword pass rate, refusal accuracy
- **Run history** — timestamped, configuration-snapshotted, with deltas vs the previous run highlighted
- **Pipeline switch** — run the eval as *Dense only*, *BM25 only*, *Hybrid*, or *Hybrid + rerank*; History records which pipeline produced each score, so a stage's real contribution is one click away
- **Chat → answer key in one click** — every chat answer has *➕ Add to answer key*, prefilled with the high-confidence sources it used; you confirm the labels and add the facts it must contain
- **Faithfulness judge (LLM-as-judge)** — splits each answer into claims and checks every claim against the retrieved text, catching invented facts that keyword checks miss. The judge is checked too: `python -m eval.judge_agreement` scores it against 12 hand-labelled answers (6 with planted hallucinations) — **12/12 agreement** on the last run
- **Two-stage eval** — fast retrieval-only (free, no LLM calls) + slower agent-end-to-end (uses LLM quota)

### Privacy + deploy
- **Per-session multi-tenancy** — ephemeral in-memory ChromaDB per browser session, isolated from other users
- **BYOK** — users paste their own Gemini API key, validated on submission, stored in session only (never disk, never logs)
- **Zero server-side persistence** — refresh = clean slate; users export their dataset/history as JSON if they want to save
- **Sample preload** — one-click "Load sample docs" + "Load sample eval set" for instant demo; the Chat tab then offers clickable suggested questions, since visitors can't guess what the sample docs contain

---

## Live demo

> **https://chenwei-rag.streamlit.app**
>
> Bring your own free Gemini API key from
> [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

The sample corpus is a small portfolio of Chen Wei's projects — load them
in the Knowledge Base tab and try questions like:
- *"Tell me about Chen Wei's production AI work"*
- *"How does the reranker work in this project?"* (meta-recursive — the demo answers questions about itself)
- *"What's the connection between the FYP's hybrid routing and Inside Advisory?"*

Then load the sample eval set and click **▶ Run evaluation** to see Hit@k and MRR computed live.

---

## Run locally

```bash
git clone https://github.com/leechenwei/Agentic-RAG.git
cd Agentic-RAG

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
# → http://localhost:8501
```

Then paste your Gemini API key in the sidebar.

For convenience during local dev you can also set it in `.env`:
```bash
cp .env.example .env
echo "GEMINI_API_KEY=your-key-here" >> .env
```
(The deployed version ignores env vars — users always BYOK.)

---

## Results — what each retrieval stage adds

Measured with `python -m eval.ablation` (no LLM calls) on the 19 answerable
questions in `eval/golden_dataset.json`, with 95% bootstrap confidence intervals.
Results are identical across repeated runs.

| Pipeline | Hit@5 | 95% CI | MRR | 95% CI |
|---|---|---|---|---|
| Dense only (MiniLM) | 0.95 | 0.84–1.00 | 0.95 | 0.84–1.00 |
| BM25 only | 1.00 | 1.00–1.00* | 0.95 | 0.87–1.00 |
| **Hybrid (dense + BM25, RRF) — default** | 1.00 | 1.00–1.00* | 0.94 | 0.85–1.00 |
| Hybrid + BGE rerank (optional) | 1.00 | 1.00–1.00* | 0.89 | 0.79–0.97 |

\* A bootstrap cannot show uncertainty at 100%. Rule of three: 0 misses in 19 still
allows a true miss rate up to about 3/19 ≈ 16%.

**What the numbers do and do not show**
1. **Dense, BM25 and hybrid are statistically tied.** Their intervals overlap almost
   completely; the differences are one question out of 19. On 5 short documents,
   finding the right *file* in the top 5 is close to guaranteed.
2. **The reranker ranks lower** (MRR 0.89). Its first measurement looked worse still
   (Hit@5 0.95, MRR 0.84) because of label bias: the docs overlap, but each question
   accepted only one file. Multi-source labels (`expected_sources`) fixed that. The
   remaining misses are real: it scores a 256-character child chunk without context
   (for *"How many database types…?"* it picked *"…supports three workflow
   categories"*). Reranking on the parent text was tested and rejected (MRR 0.85).
3. **Why Hybrid is the default:** it never lost on Hit@5, and it covers both failure
   modes — dense misses exact names and numbers, BM25 misses reworded questions. The
   data here cannot separate it from BM25 alone, so the choice rests on that
   robustness argument, not on a measured win. The reranker is optional; not loading
   its 278 MB model also matters on a ~1 GB free host.
4. **Next:** a larger, harder golden set (reworded and multi-document questions,
   chunk-level labels) so the methods can actually be separated.

This is the workflow the app exists to teach: measure first, then decide
whether a component earns its latency.

---

## Tests

```bash
pytest -v
```

| Test | What it checks |
|---|---|
| `test_production_retrieval_aggregate` | Hybrid + reranked pipeline must hit ≥90% recall@5 across the labeled cases |
| `test_dense_only_recall_baseline` | Dense-only baseline ≥70% — used as a baseline to demonstrate the lift from hybrid + rerank |
| `test_reingest_shorter_file_drops_stale_chunks` | Re-uploading an edited file replaces its old chunks instead of leaving stale ones |
| `test_agent_end_to_end` (`@slow`) | Final agent answers must contain expected keywords or refuse for negative cases |

`tests/conftest.py` ingests `data/` into the test session's ephemeral Chroma
once per pytest run, so tests don't depend on persistent state.

---

## Project structure

```
agentic_rag/
├── app.py                          Streamlit UI (5 tabs)
├── requirements.txt
├── README.md
├── .env.example                    (local-dev only; deployed version uses BYOK)
│
├── data/                           Sample corpus (5 portfolio docs)
│   ├── about_chen_wei.txt
│   ├── inside_assistant_project.txt
│   ├── agentic_rag_project.txt     ← meta: doc describing THIS app
│   ├── fyp_dialogue_system.txt
│   └── dell_internship.txt
│
├── rag/
│   ├── session.py                  Per-session state (Chroma, BM25, API key, dataset)
│   ├── ingest.py                   Parent-child chunking + recursive splitter
│   ├── bm25_store.py               BM25 lexical index
│   ├── retriever.py                Dense + BM25 + RRF + reranker pipeline
│   ├── reranker.py                 BGE cross-encoder
│   └── agent.py                    Streaming Gemini agent with retrieve tool
│
├── eval/
│   ├── dataset_store.py            Session-scoped golden Q&A CRUD
│   ├── runner.py                   Hit@k / MRR / keyword / refusal metrics
│   ├── history.py                  Per-session run history with deltas
│   ├── ablation.py                 Dense vs hybrid vs rerank comparison table
│   └── golden_dataset.json         21 sample cases (19 answerable + 2 refusal)
│
└── tests/
    ├── conftest.py                 Ingests data/ into test session
    ├── eval_dataset.py             Loads from golden_dataset.json (single source of truth)
    └── test_retrieval.py
```

---

## Design decisions (and the reasoning)

### Why hybrid retrieval (dense + BM25) instead of pure dense?
Dense embeddings blur exact-token matches — IDs, code identifiers, acronyms, version numbers all get treated as "generic invoice-like words." BM25 catches those literally. RRF combines the two rankings using only ranks (not raw scores), so the incompatible cosine and BM25 score scales never need normalizing. The constant `k=60` is from the original RRF paper.

### Why a cross-encoder reranker?
Bi-encoders (the dense retriever) embed query and doc independently — fast, but the embedding has to compress all possible meanings of a doc into one vector. Cross-encoders read query and doc *jointly* through the same model, so attention captures direct relevance. Far more accurate, but expensive — which is why we only run it on the top-20 candidates from broad retrieval.

### Why parent-child chunking?
Small chunks (256 characters, ~64 tokens) embed precisely — retrieval matches the right *passage*. Large chunks (1024 characters, ~256 tokens) give the LLM enough surrounding context to write a coherent answer. Parent-child lets us have both: embed children for retrieval precision, return parents to the LLM for context.

### Why ephemeral per-session storage?
Public demo on free-tier hosting + uploaded user documents = a privacy and cost minefield if persisted. Ephemeral storage means each browser session is isolated, nothing is logged server-side, and storage costs stay at zero. Users export their dataset/history as JSON if they want to save it.

### Why BYOK (Bring Your Own Key)?
A shared key on a public demo gets exhausted by the first curious visitor — Gemini's free tier is 25 requests/day. BYOK eliminates that abuse vector, eliminates the maintainer's API bill, and is the production-correct pattern. The trade-off (users need to get a key) is well-understood by the AI-tooling audience this demo targets.

### Why streaming on the final turn only?
Tool-calling turns can't be safely streamed — partial function-call structured output would garble the UI. We use a "peek-then-stream" approach: one non-streaming call to detect whether the turn is text or tool, then re-call with streaming for the final answer. Costs one extra LLM call on the final turn but gives a clean per-token typing UX.

---

## Tech stack

- **Python 3.11+**
- **Streamlit** — UI
- **ChromaDB** (ephemeral mode) — vector store
- **sentence-transformers / all-MiniLM-L6-v2** — embeddings (384 dims, CPU)
- **rank-bm25** — lexical retrieval
- **BAAI/bge-reranker-base** — cross-encoder reranker
- **LangChain text-splitters** — `RecursiveCharacterTextSplitter`
- **LangGraph** — explicit `StateGraph` for the non-streaming agent loop
- **Google Gemini SDK** — `gemini-2.5-flash` LLM (direct SDK for the streaming chat path)
- **pytest** — eval harness

---

## What's next

- A larger judge-agreement set labelled from real chat answers
- Adaptive routing — skip retrieval entirely for trivial queries
- MCP server wrapping the `retrieve` tool
- Multi-provider LLM abstraction (OpenAI / Claude alongside Gemini)
- Cohere Rerank as a managed alternative to BGE

---

## Author

**Chen Wei, Lee** — AI Engineer · Malaysia
[LinkedIn](https://linkedin.com/in/lcw02) · [GitHub](https://github.com/leechenwei) · LuisLCW02@gmail.com
