"""Streamlit UI for the Self-Evaluating Agentic RAG.

Tabs:
  💬 Chat              streaming agent with hybrid retrieval (reranker optional)
  📚 Knowledge Base    upload, list, delete documents
  🎯 Eval Dataset      manage the golden Q&A pairs that define "correct"
  📊 Run Evaluation    run the dataset through the pipeline, show metrics
  📈 History           track metric deltas across runs (regression / win)

The eval tabs are the differentiator vs NotebookLM-style demos: you can
PROVE the system stays relevant as you change chunking / embeddings / prompts.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv


@st.cache_data
def _get_build_info() -> str:
    """Return short commit hash + date for the sidebar footer.

    Cached at module load so every user in the session sees the same value.
    Falls back to 'dev' if git isn't available (e.g., in unit tests).
    Streamlit Cloud clones the repo, so this works in production too.
    """
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        date = subprocess.check_output(
            ["git", "log", "-1", "--format=%cd", "--date=short"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{commit} · {date}"
    except Exception:
        return "dev"


APP_BUILD = _get_build_info()

from eval.dataset_store import (
    add_case,
    expected_sources,
    delete_case,
    import_from_json,
    load_dataset,
)
from eval.history import delta_vs_previous, load_history, record_run
from eval.runner import run_evaluation
from rag.agent import run_agent_stream
from rag.ingest import ingest_directory, ingest_file
from rag.retriever import (
    DEFAULT_MODE, RERANK_MODE, RETRIEVAL_MODES, RRF_MAX, delete_source, list_sources,
)
from rag.session import (
    MissingAPIKey,
    embedding_model_loaded,
    get_api_key,
    get_embedding_function,
    get_session,
    reset_session,
    set_api_key,
)

load_dotenv()

st.set_page_config(page_title="Self-Evaluating RAG", layout="wide")
st.title("🔍 Self-Evaluating Agentic RAG")
st.caption(
    "Hybrid retrieval (dense + BM25 + RRF), with an optional BGE reranker → "
    "agentic LLM with streaming. Built-in eval workflow proves it stays "
    "relevant as you tune it."
)

@st.cache_resource(show_spinner=False)
def _warm_embedding_model() -> None:
    """Start loading the embedding model once per server process, in the
    background, so it is ready by the time a visitor has pasted a key."""
    import threading
    threading.Thread(target=get_embedding_function, daemon=True).start()


_warm_embedding_model()


@st.dialog("👋 How to try this demo", width="large")
def _show_guide() -> None:
    st.markdown(
        "This chatbot answers **only from the documents you give it**, shows "
        "the sources it used, and **tests itself** with a built-in evaluation.\n\n"
        "**1. Add a Gemini key** (free, 30 seconds): get one at "
        "[aistudio.google.com/apikey](https://aistudio.google.com/apikey), then "
        "paste it in the sidebar and click **Validate & save**.\n\n"
        "**2. Choose the documents** (the knowledge base). Pick one:\n"
        "- **Sample documents** (already loaded): 5 short files about the "
        "author, Chen Wei. Good for a quick look.\n"
        "- **Your own document**: in **📚 Knowledge Base**, upload a PDF, DOCX, "
        "TXT or MD file. Click **🗑️ Remove sample docs** there first, so "
        "answers come only from your document.\n\n"
        "**3. Ask a question** in the **💬 Chat** tab. With the samples, click "
        "a suggested question.\n\n"
        "**4. Check the sources.** Under each answer you see the passages it "
        "used. **Match** shows how highly the keyword and meaning searches "
        "ranked each passage (100% = ranked first by both).\n\n"
        "**5. Try a trick question.** Ask something your documents do not "
        "answer, such as *\"What is Chen Wei's monthly salary?\"* with the "
        "samples. The bot says it does not know instead of guessing.\n\n"
        "**6. Run the self-test.** **🎯 Eval Dataset** → *Load sample eval set*, "
        "then **📊 Run Evaluation** → *▶ Run evaluation*. Retrieval scores "
        "need no key."
    )
    if st.button("Start", type="primary", width="stretch"):
        st.rerun()


if not st.session_state.get("_guide_shown"):
    st.session_state["_guide_shown"] = True
    _show_guide()

# Load the sample docs once per session, so the first question works at once.
_rag_session = get_session()
if not _rag_session.get("_samples_loaded"):
    _rag_session["_samples_loaded"] = True
    _msg = (
        "Loading the sample documents..." if embedding_model_loaded()
        else "Starting up: loading the search model (first visit only, about 10 seconds)..."
    )
    with st.spinner(_msg):
        try:
            ingest_directory("data")
        except Exception as e:
            st.error(f"Could not load the sample documents: {e}")


def _match_label(c) -> str:
    """Explain a source's score in words a visitor can read."""
    if DEFAULT_MODE == RERANK_MODE:
        return f"relevance `{c.score:.0%}`"
    ranks = [
        f"#{r} by {name}"
        for r, name in ((c.dense_rank, "meaning"), (c.bm25_rank, "keywords"))
        if r is not None
    ]
    return f"match `{min(c.score / RRF_MAX, 1):.0%}` ({', '.join(ranks)})"


# ----- Ephemeral-mode banner + sidebar session controls --------------------
st.warning(
    "⚡ **Demo mode** — your documents, dataset, and history live only in "
    "this browser session. Refresh or close the tab and they're gone. "
    "Use **💾 Export session** in the sidebar to save your dataset + history."
)

with st.sidebar:
    # --- BYOK: Gemini API key ----------------------------------------------
    st.header("🔑 Gemini API key")
    _current_key = get_api_key()
    if _current_key:
        st.success(f"Key set (`…{_current_key[-4:]}`)")
        if st.button("Clear key", width="stretch"):
            set_api_key(None)
            st.rerun()
    else:
        st.caption(
            "**Required for chat + agent eval.** "
            "Free key: [aistudio.google.com/apikey]"
            "(https://aistudio.google.com/apikey)"
        )
        with st.form("api_key_form", clear_on_submit=False):
            new_key = st.text_input(
                "Paste key", type="password", placeholder="AIza...",
            )
            if st.form_submit_button("Validate & save", width="stretch"):
                if not new_key.strip():
                    st.error("Key cannot be empty.")
                else:
                    try:
                        from google import genai
                        from google.genai import types as _types
                        _client = genai.Client(api_key=new_key.strip())
                        _client.models.generate_content(
                            model="gemini-2.5-flash",
                            contents="hi",
                            config=_types.GenerateContentConfig(
                                max_output_tokens=1
                            ),
                        )
                    except Exception as e:
                        st.error(f"Key rejected by Gemini: {e}")
                    else:
                        set_api_key(new_key)
                        st.success("Validated — key saved for this session.")
                        st.rerun()

    st.markdown("---")
    st.header("⚙️ Session")
    _session = get_session()
    st.caption(f"Session ID: `{_session['session_id']}`")

    # --- Export current session's dataset + history -----------------------
    export_payload = {
        "golden_dataset": _session.get("golden_dataset", []),
        "eval_history": _session.get("eval_history", []),
    }
    st.download_button(
        "💾 Export session (JSON)",
        data=json.dumps(export_payload, indent=2, ensure_ascii=False),
        file_name=f"rag_session_{_session['session_id']}.json",
        mime="application/json",
        width="stretch",
    )

    # --- Import a previously exported session -----------------------------
    imported = st.file_uploader(
        "📂 Restore session", type=["json"], key="session_import"
    )
    if imported is not None:
        try:
            payload = json.loads(imported.read().decode("utf-8"))
            _session["golden_dataset"] = list(payload.get("golden_dataset", []))
            _session["eval_history"] = list(payload.get("eval_history", []))
            st.success("Session restored. (You'll need to re-upload documents.)")
        except Exception as e:
            st.error(f"Import failed: {e}")

    # --- Hard reset -------------------------------------------------------
    if st.button("🔄 Reset session", width="stretch"):
        reset_session()
        st.rerun()

    st.markdown("---")
    if st.button("❓ How to use this demo", width="stretch"):
        st.session_state["_guide_shown"] = False  # dialogs cannot open in the sidebar
        st.rerun()
    st.caption(
        "🔒 Your data and API key live in-session only. Nothing is logged "
        "or stored server-side."
    )
    st.caption(f"Build: `{APP_BUILD}`")

TAB_CHAT, TAB_KB, TAB_DATASET, TAB_EVAL, TAB_HISTORY = st.tabs(
    ["💬 Chat", "📚 Knowledge Base", "🎯 Eval Dataset",
     "📊 Run Evaluation", "📈 History"]
)


# =============================================================================
# 💬 CHAT TAB
# =============================================================================
SAMPLE_FILES = {p.name for p in Path("data").glob("*.txt")}
SAMPLE_QUESTIONS = [
    "Tell me about Chen Wei's production AI work",
    "What did Chen Wei build at Dell Technologies?",
    "How does the reranker work in this project?",
    "How does the FYP's hybrid routing connect to his work at Inside Advisory?",
    "What is Chen Wei's monthly salary?",  # not in the docs: shows an honest refusal
]


def _add_case_popover(idx: int, question: str, sources: list[str]) -> None:
    """Turn one chat answer into a golden-dataset case. The sources the agent
    used are only a draft label: the user confirms or corrects them."""
    with st.popover("➕ Add to answer key"):
        with st.form(f"add_from_chat_{idx}"):
            st.caption(f"Question: {question}")
            src = st.text_input(
                "Files that directly state the answer (comma-separated)",
                ", ".join(sources),
                help="Prefilled with the high-confidence sources this answer used. Check them.",
            )
            kw = st.text_input(
                "Facts the answer must contain (comma-separated)",
                placeholder="e.g., 3.80, university of malaya",
            )
            refusal = st.checkbox(
                "The answer is NOT in the documents (refusal case)", value=not sources
            )
            if st.form_submit_button("Save case"):
                add_case(question, [] if refusal else src.split(","), kw.split(","), refusal)
                st.success("Added. Run it in the Run Evaluation tab.")


def _render_chat() -> None:
    if not get_api_key():
        st.info(
            "👋 **Welcome!** To chat with the agent, paste your Gemini API key "
            "in the sidebar (left). Don't have one? Get a free key in 30 "
            "seconds at [aistudio.google.com/apikey]"
            "(https://aistudio.google.com/apikey).\n\n"
            "The sample documents are already loaded. While you get a key, "
            "**🎯 Eval Dataset** → *Load sample eval set* and **📊 Run Evaluation** "
            "both work without one."
        )
        return  # not st.stop(): later tabs must still render

    if not list_sources():
        st.info(
            "📚 **No documents loaded yet.** The chatbot answers only from your "
            "documents, so add some first. Go to **📚 Knowledge Base** and click "
            "**📥 Load sample docs**, or upload your own PDF, DOCX, TXT or MD file."
        )
        st.chat_input("Load documents in the Knowledge Base tab first", disabled=True)
        return  # not st.stop(): later tabs must still render

    if "history" not in st.session_state:
        st.session_state.history = []

    history = st.session_state.history
    for i, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _add_case_popover(i, history[i - 1]["content"], msg.get("sources", []))

    # Sample docs are about the author, so visitors can't guess what to ask.
    picked = None
    if not history and SAMPLE_FILES & set(list_sources()):
        st.caption(
            "**Sample docs loaded** — Chen Wei's bio, his Inside Advisory work, "
            "Dell internship, final year project, and this RAG project itself. Try one:"
        )
        for q in SAMPLE_QUESTIONS:
            if st.button(q, key=f"suggest_{q}"):
                picked = q

    question = st.chat_input("Ask a question about the indexed documents...") or picked
    if question:
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            trace_holder: dict = {}

            def text_stream():
                """Adapter — yields text tokens, captures the final AgentTrace
                in trace_holder for the trace panel."""
                for item in run_agent_stream(
                    question,
                    history=[
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.history
                    ],
                ):
                    if isinstance(item, str):
                        yield item
                    else:
                        trace_holder["trace"] = item

            try:
                with st.spinner("🔍 Retrieving + reasoning..."):
                    st.write_stream(text_stream())
            except MissingAPIKey as e:
                st.error("🔑 **API key missing or invalid.** Paste your Gemini API key in the sidebar.")
                st.info("💡 Get a free key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)")
                return  # not st.stop(): later tabs must still render
            except Exception as e:
                _msg = str(e).lower()
                if "quota" in _msg or "rate" in _msg or "429" in _msg:
                    st.error("⏱️ **Rate limit hit.** Gemini's free tier is 25 req/day. Try again later or use a different key.")
                elif "invalid" in _msg and "key" in _msg:
                    st.error("🔑 **Invalid API key.** Re-paste and validate your Gemini API key in the sidebar.")
                elif "network" in _msg or "timeout" in _msg or "connection" in _msg:
                    st.error("🌐 **Network error.** Check your internet connection and retry.")
                elif "no documents" in _msg or "empty" in _msg or "no results" in _msg:
                    st.error("📚 **No documents indexed yet.** Head to the **Knowledge Base** tab and upload or load samples first.")
                else:
                    st.error(f"❌ **Something went wrong:** {e}")
                    with st.expander("🔍 Debug details"):
                        st.exception(e)
                return  # not st.stop(): later tabs must still render

            trace = trace_holder.get("trace")
            if trace:
                # Deduplicate by (source, parent_index) then split by confidence tier
                seen_keys = set()
                unique_chunks = []
                for c in sorted(trace.all_chunks, key=lambda x: x.score, reverse=True):
                    key = (c.source, c.parent_index)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    unique_chunks.append(c)

                if DEFAULT_MODE == RERANK_MODE:
                    # Reranker scores are calibrated relevance in [0, 1].
                    top_tier = [c for c in unique_chunks if c.score >= 0.7]
                    mid_tier = [c for c in unique_chunks if 0.4 <= c.score < 0.7]
                    low_tier = [c for c in unique_chunks if c.score < 0.4]
                else:
                    # RRF scores (~0.01-0.03) only order results; tier by rank.
                    top_tier, mid_tier, low_tier = (
                        unique_chunks[:3], unique_chunks[3:6], unique_chunks[6:]
                    )

                st.markdown("---")

                # Top-tier: shown expanded — the LLM's grounding
                if top_tier:
                    st.markdown(
                        f"**📖 Sources used to ground this answer** "
                        f"({len(top_tier)} " + ("high-confidence)" if DEFAULT_MODE == RERANK_MODE else "top-ranked)")
                    )
                    for i, c in enumerate(top_tier, 1):
                        st.markdown(
                            f"**`[{i}]`** 🟢 **{c.cite()}** · {_match_label(c)}"
                        )
                        st.markdown(
                            f"> {c.parent_text[:300].strip()}"
                            + ("..." if len(c.parent_text) > 300 else "")
                        )
                        st.markdown("")

                # Mid-tier: in expander — supporting context
                if mid_tier:
                    with st.expander(
                        f"📚 Also considered — medium confidence ({len(mid_tier)} chunks)"
                    ):
                        for i, c in enumerate(mid_tier, len(top_tier) + 1):
                            st.markdown(
                                f"**`[{i}]`** 🟡 **{c.cite()}** · {_match_label(c)}"
                            )
                            st.markdown(
                                f"> {c.parent_text[:200].strip()}"
                                + ("..." if len(c.parent_text) > 200 else "")
                            )

                # Low-tier: hidden by default — retrieved but likely unused
                if low_tier:
                    with st.expander(
                        f"🔍 Retrieved but not likely used ({len(low_tier)} low-score chunks)"
                    ):
                        for i, c in enumerate(low_tier, len(top_tier) + len(mid_tier) + 1):
                            st.markdown(
                                f"**`[{i}]`** ⚪ **{c.cite()}** · {_match_label(c)}"
                            )

                # Retrieval query details in a compact sub-expander (debug)
                with st.expander(
                    f"⚙️ Retrieval details — {trace.steps} step(s), {len(trace.tool_calls)} call(s)"
                ):
                    for i, call in enumerate(trace.tool_calls, 1):
                        st.markdown(
                            f"  {i}. query=`{call['query']}` · k={call['k']} "
                            f"· {call['n_results']} chunks retrieved"
                        )

            # Draft labels = the sources shown as "used" above; the user confirms them.
            answer_sources = list(dict.fromkeys(c.source for c in top_tier)) if trace else []
            # Index this assistant message will have once both turns are appended.
            _add_case_popover(len(history) + 1, question, answer_sources)

        history.append({"role": "user", "content": question})
        history.append({
            "role": "assistant",
            "content": trace.answer if trace else "",
            "sources": answer_sources,
        })


with TAB_CHAT:
    _render_chat()


# =============================================================================
# 📚 KNOWLEDGE BASE TAB
# =============================================================================
with TAB_KB:
    # --- Quick-start: load the bundled sample corpus ---
    col_sample, col_caption = st.columns([1, 4])
    with col_sample:
        if st.button("📥 Load sample docs", width="stretch"):
            with st.spinner(f"Indexing {len(SAMPLE_FILES)} sample documents..."):
                try:
                    n = ingest_directory("data")
                except Exception as e:
                    st.error(f"Failed to load samples: {e}")
                else:
                    st.toast(f"Indexed {n} child chunks. Suggested questions are in the Chat tab.")
                    st.rerun()  # the Chat tab already rendered this run; refresh it
        _loaded_samples = SAMPLE_FILES & set(list_sources())
        if _loaded_samples and st.button("🗑️ Remove sample docs", width="stretch"):
            for name in _loaded_samples:
                delete_source(name)
            st.toast("Sample docs removed. Upload your own document below.")
            st.rerun()
    with col_caption:
        st.caption(
            "Loads 5 short docs about the author, Chen Wei: his bio, AI work at "
            "Inside Advisory, Dell internship, final year project, and this RAG "
            "project itself. The Chat tab then suggests questions to try."
        )

    st.markdown("---")
    st.subheader("Upload your own document")
    uploaded = st.file_uploader(
        "PDF, TXT, MD, or DOCX (max 10MB)",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=False,
        help="Files are chunked (parent-child), embedded, indexed in Chroma + BM25. "
             "Kept in your session only. The file is deleted from the server right after indexing.",
    )
    # file_uploader keeps its value across reruns; without this guard every
    # chat message re-embedded the same upload.
    if uploaded is not None and st.session_state.get("_ingested_upload") != uploaded.file_id:
        # Private dir per upload: two users uploading "faq.md" must not share one path.
        final_path = Path(tempfile.mkdtemp()) / Path(uploaded.name).name
        final_path.write_bytes(uploaded.getbuffer())

        # Progress UI — one bar + one status label that update in real time
        progress_bar = st.progress(0)
        status_text = st.empty()

        def _update_progress(percent: int, message: str) -> None:
            progress_bar.progress(percent)
            status_text.markdown(f"**{message}**")

        try:
            n = ingest_file(final_path, progress_callback=_update_progress)
            progress_bar.empty()
            status_text.empty()
            if n == 0:
                st.warning(
                    f"⚠️ Uploaded **{uploaded.name}** but no content was extracted. "
                    "Try a different file or format."
                )
            else:
                st.success(f"✨ Added **{n}** child chunks from **{uploaded.name}**")
            st.session_state["_ingested_upload"] = uploaded.file_id
        except ValueError as e:
            progress_bar.empty()
            status_text.empty()
            st.error(f"❌ **File type not supported.** {e}")
            st.info("💡 Try uploading a PDF, TXT, MD, or DOCX file.")
        except Exception as e:
            progress_bar.empty()
            status_text.empty()
            _msg = str(e).lower()
            if "memory" in _msg or "size" in _msg or "too large" in _msg:
                st.error("❌ **File too large.** Try a smaller file (under 10 MB).")
            elif "encoding" in _msg or "decode" in _msg:
                st.error("❌ **Could not read file encoding.** Ensure the file is UTF-8 or a supported binary format (PDF/DOCX).")
            elif "network" in _msg or "timeout" in _msg or "connection" in _msg:
                st.error("🌐 **Network error while indexing.** Please check your internet connection.")
            else:
                st.error(f"❌ **Ingest failed:** {e}")
                with st.expander("🔍 Debug details"):
                    st.exception(e)
        finally:
            final_path.unlink(missing_ok=True)
            final_path.parent.rmdir()

    st.markdown("---")
    st.subheader("Indexed sources")
    sources = list_sources()
    if not sources:
        st.info("No documents indexed yet. Upload one above.")
    else:
        total = sum(sources.values())
        st.caption(f"{len(sources)} file(s) · {total} child chunks total")
        for name, count in sources.items():
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(f"**{name}** · `{count} chunks`")
            with col2:
                if st.button("Delete", key=f"del-{name}"):
                    n = delete_source(name)
                    st.success(f"Removed {n} chunks")
                    st.rerun()


# =============================================================================
# 🎯 EVAL DATASET TAB
# =============================================================================
with TAB_DATASET:
    st.markdown(
        "Define what *correct* looks like for your knowledge base. "
        "Each Q&A case below is checked when you run an evaluation — "
        "this is how you make sure the RAG stays relevant after every "
        "change to chunking, embeddings, prompts, or models."
    )

    # --- Quick-start: load the bundled sample dataset ---
    col_smp, col_smp_cap = st.columns([1, 4])
    with col_smp:
        if st.button("📥 Load sample eval set", width="stretch"):
            sample_path = Path("eval/golden_dataset.json")
            try:
                payload = json.loads(sample_path.read_text(encoding="utf-8"))
                n = import_from_json(payload)
                st.success(f"Loaded {n} sample eval cases.")
                st.rerun()
            except FileNotFoundError:
                st.error(
                    "Sample dataset file missing — re-clone the repo or "
                    "import your own JSON below."
                )
            except Exception as e:
                st.error(f"Failed to load samples: {e}")
    with col_smp_cap:
        st.caption(
            "Loads 21 hand-labeled cases covering the bundled sample docs "
            "(positive + multi-hop + refusal). Pairs with **Load sample docs** "
            "in the Knowledge Base tab for an instant working demo."
        )
    st.markdown("---")

    # ----- Add new case -----
    with st.expander("➕ Add a new case", expanded=False):
        with st.form("add_case_form", clear_on_submit=True):
            q = st.text_area("Question", placeholder="e.g., What is HNSW?")
            es = st.text_input(
                "Expected source filename(s) (comma-separated, optional)",
                placeholder="e.g., vector_db_overview.txt, faq.md — every file that directly answers it; blank for refusal cases",
            )
            ek = st.text_input(
                "Expected keywords (comma-separated)",
                placeholder="e.g., hnsw, navigable",
            )
            er = st.checkbox(
                "Refusal case (agent must say 'I don't know')",
                value=False,
                help="Use for questions whose answer is NOT in the corpus.",
            )
            if st.form_submit_button("Add case"):
                if not q.strip():
                    st.error("Question is required.")
                else:
                    keywords = [k.strip() for k in ek.split(",") if k.strip()]
                    case = add_case(q, es.split(","), keywords, er)
                    st.success(f"Added case {case['id']}: {case['question'][:60]}")
                    st.rerun()

    # ----- Bulk import / export -----
    with st.expander("📂 Import / export full dataset", expanded=False):
        col_imp, col_exp = st.columns(2)
        with col_imp:
            up = st.file_uploader("Import JSON", type=["json"], key="dataset_import")
            if up is not None:
                try:
                    payload = json.loads(up.read().decode("utf-8"))
                    n = import_from_json(payload)
                    st.success(f"Imported {n} cases (replaced existing dataset).")
                    st.rerun()
                except Exception as e:
                    st.error(f"Import failed: {e}")
        with col_exp:
            current = load_dataset()
            if current:
                st.download_button(
                    "Download current dataset (JSON)",
                    data=json.dumps(current, indent=2, ensure_ascii=False),
                    file_name="golden_dataset.json",
                    mime="application/json",
                )

    st.markdown("---")
    # ----- Cases table -----
    cases = load_dataset()
    st.subheader(f"Current dataset · {len(cases)} case(s)")

    if not cases:
        st.info("No cases yet. Add one above, or import a JSON dataset.")
    else:
        for case in cases:
            with st.container(border=True):
                col_main, col_actions = st.columns([5, 1])
                with col_main:
                    label = "🔴 refusal" if case["expect_refusal"] else "🟢 positive"
                    st.markdown(f"**{label}** · `{case['id']}` · {case['question']}")
                    parts = []
                    if expected_sources(case):
                        parts.append("source: " + ", ".join(f"`{s}`" for s in expected_sources(case)))
                    if case["expected_keywords"]:
                        parts.append(
                            "keywords: " + ", ".join(
                                f"`{k}`" for k in case["expected_keywords"]
                            )
                        )
                    if parts:
                        st.caption(" · ".join(parts))
                with col_actions:
                    if st.button("Delete", key=f"del-case-{case['id']}"):
                        delete_case(case["id"])
                        st.rerun()


# =============================================================================
# 📊 RUN EVALUATION TAB
# =============================================================================
with TAB_EVAL:
    cases = load_dataset()
    st.markdown(
        "Run the full pipeline against every case in your golden dataset. "
        "Retrieval metrics (Hit@k, MRR) are computed deterministically; "
        "answer-quality metrics also require LLM calls per case."
    )

    if not cases:
        st.warning(
            "No cases in the golden dataset. Add some in the **Eval Dataset** tab first."
        )
    else:
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            top_k = st.number_input("top_k", min_value=1, max_value=10, value=5)
        with col2:
            candidate_k = st.number_input(
                "candidate_k", min_value=5, max_value=50, value=20
            )
        with col3:
            run_agent_too = st.checkbox(
                "Also run agent end-to-end (slower; needs API quota)",
                value=False,
                help=(
                    "Off: retrieval-only eval (Hit@k, MRR). Fast. "
                    "On: also calls the LLM per question and checks keyword/refusal."
                ),
            )
            judge = st.checkbox(
                "Also judge faithfulness (+1 LLM call per question)",
                value=False,
                disabled=not run_agent_too,
                help=(
                    "An LLM judge splits each answer into claims and checks each "
                    "claim against the retrieved text. Catches invented facts that "
                    "keyword checks miss."
                ),
            )

        mode = st.radio(
            "Retrieval pipeline",
            list(RETRIEVAL_MODES),
            index=list(RETRIEVAL_MODES).index(DEFAULT_MODE),
            horizontal=True,
            help=(
                "Switch a stage off, run again, and compare in History. "
                "The agent uses the same pipeline when it runs."
            ),
        )

        note = st.text_input(
            "Note for this run (optional)",
            placeholder="e.g., 'switched chunk_size 512→1024'",
            help="Annotate what you changed since the last run. Shows in History.",
        )

        # Block agent-mode eval if no API key is set
        if run_agent_too and not get_api_key():
            st.warning(
                "⚠️  Agent eval requires a Gemini API key — paste one in the "
                "sidebar, OR uncheck the box above to run retrieval-only eval "
                "(no API needed)."
            )

        run_button = st.button(
            "▶ Run evaluation",
            type="primary",
            disabled=(run_agent_too and not get_api_key()),
        )

        if run_button:
            progress = st.progress(0.0)
            status = st.empty()

            def _on_progress(idx: int, total: int, result: dict):
                progress.progress(idx / total)
                status.write(
                    f"[{idx}/{total}] {result['question'][:80]} → "
                    f"hit={result['hit_at_k']} rr={result['reciprocal_rank']}"
                )

            try:
                result = run_evaluation(
                    cases,
                    top_k=int(top_k),
                    candidate_k=int(candidate_k),
                    run_agent_too=run_agent_too,
                    mode=mode,
                    judge=judge and run_agent_too,
                    on_progress=_on_progress,
                )
            except Exception as e:
                st.error(f"Evaluation failed: {e}")
            else:
                progress.empty()
                status.empty()
                record_run(result, note=note)
                st.session_state["last_eval"] = result
                st.success(
                    f"Done in {result['aggregate']['elapsed_seconds']}s. "
                    "Result recorded to History."
                )

        # Show the most recent run's results, if any
        result = st.session_state.get("last_eval")
        if result:
            agg = result["aggregate"]
            st.markdown("---")
            st.markdown("### Aggregate metrics")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(
                "Hit@k",
                f"{agg['hit_at_k']:.2%}" if agg.get("hit_at_k") is not None else "—",
            )
            m2.metric(
                "MRR",
                f"{agg['mrr']:.3f}" if agg.get("mrr") is not None else "—",
            )
            m3.metric(
                "Keyword acc.",
                f"{agg['answer_keyword_acc']:.2%}"
                if agg.get("answer_keyword_acc") is not None else "—",
            )
            m4.metric(
                "Refusal acc.",
                f"{agg['refusal_acc']:.2%}"
                if agg.get("refusal_acc") is not None else "—",
            )
            m5.metric(
                "Faithfulness",
                f"{agg['faithfulness']:.2%}"
                if agg.get("faithfulness") is not None else "—",
                help="Share of answer claims supported by the retrieved text (LLM judge).",
            )

            st.markdown("### Per-case results")
            rows = []
            for r in result["per_case"]:
                rows.append({
                    "id": r.get("id"),
                    "question": r["question"],
                    "expected_sources": ", ".join(r.get("expected_sources") or []) or "—",
                    "Hit@k": r["hit_at_k"],   # None for refusal cases; a "—" string broke Arrow
                    "RR": r["reciprocal_rank"],
                    "keyword_pass": r.get("keyword_pass"),
                    "refusal_pass": r.get("refusal_pass"),
                    "faithfulness": r.get("faithfulness"),
                    "unsupported_claims": "; ".join(r.get("unsupported_claims") or []),
                    "top_sources": ", ".join(
                        f"{s['source']}#{s['chunk_index']}"
                        for s in r["retrieved"][:3]
                    ),
                })
            st.dataframe(pd.DataFrame(rows), width="stretch")


# =============================================================================
# 📈 HISTORY TAB
# =============================================================================
with TAB_HISTORY:
    runs = load_history(limit=20)
    annotated = delta_vs_previous(runs)

    if not annotated:
        st.info(
            "No evaluation runs yet. Run an evaluation in the **Run Evaluation** "
            "tab to start tracking history."
        )
    else:
        st.markdown(
            "Each row is one run. Deltas compare against the previous (older) run "
            "— green ↑ for improvement, red ↓ for regression."
        )
        rows = []
        for run in annotated:
            agg = run["aggregate"]
            d = run.get("delta", {})
            def _fmt(key: str, kind: str = "pct") -> str:
                v = agg.get(key)
                if v is None:
                    return "—"
                dv = d.get(key)
                base = f"{v:.2%}" if kind == "pct" else f"{v:.3f}"
                if dv is None:
                    return base
                arrow = "↑" if dv > 0 else ("↓" if dv < 0 else "·")
                dstr = f"{dv:+.2%}" if kind == "pct" else f"{dv:+.3f}"
                return f"{base} ({arrow} {dstr})"

            rows.append({
                "When (UTC)": run["timestamp"],
                "Pipeline": run.get("config", {}).get("mode", "—"),
                "Note": run.get("note", ""),
                "Hit@k": _fmt("hit_at_k"),
                "MRR": _fmt("mrr", kind="num"),
                "Keyword acc.": _fmt("answer_keyword_acc"),
                "Refusal acc.": _fmt("refusal_acc"),
                "Faithfulness": _fmt("faithfulness"),
                "Elapsed (s)": agg.get("elapsed_seconds"),
            })
        st.dataframe(pd.DataFrame(rows), width="stretch")
