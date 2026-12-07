"""Evaluation runner — measures whether the RAG pipeline answers correctly.

Two layers of metrics:

  RETRIEVAL (does the right source come back?)
    - Hit@k        : binary — was any relevant doc in top-k?
    - Recall@k     : fraction — what fraction of relevant docs are in top-k?
                     (Equal to Hit@k when each case has exactly 1 expected source.)
    - MRR          : Mean Reciprocal Rank — 1/rank_of_first_relevant, averaged.

  GENERATION (does the answer actually address the question?)
    - keyword_hit  : all required keywords appear in the answer (case-insensitive)
    - refusal_ok   : for negative cases, did the agent honestly refuse?

The runner returns a structured dict with per-case results AND aggregates,
which the UI uses for the metrics dashboard and history tracking.
"""
from __future__ import annotations

import time
from typing import Callable

from eval.judge import judge_faithfulness
from rag.agent import run_agent
from eval.dataset_store import expected_sources
from rag.retriever import DEFAULT_MODE, RETRIEVAL_MODES, RetrievedChunk, to_llm_context

REFUSAL_PHRASES = ("don't know", "do not know", "no information", "cannot",
                   "not in", "isn't in", "not provided")


# ---------------------------------------------------------------------------
# Per-case scoring helpers
# ---------------------------------------------------------------------------

def _hit_at_k(chunks: list[RetrievedChunk], expected: list[str]) -> int:
    """1 if any chunk comes from ANY of the acceptable sources."""
    return 1 if any(c.source in expected for c in chunks) else 0


def _reciprocal_rank(chunks: list[RetrievedChunk], expected: list[str]) -> float:
    """1 / rank_of_first_match (1-indexed). 0 if no match."""
    for i, c in enumerate(chunks, start=1):
        if c.source in expected:
            return 1.0 / i
    return 0.0


def _keyword_check(answer: str, keywords: list[str]) -> bool:
    if not keywords:
        return True
    lower = answer.lower()
    return all(k.lower() in lower for k in keywords)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_evaluation(
    cases: list[dict],
    *,
    top_k: int = 5,
    candidate_k: int = 20,
    run_agent_too: bool = True,
    mode: str = DEFAULT_MODE,
    judge: bool = False,
    on_progress: Callable[[int, int, dict], None] | None = None,
) -> dict:
    """Evaluate the RAG pipeline against a golden dataset.

    Args:
      cases: list of dicts with question / expected_sources / expected_keywords /
             expect_refusal.
      top_k: number of chunks to consider when computing Hit@k / MRR.
      candidate_k: candidates per retriever before fusion (for the production pipeline).
      run_agent_too: if True, also runs the agent end-to-end for keyword/refusal
                     scoring. Set False for fast retrieval-only eval.
      mode: key of RETRIEVAL_MODES — which retrieval pipeline to evaluate.
            The agent uses the same pipeline, so answer metrics follow it too.
      judge: if True (and run_agent_too), an LLM judge scores faithfulness:
             the share of answer claims supported by the retrieved context.
             One extra LLM call per answered question.
      on_progress: optional callback(idx, total, per_case_result) for UI updates.

    Returns:
      A dict with `per_case` results and `aggregate` metrics, ready to display
      and persist to history.
    """
    started = time.time()
    per_case: list[dict] = []
    n = len(cases)

    hits = 0
    mrr_sum = 0.0
    answer_ok = 0
    refusal_ok = 0
    refusal_cases = 0
    answer_cases = 0
    faith_scores: list[float] = []

    for idx, case in enumerate(cases):
        question = case["question"]
        expected = expected_sources(case)
        expected_keywords = case.get("expected_keywords") or []
        expect_refusal = bool(case.get("expect_refusal"))

        # Stage A — retrieval-only metrics (fast, deterministic)
        try:
            chunks = RETRIEVAL_MODES[mode](question, top_k, candidate_k)
        except Exception as e:
            chunks = []
            retrieval_error = str(e)
        else:
            retrieval_error = None

        hit = _hit_at_k(chunks, expected)
        rr = _reciprocal_rank(chunks, expected)
        if expected:
            hits += hit
            mrr_sum += rr

        retrieved_sources = [
            {"source": c.source, "chunk_index": c.chunk_index, "score": round(c.score, 4)}
            for c in chunks
        ]

        # Stage B — answer quality (only if requested; LLM calls cost money/time)
        agent_answer: str | None = None
        keyword_pass: bool | None = None
        refusal_pass: bool | None = None
        agent_error: str | None = None
        faithfulness: float | None = None
        unsupported: list[str] = []
        judge_error: str | None = None
        if run_agent_too:
            try:
                trace = run_agent(question, mode=mode)
                agent_answer = trace.answer
            except Exception as e:
                agent_error = str(e)

            if agent_answer is not None:
                if expect_refusal:
                    refusal_cases += 1
                    lower = agent_answer.lower()
                    rok = any(p in lower for p in REFUSAL_PHRASES)
                    refusal_pass = rok
                    if rok:
                        refusal_ok += 1
                else:
                    answer_cases += 1
                    kok = _keyword_check(agent_answer, expected_keywords)
                    keyword_pass = kok
                    if kok:
                        answer_ok += 1

                # Judge against the exact context the agent saw. A refusal has
                # no claims, so it scores None and does not count.
                if judge:
                    try:
                        verdict = judge_faithfulness(
                            question, to_llm_context(trace.all_chunks), agent_answer
                        )
                    except Exception as e:
                        judge_error = str(e)
                    else:
                        faithfulness = verdict["score"]
                        unsupported = verdict["unsupported"]
                        if faithfulness is not None:
                            faith_scores.append(faithfulness)

        result = {
            "id": case.get("id"),
            "question": question,
            "expected_sources": expected,
            "expected_keywords": expected_keywords,
            "expect_refusal": expect_refusal,
            "hit_at_k": hit if expected else None,
            "reciprocal_rank": round(rr, 4) if expected else None,
            "retrieved": retrieved_sources,
            "retrieval_error": retrieval_error,
            "agent_answer": agent_answer,
            "keyword_pass": keyword_pass,
            "refusal_pass": refusal_pass,
            "agent_error": agent_error,
            "faithfulness": round(faithfulness, 4) if faithfulness is not None else None,
            "unsupported_claims": unsupported,
            "judge_error": judge_error,
        }
        per_case.append(result)
        if on_progress:
            on_progress(idx + 1, n, result)

    positive_cases = sum(1 for c in cases if expected_sources(c))
    aggregate = {
        "n_cases": n,
        "n_positive": positive_cases,
        "n_refusal": refusal_cases if run_agent_too else None,
        "hit_at_k": round(hits / positive_cases, 4) if positive_cases else None,
        "mrr": round(mrr_sum / positive_cases, 4) if positive_cases else None,
        "answer_keyword_acc": round(answer_ok / answer_cases, 4) if answer_cases else None,
        "refusal_acc": round(refusal_ok / refusal_cases, 4) if refusal_cases else None,
        "faithfulness": round(sum(faith_scores) / len(faith_scores), 4) if faith_scores else None,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    return {
        "per_case": per_case,
        "aggregate": aggregate,
        "config": {
            "top_k": top_k,
            "candidate_k": candidate_k,
            "run_agent_too": run_agent_too,
            "mode": mode,
            "judge": judge,
        },
    }
