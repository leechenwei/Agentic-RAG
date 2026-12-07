"""Retrieval quality tests.

Two layers of testing:
  1. UNIT: deterministic retrieval — does the right source appear in top-k?
  2. END-TO-END: does the agent produce an answer mentioning required keywords
     and properly cite (or refuse if answer absent)?

Run with: pytest -v
"""
from __future__ import annotations

import pytest

from rag.retriever import retrieve_dense, retrieve_hybrid_reranked
from eval.dataset_store import expected_sources
from eval.runner import REFUSAL_PHRASES
from rag.agent import run_agent
from rag.ingest import ingest_file
from rag.retriever import delete_source, list_sources
from tests.eval_dataset import EVAL_SET


def test_reingest_shorter_file_drops_stale_chunks(tmp_path):
    f = tmp_path / "reingest_probe.txt"
    f.write_text("alpha beta gamma. " * 200)
    ingest_file(f)
    f.write_text("short text.")
    ingest_file(f)
    assert list_sources()["reingest_probe.txt"] == 1
    delete_source(f.name)


def test_production_retrieval_aggregate():
    """Production recall@5 across positive cases must be >= 90%.

    Note: some questions are legitimately answerable from more than one doc
    (e.g. Dell internship is covered both in dell_internship.txt and the
    about_chen_wei.txt bio paragraph). The threshold allows 1-2 such cases
    while still proving the pipeline is healthy.
    """
    positive = [c for c in EVAL_SET if expected_sources(c)]
    hits = 0
    for case in positive:
        sources = {c.source for c in retrieve_hybrid_reranked(case["question"], k=5)}
        if sources & set(expected_sources(case)):
            hits += 1
    recall = hits / len(positive)
    assert recall >= 0.90, f"Production recall@5 = {recall:.2f}, below 0.90 threshold"


def test_dense_only_recall_baseline():
    """Dense-only baseline — must stay >= 70% so we can show the lift from hybrid+rerank."""
    positive = [c for c in EVAL_SET if expected_sources(c)]
    hits = 0
    for case in positive:
        sources = {c.source for c in retrieve_dense(case["question"], k=4)}
        if sources & set(expected_sources(case)):
            hits += 1
    recall = hits / len(positive)
    assert recall >= 0.7, f"Dense recall@4 = {recall:.2f}, below 0.7 baseline"


@pytest.mark.slow
@pytest.mark.parametrize("case", EVAL_SET)
def test_agent_end_to_end(case):
    """Agent answers should contain expected keywords (or refuse for negatives)."""
    result = run_agent(case["question"])
    answer = result.answer.lower()
    for kw in case["expected_keywords"]:
        assert kw.lower() in answer, (
            f"Expected keyword {kw!r} in answer to {case['question']!r}, "
            f"got: {result.answer}"
        )
    if case.get("expect_refusal"):
        # Refusal cases should NOT have retrieved chunks that were used
        # to fabricate an answer with confident facts.
        assert any(phrase in answer for phrase in REFUSAL_PHRASES)


def test_eval_records_each_retrieval_mode():
    """Every UI-selectable pipeline runs and is stored in the run config."""
    from eval.runner import run_evaluation
    from rag.retriever import RETRIEVAL_MODES

    for mode in RETRIEVAL_MODES:
        result = run_evaluation(EVAL_SET[:3], mode=mode, run_agent_too=False)
        assert result["config"]["mode"] == mode
        assert result["aggregate"]["hit_at_k"] is not None


def test_multi_source_labels_and_legacy_field():
    from eval.runner import _hit_at_k, _reciprocal_rank
    from rag.retriever import RetrievedChunk

    chunks = [RetrievedChunk("t", "p", src, 0, 0, 0.0) for src in ("bio.txt", "fyp.txt")]
    assert _hit_at_k(chunks, ["fyp.txt", "bio.txt"]) == 1
    assert _reciprocal_rank(chunks, ["fyp.txt"]) == 0.5          # 2nd place
    assert _reciprocal_rank(chunks, ["fyp.txt", "bio.txt"]) == 1.0  # bio is also correct
    assert expected_sources({"expected_source": "a.txt"}) == ["a.txt"]   # old JSON
    assert expected_sources({"expected_sources": [], "expected_source": None}) == []


def test_faithfulness_score_and_runner_aggregate(monkeypatch):
    """Offline: fake agent + fake judge. Refusals (no claims) must not count."""
    import eval.runner as runner
    from eval.judge import Claim, faithfulness_score
    from rag.agent import AgentTrace

    assert faithfulness_score([Claim(claim="a", supported=True, evidence="x"),
                               Claim(claim="b", supported=False, evidence="")]) == 0.5
    assert faithfulness_score([]) is None

    monkeypatch.setattr(runner, "run_agent", lambda q, mode: AgentTrace(answer=f"ans {q}"))
    scores = {"q1": 1.0, "q2": 0.5, "q3": None}   # q3 = refusal, no claims
    monkeypatch.setattr(runner, "judge_faithfulness",
                        lambda q, ctx, a: {"score": scores[q], "claims": [], "unsupported": []})
    cases = [{"question": q, "expected_sources": [], "expected_keywords": []} for q in scores]
    agg = runner.run_evaluation(cases, run_agent_too=True, judge=True)["aggregate"]
    assert agg["faithfulness"] == 0.75
