"""Retrieval ablation: how much does each pipeline stage add?

Run:  python -m eval.ablation
No LLM calls. Prints a markdown table of Hit@5 and MRR per stage.
"""
from rag.ingest import ingest_directory
from rag.retriever import RETRIEVAL_MODES
from eval.dataset_store import expected_sources
from eval.runner import _hit_at_k, _reciprocal_rank
from tests.eval_dataset import EVAL_SET

K = 5

if __name__ == "__main__":
    ingest_directory("data")
    cases = [c for c in EVAL_SET if expected_sources(c)]
    print(f"\n{len(cases)} answerable questions, k={K}\n")
    print("| Pipeline | Hit@5 | MRR |\n|---|---|---|")
    for name, fn in RETRIEVAL_MODES.items():
        results = [(fn(c["question"], K, 20), expected_sources(c)) for c in cases]
        hit = sum(_hit_at_k(r, s) for r, s in results) / len(cases)
        mrr = sum(_reciprocal_rank(r, s) for r, s in results) / len(cases)
        print(f"| {name} | {hit:.2f} | {mrr:.2f} |")
