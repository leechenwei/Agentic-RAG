"""Retrieval ablation: how much does each pipeline stage add — and how sure are we?

Run:  python -m eval.ablation
No LLM calls. Prints Hit@5 and MRR per pipeline with 95% bootstrap confidence
intervals: resample the questions with replacement 2000 times and take the
2.5th-97.5th percentile of the metric. Wide intervals = too few questions.
"""
import random

from rag.ingest import ingest_directory
from rag.retriever import RETRIEVAL_MODES
from eval.dataset_store import expected_sources
from eval.runner import _hit_at_k, _reciprocal_rank
from tests.eval_dataset import EVAL_SET

K = 5


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean. Fixed seed = repeatable."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


if __name__ == "__main__":
    ingest_directory("data")
    cases = [c for c in EVAL_SET if expected_sources(c)]
    print(f"\n{len(cases)} answerable questions, k={K}, 95% bootstrap CI\n")
    print("| Pipeline | Hit@5 | 95% CI | MRR | 95% CI |\n|---|---|---|---|---|")
    for name, fn in RETRIEVAL_MODES.items():
        results = [(fn(c["question"], K, 20), expected_sources(c)) for c in cases]
        hits = [_hit_at_k(r, s) for r, s in results]
        rrs = [_reciprocal_rank(r, s) for r, s in results]
        (hl, hh), (ml, mh) = bootstrap_ci(hits), bootstrap_ci(rrs)
        print(f"| {name} | {sum(hits)/len(hits):.2f} | {hl:.2f}–{hh:.2f} "
              f"| {sum(rrs)/len(rrs):.2f} | {ml:.2f}–{mh:.2f} |")
