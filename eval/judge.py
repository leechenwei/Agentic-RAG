"""LLM-as-judge faithfulness: is every claim in the answer backed by the
retrieved context?

Keyword checks prove the right facts are PRESENT. They cannot see facts that
were INVENTED. The judge splits the answer into single claims and marks each
one supported / unsupported against the exact context the agent saw.

    faithfulness = supported claims / all claims   (None when no claims,
                                                    e.g. an honest refusal)

The judge is an LLM too, so it can be wrong. `python -m eval.judge_agreement`
measures how often it agrees with human labels — report that number with it.
"""
from __future__ import annotations

from google import genai
from google.genai import types
from pydantic import BaseModel

from rag.agent import MODEL, _call_with_retry
from rag.session import require_api_key

# ponytail: same model as the agent. A stronger or different model approves
# fewer of its own mistakes; swap it here and re-run judge_agreement.
JUDGE_MODEL = MODEL

JUDGE_PROMPT = """You check whether an ANSWER is faithful to a CONTEXT.

1. Split the ANSWER into single factual claims. Ignore citation markers like [1],
   greetings, and statements that the information is not available.
2. Mark a claim supported=true only if the CONTEXT states it or directly implies it.
   Paraphrases and equal values count ("three" = "3", "RM5k" = "RM5,000").
   A claim that is not in the CONTEXT is unsupported, even if it is true in the real world.
3. evidence: the shortest quote from the CONTEXT that supports the claim, or "" if unsupported.

QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
{answer}
"""


class Claim(BaseModel):
    claim: str
    supported: bool
    evidence: str


class Verdict(BaseModel):
    claims: list[Claim]


def faithfulness_score(claims: list[Claim]) -> float | None:
    """Fraction of supported claims; None when there is nothing to check."""
    if not claims:
        return None
    return sum(c.supported for c in claims) / len(claims)


def judge_faithfulness(question: str, context: str, answer: str) -> dict:
    """Return {"score", "claims": [...], "unsupported": [...]} for one answer."""
    client = genai.Client(api_key=require_api_key())
    resp = _call_with_retry(
        client.models.generate_content,
        model=JUDGE_MODEL,
        contents=JUDGE_PROMPT.format(
            question=question, context=context or "(empty)", answer=answer
        ),
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=Verdict,
        ),
    )
    verdict: Verdict = resp.parsed
    return {
        "score": faithfulness_score(verdict.claims),
        "claims": [c.model_dump() for c in verdict.claims],
        "unsupported": [c.claim for c in verdict.claims if not c.supported],
    }
