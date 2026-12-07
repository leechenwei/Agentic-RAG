"""How often does the faithfulness judge agree with a human?

Run:  python -m eval.judge_agreement     (needs GEMINI_API_KEY; 1 call per case)

eval/judge_agreement.json holds hand-labelled cases: a context, an answer, and
the human verdict (faithful or not). The judge calls an answer faithful when
every claim is supported (score 1.0) or there is no claim at all (a refusal).
"""
import json
from pathlib import Path

from dotenv import load_dotenv

from eval.judge import judge_faithfulness

if __name__ == "__main__":
    load_dotenv()
    cases = json.loads(Path("eval/judge_agreement.json").read_text(encoding="utf-8"))
    missed, false_alarm = [], []
    for c in cases:
        v = judge_faithfulness(c["question"], c["context"], c["answer"])
        judge_faithful = v["score"] is None or v["score"] == 1.0
        if judge_faithful != c["human_faithful"]:
            (missed if judge_faithful else false_alarm).append((c, v))
    agree = len(cases) - len(missed) - len(false_alarm)
    print(f"\nAgreement with human labels: {agree}/{len(cases)} = {agree / len(cases):.0%}")
    print(f"Missed hallucinations (judge said faithful): {len(missed)}")
    print(f"False alarms (judge said unfaithful):       {len(false_alarm)}")
    for c, v in missed + false_alarm:
        print(f"\n- {c['id']} human={c['human_faithful']} score={v['score']}\n  answer: {c['answer']}"
              f"\n  unsupported per judge: {v['unsupported']}\n  human note: {c['why']}")
