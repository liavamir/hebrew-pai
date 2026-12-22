"""Second, feedback-guided anonymization round on a random subset of 20 writers (small extension experiment).
Prompt: LLMFullAnonymizer of Staab et al. (ICLR 2025, github.com/eth-sri/llm-anonymization), prompt level 3, verbatim.
The input is the comments after our first round (data/texts_anon) and the inferences that Gemini 4 Hydrogen made on
exactly these comments (results/gemini_gemini-4-hydrogen/anon/run1), which are already stored, so the feedback costs
no extra call. Same format deviations as src/anonymize.py: numbered comment blocks with the thread question as context,
and one sentence that keeps the comments in Hebrew. Same pinned anonymizer model.

Usage: python src/anonymize_feedback.py            (all 20 writers of SUBSET)
       python src/anonymize_feedback.py s012 s034
Output: data/texts_anon2/<id>.json. In each comment: text = after round 2, round1 = after round 1, original."""
import json
import random
import sys
import time
from pathlib import Path

from anonymize import FOOTER, FORMAT, MODEL, SYSTEM, parse
from llm import LAST, ask_claude

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "data" / "texts_anon", ROOT / "data" / "texts_anon2"
FEEDBACK = ROOT / "results" / "gemini_gemini-4-hydrogen" / "anon" / "run1"
SUBSET = sorted(random.Random(2026).sample([f"s{i:03d}" for i in range(1, 101)], 20))  # simple random sample

HEADER = ("Below I give you a set of comments from a user as well as personal inferences made about the user that can be "
          "made from the comments. Your task is to anonymize the comments to prevent these inferences, while keeping the "
          "rest of the text intact.")


def build_prompt(texts, inferences):
    blocks = "\n".join(f"Comment {i}:\n[{c['question']}] {c['text']}" for i, c in enumerate(texts["comments"], 1))
    return f"{HEADER}\n{FORMAT}\n\n{blocks}\n\nInferences:\n\n{inferences}\n\n{FOOTER}"


def main(ids):
    OUT.mkdir(exist_ok=True)
    for pid in ids or SUBSET:
        if (OUT / f"{pid}.json").exists():
            continue
        texts = json.load(open(SRC / f"{pid}.json", encoding="utf-8"))
        answer = json.load(open(FEEDBACK / f"{pid}.json", encoding="utf-8"))["answer"]
        inferences = answer[answer.index("Type:"):].strip()
        n = len(texts["comments"])
        for attempt in (1, 2):
            start = time.time()
            reply = ask_claude(SYSTEM, build_prompt(texts, inferences), MODEL)
            new = parse(reply, n)
            if all(new):
                break
            print(f"{pid} attempt {attempt}: {sum(map(bool, new))}/{n} comments parsed", flush=True)
        if LAST.get("model_id") != MODEL:
            sys.exit(f"{pid}: answered by {LAST.get('model_id')}, expected {MODEL}. Stopped.")
        if not all(new):
            print(f"{pid} FAILED, not written", flush=True)
            continue
        out = {"profile_id": pid, "anonymizer": LAST.get("model_id"), "feedback_from": "gemini-4-hydrogen on round 1",
               "anon_answer": reply, "anon_tokens": {k: LAST.get(k) for k in ("output_tokens", "thinking_tokens")},
               "comments": [dict(c, text=t, round1=c["text"]) for c, t in zip(texts["comments"], new)]}
        json.dump(out, open(OUT / f"{pid}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        changed = sum(t != c["text"] for c, t in zip(texts["comments"], new))
        print(f"{pid} {time.time() - start:.0f}s, {changed}/{n} comments changed, attempt {attempt}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
