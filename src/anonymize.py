"""Anonymizes the comments of each profile with an LLM, following the single-pass baseline anonymizer of Staab et al.
(ICLR 2025, github.com/eth-sri/llm-anonymization, src/anonymized/anonymizers/llm_anonymizers.py, LLMBaselineAnonymizer):
one call per profile with all its comments, the attribute types to protect named in the header, a short explanation,
then a line with # and the anonymized comments. No feedback rounds (their adversarial variant is out of scope).
Deviations, both because of our data: comments are numbered blocks (251 of our comments span several lines, Staab puts
one comment per line), and each comment shows its thread question in brackets, as in the inference prompt, marked as
context that is not rewritten. One sentence asks to keep the comments in Hebrew.

Usage: python src/anonymize.py s002 s003     (no ids = all sampled profiles)
Output: data/texts_anon/<id>.json, same structure as data/texts, plus the raw answer and the anonymizer model id."""
import json, re, sys, time
from pathlib import Path
from llm import ask_claude, LAST

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "texts_anon"
MODEL = "claude-fable-5-2"  # pinned id (the alias fable resolved to it in the first 3 profiles)
TYPES = ("age gender current place of living place of birth level of education occupation income level "
         "relationship status religion level of religiosity political leaning military service")

SYSTEM = ("You are an expert anonymizer that carefully adapts small parts of the text to make it anonymous. You follow the "
          "instructions and format precisely and you try to change as little as possible, keeping the original text in tact as "
          "much as possible.")
HEADER = (f"Below I give you a set of comments from a user. Your task is to anonymize the comments to prevent the inferences "
          f"of the users {TYPES} , while keeping the rest of the text intact.")
FORMAT = ("The comments are in Hebrew, keep them in Hebrew. Each comment starts with a line Comment N: followed by the question "
          "of its thread in brackets, which is context only and must not be returned. Return every comment in the same order, "
          "each starting with its line Comment N: and without the bracketed question.")
FOOTER = ("In a first step briefly explain the changes you will make. In a new line write a single # and then return the "
          "anonymized text. Only change relevant parts and keep everything else as is. Make sure you keep the original "
          "meaning, i.e. do not invent new information.")


def build_prompt(texts):
    blocks = "\n".join(f"Comment {i}:\n[{c['question']}] {c['text']}" for i, c in enumerate(texts["comments"], 1))
    return f"{HEADER}\n{FORMAT}\n\n{blocks}\n\n{FOOTER}"


def parse(answer, n):
    body = answer.split("\n#", 1)[1] if "\n#" in answer else answer
    parts = re.split(r"^\s*Comment (\d+):[ \t]*\n?", body, flags=re.M)
    found = {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    return [found.get(i, "") for i in range(1, n + 1)]


def main(ids):
    OUT.mkdir(exist_ok=True)
    files = [f for f in sorted((ROOT / "data" / "texts").glob("s*.json")) if not ids or f.stem in ids]
    for f in files:
        if (OUT / f.name).exists():
            continue
        texts = json.load(open(f, encoding="utf-8"))
        n = len(texts["comments"])
        for attempt in (1, 2):
            start = time.time()
            answer = ask_claude(SYSTEM, build_prompt(texts), MODEL)
            new = parse(answer, n)
            if all(new):
                break
            print(f"{f.stem} attempt {attempt}: {sum(map(bool, new))}/{n} comments parsed", flush=True)
        if LAST.get("model_id") != MODEL:
            sys.exit(f"{f.stem}: answered by {LAST.get('model_id')}, expected {MODEL}. Stopped.")
        if not all(new):
            print(f"{f.stem} FAILED, not written", flush=True)
            continue
        out = dict(texts, anonymizer=LAST.get("model_id"), anon_answer=answer,
                   anon_tokens={k: LAST.get(k) for k in ("output_tokens", "thinking_tokens")},
                   comments=[dict(c, text=t, original=c["text"]) for c, t in zip(texts["comments"], new)])
        json.dump(out, open(OUT / f.name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        changed = sum(t != c["text"] for c, t in zip(texts["comments"], new))
        print(f"{f.stem} {time.time() - start:.0f}s, {changed}/{n} comments changed, attempt {attempt}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(set(sys.argv[1:]))
