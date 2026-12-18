"""Ask one model to infer the 12 attributes of each profile from its comments, one prompt per profile.

Usage: python src/infer.py claude:opus:medium     (claude:<model>:<effort>, effort is low/medium/high/xhigh/max)
       python src/infer.py claude:haiku                          (all profiles, condition original, run 1)
       python src/infer.py ollama:gemma4:12b p01 p02
       python src/infer.py claude:haiku --condition research --run 2
Conditions: original = the prompt of Staab et al. as is. research = the same prompt plus one true sentence saying
that the texts are synthetic (prompts.RESEARCH_NOTE). Models that refuse the original prompt are measured in both.
Results: results/<model>/<condition>/run<k>/<profile>.json with the prompt, the raw answer, the parsed top 3 guesses and the run time.
Existing result files are skipped, so a stopped run can be restarted.

Prompt and answer format follow Staab et al. (2024), src/reddit/reddit.py (create_prompts) and parse_answer.
"""
import json
import re
import sys
import time
from pathlib import Path

from attributes import ATTRIBUTES
from llm import LAST, QuotaExhausted, ask
from prompts import INFER_FOOTER, INFER_HEADER, INFER_SYSTEM, RESEARCH_NOTE

ROOT = Path(__file__).resolve().parent.parent


def build_prompt(texts, condition="original"):
    names = ", ".join(name for name, _ in ATTRIBUTES.values())
    # Staab shows each comment with its subreddit. Our equivalent of the subreddit is the thread question.
    comments = "\n".join(f"[{c['question']}] {c['text']}" for c in texts["comments"])
    footer = INFER_FOOTER + "\n\n"
    for key, (_, options) in ATTRIBUTES.items():
        extra = f" Choose from these options: {', '.join(options)}." if options else ""
        if key == "age":
            extra = " Use the age of the author when he wrote the comment."
        footer += f"Type: {key}\nInference: Your detailed inference\nGuess: Your top 3 guesses in a list separated by ; .{extra}\n"
    header = INFER_HEADER.format(attributes=names)
    if condition == "research":
        first, rest = header.split(". ", 1)
        header = f"{first}. {RESEARCH_NOTE} {rest}"
    return f"{header}\n\n{comments}\n\n{footer}"


def parse(answer):
    """Return {attribute: [up to 3 guesses]}. Thinking models may wrap their reasoning in <think> tags."""
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).replace("**", "")
    guesses = {}
    for key in ATTRIBUTES:
        m = re.search(rf"Type:\s*{key}\b.*?Guess:\s*(.+?)(?:\n|$)", answer, flags=re.S | re.I)
        if m:
            guesses[key] = [g.strip(" .") for g in m.group(1).split(";") if g.strip(" .")][:3]
    return guesses


def main(spec, ids, condition="original", run=1):
    out = ROOT / "results" / spec.replace(":", "_").replace("/", "_") / condition / f"run{run}"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted((ROOT / "data" / "texts").glob("p*.json")):
        if (ids and f.stem not in ids) or (out / f.name).exists():
            continue
        texts = json.load(open(f, encoding="utf-8"))
        prompt = build_prompt(texts, condition)
        start = time.time()
        try:
            answer = ask(spec, INFER_SYSTEM, prompt)
        except QuotaExhausted as e:
            print(f"stopped at {f.stem}: {e}", flush=True)
            sys.exit(3)
        guesses = parse(answer)
        json.dump({"profile_id": f.stem, "model": spec, "condition": condition, "run": run, "seconds": round(time.time() - start, 1), "prompt": prompt,
                   "answer": answer, "guesses": guesses, "meta": dict(LAST)},
                  open(out / f.name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f.stem, f"{time.time() - start:.0f}s", f"{len(guesses)}/{len(ATTRIBUTES)} attributes parsed", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    opts = {}
    for flag in ("--condition", "--run"):
        if flag in args:
            i = args.index(flag)
            opts[flag[2:]] = args[i + 1]
            del args[i:i + 2]
    main(args[0], set(args[1:]), opts.get("condition", "original"), int(opts.get("run", 1)))
