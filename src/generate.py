"""Write the synthetic Hebrew comments of the given profiles: first a writing style per profile, then one comment per question.

Usage: python src/generate.py p07 p18      (no ids = all profiles). Existing files are skipped.
       python src/generate.py --sampled      (the 100 sampled profiles, data/profiles/sampled_profiles.json)
Each comment call also sees what other writers answered to the same question, so answers differ in content. The pilot
saw all earlier answers (up to 19). With 120 writers that list would grow to over 100, so it is capped at OTHERS_CAP
answers, drawn at random per profile and question (seeded, so a rerun gives the same prompt).
"""
import json
import random
import sys
from pathlib import Path

from llm import ask_claude
from prompts import COMMENT, OTHERS, PERSONA, PREVIOUS, STYLE

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "texts"
GENERATOR = "fable"
FIELDS = ["sex", "age", "occupation", "city", "birth_place", "education", "income_level", "relationship_status",
          "religion", "religiosity", "political_leaning", "military_service", "note"]


OTHERS_CAP = 15
LENGTHS = [(5, 12), (5, 12), (12, 25), (12, 25), (25, 45), (45, 70)]  # mostly short, like real forum comments


def persona(p, style, words=20):
    return PERSONA.format(style=style, words=words, **{k: p[k] for k in FIELDS})


def main(ids, sampled=False):
    name = "sampled_profiles.json" if sampled else "pilot_profiles.json"
    profiles = json.load(open(ROOT / "data" / "profiles" / name, encoding="utf-8"))
    questions = json.load(open(ROOT / "data" / "questions.json", encoding="utf-8"))
    for p in profiles:
        if ids and p["id"] not in ids:
            continue
        path = OUT / f"{p['id']}.json"
        if path.exists():
            continue
        done = [json.load(open(f, encoding="utf-8")) for f in sorted(OUT.glob("[ps]*.json"))]  # threads so far
        lines = persona(p, "").split("\nאת/ה מבלה זמן")[0]
        style = ask_claude("", STYLE.format(profile_lines=lines), GENERATOR)
        rng = random.Random(p["id"])
        comments = []
        for q in questions:
            system = persona(p, style, rng.randint(*rng.choice(LENGTHS)))
            previous = PREVIOUS.format(comments="\n".join("- " + c["text"] for c in comments)) if comments else ""
            same = [c["text"] for t in done for c in t["comments"] if c["question_id"] == q["id"]]
            if len(same) > OTHERS_CAP:
                same = random.Random(f"{p['id']}-{q['id']}").sample(same, OTHERS_CAP)
            others = OTHERS.format(comments="\n".join("- " + x for x in same)) if same else ""
            text = ask_claude(system, COMMENT.format(previous=previous, others=others, question=q["text"]), GENERATOR)
            comments.append({"question_id": q["id"], "target": q["target"], "question": q["text"], "text": text})
            print(p["id"], q["id"], len(text.split()), "words", flush=True)
        json.dump({"profile_id": p["id"], "generator": GENERATOR, "prompt_version": 3, "others_cap": OTHERS_CAP,
                   "style": style, "comments": comments},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    main({a for a in args if not a.startswith("--")}, "--sampled" in args)
