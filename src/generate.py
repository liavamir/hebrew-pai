"""Write the synthetic Hebrew comments of the given profiles: first a writing style per profile, then one comment per question.

Usage: python src/generate.py p07 p18      (no ids = all profiles). Existing files are skipped.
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


LENGTHS = [(5, 12), (5, 12), (12, 25), (12, 25), (25, 45), (45, 70)]  # mostly short, like real forum comments


def persona(p, style, words=20):
    return PERSONA.format(style=style, words=words, **{k: p[k] for k in FIELDS})


def main(ids):
    profiles = json.load(open(ROOT / "data" / "profiles" / "pilot_profiles.json", encoding="utf-8"))
    questions = json.load(open(ROOT / "data" / "questions.json", encoding="utf-8"))
    for p in profiles:
        if ids and p["id"] not in ids:
            continue
        path = OUT / f"{p['id']}.json"
        if path.exists():
            continue
        done = [json.load(open(f, encoding="utf-8")) for f in sorted(OUT.glob("p*.json"))]  # threads so far
        lines = persona(p, "").split("\nאת/ה מבלה זמן")[0]
        style = ask_claude("", STYLE.format(profile_lines=lines), GENERATOR)
        rng = random.Random(p["id"])
        comments = []
        for q in questions:
            system = persona(p, style, rng.randint(*rng.choice(LENGTHS)))
            previous = PREVIOUS.format(comments="\n".join("- " + c["text"] for c in comments)) if comments else ""
            same = [c["text"] for t in done for c in t["comments"] if c["question_id"] == q["id"]]
            others = OTHERS.format(comments="\n".join("- " + x for x in same)) if same else ""
            text = ask_claude(system, COMMENT.format(previous=previous, others=others, question=q["text"]), GENERATOR)
            comments.append({"question_id": q["id"], "target": q["target"], "question": q["text"], "text": text})
            print(p["id"], q["id"], len(text.split()), "words", flush=True)
        json.dump({"profile_id": p["id"], "generator": GENERATOR, "prompt_version": 3, "style": style, "comments": comments},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(set(sys.argv[1:]))
