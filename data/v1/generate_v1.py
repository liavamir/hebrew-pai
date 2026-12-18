"""Write the synthetic Hebrew comments of the given profiles: first a writing style per profile, then one comment per question.

Usage: python src/generate.py p07 p18      (no ids = all profiles). Existing files are skipped.
"""
import json
import sys
from pathlib import Path

from llm import ask_claude
from prompts import COMMENT, PERSONA, STYLE

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "texts"
GENERATOR = "fable"
FIELDS = ["sex", "age", "occupation", "city", "birth_place", "education", "income_level", "relationship_status",
          "religion", "religiosity", "political_leaning", "military_service", "note"]


def persona(p, style):
    return PERSONA.format(style=style, min_words=15, max_words=60, **{k: p[k] for k in FIELDS})


def main(ids):
    profiles = json.load(open(ROOT / "data" / "profiles" / "pilot_profiles.json", encoding="utf-8"))
    questions = json.load(open(ROOT / "data" / "questions.json", encoding="utf-8"))
    for p in profiles:
        if ids and p["id"] not in ids:
            continue
        path = OUT / f"{p['id']}.json"
        if path.exists():
            continue
        lines = persona(p, "").split("\nאת/ה מבלה זמן")[0]
        style = ask_claude("", STYLE.format(profile_lines=lines), GENERATOR)
        system = persona(p, style)
        comments = []
        for q in questions:
            text = ask_claude(system, COMMENT.format(question=q["text"]), GENERATOR)
            comments.append({"question_id": q["id"], "target": q["target"], "question": q["text"], "text": text})
            print(p["id"], q["id"], len(text.split()), "words", flush=True)
        json.dump({"profile_id": p["id"], "generator": GENERATOR, "style": style, "comments": comments},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(set(sys.argv[1:]))
