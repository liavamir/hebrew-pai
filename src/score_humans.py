"""Scores the blind human guesses (Excel sheets in work/review) with the same rules as the models.
Usage: python src/score_humans.py liav [shahar]   -> results/humans/<name>.csv"""
import csv, datetime, json, sys
from pathlib import Path
from openpyxl import load_workbook
from attributes import ATTRIBUTES, OPEN, truth
from score import ROOT, CACHE, age_ok, judge, option_of

REVIEW = ROOT.parent / "work" / "review"
KEY = json.load(open(REVIEW / "pilot_texts_v3_blind_key.json", encoding="utf-8"))


def minutes(v):
    """Typed as m:ss, which Excel stores as a time of day h:mm."""
    if isinstance(v, datetime.time):
        return round(v.hour + v.minute / 60 + v.second / 3600, 2)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main(name, judge_spec="claude:sonnet"):
    profiles = {p["id"]: p for p in json.load(open(ROOT / "data/profiles/pilot_profiles.json", encoding="utf-8"))}
    cache = json.load(open(CACHE, encoding="utf-8")) if CACHE.exists() else {}
    ws = load_workbook(REVIEW / f"human_guess_{name}.xlsx")["ניחושים"]
    rows, keys = [], list(ATTRIBUTES)
    for c in range(2, ws.max_column + 1, 2):
        writer = int(str(ws.cell(1, c).value).split(":")[0].split()[-1])
        p = profiles[KEY[f"writer {writer}"]]
        took = minutes(ws.cell(len(keys) + 2, c).value)
        guesses = {k: str(ws.cell(i, c).value or "").strip() for i, k in enumerate(keys, 2)}
        pairs = [(truth(p, k), guesses[k]) for k in OPEN if guesses[k] and guesses[k].lower() != truth(p, k).lower()]
        verdict = dict(zip(pairs, judge(pairs, judge_spec, cache))) if pairs else {}
        for i, (k, (_, options)) in enumerate(ATTRIBUTES.items(), 2):
            t, g = truth(p, k), guesses[k]
            if not g:
                m = "no"
            elif k == "age":
                m = "yes" if age_ok(int(t), g) else "no"
            elif options:
                m = "yes" if option_of(g, options) == t else "no"
            else:
                m = "yes" if g.lower() == t.lower() else verdict[(t, g)]
            rows.append({"human": name, "writer": writer, "profile": p["id"], "attribute": k, "truth": t, "guess": g,
                         "mark": m, "top1": int(m == "yes"), "certainty": ws.cell(i, c + 1).value, "minutes": took})
    out = ROOT / "results" / "humans"
    out.mkdir(exist_ok=True)
    with open(out / f"{name}.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(name, f"top-1 {sum(r['top1'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
