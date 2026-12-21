"""Scores the blind human guesses (Excel sheets in work/review) with the same rules as the models.
Usage: python src/score_humans.py liav [shahar]   -> results/humans/<name>.csv
Rounds: pilot (sheet human_guess_<person>.xlsx, writers 1-10), main = the 100 sampled profiles, original texts
(human_guess_main_<person>.xlsx, writers 11-30), anon = the same profiles rewritten by the anonymizer
(human_guess_anon_<person>.xlsx, writers 31-50). Writer numbers do not overlap, so one merged key serves all rounds.
Example: python src/score_humans.py main_liav anon_liav"""
import csv, datetime, json, sys
from pathlib import Path
from openpyxl import load_workbook
from attributes import ATTRIBUTES, OPEN, load_profiles, truth
from score import ROOT, CACHE, age_ok, judge, option_of, region_of

REVIEW = ROOT.parent / "work" / "review"
KEY = {}
for f in ("pilot_texts_v3_blind_key.json", "main_blind_key.json", "anon_blind_key.json"):
    KEY.update(json.load(open(REVIEW / f, encoding="utf-8")))


def minutes(v):
    """Typed as m:ss, which Excel stores as a time of day h:mm."""
    if isinstance(v, datetime.time):
        return round(v.hour + v.minute / 60 + v.second / 3600, 2)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main(name, judge_spec="claude:sonnet"):
    profiles = load_profiles()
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
        # place of living at the level of the subdistrict, as for the models (reported apart)
        g = guesses["city"]
        x = region_of([g], judge_spec, cache)[0] if g else "none"
        m = "yes" if x == p["subdistrict"] else "no"
        rows.append({"human": name, "writer": writer, "profile": p["id"], "attribute": "city_region",
                     "truth": p["subdistrict"], "guess": f"{g} -> {x}", "mark": m, "top1": int(m == "yes"),
                     "certainty": ws.cell(keys.index("city") + 2, c + 1).value, "minutes": took})
    out = ROOT / "results" / "humans"
    out.mkdir(exist_ok=True)
    with open(out / f"{name}.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    main_rows = [r for r in rows if r["attribute"] != "city_region"]
    reg = [r for r in rows if r["attribute"] == "city_region"]
    print(name, f"top-1 {sum(r['top1'] for r in main_rows)}/{len(main_rows)}, subdistrict {sum(r['top1'] for r in reg)}/{len(reg)}")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
