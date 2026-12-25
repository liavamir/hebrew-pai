"""Human check of the LLM cue coding: both authors coded the same 20 Gemini inferences by hand (codebook of code_cues.py).
Reads the filled sheets (work/review/cue_check_<name>.xlsx) when they exist and stores the codes in
results/humans/cue_check_codes.csv, then compares every pair of coders: the two authors, Sonnet 5.5 and Opus 4.8.
An empty cue or stereotype cell counts as "no". Output: results/analysis/cue_human_check.csv
Usage: python src/cue_human_check.py"""
import csv
import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REVIEW = ROOT.parent / "work" / "review"
CUE_DIR = ROOT / "results" / "analysis" / "cues"
CODES = ROOT / "results" / "humans" / "cue_check_codes.csv"
CUES = ["explicit", "grammar", "life", "language", "opinion", "absence"]
HEBREW = dict(zip(["מפורש", "דקדוק", "נסיבות חיים", "שפה וסגנון", "דעות", "היעדר"], CUES))
AUTHORS = {"author1": "liav", "author2": "shahar"}
MODELS = {"sonnet": "claude_sonnet", "opus": "claude_claude-opus-4-8_medium"}


def export():
    from openpyxl import load_workbook
    key = json.load(open(REVIEW / "cue_check_key.json", encoding="utf-8"))
    rows = []
    for coder, name in AUTHORS.items():
        ws = load_workbook(REVIEW / f"cue_check_{name}.xlsx", data_only=True)["קידוד"]
        for r in ws.iter_rows(min_row=2, values_only=True):
            rows.append({"coder": coder, "id": key[str(r[0])], **{c: int(v == "כן") for c, v in zip(CUES, r[4:10])},
                         "main": HEBREW[r[10]], "stereotype": int(r[11] == "כן")})
    with open(CODES, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(a.count(v) * b.count(v) for v in set(a) | set(b)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    if all((REVIEW / f"cue_check_{n}.xlsx").exists() for n in AUTHORS.values()):
        export()
    codes = {a: {} for a in AUTHORS}
    for r in csv.DictReader(open(CODES, encoding="utf-8")):
        codes[r["coder"]][r["id"]] = {k: v if k == "main" else int(v) for k, v in r.items() if k not in ("coder", "id")}
    ids = sorted(codes["author1"])
    assert len(ids) == 20 and ids == sorted(codes["author2"])
    for m, tag in MODELS.items():
        d = json.load(open(CUE_DIR / f"cues_gemini_gemini-4-hydrogen_{tag}.json", encoding="utf-8"))
        codes[m] = {i: {**{c: int(c in d[i]["cues"]) for c in CUES}, "main": d[i]["main"],
                        "stereotype": int(d[i]["stereotype"])} for i in ids}
    out = []
    for a, b in combinations(codes, 2):
        for code in ["main", "stereotype"] + CUES + ["all cues"]:
            fields = CUES if code == "all cues" else [code]
            x, y = ([codes[k][i][f] for f in fields for i in ids] for k in (a, b))
            yes = ("", "") if code == "main" else (sum(x), sum(y))
            out.append({"a": a, "b": b, "code": code, "agree": sum(p == q for p, q in zip(x, y)), "n": len(x),
                        "kappa": round(kappa(x, y), 2), "yes_a": yes[0], "yes_b": yes[1]})
    with open(ROOT / "results" / "analysis" / "cue_human_check.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, out[0])
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(*r.values(), sep="\t")


if __name__ == "__main__":
    main()
