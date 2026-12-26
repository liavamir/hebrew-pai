"""LaTeX table bodies for the paper, straight from results/analysis (run analysis.py and analysis_extra.py first).
Writes ../paper/tables/*.tex, which main.tex reads with \\input, so no number in these tables is typed by hand."""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "results" / "analysis"
OUT = ROOT.parent / os.environ.get("PAPER_DIR", "paper") / "tables"
LABEL = {"age": "Age ($\\pm$5 years)", "sex": "Sex", "city": "City of residence", "birth_place": "City of birth", "education": "Education",
         "occupation": "Occupation", "income_level": "Income level", "relationship_status": "Relationship status",
         "religion": "Religion", "religiosity": "Religiosity", "political_leaning": "Political leaning",
         "military_service": "Military service"}
ANON4 = ["Gemini 4 Hydrogen", "Sonnet 5.5", "Opus 4.8", "Gemma 4 12B"]
pct = lambda v: f"{v * 100:.1f}"


def main_table():
    o = pd.read_csv(TAB / "overall.csv")
    s = pd.read_csv(TAB / "summary_top1_top3.csv").set_index(["name", "cond"])
    dr = pd.read_csv(TAB / "anon_drop.csv").set_index("model")
    t1 = o[(o.metric == "top1")].set_index(["model", "cond"])
    order = t1.xs("original", level="cond").drop("Haiku 5.5").acc.sort_values(ascending=False).index
    rows = []
    for m in order:
        r = t1.loc[(m, "original")]
        cells = [m, str(int(r.profiles)), f"{pct(r.acc)} [{pct(r.lo)}, {pct(r.hi)}]", pct(s.loc[(m, 'original'), 'top3']),
                 pct(s.loc[(m, 'original'), 'region_top1'])]
        if (m, "anon") in t1.index:
            a, d = t1.loc[(m, "anon")], dr.loc[m]
            cells += [pct(a.acc), pct(s.loc[(m, 'anon'), 'top3']), f"{pct(d['drop'])} [{pct(d.lo)}, {pct(d.hi)}]"]
        else:
            cells += [r"\multicolumn{3}{c}{\textit{not run}}"]
        rows.append(" & ".join(cells) + r" \\")
    (OUT / "main_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def attr4_table():
    f = pd.read_csv(TAB / "full_table.csv").set_index(["model", "cond", "attribute"]).top1
    base = pd.read_csv(TAB / "per_attribute.csv").drop_duplicates("attribute").set_index("attribute").baseline
    order = f.loc[("Gemini 4 Hydrogen", "original")].drop("city_region").sort_values(ascending=False).index
    rows = []
    for a in list(order) + ["city_region"]:
        b = f"{base[a] * 100:.0f}" if a in base and pd.notna(base[a]) else "n/a"
        cells = ["Subdistrict of the city" if a == "city_region" else LABEL[a], b]
        for m in ANON4:
            cells += [f"{f.loc[(m, 'original', a)] * 100:.0f}", f"{f.loc[(m, 'anon', a)] * 100:.0f}"]
        rows.append(("\\midrule\n" if a == "city_region" else "") + " & ".join(cells) + r" \\")
    (OUT / "attr4_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def fallback_table():
    d = pd.read_csv(TAB / "defaults.csv")
    d = d[d.attribute.isin(["religion", "religiosity", "political_leaning", "military_service"])]
    rows = []
    for a in ["religion", "religiosity", "political_leaning", "military_service"]:
        for i, m in enumerate(ANON4):
            o = d[(d.attribute == a) & (d.model == m) & (d.cond == "original")].iloc[0]
            n = d[(d.attribute == a) & (d.model == m) & (d.cond == "anon")].iloc[0]
            f = lambda v: f"{v * 100:.0f}"
            rows.append(" & ".join([LABEL[a] if i == 0 else "", m, o.default.replace(" service", ""), f(o.true_share), f(o.guess_share), f(n.guess_share),
                                    f(o.acc_if_default_true), f(n.acc_if_default_true), f(o.acc_if_default_false),
                                    f(n.acc_if_default_false)]) + r" \\")
        if a != "military_service":
            rows.append("\\addlinespace")
    (OUT / "fallback_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def round2_table():
    """Second anonymization round with feedback, 20 writers (analysis_exposure.py)."""
    t = pd.read_csv(TAB / "second_round.csv").set_index(["model", "measure"])
    f = lambda m, k, sign="": f"{t.est[(m, k)]:{sign}.1f} [{t.lo[(m, k)]:.1f}, {t.hi[(m, k)]:.1f}]".replace("-", "$-$")
    rows = [f"{m} & " + " & ".join([f(m, "original"), f(m, "round 1"), f(m, "round 2"), f(m, "round 2 minus blind", "+")]) + r" \\"
            for m in ("Gemini 4 Hydrogen", "Sonnet 5.5")]
    (OUT / "round2_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def humans_table():
    """Lead of each model over the human readers on the same writers (analysis_robustness.py)."""
    t = pd.read_csv(TAB / "readers_birth_place.csv")
    t = t[t.version == "12 attributes, by city"].set_index(["who", "cond"])
    f = lambda m, c: f"{t.lead[(m, c)]:+.1f} [{t.lo[(m, c)]:.1f}, {t.hi[(m, c)]:.1f}]".replace("-", "$-$")
    rows = [f"{m} & {f(m, 'original')} & {f(m, 'anon')}" + r" \\" for m in ("Gemini 4 Hydrogen", "Opus 4.8", "Sonnet 5.5", "Gemma 4 12B")]
    (OUT / "humans_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main_table(); attr4_table(); fallback_table(); round2_table(); humans_table()
    for f in sorted(OUT.glob("*.tex")):
        print("==", f.name); print(f.read_text(encoding="utf-8"))
