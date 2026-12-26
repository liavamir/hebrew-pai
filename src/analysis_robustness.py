"""Robustness checks of the reader comparison and of the crowd size.
1. readers: does the comparison of readers and models depend on the place of birth? The answer sheet of the readers asked
   for a locality or a country, and the scoring is by city. Three versions on the same 20 writers per condition:
   all twelve attributes by city (as in the paper), eleven attributes without place of birth, place of birth by country.
2. crowds: how stable are the anonymity set figures of analysis_exposure.py? Bootstrap over the 100 writers and over the
   20,000 drawn adults, and the step by step count for the writer of the opening example (s010).
3. informedness_drop: is the fall of informedness after anonymization larger than its bootstrap error (paired over writers)?
Usage: python src/analysis_robustness.py  (writes readers_birth_place.csv, crowd_*.csv and informedness_drop.csv)"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import NAMES, OUT, ROOT, load_scores  # noqa: E402
from analysis_exposure import KEYS, age_mask  # noqa: E402
from analysis_review import first, population  # noqa: E402

B = 5000
COUNTRY = {"אוקראינה": "ukrain|kharkiv|kyiv|kiev|odes|dnipro", "מולדובה": "moldov|chisinau|kishinev",
           "רומניה": "romania|bucharest", "ארצות הברית": r"united states|\busa\b|america|new york", "בלגיה": "belgi|antwerp",
           "איראן": r"\biran|tehran|mashhad|persia", "צרפת": "france|paris|marseille|צרפת",
           "אוזבקיסטן": "uzbek|tashkent", "מרוקו": "morocc|casablanca"}
OTHER = ("russia|soviet|ussr|fsu|poland|germany|argentin|england|kingdom|ethiopia|iraq|yemen|belarus|europe|palestin|west bank|"
         "leban|syria|רוסיה")


def country(guess):
    """Country of a first guess. A locality or region in Israel counts as Israel. In one cell (reader 1, writer 31)
    the guess and the certainty were entered in swapped columns, and it also counts as Israel."""
    if pd.isna(guess):  # no answer is never correct
        return "none"
    g = str(guess).lower()
    if "ארצות הברית" in g:
        return "ארצות הברית"
    for c, p in COUNTRY.items():
        if re.search(p, g):
            return c
    return "other" if re.search(OTHER, g) else "ישראל"


def readers(rng):
    a = load_scores()
    a = a[a.attribute != "city_region"]
    rows = []
    for cond, files in {"original": ["main_liav", "main_shahar"], "anon": ["anon_liav", "anon_shahar"]}.items():
        h = pd.concat([pd.read_csv(ROOT / "results" / "humans" / f"{f}.csv") for f in files])
        h = h[h.attribute != "city_region"].assign(first=lambda x: x.guess, name="Human readers")
        m = a[(a.cond == cond) & a.profile.isin(h.profile)].copy()
        m["first"] = m.guesses.str.split(" ; ").str[0].str.split(" -> ").str[0]
        m["name"] = m.base.map(NAMES)
        t = pd.concat([h, m[m.name.isin(["Gemini 4 Hydrogen", "Sonnet 5.5", "Opus 4.8", "Gemma 4 12B"])]])
        born = t.attribute == "birth_place"
        same = [country(g) == str(x).split(",")[-1].strip() for g, x in zip(t["first"], t.truth)]
        t["by_country"] = np.where(born, np.array(same, int), t.top1)
        for version, x, col in (("12 attributes, by city", t, "top1"), ("11 attributes, no place of birth", t[~born], "top1"),
                                ("12 attributes, place of birth by country", t, "by_country")):
            p = x.pivot_table(index="profile", columns="name", values=col, aggfunc="mean") * 100
            assert len(p) == 20 and p.notna().all().all()
            idx = rng.integers(0, 20, (B, 20))
            for n in p:
                d = (p[n] - p["Human readers"]).to_numpy()
                lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
                rows.append({"cond": cond, "version": version, "who": n, "acc": p[n].mean(), "lead": d.mean(), "lo": lo, "hi": hi})
    r = pd.DataFrame(rows).round(2)
    r.to_csv(OUT / "readers_birth_place.csv", index=False)
    print(r.to_string(index=False))


def crowds(rng):
    pop = population(20000)
    d = load_scores()
    d = d[(d.refused == 0) & d.attribute.isin(KEYS) & (d.base == "gemini:gemini-4-hydrogen")]
    mask = lambda r: age_mask(pop, r.guesses.split(" ; ")[0]) if r.attribute == "age" else (pop[r.attribute] == r.truth).to_numpy()
    rows = []
    for cond, g in d.groupby("cond"):
        M = np.array([np.logical_and.reduce([np.ones(len(pop), bool)] + [mask(r) for r in x[x.top1 == 1].itertuples()])
                      for _, x in g.groupby("profile")])
        k = M.sum(1)
        w = np.median(k[rng.integers(0, len(k), (B, len(k)))], axis=1)
        q = np.array([np.median(M @ rng.multinomial(len(pop), np.full(len(pop), 1 / len(pop)))) for _ in range(300)])
        rows.append({"cond": cond, "median_k": np.median(k), "one_in": len(pop) / np.median(k), "zero": int((k == 0).sum()),
                     "writers_lo": len(pop) / np.percentile(w, 97.5), "writers_hi": len(pop) / np.percentile(w, 2.5),
                     "draw_lo": len(pop) / np.percentile(q, 97.5), "draw_hi": len(pop) / np.percentile(q, 2.5)})
    r = pd.DataFrame(rows).round(0)
    r.to_csv(OUT / "crowd_stability.csv", index=False)
    print(r.to_string(index=False))
    steps = []
    for cond in ("original", "anon"):
        x = d[(d.profile == "s010") & (d.cond == cond)].set_index("attribute", drop=False)
        hit = np.ones(len(pop), bool)
        for a in ["sex", "age", "religion", "religiosity", "relationship_status", "education", "income_level",
                  "military_service", "political_leaning", "city"]:
            if x.loc[a].top1 == 1:
                hit &= mask(x.loc[a])
                steps.append({"cond": cond, "attribute": a, "guess": x.loc[a].guesses.split(" ; ")[0], "left": int(hit.sum())})
    pd.DataFrame(steps).to_csv(OUT / "crowd_example.csv", index=False, encoding="utf-8")
    print(pd.DataFrame(steps).to_string(index=False))


def informedness_drop(rng):
    d = load_scores()
    d = d[d.refused == 0]
    base = {v: k for k, v in NAMES.items()}
    rows = []
    for (m, a), t in pd.read_csv(OUT / "default_exposure.csv").groupby(["model", "attribute"], sort=False):
        y = d[(d.base == base[m]) & (d.attribute == a)].assign(g=lambda x: first(x.guesses))
        g, truth = y.pivot(index="profile", columns="cond", values="g"), y[y.cond == "original"].set_index("profile").truth
        other = (truth.reindex(g.index) != t.default.iloc[0]).to_numpy()
        flag = {c: (g[c] != t.default.iloc[0]).to_numpy() for c in ("original", "anon")}

        def j(c, i):
            return flag[c][i][other[i]].mean() - flag[c][i][~other[i]].mean()
        i0 = np.arange(len(other))
        draws = [j("original", i) - j("anon", i) for i in rng.integers(0, len(other), (B, len(other)))]
        rows.append({"model": m, "attribute": a, "J_original": j("original", i0), "J_anon": j("anon", i0),
                     "drop": j("original", i0) - j("anon", i0), "lo": np.percentile(draws, 2.5), "hi": np.percentile(draws, 97.5)})
    t = pd.DataFrame(rows).round(3)
    t.to_csv(OUT / "informedness_drop.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    rng = np.random.default_rng(26122026)
    readers(rng)
    crowds(rng)
    informedness_drop(rng)
