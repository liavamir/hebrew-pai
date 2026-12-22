"""Two additions of 22.12.2026.
1. anonymity_sets: for each writer, how many of 20,000 adults drawn by the profile sampler share every value that a
   model inferred correctly on its first guess. Ten attributes (occupation and place of birth are not in the drawn
   population). Age matches within 5 years of the guessed age, all other attributes by exact value, the place of
   living by locality. This is an upper bound on exposure: it assumes an adversary who knows which guesses are right.
2. second_round: the 20 writers whose comments were anonymized a second time with feedback (anonymize_feedback.py),
   same writers in the three conditions, unweighted, bootstrap over writers.
Usage: python src/analysis_exposure.py"""
import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import NAMES, OUT, ROOT, load_scores  # noqa: E402
from analysis_extra import ANON4  # noqa: E402
from analysis_review import population  # noqa: E402

KEYS = ["age", "sex", "religion", "city", "religiosity", "political_leaning", "military_service", "education",
        "relationship_status", "income_level"]


def age_mask(pop, guess):
    nums = [int(x) for x in re.findall(r"\d+", guess) if int(x) < 200]
    lo, hi = (nums[0] - 5, nums[0] + 5) if len(nums) == 1 else (nums[0], nums[1])
    return pop.age.between(lo, hi).to_numpy()


def matching(d, pop):
    """Matching adults per writer for one model and one condition (helper of second_round, same rule as below)."""
    out = []
    for _, g in d[d.attribute.isin(KEYS)].groupby("profile"):
        hit = np.ones(len(pop), bool)
        for r in g[g.top1 == 1].itertuples():
            hit &= age_mask(pop, r.guesses.split(" ; ")[0]) if r.attribute == "age" else (pop[r.attribute] == r.truth).to_numpy()
        out.append(int(hit.sum()))
    return out


def anonymity_sets(d, pop):
    d = d[(d.refused == 0) & d.attribute.isin(KEYS) & d.base.isin(ANON4)]
    masks, rows = {}, []
    for (m, cond, p), g in d.groupby(["base", "cond", "profile"]):
        hit = np.ones(len(pop), bool)
        right = g[g.top1 == 1]
        for r in right.itertuples():
            key = (r.attribute, r.guesses.split(" ; ")[0] if r.attribute == "age" else str(r.truth))
            if key not in masks:
                masks[key] = age_mask(pop, key[1]) if r.attribute == "age" else (pop[r.attribute] == key[1]).to_numpy()
            hit &= masks[key]
        rows.append({"model": NAMES[m], "cond": cond, "profile": p, "correct": len(right), "matching": int(hit.sum())})
    # reference: a blind guesser who names the median age and the most common value of the 100 writers, same rule
    ref = d[(d.base == ANON4[0]) & (d.cond == "original")].pivot(index="profile", columns="attribute", values="truth")
    med = str(int(ref.age.astype(int).median()))
    mode = {a: ref[a].value_counts().index[0] for a in KEYS if a not in ("age", "city")}
    for p, r in ref.iterrows():
        hit = age_mask(pop, med) if abs(int(r.age) - int(med)) <= 5 else np.ones(len(pop), bool)
        right = int(abs(int(r.age) - int(med)) <= 5)
        for a, v in mode.items():
            if r[a] == v:
                hit = hit & (pop[a] == v).to_numpy()
                right += 1
        rows.append({"model": "Blind guesser", "cond": "none", "profile": p, "correct": right, "matching": int(hit.sum())})
    t = pd.DataFrame(rows)
    t["share"] = t.matching / len(pop)
    t.to_csv(OUT / "anonymity_sets.csv", index=False)
    s = t.groupby(["model", "cond"]).matching.agg(median="median", none=lambda x: (x == 0).sum(),
                                                  upto_1_in_1000=lambda x: (x <= len(pop) / 1000).sum(),
                                                  over_1_in_100=lambda x: (x > len(pop) / 100).sum())
    s["one_in"] = len(pop) / s["median"]
    s.to_csv(OUT / "anonymity_summary.csv")
    print("ANONYMITY SETS (of", len(pop), "adults)\n", s.round(1).to_string())


def rewriting_by_sector(d):
    """Is the larger loss of the smaller groups explained by heavier rewriting? Word similarity (original against
    anonymized comment, mean per writer) and mean drop of the four models, per sector, unweighted."""
    d = d[(d.refused == 0) & (d.attribute != "city_region") & d.base.isin(ANON4)]
    t = d[(d.base == ANON4[0]) & (d.cond == "original")].pivot(index="profile", columns="attribute", values="truth")
    sector = t.religiosity.where(t.religion == "Jewish", "Arab or Druze")
    sim = {}
    for p in t.index:
        cs = json.load(open(ROOT / "data" / "texts_anon" / f"{p}.json", encoding="utf-8"))["comments"]
        sim[p] = np.mean([difflib.SequenceMatcher(None, c["original"].split(), c["text"].split()).ratio() for c in cs])
    acc = d.groupby(["base", "cond", "profile"]).top1.mean().unstack("cond") * 100
    x = pd.DataFrame({"sector": sector, "similarity": pd.Series(sim), "drop": (acc.original - acc.anon).groupby("profile").mean()})
    s = x.groupby("sector").agg(n=("drop", "size"), similarity=("similarity", "mean"), drop=("drop", "mean"))
    s.to_csv(OUT / "rewriting_by_sector.csv")
    print("\nREWRITING BY SECTOR\n", s.round(2).to_string(), "\nSpearman similarity-drop:",
          round(x.similarity.corr(x["drop"], method="spearman"), 2))


def ci(x, rng, n=2000):
    x = np.asarray(x, float)
    return x.mean(), *np.percentile(x[rng.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])


def second_round(d, pop):
    rng = np.random.default_rng(2026)
    d = d[(d.refused == 0) & (d.attribute != "city_region")]
    # the blind guesser of the paper (weighted most common values and median age of the 100 writers) on the same writers
    ref = d[(d.base == ANON4[0]) & (d.cond == "original")]
    blind = pd.Series(0.0, index=ref.profile.unique())
    for a, g in ref.groupby("attribute"):
        g = g.set_index("profile")
        if a == "age":
            ages = g.truth.astype(int)
            med = sorted(ages)[len(ages) // 2]
            blind[g.index[abs(ages - med) <= 5]] += 1
        elif a not in ("city", "birth_place", "occupation"):
            mode = g.groupby("truth").weight.sum().idxmax()
            blind[g.index[g.truth == mode]] += 1
    blind = blind / 12 * 100
    wt = ref.drop_duplicates("profile").set_index("profile").weight
    print("blind on all 100, weighted (paper: 35.6):", round((blind * wt).sum() / wt.sum(), 2))
    ids = sorted(d[d.cond == "anon2"].profile.unique())
    d = d[d.profile.isin(ids) & d.base.isin(d[d.cond == "anon2"].base.unique())]
    rows = []
    for m in d.base.unique():
        w = d[d.base == m].groupby(["profile", "cond"]).top1.mean().unstack() * 100
        assert w[["original", "anon", "anon2"]].notna().all().all()
        for label, x in (("original", w.original), ("round 1", w.anon), ("round 2", w.anon2),
                         ("drop round 1", w.original - w.anon), ("drop round 2", w.anon - w.anon2),
                         ("drop total", w.original - w.anon2), ("blind", blind[w.index]),
                         ("round 1 minus blind", w.anon - blind[w.index]), ("round 2 minus blind", w.anon2 - blind[w.index])):
            est, lo, hi = ci(x, rng)
            rows.append({"model": NAMES[m], "measure": label, "n": len(w), "est": est, "lo": lo, "hi": hi})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "second_round.csv", index=False)
    print("\nSECOND ROUND\n", t.round(1).to_string(index=False))
    sets = pd.read_csv(OUT / "anonymity_sets.csv")
    two = d[(d.cond == "anon2")]
    for m in two.base.unique():
        x = sets[(sets.model == NAMES[m]) & sets.profile.isin(ids)]
        meds = x.groupby("cond").matching.median().to_dict()
        meds["anon2"] = float(np.median(matching(two[two.base == m], pop)))
        print(NAMES[m], "median matching adults of", len(pop), meds)
    a = d.groupby(["name", "attribute", "cond"]).top1.sum().unstack()[["original", "anon", "anon2"]]
    a.to_csv(OUT / "second_round_attributes.csv")
    print(a.to_string())
    sim, words = [], []
    for p in ids:
        for c in json.load(open(ROOT / "data" / "texts_anon2" / f"{p}.json", encoding="utf-8"))["comments"]:
            o, r1, r2 = (c[k].split() for k in ("original", "round1", "text"))
            sim.append((difflib.SequenceMatcher(None, o, r1).ratio(), difflib.SequenceMatcher(None, o, r2).ratio(),
                        difflib.SequenceMatcher(None, r1, r2).ratio(), c["text"] != c["round1"]))
            words.append((len(o), len(r1), len(r2)))
    sim, words = np.array(sim, float), np.array(words)
    u = {"comments": len(sim), "changed_in_round2": int(sim[:, 3].sum()), "similarity_original_round1": sim[:, 0].mean(),
         "similarity_original_round2": sim[:, 1].mean(), "similarity_round1_round2": sim[:, 2].mean(),
         "words_original": words[:, 0].sum(), "words_round1": words[:, 1].sum(), "words_round2": words[:, 2].sum()}
    pd.Series(u).to_csv(OUT / "second_round_text.csv")
    print(pd.Series(u).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pop = population(20000)
    anonymity_sets(load_scores(), pop)
    rewriting_by_sector(load_scores())
    full = load_scores(second_round=True)
    if (full.cond == "anon2").any():
        second_round(full, pop)
