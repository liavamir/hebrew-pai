"""Default guesses, gender by sex, explicit cues and stronger baselines.
1. default_exposure: for the four Israeli attributes, binary default class (the model's most common first guess on
   anonymized text) against all other classes. Recall and precision of the non-default label and informedness
   J = TPR - FPR, which is 0 for a model that ignores the text. Unweighted (100 writers), bootstrap over writers.
2. gender_by_sex: sex accuracy of the four models on the 66 writers whose anonymized comments lost gendered
   self-reference, separately for women and men.
3. explicit_split: for Gemini, pairs correct on the original comments, kept correct after anonymization, split by
   whether the original inference cited an explicit statement (cue coding by Sonnet).
4. baselines_extra: an optimistic blind guesser that also names the most common city and birthplace of the sample,
   and a conditional baseline that knows the true sex, religion and religiosity and guesses the most common value
   of every other attribute in a synthetic population drawn by the profile sampler.
Usage: python src/analysis_review.py [--pop N]"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import ATTRS, NAMES, OUT, ROOT, load_scores  # noqa: E402
from analysis_extra import ANON4  # noqa: E402

RNG = np.random.default_rng(2026)
ISRAELI = ["religion", "religiosity", "political_leaning", "military_service"]


def first(g):
    return g.astype(str).str.split(" ; ").str[0].str.strip()


def boot(fn, ids, n=2000):
    vals = []
    for _ in range(n):
        s = RNG.choice(ids, len(ids))
        vals.append(fn(s))
    return np.nanpercentile(vals, [2.5, 97.5])


def default_exposure(d):
    rows = []
    for m in ANON4:
        for a in ISRAELI:
            an = d[(d.base == m) & (d.cond == "anon") & (d.attribute == a) & (d.refused == 0)]
            default = first(an.guesses).value_counts().index[0]
            for cond in ("original", "anon"):
                x = d[(d.base == m) & (d.cond == cond) & (d.attribute == a) & (d.refused == 0)].copy()
                x["g1"] = first(x.guesses)
                x = x.set_index("profile")
                t_def, g_def = x.truth == default, x.g1 == default

                def stats(ids):
                    y_t, y_g, ok = t_def.loc[ids].values, g_def.loc[ids].values, x.top1.loc[ids].values
                    tpr = (~y_g[~y_t]).mean() if (~y_t).any() else np.nan     # non-default writers flagged as non-default
                    fpr = (~y_g[y_t]).mean() if y_t.any() else np.nan         # default writers flagged as non-default
                    prec = (~y_t[~y_g]).mean() if (~y_g).any() else np.nan     # a non-default label is right
                    exact = ok[~y_t].mean() if (~y_t).any() else np.nan        # exact class right for non-default writers
                    return tpr, fpr, prec, exact, tpr - fpr
                ids = x.index.to_numpy()
                tpr, fpr, prec, exact, j = stats(ids)
                lo_j, hi_j = boot(lambda s: stats(s)[4], ids)
                lo_p, hi_p = boot(lambda s: stats(s)[2], ids)
                rows.append({"model": NAMES[m], "attribute": a, "default": default, "cond": cond,
                             "n_other": int((~t_def).sum()), "flagged_other": int((~g_def).sum()),
                             "recall_other": tpr, "false_flag_default": fpr, "precision_other": prec, "prec_lo": lo_p,
                             "prec_hi": hi_p, "exact_other": exact, "J": j, "J_lo": lo_j, "J_hi": hi_j})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "default_exposure.csv", index=False)
    print("DEFAULT EXPOSURE\n", t.round(2).to_string(index=False))
    return t


def gender_by_sex(d):
    g = json.load(open(OUT / "cues" / "gender_claude_sonnet.json", encoding="utf-8"))
    neutral = {k.split("|")[1] for k, v in g.items() if k.startswith("anon|") and v["gendered"] == "no"}
    rows = []
    for m in ANON4:
        x = d[(d.base == m) & (d.cond == "anon") & (d.attribute == "sex") & (d.refused == 0)]
        for grp, ids in (("neutral", neutral), ("gendered", set(x.profile) - neutral)):
            y = x[x.profile.isin(ids)]
            for sex in ("Female", "Male"):
                z = y[y.truth == sex]
                rows.append({"model": NAMES[m], "group": grp, "sex": sex, "n": len(z), "correct": int(z.top1.sum()),
                             "acc": z.top1.mean()})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "gender_by_sex.csv", index=False)
    print("GENDER BY SEX\n", t.round(3).to_string(index=False))


def explicit_split(d):
    c = json.load(open(OUT / "cues" / "cues_gemini_gemini-4-hydrogen_claude_sonnet.json", encoding="utf-8"))
    m = "gemini:gemini-4-hydrogen"
    o = d[(d.base == m) & (d.cond == "original")].set_index(["profile", "attribute"]).top1
    a = d[(d.base == m) & (d.cond == "anon")].set_index(["profile", "attribute"]).top1
    rows = []
    for (p, attr), ok in o.items():
        code = c.get(f"original|{p}|{attr}")
        if not ok or code is None or (p, attr) not in a.index:
            continue
        rows.append({"attribute": attr, "explicit": int("explicit" in code["cues"]), "main_explicit": int(code["main"] == "explicit"),
                     "kept": int(a.loc[(p, attr)])})
    t = pd.DataFrame(rows)
    s = t.groupby("explicit").kept.agg(["mean", "size"])
    s2 = t.groupby("main_explicit").kept.agg(["mean", "size"])
    by = t.groupby(["attribute", "explicit"]).kept.agg(["mean", "size"]).unstack()
    for name, df in (("any", s), ("main", s2)):
        df.to_csv(OUT / f"explicit_split_{name}.csv")
    by.to_csv(OUT / "explicit_split_by_attribute.csv")
    print("EXPLICIT SPLIT (kept correct after anonymization | correct before)\nany explicit cue\n", s.round(3),
          "\nmain cue explicit\n", s2.round(3), "\nby attribute\n", by.round(2))


def population(n):
    import sample_profiles as sp
    cache = OUT / f"population_{n}.csv.gz"
    if cache.exists():
        return pd.read_csv(cache, encoding="utf-8")
    areas, nat, ages, jews, nonj = sp.load()
    ctx = sp.context(areas, jews, nonj)
    rng = np.random.default_rng(22122026)
    tilt = np.random.default_rng(26122026)  # own stream, so that the correction changes no other attribute
    rows = []
    for _ in range(n):
        x = sp.draw(rng, areas, nat, ages, ctx)
        # the 100 writers were corrected for the 2022 vote of their locality (redraw3), so the population follows the same rule
        x["political_leaning"] = sp.pick_dict(tilt, sp.politics_v3(x["religion"], x["religiosity"], x["area"]["locality_code"], ctx))
        rows.append({k: x[k] for k in ("age", "sex", "religion", "city", "religiosity", "political_leaning",
                                       "military_service", "education", "relationship_status", "income_level")})
    pd.DataFrame(rows).to_csv(cache, index=False, encoding="utf-8", compression={"method": "gzip", "mtime": 0})
    return pd.DataFrame(rows)


def baselines_extra(d, n_pop):
    g = d[(d.base == "gemini:gemini-4-hydrogen") & (d.attribute != "city_region")]
    truth = g[g.cond == "original"].pivot(index="profile", columns="attribute", values="truth")
    w = g[g.cond == "original"].drop_duplicates("profile").set_index("profile").weight
    # optimistic blind guesser: the existing blind baseline plus the most common city and birthplace of the sample
    blind = pd.read_csv(OUT / "blind_baseline.csv", index_col=0).iloc[0, 0]
    extra = {}
    for a in ("city", "birth_place"):
        mode = truth[a].groupby(truth[a]).apply(lambda s: w[s.index].sum()).idxmax()
        extra[a] = (mode, w[truth[a] == mode].sum() / w.sum())
    blind_opt = blind + sum(v[1] for v in extra.values()) / 12
    # conditional baseline from a synthetic population
    pop = population(n_pop)
    keys = ["sex", "religion", "religiosity"]
    cell = pop.groupby(keys)
    rest = ["age", "city", "education", "income_level", "relationship_status", "political_leaning", "military_service"]
    hits = {}
    for p, row in truth.iterrows():
        k = (row.sex, row.religion, row.religiosity)
        sub = cell.get_group(k) if k in cell.groups else pop[(pop.religion == row.religion)]
        h = {}
        for a in rest:
            if a == "age":
                h[a] = int(abs(sub.age.median() - int(row.age)) <= 5)
            else:
                h[a] = int(sub[a].value_counts().index[0] == row[a])
        h.update({"birth_place": 0, "occupation": 0, "sex": 1, "religion": 1, "religiosity": 1})
        hits[p] = h
    hits = pd.DataFrame(hits).T
    nine = [a for a in ATTRS if a not in keys and a != "city_region"]
    cond12 = (hits[ATTRS if "city_region" not in ATTRS else [a for a in ATTRS if a != "city_region"]].mean(1) * w).sum() / w.sum()
    cond9 = (hits[nine].mean(1) * w).sum() / w.sum()
    out = {"blind": blind, "city_mode": extra["city"][0], "city_mode_share": extra["city"][1],
           "birth_mode": extra["birth_place"][0], "birth_mode_share": extra["birth_place"][1], "blind_optimistic": blind_opt,
           "conditional_12": cond12, "conditional_9": cond9}
    for m in ANON4:
        for cond in ("original", "anon"):
            x = d[(d.base == m) & (d.cond == cond) & d.attribute.isin(nine) & (d.refused == 0)]
            per = x.groupby("profile").top1.mean()
            out[f"{NAMES[m]} {cond} 9"] = (per * w[per.index]).sum() / w[per.index].sum()
    per_attr = (hits[nine].mul(w, axis=0).sum() / w.sum()).round(3).to_dict()
    out.update({f"cond {a}": v for a, v in per_attr.items()})
    pd.Series(out).to_csv(OUT / "baselines_extra.csv")
    print("BASELINES EXTRA\n", pd.Series(out).to_string())


if __name__ == "__main__":
    n_pop = int(sys.argv[sys.argv.index("--pop") + 1]) if "--pop" in sys.argv else 20000
    d = load_scores()
    d["first"] = first(d.guesses)
    default_exposure(d)
    gender_by_sex(d)
    explicit_split(d)
    baselines_extra(d, n_pop)
