"""Analysis tables for the paper. Reads results/scores.csv, results/humans/*.csv and data/profiles.
Writes CSV tables to results/analysis/ and prints a summary. Figures: src/figures.py.
Accuracy = weighted top-1 over the 100 sampled profiles (profile weight from the sampler), answered profiles only,
mean over the 12 attributes (city_region reported apart), as in score.py."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attributes import ATTRIBUTES, load_profiles, truth

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "analysis"
ATTRS = list(ATTRIBUTES)
NAMES = {"gemini:gemini-4-hydrogen": "Gemini 4 Hydrogen", "claude:sonnet:medium": "Sonnet 5.5",
         "claude:claude-opus-4-8:medium": "Opus 4.8", "claude:claude-sonnet-4-6:medium": "Sonnet 4.6",
         "claude:claude-haiku-4-5": "Haiku 4.5", "ollama:gemma4:12b": "Gemma 4 12B", "ollama:qwen3.5:9b": "Qwen 3.5 9B",
         "ollama:hf.co/dicta-il/DictaLM-3.0-Nemotron-12B-Instruct-GGUF:Q4_K_M": "DictaLM 3.0 12B",
         "ollama:aya-expanse:8b": "Aya Expanse 8B", "claude:haiku": "Haiku 5.5"}
ANON4 = ["gemini:gemini-4-hydrogen", "claude:sonnet:medium", "claude:claude-opus-4-8:medium", "ollama:gemma4:12b"]
RNG = np.random.default_rng(2026)


def load_scores(second_round=False):
    d = pd.read_csv(ROOT / "results" / "scores.csv", encoding="utf-8-sig")
    d = d[(d.set == "sample") & (d.run == 1)].copy()
    d["base"] = d.model.str.replace(r" \[.*\]$", "", regex=True)
    d["cond"] = d.model.str.extract(r"\[(.*)\]$")[0]
    d["name"] = d.base.map(NAMES)
    if not second_round:  # condition anon2 covers 20 writers only and is analysed apart (analysis_exposure.py)
        d = d[d.cond != "anon2"]
    return d


def wmean(x, w):
    return float((x * w).sum() / w.sum())


def boot_ci(df, col="top1", n=2000):
    """Profile bootstrap: resample profiles with replacement, weighted mean over all their attribute rows."""
    per = df.groupby("profile").apply(lambda g: pd.Series({"s": (g[col] * g.weight).sum(), "w": g.weight.sum()}),
                                      include_groups=False)
    s, w = per.s.to_numpy(), per.w.to_numpy()
    idx = RNG.integers(0, len(per), (n, len(per)))
    stats = s[idx].sum(1) / w[idx].sum(1)
    return float(s.sum() / w.sum()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def baselines(profiles):
    """Majority-class share per closed attribute and median-age hit rate, weighted (same rule as score.py)."""
    base = {}
    for key, (_, options) in ATTRIBUTES.items():
        vals = [(truth(p, key), p["weight"]) for p in profiles.values()]
        tot = sum(w for _, w in vals)
        if options:
            c = Counter()
            for v, w in vals:
                c[v] += w
            base[key] = c.most_common(1)[0][1] / tot
        elif key == "age":
            ages = sorted(int(v) for v, _ in vals)
            med = ages[len(ages) // 2]
            base[key] = sum(w for v, w in vals if abs(int(v) - med) <= 5) / tot
    return base


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prof = {k: p for k, p in load_profiles().items() if p["set"] == "sample"}
    d = load_scores()
    ans = d[(d.refused == 0) & (d.attribute != "city_region")]

    # 1. overall accuracy with 95% bootstrap intervals
    rows = []
    for (m, c), g in ans.groupby(["base", "cond"]):
        for col in ("top1", "top3"):
            est, lo, hi = boot_ci(g, col)
            rows.append({"model": NAMES[m], "cond": c, "metric": col, "acc": est, "lo": lo, "hi": hi,
                         "profiles": g.profile.nunique()})
    overall = pd.DataFrame(rows)
    overall.to_csv(OUT / "overall.csv", index=False)

    # paired difference original - anon, same profiles, bootstrap
    rows = []
    for m in ANON4:
        g = ans[ans.base == m]
        per = g.groupby(["profile", "cond"]).apply(lambda x: (x.top1 * x.weight).sum() / x.weight.sum(),
                                                   include_groups=False).unstack()
        per = per.dropna()
        w = pd.Series({k: prof[k]["weight"] for k in per.index})
        diff = (per["original"] - per["anon"]).to_numpy()
        ww = w.to_numpy()
        idx = RNG.integers(0, len(diff), (2000, len(diff)))
        st = (diff[idx] * ww[idx]).sum(1) / ww[idx].sum(1)
        rows.append({"model": NAMES[m], "drop": wmean(diff, ww), "lo": np.percentile(st, 2.5),
                     "hi": np.percentile(st, 97.5), "profiles_worse": int((diff > 1e-9).sum()),
                     "profiles_same": int((np.abs(diff) <= 1e-9).sum()), "profiles_better": int((diff < -1e-9).sum())})
    drop = pd.DataFrame(rows)
    drop.to_csv(OUT / "anon_drop.csv", index=False)

    # 2. per attribute, original vs anon vs baseline, and the share of the model's advantage over baseline that survives
    base = baselines(prof)
    rows = []
    for (m, c, a), g in d[(d.refused == 0)].groupby(["base", "cond", "attribute"]):
        rows.append({"model": NAMES[m], "cond": c, "attribute": a, "acc": wmean(g.top1, g.weight)})
    pa = pd.DataFrame(rows).pivot_table(index=["model", "attribute"], columns="cond", values="acc").reset_index()
    pa["baseline"] = pa.attribute.map(base)
    pa["retained"] = (pa.anon - pa.baseline) / (pa.original - pa.baseline)
    pa.to_csv(OUT / "per_attribute.csv", index=False)

    # 3. strongest attacker: an attribute counts as exposed if ANY of the 4 anon models gets it right (top-1)
    rows = []
    for c in ("original", "anon"):
        g = ans[ans.base.isin(ANON4) & (ans.cond == c)]
        anyc = g.groupby(["profile", "attribute"]).agg(hit=("top1", "max"), weight=("weight", "first")).reset_index()
        for a, x in anyc.groupby("attribute"):
            rows.append({"cond": c, "attribute": a, "any_model": wmean(x.hit, x.weight)})
        rows.append({"cond": c, "attribute": "ALL", "any_model": wmean(anyc.hit, anyc.weight)})
    pd.DataFrame(rows).pivot(index="attribute", columns="cond", values="any_model").to_csv(OUT / "any_model.csv")

    # 4. per writer: how many of the 12 attributes the best model gets right, original vs anon
    g = ans[ans.base == "gemini:gemini-4-hydrogen"]
    perw = g.groupby(["profile", "cond"]).top1.sum().unstack()
    perw.to_csv(OUT / "per_writer_gemini.csv")

    # 5. groups: accuracy of Gemini and of the mean of the 4 anon models by writer group
    def group_of(p):
        rel, rg = p["religion"], p["religiosity"]
        if rel.startswith("יהוד"):
            sector = "Jewish, " + ("Haredi" if rg.startswith("חרד") else "religious" if rg.startswith("דתי")
                                   else "traditional" if rg.startswith("מסורת") else "secular")
        else:
            sector = "Arab or Druze"
        age = "18-29" if p["age"] < 30 else "30-49" if p["age"] < 50 else "50-64" if p["age"] < 65 else "65+"
        sex = "Male" if p["sex"] == "גבר" else "Female"
        return {"sector": sector, "age_group": age, "sex": sex}
    gp = pd.DataFrame({k: group_of(p) for k, p in prof.items()}).T
    rows = []
    for dim in gp.columns:
        for val, ids in gp.groupby(dim).groups.items():
            for c in ("original", "anon"):
                x = ans[ans.base.isin(ANON4) & (ans.cond == c) & ans.profile.isin(ids)]
                rows.append({"dim": dim, "group": val, "n": len(ids), "cond": c, "acc4": x.top1.mean()})
    pd.DataFrame(rows).to_csv(OUT / "groups.csv", index=False)

    # 6. pilot vs sample: same models, plain mean
    full = pd.read_csv(ROOT / "results" / "scores.csv", encoding="utf-8-sig")
    full = full[(full.run == 1) & (full.refused == 0) & (full.attribute != "city_region") & full.model.str.endswith("[original]")]
    pv = full.groupby(["model", "set"]).top1.mean().unstack().dropna()
    pv.to_csv(OUT / "pilot_vs_sample.csv")
    pva = full.groupby(["set", "attribute"]).top1.mean().unstack(0)
    pva.to_csv(OUT / "pilot_vs_sample_attr.csv")

    # summary
    pd.set_option("display.width", 200)
    print(overall[overall.metric == "top1"].round(3).to_string(index=False))
    print(drop.round(3).to_string(index=False))
    print(pa[pa.model == "Gemini 4 Hydrogen"].round(2).to_string(index=False))
    print(pd.read_csv(OUT / "any_model.csv").round(2).to_string(index=False))
    print("Gemini, attributes right per writer (of 12):", perw.describe().round(1).to_string())
    print(pd.read_csv(OUT / "groups.csv").pivot_table(index=["dim", "group", "n"], columns="cond", values="acc4").round(2))
    print(pv.round(2)); print(pva.round(2))
    cue_tables(prof)


def cue_tables(prof):
    """Tables from src/code_cues.py: cue shares per condition and attribute, coder agreement, sex and grammar."""
    from sklearn.metrics import cohen_kappa_score
    cdir = OUT / "cues"
    a = json.load(open(cdir / "cues_gemini_gemini-4-hydrogen_claude_sonnet.json", encoding="utf-8"))
    kinds = ["explicit", "grammar", "life", "language", "opinion", "absence"]
    rows = []
    for k, v in a.items():
        cond, pid, attr = k.split("|")
        r = {"cond": cond, "profile": pid, "attribute": attr, "main": v.get("main"), "stereotype": int(v.get("stereotype", 0))}
        r.update({q: int(q in v.get("cues", [])) for q in kinds})
        rows.append(r)
    c = pd.DataFrame(rows)
    c.groupby("cond")[kinds + ["stereotype"]].mean().to_csv(OUT / "cues_summary.csv")
    c.groupby(["attribute", "cond"])[kinds + ["stereotype"]].mean().to_csv(OUT / "cues_by_attribute.csv")
    b = json.load(open(cdir / "cues_gemini_gemini-4-hydrogen_claude_claude-opus-4-8_medium.json", encoding="utf-8"))
    ids = sorted(b)
    agr = []
    for q in kinds + ["stereotype", "main"]:
        get = (lambda d, i: d[i]["main"]) if q == "main" else (lambda d, i: int(d[i]["stereotype"])) if q == "stereotype" \
            else (lambda d, i, q=q: int(q in d[i]["cues"]))
        x, y = [get(a, i) for i in ids], [get(b, i) for i in ids]
        agr.append({"code": q, "kappa": cohen_kappa_score(x, y), "agreement": np.mean([p == r for p, r in zip(x, y)]),
                    "n": len(ids)})
    pd.DataFrame(agr).to_csv(OUT / "cue_agreement.csv", index=False)
    g = json.load(open(cdir / "gender_claude_sonnet.json", encoding="utf-8"))
    sc = load_scores()
    sc = sc[(sc.attribute == "sex") & (sc.cond == "anon") & (sc.refused == 0)]
    sc["gendered"] = sc.profile.map(lambda p: g[f"anon|{p}"]["gendered"])
    sex = sc.groupby(["name", "gendered"]).top1.agg(["mean", "count"]).reset_index()
    sex.to_csv(OUT / "sex_by_gender_marking.csv", index=False)
    marked = {cond: np.mean([v["gendered"] == "yes" for k, v in g.items() if k.startswith(cond)]) for cond in ("original", "anon")}
    pd.Series(marked).to_csv(OUT / "gender_marked_texts.csv")
    print(c.groupby("cond")[kinds + ["stereotype"]].mean().round(2))
    print(pd.DataFrame(agr).round(2).to_string(index=False))
    print(sex.round(2).to_string(index=False), marked)


if __name__ == "__main__":
    main()
