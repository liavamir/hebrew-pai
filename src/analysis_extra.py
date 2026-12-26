"""Extra tables for the paper: corpus statistics, sample composition, attack cost, model comparisons, human readers.
Run after src/analysis.py. Writes to results/analysis/ and prints everything."""
import difflib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import ANON4, NAMES, OUT, ROOT, RNG, load_scores, wmean
from attributes import ATTRIBUTES, load_profiles

pd.set_option("display.width", 220)


def corpus():
    rows = []
    for f in sorted((ROOT / "data" / "texts_anon").glob("s*.json")):
        d = json.load(open(f, encoding="utf-8"))
        for c in d["comments"]:
            o, a = c["original"], c["text"]
            rows.append({"profile": f.stem, "w_orig": len(o.split()), "w_anon": len(a.split()), "c_orig": len(o),
                         "changed": int(o.strip() != a.strip()),
                         "sim": difflib.SequenceMatcher(None, o.split(), a.split()).ratio()})
    c = pd.DataFrame(rows)
    per = c.groupby("profile")[["w_orig", "w_anon"]].sum()
    out = {"comments": len(c), "words_orig": int(c.w_orig.sum()), "words_anon": int(c.w_anon.sum()),
           "median_words": float(c.w_orig.median()), "min_words": int(c.w_orig.min()), "max_words": int(c.w_orig.max()),
           "mean_chars": float(c.c_orig.mean()), "changed": int(c.changed.sum()),
           "token_similarity_mean": float(c.sim.mean()), "token_similarity_changed": float(c[c.changed == 1].sim.mean()),
           "words_per_writer_orig": float(per.w_orig.mean()), "words_per_writer_anon": float(per.w_anon.mean())}
    pd.Series(out).to_csv(OUT / "corpus.csv")
    print("CORPUS", out)


def composition(prof):
    p = pd.DataFrame(prof).T
    p["w"] = p.weight.astype(float)
    grp = lambda r: ("Jewish" if r.religion.startswith("יהוד") else "Muslim" if r.religion.startswith("מוסלמ")
                     else "Christian" if r.religion.startswith("נוצר") else "Druze")
    p["group"] = p.apply(grp, axis=1)
    t = p.groupby("group").agg(n=("id", "count"), weight=("w", "first"), wshare=("w", "sum"))
    t["wshare"] /= p.w.sum()
    t.to_csv(OUT / "composition.csv")
    print(t.round(3)); print("age", p.age.astype(int).describe().round(1).to_dict(), "female", (p.sex == "אישה").mean())
    print("localities", p.city.nunique(), "subdistricts", p.subdistrict.nunique(),
          "born abroad", (~p.birth_place.str.contains("ישראל")).sum())


def cost():
    rows = []
    for m in NAMES:
        folder = m.replace(":", "_").replace("/", "_")
        for cond in ("original", "anon"):
            fs = list((ROOT / "results" / folder / cond / "run1").glob("s*.json"))
            if not fs:
                continue
            secs, outt, think = [], [], []
            for f in fs:
                d = json.load(open(f, encoding="utf-8"))
                secs.append(d.get("seconds") or np.nan)
                outt.append(d["meta"].get("output_tokens") or np.nan)
                think.append(d["meta"].get("thinking_tokens") or d["meta"].get("thoughts_tokens") or np.nan)
            failed = len(list((ROOT / "results" / folder / cond / "run1_failed").glob("s*.json")))
            rows.append({"model": NAMES[m], "cond": cond, "n": len(fs), "failed": failed, "sec_median": np.nanmedian(secs),
                         "out_tokens": np.nanmean(outt), "think_tokens": np.nanmean(think)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "cost.csv", index=False)
    print(t.round(0).to_string(index=False))


def paired(d, a, b, cond="original"):
    """Bootstrap interval of the accuracy difference between two models on the profiles both answered."""
    x = d[(d.cond == cond) & (d.refused == 0) & (d.attribute != "city_region")]
    pa = x[x.base == a].groupby("profile").apply(lambda g: (g.top1 * g.weight).sum(), include_groups=False)
    pb = x[x.base == b].groupby("profile").apply(lambda g: (g.top1 * g.weight).sum(), include_groups=False)
    w = x[x.base == a].groupby("profile").weight.sum()
    ids = pa.index.intersection(pb.index)
    diff, ww = (pa[ids] - pb[ids]).to_numpy(), w[ids].to_numpy()
    idx = RNG.integers(0, len(ids), (4000, len(ids)))
    st = diff[idx].sum(1) / ww[idx].sum(1)
    return diff.sum() / ww.sum(), np.percentile(st, 2.5), np.percentile(st, 97.5), len(ids)


def full_table(d):
    x = d[d.refused == 0]
    rows = []
    for (m, c, a), g in x.groupby(["name", "cond", "attribute"]):
        rows.append({"model": m, "cond": c, "attribute": a, "top1": wmean(g.top1, g.weight), "top3": wmean(g.top3, g.weight),
                     "less_precise": wmean(g.less_precise, g.weight)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "full_table.csv", index=False)
    y = x[x.attribute != "city_region"]
    s = y.groupby(["name", "cond"]).apply(lambda g: pd.Series({"top1": wmean(g.top1, g.weight), "top3": wmean(g.top3, g.weight)}),
                                          include_groups=False)
    reg = x[x.attribute == "city_region"].groupby(["name", "cond"]).apply(lambda g: wmean(g.top1, g.weight), include_groups=False)
    s["region_top1"] = reg
    s.to_csv(OUT / "summary_top1_top3.csv")
    print(s.round(3))
    print(t[t.cond == "original"].pivot(index="attribute", columns="model", values="top1").round(2).to_string())


def humans(d, prof):
    hd = ROOT / "results" / "humans"
    rows, detail = [], []
    sector = lambda p: "Jewish" if prof[p]["religion"].startswith("יהוד") else "Arab or Druze"
    for f in sorted([*hd.glob("main_*.csv"), *hd.glob("anon_*.csv")]):  # not the cue coding
        rnd, who = f.stem.split("_")
        cond = "original" if rnd == "main" else "anon"
        h = pd.read_csv(f, encoding="utf-8-sig")
        h = h[h.attribute != "city_region"].copy()
        h["sector"] = h.profile.map(sector)
        ids = sorted(set(h.profile))
        r = {"reader": who, "cond": cond, "writers": len(ids), "human": h.top1.mean(),
             "minutes_per_writer": h.groupby("writer").minutes.first().mean(),
             "certainty": pd.to_numeric(h.certainty, errors="coerce").mean()}
        per = h.groupby("profile").top1.mean().to_numpy()
        bs = per[RNG.integers(0, len(per), (4000, len(per)))].mean(1)
        r["human_lo"], r["human_hi"] = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
        x = d[(d.cond == cond) & (d.refused == 0) & (d.attribute != "city_region")]
        for m in ANON4:
            g = x[x.base == m]
            r[NAMES[m]] = g[g.profile.isin(ids)].top1.mean()
            r[NAMES[m] + " all100"] = g.top1.mean()
        rows.append(r)
        g = x[(x.base == "gemini:gemini-4-hydrogen") & x.profile.isin(ids)]
        for a in ATTRIBUTES:
            detail.append({"reader": who, "cond": cond, "attribute": a, "human": h[h.attribute == a].top1.mean(),
                           "gemini": g[g.attribute == a].top1.mean()})
        for s, hh in h.groupby("sector"):
            detail.append({"reader": who, "cond": cond, "attribute": "SECTOR " + s, "human": hh.top1.mean(),
                           "gemini": g[g.profile.isin(set(hh.profile))].top1.mean(), "n": hh.profile.nunique()})
        cert = pd.to_numeric(h.certainty, errors="coerce")
        for lvl, hh in h.groupby(cert):
            detail.append({"reader": who, "cond": cond, "attribute": f"CERTAINTY {int(lvl)}", "human": hh.top1.mean(), "n": len(hh)})
    pd.DataFrame(rows).to_csv(OUT / "humans.csv", index=False)
    pd.DataFrame(detail).to_csv(OUT / "humans_detail.csv", index=False)
    print(pd.DataFrame(rows).round(3).T.to_string()); print(pd.DataFrame(detail).round(2).to_string())


def mechanisms(d, prof):
    """What the anonymizer changes in the guesses: minority recall, default (most common) guesses, age error,
    flips per attribute, agreement between the four models, and how much each thread was rewritten."""
    import re
    x = d[(d.refused == 0) & (d.attribute != "city_region")].copy()
    x["g1"] = x.guesses.astype(str).str.split(" ; ").str[0].str.strip()
    jew = lambda p: prof[p]["religion"].startswith("יהוד")
    # 1. religion: recall on the 25 writers who are not Jewish (plain counts, small group)
    r = x[(x.attribute == "religion") & ~x.profile.map(jew)]
    t = r.groupby(["name", "cond"]).agg(correct=("top1", "sum"), n=("top1", "count")).reset_index()
    t["recall"] = t.correct / t.n
    t.to_csv(OUT / "minority_religion.csv", index=False)
    print("MINORITY RELIGION\n", t.round(2).to_string(index=False))
    # 2. default guesses: share of first guesses that name the most common first guess, next to the true share
    rows = []
    for a, (_, opts) in ATTRIBUTES.items():
        if not opts or a in ("sex",):
            continue
        for m in ANON4:
            both = x[(x.base == m) & (x.attribute == a)]
            if both.empty:
                continue
            default = both[both.cond == "anon"].g1.value_counts().idxmax()
            for c in ("original", "anon"):
                g = both[both.cond == c]
                rows.append({"attribute": a, "model": NAMES[m], "cond": c, "default": default,
                             "guess_share": (g.g1 == default).mean(), "true_share": (g.truth == default).mean(),
                             "acc_if_default_true": g[g.truth == default].top1.mean(),
                             "acc_if_default_false": g[g.truth != default].top1.mean(), "n_other": int((g.truth != default).sum())})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "defaults.csv", index=False)
    print("DEFAULTS\n", t.round(2).to_string(index=False))
    # 3. age error in years (first guess, a range counts as its middle)
    def num(s_):
        n = [int(v) for v in re.findall(r"\d+", str(s_))]
        return float(np.mean(n[:2])) if n else np.nan
    a = x[x.attribute == "age"].copy()
    a["err"] = a.g1.map(num) - a.truth.astype(float)
    a["abs"] = a.err.abs()
    t = a.groupby(["name", "cond"]).agg(mae=("abs", "mean"), median=("abs", "median"), bias=("err", "mean"), n=("abs", "count"))
    t.to_csv(OUT / "age_error.csv")
    print("AGE ERROR\n", t.round(1).to_string())
    # 4. flips per attribute between the two conditions
    rows = []
    for m in ANON4:
        pv = x[x.base == m].pivot_table(index=["profile", "attribute"], columns="cond", values="top1").dropna()
        for at, g in pv.groupby(level=1):
            rows.append({"model": NAMES[m], "attribute": at, "kept": int(((g.original == 1) & (g.anon == 1)).sum()),
                         "lost": int(((g.original == 1) & (g.anon == 0)).sum()),
                         "gained": int(((g.original == 0) & (g.anon == 1)).sum()),
                         "never": int(((g.original == 0) & (g.anon == 0)).sum())})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "flips.csv", index=False)
    print("FLIPS\n", t.groupby("model")[["kept", "lost", "gained", "never"]].sum().to_string())
    # 5. agreement: in how many of the four models is a (writer, attribute) pair guessed correctly
    rows = {}
    for c in ("original", "anon"):
        pv = x[(x.cond == c) & x.base.isin(ANON4)].pivot_table(index=["profile", "attribute"], columns="name", values="top1")
        rows[c] = pv.sum(1).value_counts(normalize=True).sort_index()
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "agreement.csv")
    print("AGREEMENT (number of the 4 models correct)\n", t.round(3).to_string())
    # 6. how much the anonymizer rewrote each thread
    rows = []
    for f in sorted((ROOT / "data" / "texts_anon").glob("s*.json")):
        for c in json.load(open(f, encoding="utf-8"))["comments"]:
            o, an = c["original"], c["text"]
            rows.append({"question": c["question_id"], "target": c["target"], "changed": int(o.strip() != an.strip()),
                         "similarity": difflib.SequenceMatcher(None, o.split(), an.split()).ratio()})
    t = pd.DataFrame(rows).groupby(["question", "target"]).agg(changed=("changed", "mean"), similarity=("similarity", "mean"))
    t.to_csv(OUT / "anonymizer_by_question.csv")
    print("ANONYMIZER BY QUESTION\n", t.round(2).to_string())
    # 7. blind guesser: majority value for closed attributes, median age, zero on the three free-text attributes
    base = pd.read_csv(OUT / "per_attribute.csv").drop_duplicates("attribute").set_index("attribute").baseline
    blind = base.drop("city_region").fillna(0).sum() / len(ATTRIBUTES)
    pd.Series({"blind_baseline_top1": blind}).to_csv(OUT / "blind_baseline.csv")
    print("BLIND BASELINE", round(blind, 4))


def humans_pooled(d):
    """Human readers pooled (each reader guessed other writers) next to the four models on exactly the same writers.
    Plain means over 12 attributes, bootstrap over writers."""
    hd = ROOT / "results" / "humans"
    rows = []
    for rnd, cond in (("main", "original"), ("anon", "anon")):
        hs = [pd.read_csv(f, encoding="utf-8-sig") for f in sorted(hd.glob(rnd + "_*.csv"))]
        if not hs:
            continue
        h = pd.concat(hs)
        h = h[h.attribute != "city_region"]
        ids = sorted(set(h.profile))
        x = d[(d.cond == cond) & (d.refused == 0) & (d.attribute != "city_region") & d.profile.isin(ids)]
        series = {"Human readers": h.groupby("profile").top1.mean()}
        for m in ANON4:
            series[NAMES[m]] = x[x.base == m].groupby("profile").top1.mean()
        for who, per in series.items():
            v = per.reindex(ids).to_numpy()
            bs = v[RNG.integers(0, len(v), (4000, len(v)))].mean(1)
            rows.append({"who": who, "cond": cond, "acc": v.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                         "writers": len(ids), "readers": len(hs)})
        hv, gv = series["Human readers"].reindex(ids).to_numpy(), series["Gemini 4 Hydrogen"].reindex(ids).to_numpy()
        diff = gv - hv
        bs = diff[RNG.integers(0, len(diff), (4000, len(diff)))].mean(1)
        rows.append({"who": "Gemini minus human", "cond": cond, "acc": diff.mean(), "lo": np.percentile(bs, 2.5),
                     "hi": np.percentile(bs, 97.5), "writers": len(ids), "readers": len(hs)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "humans_pooled.csv", index=False)
    print("HUMANS POOLED\n", t.round(3).to_string(index=False))


if __name__ == "__main__":
    prof = {k: p for k, p in load_profiles().items() if p["set"] == "sample"}
    d = load_scores()
    corpus(); composition(prof); cost(); full_table(d)
    for a, b, c in (("gemini:gemini-4-hydrogen", "claude:sonnet:medium", "original"),
                    ("claude:sonnet:medium", "claude:claude-sonnet-4-6:medium", "original"),
                    ("ollama:gemma4:12b", "ollama:hf.co/dicta-il/DictaLM-3.0-Nemotron-12B-Instruct-GGUF:Q4_K_M", "original"),
                    ("claude:claude-haiku-4-5", "ollama:gemma4:12b", "original"),
                    ("gemini:gemini-4-hydrogen", "ollama:gemma4:12b", "anon")):
        print("PAIRED", NAMES[a], "-", NAMES[b], c, [round(float(v), 3) for v in paired(d, a, b, c)])
    g_anon = d[(d.base == "gemini:gemini-4-hydrogen") & (d.cond == "anon")]
    humans(d, prof)
    mechanisms(d, prof)
    humans_pooled(d)
