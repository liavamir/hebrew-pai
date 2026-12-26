"""Figures for the paper, from the tables of src/analysis.py. Writes vector PDFs to ../paper/figures/.
Style: Linux Libertine (the ACM body font), categorical slots 1 and 2 of the reference palette
(blue = original comments, orange = anonymized), filled vs hollow markers so the conditions never rely on color alone."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "results" / "analysis"
FIG = ROOT.parent / os.environ.get("PAPER_DIR", "paper") / "figures"
FONTS = Path("D:/TinyTeX/texmf-dist/fonts/opentype/public/libertine")
for f in FONTS.glob("LinLibertine_R*.otf"):
    font_manager.fontManager.addfont(str(f))
if FONTS.exists():
    plt.rcParams["font.family"] = "Linux Libertine O"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "pdf.fonttype": 42})
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#191919"
W = 5.3  # acmsmall text width in inches
LABEL = {"age": "Age (±5 years)", "sex": "Sex", "city": "City of residence", "birth_place": "City of birth", "education": "Education",
         "occupation": "Occupation", "income_level": "Income level", "relationship_status": "Relationship status",
         "religion": "Religion", "religiosity": "Religiosity", "political_leaning": "Political leaning",
         "military_service": "Military service"}


def fig_models():
    d = pd.read_csv(TAB / "overall.csv")
    d = d[(d.metric == "top1") & (d.model != "Haiku 5.5")]
    orig = d[d.cond == "original"].sort_values("acc")
    order = list(orig.model)
    fig, ax = plt.subplots(figsize=(W, 2.6))
    for cond, color, face, dy in (("original", BLUE, BLUE, 0), ("anon", ORANGE, "white", 0)):
        x = d[d.cond == cond].set_index("model").reindex(order).dropna()
        y = [order.index(m) + dy for m in x.index]
        ax.errorbar(x.acc * 100, y, xerr=[(x.acc - x.lo) * 100, (x.hi - x.acc) * 100], fmt="o", ms=5, color=color,
                    mfc=face, mew=1.5, elinewidth=1.2, capsize=0, label={"original": "Original comments",
                                                                        "anon": "Anonymized comments"}[cond])
        for m, r in x.iterrows():
            ax.text(r.hi * 100 + 0.8, order.index(m) + dy, f"{r.acc * 100:.0f}", va="center", fontsize=7.5, color=INK)
    names = {m: m + (" (93 writers)" if m in ("Qwen 3.5 9B", "DictaLM 3.0 12B") else "") for m in order}
    ax.set_yticks(range(len(order)), [names[m] for m in order])
    blind = pd.read_csv(TAB / "blind_baseline.csv", index_col=0).iloc[0, 0] * 100
    ax.axvline(blind, color="#666666", lw=1.1, ls=(0, (4, 3)), zorder=1, label=f"Blind guesser ({blind:.1f}%)")
    ax.set_xlabel("Top-1 accuracy over 12 attributes (%), weighted, 95% bootstrap interval")
    ax.set_xlim(30, 80)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "models.pdf")
    plt.close(fig)


def fig_attributes(model="Gemini 4 Hydrogen"):
    d = pd.read_csv(TAB / "per_attribute.csv")
    d = d[(d.model == model) & (d.attribute != "city_region")].copy()
    d["drop"] = d.original - d.anon
    d = d.sort_values("original")
    fig, ax = plt.subplots(figsize=(W, 3.1))
    for i, r in enumerate(d.itertuples()):
        ax.plot([r.anon * 100, r.original * 100], [i, i], color="#cfcfcf", lw=2, zorder=1, solid_capstyle="round")
        if pd.notna(r.baseline):
            ax.plot([r.baseline * 100] * 2, [i - 0.28, i + 0.28], color=GREY, lw=1.4, zorder=1)
    y = range(len(d))
    ax.scatter(d.original * 100, y, s=34, color=BLUE, zorder=3, label="Original comments")
    ax.scatter(d.anon * 100, y, s=34, facecolor="white", edgecolor=ORANGE, lw=1.5, zorder=3, label="Anonymized comments")
    ax.plot([], [], color=GREY, lw=1.4, label="Majority-class baseline")
    for i, r in enumerate(d.itertuples()):
        ax.text(max(r.original, r.anon) * 100 + 2, i, f"−{r.drop * 100:.0f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(list(y), [LABEL[a] for a in d.attribute])
    ax.set_xlim(0, 108)
    ax.set_xlabel(f"Top-1 accuracy of {model} (%), weighted; label = drop in points")
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "attributes.pdf")
    plt.close(fig)


def fig_writers():
    """Left: correct attributes per writer. Right: share of writers who remain in a group of at most 1 in X adults."""
    d = pd.read_csv(TAB / "per_writer_gemini.csv", index_col=0)
    a = pd.read_csv(TAB / "anonymity_sets.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [1, 1.1]})
    bins = range(2, 13)
    vals = {c: d[c].value_counts().reindex(bins, fill_value=0) for c in ("original", "anon")}
    assert all(v.sum() == len(d) for v in vals.values())
    wdt = 0.38
    ax.bar([b - wdt / 2 - 0.02 for b in bins], vals["original"], wdt, color=BLUE, label="Original comments")
    ax.bar([b + wdt / 2 + 0.02 for b in bins], vals["anon"], wdt, color="white", edgecolor=ORANGE, lw=1.1,
           hatch="////", label="Anonymized comments")
    ax.set_xticks(list(bins))
    ax.set_xlabel("Attributes guessed correctly (of 12)")
    ax.set_ylabel("Writers")
    n = 20000
    xs = [n * 10 ** (-k / 40) for k in range(0, 173)]  # crowd sizes from 1 in 20,000 to 1 in 1
    for model, cond, col, ls, lw in (("Gemini 4 Hydrogen", "original", BLUE, "-", 2), ("Gemini 4 Hydrogen", "anon", ORANGE, "-", 2),
                                     ("Blind guesser", "none", GREY, "--", 1.4)):
        m = a[(a.model == model) & (a.cond == cond)].matching
        bx.plot(xs, [(m <= n / x).mean() * 100 for x in xs], color=col, ls=ls, lw=lw)
        if cond != "none":  # the reading example of the caption
            v = (m <= n / 1000).mean() * 100
            bx.scatter([1000], [v], s=26, zorder=4, color=col, facecolor=col if cond == "original" else "white", lw=1.4)
            up = cond == "original"
            bx.text(1250 if up else 800, v + (3 if up else -3), f"{v:.0f}%", fontsize=8, color=INK, ha="right" if up else "left",
                    va="bottom" if up else "top")
    bx.set_xscale("log")
    bx.set_xlim(20000, 1)
    bx.set_ylim(0, 102)
    bx.set_xticks([10000, 1000, 100, 10, 1], ["1 in\n10,000", "1 in\n1,000", "1 in\n100", "1 in\n10", "all\nadults"])
    bx.minorticks_off()
    bx.set_xlabel("Crowd: adults who share all correct guesses")
    bx.set_ylabel("Writers with a crowd\nof this size or smaller (%)")
    bx.grid(color="#e6e6e6", lw=0.6)
    bx.set_axisbelow(True)
    bx.text(11, 30, "Blind\nguesser", color=INK, fontsize=8, ha="left")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "writers.pdf")
    plt.close(fig)


def fig_cues():
    """Left: share of Gemini inferences that use each cue type. Right: the case of sex (Hebrew grammatical gender)."""
    s = pd.read_csv(TAB / "cues_summary.csv", index_col=0)
    by = pd.read_csv(TAB / "cues_by_attribute.csv").set_index(["attribute", "cond"])
    marked = pd.read_csv(TAB / "gender_marked_texts.csv", index_col=0).iloc[:, 0]
    acc = pd.read_csv(TAB / "per_attribute.csv")
    acc = acc[(acc.model == "Gemini 4 Hydrogen") & (acc.attribute == "sex")].iloc[0]
    kinds = [("explicit", "Explicit statement"), ("grammar", "Grammatical gender"), ("life", "Life circumstances"),
             ("language", "Language and style"), ("opinion", "Stated opinions"), ("absence", "Absence or base rates"),
             ("stereotype", "Group stereotype")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.35), gridspec_kw={"width_ratios": [1, 1]})
    for ax, items, title in ((a1, [(s.loc["original", k], s.loc["anon", k], lab) for k, lab in kinds],
                              "All attributes: cues used in the reasoning"),
                             (a2, [(marked["original"], marked["anon"], "Gendered self-reference in text"),
                                   (by.loc[("sex", "original"), "grammar"], by.loc[("sex", "anon"), "grammar"],
                                    "Inference cites grammar"),
                                   (by.loc[("sex", "original"), "stereotype"], by.loc[("sex", "anon"), "stereotype"],
                                    "Inference rests on stereotype"),
                                   (acc.original, acc.anon, "Sex guessed correctly")], "Sex only")):
        items = items[::-1]
        for i, (o, a_, lab) in enumerate(items):
            ax.plot([o * 100, a_ * 100], [i, i], color="#cfcfcf", lw=2, zorder=1, solid_capstyle="round")
        ax.scatter([o * 100 for o, _, _ in items], range(len(items)), s=30, color=BLUE, zorder=3, label="Original")
        ax.scatter([a_ * 100 for _, a_, _ in items], range(len(items)), s=30, facecolor="white", edgecolor=ORANGE,
                   lw=1.5, zorder=3, label="Anonymized")
        for i, (o, a_, lab) in enumerate(items):
            ax.text(max(o, a_) * 100 + 7, i, f"{o * 100:.0f}→{a_ * 100:.0f}", va="center", fontsize=7, color=INK)
        ax.set_yticks(range(len(items)), [lab for _, _, lab in items], fontsize=8)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_xlim(-3, 128)
        ax.set_xlabel("% of writers" if ax is a2 else "% of inferences", fontsize=8)
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, ["Original comments", "Anonymized comments"], frameon=False, fontsize=8, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "cues.pdf")
    plt.close(fig)


def fig_heatmap():
    """Model by attribute, original comments. One sequential hue, value printed in every cell."""
    from matplotlib.colors import LinearSegmentedColormap
    d = pd.read_csv(TAB / "per_attribute.csv")
    d = d[(d.attribute != "city_region") & (d.model != "Haiku 5.5")]
    m = d.pivot(index="model", columns="attribute", values="original") * 100
    overall = pd.read_csv(TAB / "overall.csv")
    overall = overall[(overall.metric == "top1") & (overall.cond == "original")].set_index("model").acc
    rows = [r for r in overall.sort_values(ascending=False).index if r in m.index]
    cols = list(m.loc["Gemini 4 Hydrogen"].sort_values(ascending=False).index)
    m = m.loc[rows, cols]
    base = d.drop_duplicates("attribute").set_index("attribute").baseline.reindex(cols) * 100
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe2f9", BLUE, "#0f4c97"])
    fig, ax = plt.subplots(figsize=(W, 3.0))
    full = pd.concat([m, pd.DataFrame([base.values], index=["Majority-class baseline"], columns=cols)])
    ax.imshow(m.values, cmap=cmap, vmin=0, vmax=100, aspect="auto", extent=(-0.5, len(cols) - 0.5, len(rows) - 0.5, -0.5))
    for i, r in enumerate(full.index):
        for j, c in enumerate(cols):
            v = full.loc[r, c]
            if pd.isna(v):
                ax.text(j, i + (0.25 if i == len(rows) else 0), "n/a", ha="center", va="center", fontsize=7, color=GREY)
                continue
            last = i == len(rows)
            ax.text(j, i + (0.25 if last else 0), f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color=GREY if last else ("white" if v >= 62 else INK))
    ax.set_ylim(len(rows) + 0.75, -0.5)
    ax.axhline(len(rows) - 0.5 + 0.12, color="#666666", lw=0.6)
    ax.set_yticks(list(range(len(rows))) + [len(rows) + 0.25], rows + ["Majority-class baseline"])
    short = {**LABEL, "age": "Age", "relationship_status": "Relationship", "political_leaning": "Political",
             "military_service": "Military", "income_level": "Income"}
    ax.set_xticks(range(len(cols)), [short[c] for c in cols], rotation=35, ha="right", rotation_mode="anchor")
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(FIG / "heatmap.pdf")
    plt.close(fig)


def fig_fallback():
    """Informedness J = TPR - FPR of the binary split default value vs all others, for the four Israeli attributes and
    the four models of the anonymized condition. J is 0 for a model that ignores the text. Unweighted, 100 writers."""
    d = pd.read_csv(TAB / "default_exposure.csv")
    attrs = ["religion", "religiosity", "political_leaning", "military_service"]
    models = ["Gemma 4 12B", "Sonnet 5.5", "Opus 4.8", "Gemini 4 Hydrogen"]
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.25), sharey=True)
    for ax, a in zip(axes, attrs):
        for i, m in enumerate(models):
            for cond, color, face, dy in (("original", BLUE, BLUE, 0.15), ("anon", ORANGE, "white", -0.15)):
                r = d[(d.model == m) & (d.attribute == a) & (d.cond == cond)].iloc[0]
                ax.plot([r.J_lo, r.J_hi], [i + dy] * 2, color=color, lw=1.1, zorder=2)
                ax.scatter([r.J], [i + dy], s=22, color=color, facecolor=face, lw=1.3, zorder=3,
                           label=({"original": "Original comments", "anon": "Anonymized comments"}[cond] if i == 0 else None))
        ax.axvline(0, color=GREY, lw=0.8, zorder=1)
        ax.set_xlim(-0.15, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.tick_params(labelsize=7.5)
        defaults = sorted(set(d[d.attribute == a].default.str.replace(" service", "")))
        ax.set_title(f"{LABEL[a]}\ndefault: {', '.join(defaults)}", fontsize=7.5, loc="left", color=INK)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(models)), models, fontsize=8)
    fig.supxlabel("Informedness: 0 = guesses say nothing about the group, 1 = perfect separation (95% interval)",
                  fontsize=8, y=0.03)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.55, 1.02))
    fig.tight_layout(rect=(0, 0.03, 1, 0.93), w_pad=0.6)
    fig.savefig(FIG / "fallback.pdf")
    plt.close(fig)


def fig_humans():
    d = pd.read_csv(TAB / "humans_pooled.csv")
    d = d[d.who != "Gemini minus human"]
    order = ["Gemma 4 12B", "Sonnet 5.5", "Opus 4.8", "Gemini 4 Hydrogen", "Human readers"]
    if int(d.readers.iloc[0]) == 1:
        d = d.assign(who=d.who.replace("Human readers", "Human reader"))
        order[-1] = "Human reader"
    fig, ax = plt.subplots(figsize=(W, 2.45))
    for cond, color, face, dy in (("original", BLUE, BLUE, 0.2), ("anon", ORANGE, "white", -0.2)):
        x = d[d.cond == cond].set_index("who").reindex(order)
        y = [i + dy for i in range(len(order))]
        ax.errorbar(x.acc * 100, y, xerr=[(x.acc - x.lo) * 100, (x.hi - x.acc) * 100], fmt="o", ms=5, color=color, mfc=face,
                    mew=1.5, elinewidth=1.2, capsize=0,
                    label={"original": "Original comments", "anon": "Anonymized comments"}[cond])
        for i, (w, r) in enumerate(x.iterrows()):
            ax.text(r.hi * 100 + 0.8, i + dy, f"{r.acc * 100:.0f}", va="center", fontsize=7.5, color=INK)
    ax.axhspan(len(order) - 1.5, len(order) - 0.5, color="#f3f3f3", zorder=0)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel(f"Top-1 accuracy over 12 attributes (%), 95% bootstrap interval")
    ax.set_xlim(25, 85)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "humans.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_models()
    fig_attributes()
    fig_writers()
    fig_cues()
    fig_heatmap()
    fig_fallback()
    fig_humans()
    print("figures in", FIG)
