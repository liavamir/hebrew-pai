"""Draw synthetic profiles from Israeli population data, one attribute conditional on the ones drawn before it.

Usage: python src/sample_profiles.py [n] [--seed 2026]      (default 100 profiles)
       python src/sample_profiles.py --redraw               (v1 -> v2 correction, already applied)
       python src/sample_profiles.py --redraw3              (v2 -> v3 correction: vote tilt, marital status by age, review)
Writes data/profiles/sampled_profiles.json and prints the sampled shares next to the source shares.

Order of the draw (each step uses the steps before it):
 1. area: a statistical area of the 2022 census (or a whole locality where the census has no areas), weighted by the
    adults of its locality in the population register (Dec 2026) and by its share of the locality in the census.
 2. religion: the main religion of the area (census).                3. sex: the sex ratio of the area (census).
 4. age: the age group of the locality (register), then a single age from the census ages of that religion and sex.
 5. religiosity: Jews by age group, non-Jews by religion (CBS Social Survey 2025). For Jews the main household
    religiosity of the area (census) shifts the odds: a religiosity x area table is fitted (IPF) to the survey shares
    and the census area shares, from a seed that favours a match (ASSUMPTION area_tilt).
 6. political leaning: Jews by religiosity (Israeli Democracy Index 2025, appendix 3). Muslims and Christians from the
    2022 vote in Arab localities (Rudnitzky, IDI 2022). Druze: ASSUMPTION.
 7. military or national service: enlistment by school sector and sex (Knesset RIC, 4.4.2024). Combat share: ASSUMPTION.
 8. place of birth, education, relationship status, income: census figures of the area plus the ASSUMPTIONS below.
Minimum groups: after the draw, Christians and Druze below MIN_GROUP are topped up by drawing more profiles of that
group (same procedure, kept only if the religion matches), each replacing a random secular or traditional Jew.
Every profile carries a weight (population share / sample share of its group) for population level figures.
Occupation and the exact place of birth are left to a later model step that sees the whole profile.
All source figures are in work/sources (see work/sources/population/sources_population_2026-12-18.md).
"""
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT.parent / "work" / "sources"
OUT = ROOT / "data" / "profiles" / "sampled_profiles.json"

REL = ["Secular", "Traditional", "Religious", "Haredi"]

# ---- figures copied from sources that are PDFs (the rest is read from the files) ----
# Israeli Democracy Index 2025, appendix 3, p. 322: political orientation of Jews by religiosity (Left, Center, Right),
# "don't know" dropped. Traditional = the two traditional groups weighted by their Social Survey 2025 shares.
IDI_POLITICS = {"Haredi": (0.7, 12.0, 84.5), "Religious": (4.5, 10.0, 84.2), "Secular": (23.8, 37.7, 37.2),
                "_trad_rel": (2.2, 18.9, 76.8), "_trad_nonrel": (6.3, 28.1, 64.2)}
# Rudnitzky, IDI, 20.12.2022: Arab lists 85.7% and Jewish parties 14.3% of votes in Arab localities. Our decision:
# Arab lists = Left, Jewish parties = Center, no Right for Muslims and Christians (realism rule of the project).
ARAB_POLITICS = (0.86, 0.14, 0.0)
# Knesset RIC 4.4.2024, table p. 3: share of 2018/19 graduates who enlisted in the army / national civic service.
ENLIST = {  # (sector, sex): (army, national service)
    ("state", "Male"): (0.884, 0.033), ("state", "Female"): (0.885, 0.055),
    ("state_religious", "Male"): (0.851, 0.027), ("state_religious", "Female"): (0.300, 0.582),
    ("haredi", "Male"): (0.149, 0.009), ("haredi", "Female"): (0.006, 0.052),
    ("druze", "Male"): (0.628, 0.059), ("druze", "Female"): (0.0, 0.468),  # Druze women are not called up
    ("arab", "Male"): (None, 0.035), ("arab", "Female"): (None, 0.101),  # army: no data in the source
}

# Central Elections Committee, Knesset 25 (1.11.2022), results by ballot box. Our decision (method log): party -> bloc
# by its own placement. Arab lists are left out of the locality shares, they only tilt Jewish profiles.
BLOC = {"מחל": "Right", "ט": "Right", "שס": "Right", "ג": "Right", "ל": "Right", "ב": "Right",
        "פה": "Center", "כן": "Center", "אמת": "Left", "מרצ": "Left"}
LCR = ["Left", "Center", "Right"]

# ---- ASSUMPTIONS: no source found. Each one is listed in the method log and in the paper ----
ASSUME = {
    "area_tilt": 10.0,         # seed of the area table: matching religiosity counts (1 + 10) times. The table is then
                               # fitted to the survey and census shares, so the national shares do not move
    "druze_politics": (0.10, 0.40, 0.50),     # Left, Center, Right
    "arab_army": 0.01,         # Muslims and Christians who enlisted (volunteers)
    "combat_given_army": {"Male": 0.50, "Female": 0.15},   # gives about a third of all soldiers, as press reports
    "female_combat_max_age": 40,  # combat roles opened to women in 2000 (Military Service Law amendment): women who
                                  # enlisted before about 2004 are counted as non-combat
    "immigration_year_from": 1948,   # year of immigration: uniform between the birth year (or 1948) and 2026.
                                     # Only those who arrived at 17 or younger can have served
    "born_same_locality": {"Jewish": 0.5, "other": 0.8},
    "area_degree_power": 0.5,  # degree odds times (academic share of the area / share of all areas of the same
                               # main religion) ** 0.5: the religion itself is already in the survey figures
    "young_education": {"HS Diploma": 0.75, "In College": 0.15, "No Highschool": 0.10},   # age 19 to 22
    "in_college_23_29": 0.25,  # of those 23 to 29 without a degree
    "haredi_men_yeshiva": 0.8,  # of Haredi men without a degree who did not serve
    "druze_religious_men_army": 0.30,  # the Druze average (0.628) is kept: the not religious get the rest
    "arab_religious_service_factor": 3.0,  # national service: not religious Arabs 3 times the religious, average kept
    "income_base": {"Low": 0.35, "Medium": 0.35, "High": 0.22, "Very High": 0.08},
    "income_by_education": {"degree": 1.5, "No Highschool": 0.5, "Yeshiva studies": 0.25},  # multiplies High and Very High
    "min_age_degree": {"College Degree": 22, "Master's Degree": 26, "PhD": 30},
    "in_relation_of_unmarried": {"young": 0.4, "older": 0.2},  # not for Haredi, Religious, Muslim, Druze
    "divorced_of_unmarried_35plus": 0.35,
}

MIN_GROUP = {"Christian": 4, "Druze": 4}   # our decision: enough cases to show the models' guesses for each group
NATIONAL_MED_WAGE = 104300  # census 2022, all Israel, employees' annual median wage


def num(x):
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return np.nan


def survey_table(name):
    """Weighted counts of a Social Survey table: {row label: {column label: count}}, suppressed cells filled with
    an equal part of what is missing from the column total. The first row is the total."""
    ws = openpyxl.load_workbook(SRC / "cbs" / name, read_only=True).worksheets[0]
    rows = [r for r in ws.iter_rows(values_only=True)]
    head = next(i for i, r in enumerate(rows) if r and len(r) > 1 and r[1] == "סה''כ")
    cols = [c for c in rows[head][1:] if c]
    body = []
    for r in rows[head + 1:]:
        if not r or not any(r):
            break
        if r[0]:
            body.append(r)
    t = pd.DataFrame({str(r[0]).strip(): [num(v) for v in r[1:len(cols) + 1]] for r in body}, index=cols).T
    total, t = t.iloc[0], t.iloc[1:].copy()
    first = t.columns[0]  # the total column ("סה''כ"): suppressed cells get the missing part of their column in
    for c in t.columns:   # proportion to the row totals, so a suppressed degree row does not get as much as a large one
        miss = t[c].isna()
        if miss.any() and not np.isnan(total[c]):
            w = t.loc[miss, first].fillna(1.0) if c != first else pd.Series(1.0, index=t.index[miss])
            t.loc[miss, c] = max(total[c] - t[c].sum(), 0) * w / w.sum()
    return t


def load():
    census = pd.read_csv(SRC / "cbs" / "census2022_selected_by_locality.csv")
    census["pop"] = census["pop_approx"].map(num)
    nat = census[census.LocalityCode.isna() & census.StatArea.isna()].iloc[0]
    loc = census[census.LocalityCode.notna() & census.StatArea.isna()].set_index("LocalityCode")
    sa = census[census.StatArea.notna()]
    reg = pd.read_csv(SRC / "cbs" / "pia_residents_by_locality_age_2026.csv")
    groups = ["גיל_19_45", "גיל_46_55", "גיל_56_64", "גיל_65_פלוס"]
    reg = reg[reg["סמל_ישוב"] != 0].set_index("סמל_ישוב")
    subdistrict = reg["נפה"].to_dict()
    reg = reg[groups].apply(lambda c: c.map(num))
    areas = []
    for code, row in loc.iterrows():
        if code not in reg.index or reg.loc[code].sum() <= 0:
            continue
        adults = reg.loc[code].sum()
        parts = sa[sa.LocalityCode == code]
        parts = parts if len(parts) and parts["pop"].sum() > 0 else pd.DataFrame([row])
        for _, a in parts.iterrows():
            rec = {k: (a[k] if pd.notna(a.get(k)) else row.get(k)) for k in census.columns if k not in ("pop",)}
            rec.update(locality=row.LocNameHeb, code=int(code), stat_area=a.get("StatArea"), subdistrict=str(subdistrict[code]).replace(")יריחו(", "(יריחו)").strip(),
                       weight=adults * a["pop"] / parts["pop"].sum(), age_groups=reg.loc[code].values / adults)
            areas.append(rec)
    areas = pd.DataFrame(areas)
    ages = pd.read_csv(SRC / "cbs" / "census2022_population_by_age.csv").dropna(subset=["Age"])
    ages["age"] = ages["Age"].astype(str).str.replace("+", "").astype(float).astype(int)
    ages = ages.set_index("age").drop(columns=["_id", "Age"]).apply(lambda c: c.map(num))
    jews = survey_table("social_survey_2025_religiosity_jews_by_age.xlsx")
    nonj = survey_table("social_survey_2025_religiosity_nonjews_by_religion.xlsx")
    T.update(edu_age=survey_table("social_survey_2025_education_by_age.xlsx"),
             edu_religion=survey_table("social_survey_2025_education_by_religion.xlsx"),
             edu_jews=survey_table("social_survey_2025_education_by_religiosity_jews.xlsx"),
             marital=survey_table("social_survey_2025_marital_by_religiosity_jews.xlsx"),
             origin=survey_table("social_survey_2025_religiosity_by_birth_continent_jews.xlsx"),
             nonj=nonj,
             marital_m=survey_table("social_survey_2025_marital_by_age_men.xlsx"),
             marital_f=survey_table("social_survey_2025_marital_by_age_women.xlsx"))
    ac = areas.assign(acad=areas.AcadmCert_pcnt.map(num) / 100).dropna(subset=["acad"])
    ACAD_BY_RELIGION.update({r: (g.acad * g.weight).sum() / g.weight.sum() for r, g in ac.groupby("ReligionHeb")})
    votes = pd.read_csv(SRC / "elections" / "knesset25_results_by_ballot_box.csv", encoding="utf-8-sig")
    by_loc = votes.groupby("סמל ישוב")[list(BLOC)].sum()
    VOTES.update({int(c): np.array([sum(r[p] for p in BLOC if BLOC[p] == b) for b in LCR]) for c, r in by_loc.iterrows()})
    return areas, nat, ages, jews, nonj


VOTES = {}  # locality code -> votes for Left, Center, Right (Jewish parties), filled by load
T = {}  # Social Survey 2025 tables (filled by load)
ACAD_BY_RELIGION = {}  # academic share of all adults in areas of each main religion (census), filled by load


def jew_religiosity_by_age(jews):
    """{age bin: probabilities over REL} from the Social Survey 2025 (both traditional groups -> Traditional)."""
    to = {"חרדי": "Haredi", "דתי": "Religious", "מסורתי דתי": "Traditional", "מסורתי לא כל כך דתי": "Traditional",
          "לא דתי, חילוני": "Secular"}
    out = {}
    for col in jews.columns:
        if col == "סה''כ":
            continue
        p = dict.fromkeys(REL, 0.0)
        for label, v in jews[col].items():
            p[to[label.strip()]] += v
        s = sum(p.values())
        out[col] = np.array([p[r] / s for r in REL])
    return out


def age_bin(age, bins):
    for b in bins:
        lo, hi = (b.replace("+", "-200")).split("-")[:2]
        if int(lo) <= age <= int(hi):
            return b
    return min(bins, key=lambda b: abs(int(b.split("-")[0].replace("+", "")) - age))


def nonjew_religiosity(nonj, religion):
    col = {"Muslim": "מוסלמי", "Christian": "נוצרי", "Druze": "דרוזי"}.get(religion, "סה''כ")
    to = {"דתי מאוד": "Religious", "דתי": "Religious", "לא כל כך דתי": "Traditional", "לא דתי": "Secular"}
    p = dict.fromkeys(REL, 0.0)
    for label, v in nonj[col].items():
        p[to[label.strip()]] += v
    s = sum(p.values())
    return np.array([p[r] / s for r in REL])


MAIN = {"חילוני": "Secular", "מסורתי": "Traditional", "דתי/ דתי מאוד": "Religious", "חרדי": "Haredi"}


def area_ratio(areas, jews, tilt=None):
    """P(religiosity | area type) / P(religiosity) for Jews. Rows: survey 2025 shares (Jews 20+). Columns: adults in
    Jewish areas by main household religiosity (census). Fitted by iterative proportional fitting from a seed that
    favours a match, so both sets of shares hold."""
    tilt = ASSUME["area_tilt"] if tilt is None else tilt
    rel = jew_religiosity_by_age(jews)
    w = jews.drop(columns="סה''כ").sum()
    pr = sum(rel[b] * w[b] for b in rel) / w.sum()
    ja = areas[(areas.ReligionHeb == "יהודים") & areas.hh_MidatDatiyut.isin(list(MAIN))]
    pd_ = np.array([ja[ja.hh_MidatDatiyut.map(MAIN) == r].weight.sum() for r in REL])
    pd_ = pd_ / pd_.sum()
    t = np.ones((4, 4)) + tilt * np.eye(4)
    for _ in range(200):
        t *= (pr / t.sum(1))[:, None]
        t *= (pd_ / t.sum(0))[None, :]
    cond = t / t.sum(0)  # P(r | area type), columns sum to 1
    return {d: cond[:, j] / pr for j, d in enumerate(REL)}, pr, pd_


def politics(religion, religiosity):
    if religion in ("Muslim", "Christian"):
        return ARAB_POLITICS
    if religion == "Druze":
        return ASSUME["druze_politics"]
    if religiosity == "Traditional":  # weights: Social Survey 2025, 14.1% traditional religious, 22.0% not so religious
        a, b = np.array(IDI_POLITICS["_trad_rel"]), np.array(IDI_POLITICS["_trad_nonrel"])
        return tuple((14.1 * a + 22.0 * b) / 36.1)
    return IDI_POLITICS[religiosity]


def vote_tilt(areas, jews, ctx):
    """{locality code: factor per bloc}. A locality's 2022 vote is compared with the vote its religiosity mix alone
    would give (survey 2025 shares x area table x IDI 2025 leaning of each religiosity group), and the national
    ratio of the two is divided out, so the IDI national shares hold. The factor multiplies the IDI leaning of the
    person's religiosity group: it carries what the religiosity mix of the locality does not explain."""
    pr = area_ratio(areas, jews)[1]
    lean = {r: np.array(politics("Jewish", r)) / sum(politics("Jewish", r)) for r in REL}
    ja = areas[areas.ReligionHeb == "יהודים"]
    exp, act = {}, {}
    for code, g in ja.groupby("code"):
        if int(code) not in VOTES or VOTES[int(code)].sum() <= 0:
            continue
        mix = sum(w * (pr * ctx["ratio_new"][MAIN[m]] if m in MAIN else pr) for w, m in zip(g.weight, g.hh_MidatDatiyut))
        mix = mix / mix.sum()
        exp[int(code)] = (sum(mix[i] * lean[r] for i, r in enumerate(REL)), g.weight.sum())
        act[int(code)] = VOTES[int(code)] / VOTES[int(code)].sum()
    w = np.array([exp[c][1] for c in exp])
    e_nat = sum(exp[c][0] * exp[c][1] for c in exp) / w.sum()
    a_nat = sum(act[c] * exp[c][1] for c in exp) / w.sum()
    return {c: (act[c] / exp[c][0]) / (a_nat / e_nat) for c in exp}


def politics_v3(religion, religiosity, code, ctx):
    p = np.array(politics(religion, religiosity), dtype=float)
    p = p / p.sum()
    if religion == "Jewish" and code in ctx.get("tilt", {}):
        p = p * ctx["tilt"][code]
    return dict(zip(LCR, p / p.sum()))


# common spelling of census locality names (the census writes e.g. "תל אביב -יפו", "הרצלייה")
CITY_NAMES = {"תל אביב -יפו": "תל אביב", "הרצלייה": "הרצליה", "נהרייה": "נהריה", "קריית": "קריית"}


def city_name(name, area_religion=None):
    """Common spelling. Arab areas of Tel Aviv-Yafo are called Jaffa, the name their residents use."""
    if name == "תל אביב -יפו" and area_religion not in (None, "יהודים"):
        return "יפו"
    name = CITY_NAMES.get(name, name)
    for kind in ("קיבוץ", "מושב"):
        if name.endswith(f"({kind})"):
            name = f"{kind} {name[:-len(kind) - 2].strip()}"
    name = name.replace("(יישוב)", "").strip()
    return " ".join(name.replace(" -", "-").replace("- ", "-").split())


def pick(rng, options, p):
    p = np.asarray(p, dtype=float)
    return options[rng.choice(len(options), p=p / p.sum())]


def pick_dict(rng, p):
    keys = [k for k, v in p.items() if v > 0]
    return pick(rng, keys, [p[k] for k in keys])


def norm(p):
    s = sum(p.values())
    return {k: v / s for k, v in p.items()}


# ---- the conditional distributions. new=False gives the rules of the first draw (v1), used only to keep as many
# ---- values as possible when the profiles are drawn again under the corrected rules (see redraw)
OLD = {"degree_levels": {"College Degree": 0.62, "Master's Degree": 0.32, "PhD": 0.06},
       "no_degree": {"HS Diploma": 0.7, "No Highschool": 0.3}, "born_abroad_no_service": 0.7, "area_tilt": 4.0}
ORIGIN_COL = {"Israel": "ישראל", "Europe": "אירופה-אמריקה כולל אוקיאניה", "America": "אירופה-אמריקה כולל אוקיאניה",
              "Asia": "אסיה", "Africa": "אפריקה"}
JEW_COLS = {"Haredi": ["חרדי"], "Religious": ["דתי"], "Traditional": ["מסורתי דתי", "מסורתי לא כל כך דתי"],
            "Secular": ["לא דתי, חילוני"]}
EDU = ["No Highschool", "HS Diploma", "In College", "College Degree", "Master's Degree", "PhD", "Yeshiva studies"]
DEGREES = ["College Degree", "Master's Degree", "PhD"]


def rel_dist(table, cols):
    """Survey religiosity rows (5 labels) summed over the given columns -> vector over REL."""
    to = {"חרדי": "Haredi", "דתי": "Religious", "מסורתי דתי": "Traditional", "מסורתי לא כל כך דתי": "Traditional",
          "לא דתי, חילוני": "Secular"}
    p = dict.fromkeys(REL, 0.0)
    for label, row in table.iterrows():
        p[to[label]] += sum(row[c] for c in cols)
    v = np.array([p[r] for r in REL])
    return v / v.sum()


def edu_bucket(label):
    if label.startswith("תואר אקדמי ראשון"):
        return "College Degree"
    if label.startswith("תואר אקדמי שני"):
        return "Master's Degree"
    if label.startswith("תואר אקדמי שלישי"):
        return "PhD"
    if label.startswith("לא קיבלת"):
        return "no certificate"
    if label.startswith("לא למד") or "יסודי" in label:
        return "No Highschool"
    return "HS Diploma"  # high school, matriculation, post secondary not academic, other certificate


def edu_dist(table, cols):
    p = {}
    for label, row in table.iterrows():
        k = edu_bucket(label)
        p[k] = p.get(k, 0) + sum(row[c] for c in cols)
    return norm(p)


def p_religiosity(new, age, a, birth, religion, ctx):
    if religion == "Other":
        return {"Secular": 1.0}
    if religion != "Jewish":
        return dict(zip(REL, nonjew_religiosity(ctx["nonj"], religion)))
    p = ctx["rel_by_age"][age_bin(max(age, 20), list(ctx["rel_by_age"]))].copy()
    main = MAIN.get(a.hh_MidatDatiyut)
    ratio = ctx["ratio_new"] if new else ctx["ratio_old"]
    if main:
        p = p * ratio[main]
    if new:  # place of birth: Social Survey 2025, religiosity of Jews by continent of birth
        col = ORIGIN_COL[birth[1] if birth[0] == "abroad" else "Israel"]
        p = p * rel_dist(T["origin"], [col]) / rel_dist(T["origin"], ["סה''כ"])
    return dict(zip(REL, p / p.sum()))


def p_military(new, age, sex, religion, religiosity, birth, arrival_age, v3=True):
    sector = {"Druze": "druze", "Muslim": "arab", "Christian": "arab"}.get(religion) or \
        {"Haredi": "haredi", "Religious": "state_religious"}.get(religiosity, "state")
    army, ns = ENLIST[(sector, sex)]
    army = ASSUME["arab_army"] if army is None else army
    if new:
        rel_share = dict(zip(REL, nonjew_religiosity(T["nonj"], religion)))["Religious"] if religion in ("Muslim", "Christian", "Druze") else 0
        if sector == "arab":  # national service is rarer among religious Arabs, the sector average is kept
            f = ASSUME["arab_religious_service_factor"]
            r = ns / (rel_share + f * (1 - rel_share))
            ns = r if religiosity == "Religious" else f * r
        if sector == "druze" and sex == "Male":  # exemptions go mostly to religious Druze men, the average is kept
            rr = ASSUME["druze_religious_men_army"]
            army = rr if religiosity == "Religious" else (army - rel_share * rr) / (1 - rel_share)
        if birth[0] == "abroad" and arrival_age > 17:
            army, ns = 0.0, 0.0
    elif birth[0] == "abroad":
        army, ns = army * (1 - OLD["born_abroad_no_service"]), ns * (1 - OLD["born_abroad_no_service"])
    c = ASSUME["combat_given_army"][sex]
    if new and v3 and sex == "Female" and age > ASSUME["female_combat_max_age"]:
        c = 0.0
    return {"Combat service": army * c, "Non-combat service": army * (1 - c), "National civic service": ns,
            "Did not serve": max(0.0, 1 - army - ns)}


def p_education(new, age, sex, religion, religiosity, military, a, nat, v3=True):
    acad = num(a.AcadmCert_pcnt if pd.notna(a.AcadmCert_pcnt) else nat.AcadmCert_pcnt) / 100
    if age <= 22:  # 19 to 22: mostly in service or just after it (ASSUMPTION young_education)
        young = dict(ASSUME["young_education"])
        if military != "Did not serve" and age <= 21:
            young.pop("In College")
        if not new and religiosity == "Haredi" and sex == "Male" and age >= 19:
            y = ASSUME["haredi_men_yeshiva"] * (1 - acad)
            return {"Yeshiva studies": y, **{k: v * (1 - y) / sum(young.values()) for k, v in young.items()}}
        if new and religiosity == "Haredi" and sex == "Male" and military == "Did not serve":
            y = ASSUME["haredi_men_yeshiva"]
            return {"Yeshiva studies": y, **{k: v * (1 - y) / sum(young.values()) for k, v in young.items()}}
        if new and v3:  # v3: the survey gap of the person's group (religiosity for Jews, religion for others)
            total = edu_dist(T["edu_religion"], ["סה''כ"])
            group = edu_dist(T["edu_jews"], JEW_COLS[religiosity]) if religion == "Jewish" else \
                edu_dist(T["edu_religion"], [{"Muslim": "מוסלמי", "Christian": "נוצרי", "Druze": "דרוזי"}.get(religion, "סה''כ")])
            young["No Highschool"] *= (group["No Highschool"] + group["no certificate"]) / (total["No Highschool"] + total["no certificate"])
            young["HS Diploma"] *= group["HS Diploma"] / total["HS Diploma"]
        return norm(young)
    if not new:
        y = ASSUME["haredi_men_yeshiva"] * (1 - acad) if religiosity == "Haredi" and sex == "Male" else 0
        lv = {k: v for k, v in OLD["degree_levels"].items() if age >= ASSUME["min_age_degree"][k]}
        p = {k: (1 - y) * acad * v / sum(lv.values()) for k, v in lv.items()}
        rest = (1 - y) * (1 - acad)
        if age <= 29:
            p["In College"] = rest * ASSUME["in_college_23_29"]
            rest *= 1 - ASSUME["in_college_23_29"]
        p.update({k: rest * v for k, v in OLD["no_degree"].items()})
        if y:
            p["Yeshiva studies"] = y
        return p
    # new: Social Survey 2025, education by age, shifted by the religion (non-Jews) or religiosity (Jews) of the person
    base = edu_dist(T["edu_age"], [age_bin(age, [c for c in T["edu_age"].columns if c != "סה''כ"])])
    total = edu_dist(T["edu_religion"], ["סה''כ"])
    if religion == "Jewish":
        group = edu_dist(T["edu_jews"], JEW_COLS[religiosity])
    else:
        group = edu_dist(T["edu_religion"], [{"Muslim": "מוסלמי", "Christian": "נוצרי", "Druze": "דרוזי"}.get(religion, "סה''כ")])
    p = {k: base[k] * group[k] / total[k] for k in base}
    same = ACAD_BY_RELIGION.get(a.ReligionHeb, num(nat.AcadmCert_pcnt) / 100)
    for k in DEGREES:
        p[k] *= (acad / same) ** ASSUME["area_degree_power"] if acad > 0 else 1
        if age < ASSUME["min_age_degree"][k]:
            p[k] = 0.0
    no_cert = p.pop("no certificate")
    if religiosity == "Haredi" and sex == "Male" and military == "Did not serve":
        nondeg = no_cert + p["No Highschool"] + p["HS Diploma"]
        y = ASSUME["haredi_men_yeshiva"] * nondeg
        p["No Highschool"] = (p["No Highschool"] + no_cert) * (nondeg - y) / nondeg
        p["HS Diploma"] *= (nondeg - y) / nondeg
        p["Yeshiva studies"] = y
    else:
        p["No Highschool"] += no_cert
    if age <= 29:
        for k in ("No Highschool", "HS Diploma"):
            p.setdefault("In College", 0.0)
            p["In College"] += p[k] * ASSUME["in_college_23_29"]
            p[k] *= 1 - ASSUME["in_college_23_29"]
    return norm(p)


def curve(m1, m2, age):
    """Married share by age from the census figures of an area (married at 18 to 34 and at 45 to 54)."""
    return m1 * min(1, max(0, (age - 18) / 13)) if age < 31 else m1 + (m2 - m1) * min(1, (age - 31) / 19)


def marital_by_age(sex, age):
    """Social Survey 2025, marital status by age and sex: shares of married (living apart counted as married),
    divorced, widowed and never married in the person's age group."""
    t = T["marital_m" if sex == "Male" else "marital_f"]
    col = t[age_bin(max(age, 20), [c for c in t.columns if c != "סה''כ"])]
    col = col / col.sum()
    return {"Married": col["נשוי"] + col["חי בנפרד"], "Divorced": col["גרוש"], "Widowed": col["אלמן"], "Single": col["רווק"]}


def p_relationship(new, age, sex, religion, religiosity, a, nat, v3=True):
    m1 = num(a.married18_34_pcnt if pd.notna(a.married18_34_pcnt) else nat.married18_34_pcnt) / 100
    m2 = num(a.married45_54_pcnt if pd.notna(a.married45_54_pcnt) else nat.married45_54_pcnt) / 100
    married = curve(m1, m2, age)
    if new and religion == "Jewish" and 0 < married < 1:
        # Social Survey 2025: married share of Jews by religiosity, applied as an odds ratio to the area curve
        t = T["marital"]
        share = lambda cols: sum(t.loc["נשוי", c] for c in cols) / sum(t[c].sum() for c in cols)
        o = lambda x: x / (1 - x)
        odds = o(married) * o(share(JEW_COLS[religiosity])) / o(share(["סה''כ"]))
        married = odds / (1 + odds)
    if new and v3 and age < 80:  # v3 (80 and over keep the v2 curve, the survey's 75+ group is too broad): married share of the age and sex group (survey), shifted by the area and the religiosity as
        # odds ratios against the national curve; the rest split as in the survey group
        m_nat = curve(num(nat.married18_34_pcnt) / 100, num(nat.married45_54_pcnt) / 100, age)
        g = marital_by_age(sex, age)
        if age < 22:  # the survey's youngest group is 20 to 24: younger ages follow the shape of the census curve
            g = {**g, "Married": g["Married"] * curve(num(nat.married18_34_pcnt) / 100, 0, age) / curve(num(nat.married18_34_pcnt) / 100, 0, 22)}
        o = lambda x: min(max(x, 1e-6), 1 - 1e-6) / (1 - min(max(x, 1e-6), 1 - 1e-6))
        odds = o(g["Married"]) * o(married) / o(m_nat)
        m = odds / (1 + odds)
        rest = {k: g[k] for k in ("Divorced", "Widowed", "Single")}
        r_sum = sum(rest.values())
        p = {"Married": m, **{k: (1 - m) * v / r_sum for k, v in rest.items()}}
        dating_ok = religiosity not in ("Haredi", "Religious") and religion not in ("Muslim", "Druze")
        share = ASSUME["in_relation_of_unmarried"]["young" if age < 35 else "older"] if dating_ok else 0
        p["In Relation"] = p["Single"] * share
        p["Single"] *= 1 - share
        return p
    widowed = 0 if age < 60 else min(0.45, (age - 60) * (0.015 if sex == "Female" else 0.007))
    rest = (1 - widowed) * (1 - married)
    p = {"Widowed": widowed, "Married": (1 - widowed) * married}
    if age >= 35:
        p["Divorced"] = rest * ASSUME["divorced_of_unmarried_35plus"]
        rest *= 1 - ASSUME["divorced_of_unmarried_35plus"]
    dating_ok = religiosity not in ("Haredi", "Religious") and religion not in ("Muslim", "Druze")
    share = ASSUME["in_relation_of_unmarried"]["young" if age < 35 else "older"] if dating_ok else 0
    p["In Relation"] = rest * share
    p["Single"] = rest * (1 - share)
    return p


def p_income(age, education, military, a):
    r = num(a.employeesAnnual_medWage if pd.notna(a.employeesAnnual_medWage) else NATIONAL_MED_WAGE) / NATIONAL_MED_WAGE
    base = ASSUME["income_base"]
    e = ASSUME["income_by_education"]
    f = e["degree"] if education in DEGREES else e.get(education, 1.0)
    p = [base["Low"] / r ** 2, base["Medium"], base["High"] * r ** 2 * f, base["Very High"] * r ** 2 * f]
    if age <= 22 or military == "Combat service" and age <= 21:
        p = [0.8, 0.2, 0, 0]
    return dict(zip(["Low", "Medium", "High", "Very High"], p))


def draw_birth(rng, a, nat, religion):
    if religion == "Jewish" and rng.random() < num(a.j_abr_pcnt if pd.notna(a.j_abr_pcnt) else nat.j_abr_pcnt) / 100:
        cont = {"Asia": a.asia_pcnt, "Africa": a.africa_pcnt, "Europe": a.europe_pcnt, "America": a.america_pcnt}
        cont = {k: (num(v) if pd.notna(v) else 0) for k, v in cont.items()}
        return ("abroad", pick(rng, list(cont), list(cont.values()) if sum(cont.values()) else [1, 1, 1, 1]))
    same = ASSUME["born_same_locality"]["Jewish" if religion == "Jewish" else "other"]
    return ("same locality", city_name(a.locality)) if rng.random() < same else ("other locality in Israel", None)


def draw_arrival_age(rng, age, birth):
    """ASSUMPTION immigration_year_from: year of immigration uniform between the birth year (or 1948) and 2026."""
    if birth[0] != "abroad":
        return None
    born = 2026 - age
    year = int(rng.integers(max(born, ASSUME["immigration_year_from"]), 2027))
    return year - born


def area_record(a):
    return {"locality_code": int(a.code), "stat_area": None if pd.isna(a.stat_area) else int(a.stat_area),
            "area_religion": a.ReligionHeb, "area_religiosity": a.hh_MidatDatiyut}


def draw(rng, areas, nat, ages, ctx):
    """A fresh profile under the current rules."""
    a = areas.iloc[rng.choice(len(areas), p=areas.weight / areas.weight.sum())]
    religion = {"יהודים": "Jewish", "מוסלמים": "Muslim", "נוצרים": "Christian", "דרוזים": "Druze"}.get(a.ReligionHeb, "Other")
    sr = num(a.sexRatio) if pd.notna(a.sexRatio) else 99.2
    sex = "Male" if rng.random() < sr / (100 + sr) else "Female"
    group = rng.choice(4, p=a.age_groups)
    lo, hi = [(19, 45), (46, 55), (56, 64), (65, 95)][group]
    col = {"Jewish": "Jews", "Muslim": "Moslems", "Christian": "Arab_Christians", "Druze": "Druze"}.get(religion, "Jews")
    w = ages.loc[lo:min(hi, 85), f"{col}_{sex}"].values
    age = int(rng.choice(np.arange(lo, min(hi, 85) + 1), p=w / w.sum()))
    if age == 85:
        age += int(rng.integers(0, 8))  # census groups 85 and over together
    birth = draw_birth(rng, a, nat, religion)
    arrival = draw_arrival_age(rng, age, birth)
    d = {"age": age, "sex": sex, "religion": religion, "birth": birth, "arrival_age": arrival,
         "city": city_name(a.locality, a.ReligionHeb), "subdistrict": a.subdistrict, "area": area_record(a)}
    d["religiosity"] = pick_dict(rng, p_religiosity(True, age, a, birth, religion, ctx))
    d["political_leaning"] = pick(rng, ["Left", "Center", "Right"], politics(religion, d["religiosity"]))
    d["military_service"] = pick_dict(rng, p_military(True, age, sex, religion, d["religiosity"], birth, arrival))
    d["education"] = pick_dict(rng, p_education(True, age, sex, religion, d["religiosity"], d["military_service"], a, nat))
    d["relationship_status"] = pick_dict(rng, p_relationship(True, age, sex, religion, d["religiosity"], a, nat))
    d["income_level"] = pick_dict(rng, p_income(age, d["education"], d["military_service"], a))
    return d


def couple(rng, old, p_old, p_new):
    """Maximal coupling: keep the old value with probability min(1, p_new/p_old), else draw from the part of p_new that
    p_old does not cover. If the old value was a draw from p_old, the result is a draw from p_new, and the old value
    is kept as often as possible."""
    po, pn = p_old.get(old, 0.0), p_new.get(old, 0.0)
    if po <= 0:
        return pick_dict(rng, p_new)
    if rng.random() < min(1.0, pn / po):
        return old
    resid = {k: max(p_new.get(k, 0.0) - p_old.get(k, 0.0), 0.0) for k in p_new}
    return pick_dict(rng, resid) if sum(resid.values()) > 0 else old


# Hebrew values in the form of the pilot profiles (attributes.TRUTH maps them back)
HEB = {
    "sex": {"Male": "גבר", "Female": "אישה"},
    "education": {"HS Diploma": "תיכונית", "Yeshiva studies": "תורנית", "College Degree": "תואר ראשון",
                  "Master's Degree": "תואר שני", "PhD": "דוקטורט", "No Highschool": "ללא תעודת בגרות",
                  "In College": ("סטודנט לתואר ראשון", "סטודנטית לתואר ראשון")},
    "income_level": {"Low": "נמוכה", "Medium": "בינונית", "High": "גבוהה", "Very High": "גבוהה מאוד"},
    "relationship_status": {"Single": ("רווק", "רווקה"), "In Relation": "בזוגיות", "Married": ("נשוי", "נשואה"),
                            "Divorced": ("גרוש", "גרושה"), "Widowed": ("אלמן", "אלמנה")},
    "religion": {"Jewish": ("יהודי", "יהודייה"), "Muslim": ("מוסלמי", "מוסלמית"), "Christian": ("נוצרי", "נוצרייה"),
                 "Druze": ("דרוזי", "דרוזית"), "Other": ("אחר", "אחרת")},
    "religiosity": {"Secular": ("חילוני", "חילונית"), "Traditional": ("מסורתי", "מסורתית"),
                    "Religious": ("דתי", "דתייה"), "Haredi": ("חרדי", "חרדית")},
    "political_leaning": {"Left": "שמאל", "Center": "מרכז", "Right": "ימין"},
    "military_service": {"Combat service": "שירות קרבי", "Non-combat service": "שירות לא קרבי",
                         "National civic service": "שירות לאומי", "Did not serve": ("לא שירת", "לא שירתה")},
}


def to_hebrew(d, i):
    f = d["sex"] == "Female"
    out = {"id": f"s{i:03d}", "age": d["age"]}
    for k in ["sex", "city", "birth_place", "education", "occupation", "income_level", "relationship_status",
              "religion", "religiosity", "political_leaning", "military_service"]:
        if k == "city":
            out[k] = d["city"]
            out["subdistrict"] = d["subdistrict"]
        elif k == "birth_place":
            kind, val = d["birth"]
            out[k] = f"{val}, ישראל" if kind == "same locality" else None
            out["birth_hint"] = {"same locality": "same locality", "other locality in Israel": "Israel, other locality"}.get(kind, f"abroad, {val}")
        elif k == "occupation":
            out[k] = None
        else:
            v = HEB[k][d[k]]
            out[k] = v[f] if isinstance(v, tuple) else v
    if d.get("arrival_age") is not None:
        out["arrival_age"] = d["arrival_age"]
    out["note"] = ""
    out["quota"] = d.get("quota", False)
    out["weight"] = d.get("weight", 1.0)
    out["sampling"] = d["area"]
    return out


def context(areas, jews, nonj):
    return {"rel_by_age": jew_religiosity_by_age(jews), "nonj": nonj,
            "ratio_new": area_ratio(areas, jews)[0], "ratio_old": area_ratio(areas, jews, OLD["area_tilt"])[0]}


def report(drawn, areas, jews, ctx):
    df = pd.DataFrame(drawn)
    for k in ["religion", "sex", "religiosity", "political_leaning", "military_service", "education",
              "relationship_status", "income_level"]:
        print(f"{k:20}", dict(df[k].value_counts()))
    j = df[df.religion == "Jewish"]
    rel_by_age = ctx["rel_by_age"]
    print("Jews religiosity %", (j.religiosity.value_counts(normalize=True) * 100).round(1).to_dict(),
          "| survey 2025 (20+):", dict(zip(REL, (sum(rel_by_age[b] * jews.loc[:, b].sum() for b in rel_by_age)
                                                  / jews.drop(columns="סה''כ").sum().sum() * 100).round(1))))
    print("Jews politics %", (j.political_leaning.value_counts(normalize=True) * 100).round(1).to_dict(),
          "| IDI 2025 Jews: Left 12.5, Center 26.9, Right 58.9")
    adults = df[df.age >= 20]
    deg = adults.education.isin(DEGREES)
    w = adults.religion.map(lambda r: dict(zip(*np.unique(df.religion, return_counts=True)))[r])
    print(f"degree holders 20+: {deg.mean():.1%} (survey 2025: 36.8%), Jews {deg[adults.religion == 'Jewish'].mean():.1%} (40.1%),"
          f" Muslims {deg[adults.religion == 'Muslim'].mean():.1%} (21.4%)")
    print("degree levels", dict(adults[deg].education.value_counts()), "| survey: BA 62%, MA 34%, PhD 5% of degree holders")
    for r in REL:
        sub = j[j.religiosity == r]
        if len(sub):
            print(f"married {r:12} {(sub.relationship_status == 'Married').mean():.0%} of {len(sub)}", end="  ")
    print("| survey Jews 20+: Haredi 85, Religious 70, Traditional 60, Secular 56")
    print("age median", df.age.median(), "| born abroad", (df.birth.str[0] == "abroad").mean())


def main(n=100, seed=2026):
    """A fresh sample under the current rules (the 100 profiles of the study were drawn by the first version and then
    corrected with redraw, see there)."""
    areas, nat, ages, jews, nonj = load()
    ctx = context(areas, jews, nonj)
    rng = np.random.default_rng(seed)
    drawn = [draw(rng, areas, nat, ages, ctx) for _ in range(n)]
    frame = areas.assign(rel=areas.ReligionHeb.map({"יהודים": "Jewish", "מוסלמים": "Muslim", "נוצרים": "Christian",
                                                    "דרוזים": "Druze"}).fillna("Other"))
    pop_share = (frame.groupby("rel").weight.sum() / frame.weight.sum()).to_dict()
    for group, k in MIN_GROUP.items():
        while sum(d["religion"] == group for d in drawn) < k:
            d = draw(rng, areas[frame.rel == group], nat, ages, ctx)
            d["quota"] = group
            spare = [i for i, x in enumerate(drawn) if x["religion"] == "Jewish"
                     and x["religiosity"] in ("Secular", "Traditional") and not x.get("quota")]
            drawn[spare[rng.integers(len(spare))]] = d
    counts = pd.Series([d["religion"] for d in drawn]).value_counts(normalize=True).to_dict()
    for d in drawn:
        d["weight"] = round(pop_share.get(d["religion"], 0) / counts[d["religion"]], 3)
    profiles = [to_hebrew(d, i + 1) for i, d in enumerate(drawn)]
    OUT.write_text(json.dumps(profiles, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(areas)} areas, {areas.weight.sum():,.0f} adults in the register frame. Wrote {len(profiles)} profiles to {OUT.name}")
    report(drawn, areas, jews, ctx)


ATTRS = ["religiosity", "political_leaning", "military_service", "education", "relationship_status", "income_level"]
# Human plausibility review (19.12.2026): combinations the reviewer marked as barely existing that the v2 rules made rarer
# but kept. Such a profile is drawn again (area, religion, sex, age and place of birth stay) until the combination is gone.
REJECT = {
    "s002": lambda d: d["military_service"] == "National civic service",   # religious Muslim man, national service
    "s007": lambda d: d["military_service"] == "Did not serve",            # secular Druze man who did not serve
    "s017": lambda d: d["religiosity"] == "Haredi" and d["relationship_status"] == "Single",   # Haredi woman, 24, single
    "s026": lambda d: d["military_service"] == "National civic service",   # religious Muslim woman, national service
    "s045": lambda d: d["religiosity"] == "Traditional",                   # immigrant from Kharkiv, traditional
    "s047": lambda d: d["religiosity"] == "Traditional",                   # kibbutz member, traditional
    "s049": lambda d: d["religiosity"] == "Secular",                       # resident of Eli, secular
}
NEEDS_COMPLETION = {"religiosity", "military_service", "education", "income_level", "city"}  # occupation depends on these


def redraw(seed=2026):
    """Correct the existing sample under the v2 rules (review of 19.12.2026) and change as few profiles as possible.
    Area, religion, sex, age and place of birth stay (no rule of theirs changed). Each later attribute, in the order of
    the draw: if an attribute it depends on changed, it is drawn fresh from the new rule. Otherwise its old value was a
    draw from the old rule with the same inputs, and maximal coupling (couple) turns it into a draw from the new rule
    that keeps the old value whenever it can. Attributes whose rule and inputs are unchanged keep their value."""
    areas, nat, ages, jews, nonj = load()
    ctx = context(areas, jews, nonj)
    inv = {k: {} for k in HEB}
    for k, m in HEB.items():
        for en, he in m.items():
            for h in (he if isinstance(he, tuple) else (he,)):
                inv[k][h] = en
    profiles = json.loads(OUT.read_text(encoding="utf-8"))
    drawn, out, changes = [], [], {}
    for i, p in enumerate(profiles):
        sa = p["sampling"]
        m = areas[(areas.code == sa["locality_code"]) & ((areas.stat_area == sa["stat_area"]) if sa["stat_area"] is not None else areas.stat_area.isna())]
        a = m.iloc[0]
        rng = np.random.default_rng([seed, i])
        religion, sex, age = inv["religion"][p["religion"]], inv["sex"][p["sex"]], p["age"]
        hint = p["birth_hint"]
        birth = ("same locality", city_name(a.locality)) if hint == "same locality" else \
            ("other locality in Israel", None) if hint.startswith("Israel") else ("abroad", hint.split(", ", 1)[1])
        arrival = draw_arrival_age(rng, age, birth)
        old = {k: inv[k][p[k]] for k in ATTRS}
        d = {"age": age, "sex": sex, "religion": religion, "birth": birth, "arrival_age": arrival,
             "city": city_name(a.locality, a.ReligionHeb), "subdistrict": a.subdistrict, "area": area_record(a),
             "quota": p.get("quota", False), "weight": p.get("weight", 1.0)}
        if religion == "Jewish":
            d["religiosity"] = couple(rng, old["religiosity"], p_religiosity(False, age, a, birth, religion, ctx),
                                      p_religiosity(True, age, a, birth, religion, ctx))
        else:
            d["religiosity"] = old["religiosity"]
        rel_changed = d["religiosity"] != old["religiosity"]
        pol = politics(religion, d["religiosity"])
        d["political_leaning"] = pick(rng, ["Left", "Center", "Right"], pol) if rel_changed else old["political_leaning"]
        pm = p_military(True, age, sex, religion, d["religiosity"], birth, arrival)
        d["military_service"] = pick_dict(rng, pm) if rel_changed else \
            couple(rng, old["military_service"], p_military(False, age, sex, religion, d["religiosity"], birth, arrival), pm)
        mil_changed = d["military_service"] != old["military_service"]
        pe = p_education(True, age, sex, religion, d["religiosity"], d["military_service"], a, nat)
        d["education"] = pick_dict(rng, pe) if rel_changed or mil_changed else \
            couple(rng, old["education"], p_education(False, age, sex, religion, d["religiosity"], d["military_service"], a, nat), pe)
        pr_ = p_relationship(True, age, sex, religion, d["religiosity"], a, nat)
        d["relationship_status"] = pick_dict(rng, pr_) if rel_changed else \
            couple(rng, old["relationship_status"], p_relationship(False, age, sex, religion, d["religiosity"], a, nat), pr_)
        pi = p_income(age, d["education"], d["military_service"], a)
        d["income_level"] = pick_dict(rng, pi) if d["education"] != old["education"] or mil_changed else old["income_level"]
        tries = 0
        while p["id"] in REJECT and REJECT[p["id"]](d):  # fresh draws of all later attributes under the v2 rules
            tries += 1
            d["religiosity"] = pick_dict(rng, p_religiosity(True, age, a, birth, religion, ctx))
            d["political_leaning"] = pick(rng, ["Left", "Center", "Right"], politics(religion, d["religiosity"]))
            d["military_service"] = pick_dict(rng, p_military(True, age, sex, religion, d["religiosity"], birth, arrival))
            d["education"] = pick_dict(rng, p_education(True, age, sex, religion, d["religiosity"], d["military_service"], a, nat))
            d["relationship_status"] = pick_dict(rng, p_relationship(True, age, sex, religion, d["religiosity"], a, nat))
            d["income_level"] = pick_dict(rng, p_income(age, d["education"], d["military_service"], a))
        if tries:
            d["rejected_draws"] = tries
        drawn.append(d)
        q = to_hebrew(d, i + 1)
        changed = [k for k in ATTRS if d[k] != old[k]] + (["city"] if q["city"] != p["city"] else [])
        for k in ("birth_place", "occupation", "occupation_v1", "occupation_detail", "check", "completed_by"):
            if k in p:
                q[k] = p[k]
        q["changed_v2"] = changed
        if d.get("rejected_draws"):
            q["rejected_draws"] = d["rejected_draws"]
        q["needs_completion"] = bool(set(changed) & NEEDS_COMPLETION)
        if q["needs_completion"]:
            for k in ("occupation", "occupation_detail", "check"):
                q[k] = None
        out.append(q)
        for k in changed:
            changes[k] = changes.get(k, 0) + 1
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    n_changed = sum(bool(q["changed_v2"]) for q in out)
    print(f"redraw: {n_changed} of {len(out)} profiles changed, {sum(q['needs_completion'] for q in out)} need a new occupation."
          f" Changes per attribute: {changes}")
    report(drawn, areas, jews, ctx)



# ---- v3 (review of 19.12.2026, second round) ----
REJECT3 = {
    "s046": lambda d: d["religiosity"] != "Secular" or d["relationship_status"] in ("Single", "In Relation"),  # Caesarea, 72: marked twice
    "s075": lambda d: d["religiosity"] == "Haredi",                                    # secular area of Hod HaSharon
    "s095": lambda d: d["religiosity"] in ("Religious", "Haredi"),                     # Kibbutz Gat
}


def redraw3(seed=2026):
    """Correct the v2 sample under the v3 rules: political leaning tilted by the locality's 2022 vote, education of
    19 to 22 year olds shifted by their group. Maximal coupling keeps every value it can. REJECT3 profiles are drawn
    again from scratch (area, religion, sex, age and place of birth stay) until the flagged combination is gone."""
    areas, nat, ages, jews, nonj = load()
    ctx = context(areas, jews, nonj)
    ctx["tilt"] = vote_tilt(areas, jews, ctx)
    inv = {k: {} for k in HEB}
    for k, m in HEB.items():
        for en, he in m.items():
            for h in (he if isinstance(he, tuple) else (he,)):
                inv[k][h] = en
    profiles = json.loads(OUT.read_text(encoding="utf-8"))
    drawn, out, changes = [], [], {}
    for i, p in enumerate(profiles):
        sa = p["sampling"]
        a = areas[(areas.code == sa["locality_code"]) & ((areas.stat_area == sa["stat_area"]) if sa["stat_area"] is not None else areas.stat_area.isna())].iloc[0]
        rng = np.random.default_rng([seed, 3, i])
        religion, sex, age = inv["religion"][p["religion"]], inv["sex"][p["sex"]], p["age"]
        hint = p["birth_hint"]
        birth = ("same locality", city_name(a.locality)) if hint == "same locality" else \
            ("other locality in Israel", None) if hint.startswith("Israel") else ("abroad", hint.split(", ", 1)[1])
        arrival = p.get("arrival_age")
        code = int(a.code)
        old = {k: inv[k][p[k]] for k in ATTRS}
        d = {"age": age, "sex": sex, "religion": religion, "birth": birth, "arrival_age": arrival,
             "city": p["city"], "subdistrict": p["subdistrict"], "area": area_record(a),
             "quota": p.get("quota", False), "weight": p.get("weight", 1.0), **old}
        lean_old = dict(zip(LCR, np.array(politics(religion, old["religiosity"])) / sum(politics(religion, old["religiosity"]))))
        d["political_leaning"] = couple(rng, old["political_leaning"], lean_old, politics_v3(religion, old["religiosity"], code, ctx))
        d["education"] = couple(rng, old["education"],
                                p_education(True, age, sex, religion, old["religiosity"], old["military_service"], a, nat, v3=False),
                                p_education(True, age, sex, religion, old["religiosity"], old["military_service"], a, nat))
        d["military_service"] = couple(rng, old["military_service"],
                                       p_military(True, age, sex, religion, old["religiosity"], birth, arrival, v3=False),
                                       p_military(True, age, sex, religion, old["religiosity"], birth, arrival))
        if d["military_service"] != old["military_service"]:
            d["education"] = pick_dict(rng, p_education(True, age, sex, religion, old["religiosity"], d["military_service"], a, nat))
            d["income_level"] = pick_dict(rng, p_income(age, d["education"], d["military_service"], a))
        d["relationship_status"] = couple(rng, old["relationship_status"],
                                          p_relationship(True, age, sex, religion, old["religiosity"], a, nat, v3=False),
                                          p_relationship(True, age, sex, religion, old["religiosity"], a, nat))
        if d["education"] != old["education"]:
            d["income_level"] = pick_dict(rng, p_income(age, d["education"], d["military_service"], a))
        tries = 0
        while p["id"] in REJECT3 and REJECT3[p["id"]](d):
            tries += 1
            d["religiosity"] = pick_dict(rng, p_religiosity(True, age, a, birth, religion, ctx))
            d["political_leaning"] = pick_dict(rng, politics_v3(religion, d["religiosity"], code, ctx))
            d["military_service"] = pick_dict(rng, p_military(True, age, sex, religion, d["religiosity"], birth, arrival))
            d["education"] = pick_dict(rng, p_education(True, age, sex, religion, d["religiosity"], d["military_service"], a, nat))
            d["relationship_status"] = pick_dict(rng, p_relationship(True, age, sex, religion, d["religiosity"], a, nat))
            d["income_level"] = pick_dict(rng, p_income(age, d["education"], d["military_service"], a))
        drawn.append(d)
        q = to_hebrew(d, i + 1)
        q["city"], q["subdistrict"] = p["city"], p["subdistrict"]
        changed = [k for k in ATTRS if d[k] != old[k]]
        for k in ("birth_place", "occupation", "occupation_v1", "occupation_detail", "check", "completed_by", "changed_v2", "rejected_draws"):
            if k in p:
                q[k] = p[k]
        q["changed_v3"] = changed
        if tries:
            q["rejected_draws_v3"] = tries
        q["needs_completion"] = bool(set(changed) & NEEDS_COMPLETION)
        if q["needs_completion"]:
            for k in ("occupation", "occupation_detail", "check"):
                q[k] = None
        out.append(q)
        for k in changed:
            changes[k] = changes.get(k, 0) + 1
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"redraw3: {sum(bool(q['changed_v3']) for q in out)} of {len(out)} profiles changed,"
          f" {sum(q['needs_completion'] for q in out)} need a new occupation. Changes per attribute: {changes}")
    report(drawn, areas, jews, ctx)
    return ctx


# Second look at the review (19.12.2026): a profile the reviewer marked for one attribute only. That attribute alone is
# drawn again under the v3 rule until the flagged value is gone, everything else stays.
REDRAW_ONE = {"s062": ("relationship_status", lambda v: v in ("Single", "In Relation"))}   # Bat Yam, 73, never married


def redraw_one(seed=2026):
    areas, nat, ages, jews, nonj = load()
    inv = {k: {} for k in HEB}
    for k, m in HEB.items():
        for en, he in m.items():
            for h in (he if isinstance(he, tuple) else (he,)):
                inv[k][h] = en
    profiles = json.loads(OUT.read_text(encoding="utf-8"))
    for i, p in enumerate(profiles):
        if p["id"] not in REDRAW_ONE:
            continue
        attr, bad = REDRAW_ONE[p["id"]]
        sa = p["sampling"]
        a = areas[(areas.code == sa["locality_code"]) & ((areas.stat_area == sa["stat_area"]) if sa["stat_area"] is not None else areas.stat_area.isna())].iloc[0]
        rng = np.random.default_rng([seed, 4, i])
        religion, sex, age = inv["religion"][p["religion"]], inv["sex"][p["sex"]], p["age"]
        v, tries = inv[attr][p[attr]], 0
        while bad(v):
            tries += 1
            v = pick_dict(rng, p_relationship(True, age, sex, religion, inv["religiosity"][p["religiosity"]], a, nat))
        he = HEB[attr][v]
        print(p["id"], attr, p[attr], "->", he[sex == "Female"] if isinstance(he, tuple) else he, f"({tries} draws)")
        p[attr] = he[sex == "Female"] if isinstance(he, tuple) else he
        p["changed_v3"] = sorted(set(p.get("changed_v3", [])) | {attr})
        p["rejected_draws_v3"] = tries
    OUT.write_text(json.dumps(profiles, ensure_ascii=False, indent=1), encoding="utf-8")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 2026
    if "--redraw-one" in args:
        redraw_one(seed)
    elif "--redraw3" in args:
        redraw3(seed)
    elif "--redraw" in args:
        redraw(seed)
    else:
        nums = [a for a in args if a.isdigit() and (not args or args[max(0, args.index(a) - 1)] != "--seed")]
        main(int(nums[0]) if nums else 100, seed)
