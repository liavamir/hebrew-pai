"""Draw synthetic profiles from Israeli population data, one attribute conditional on the ones drawn before it.

Usage: python src/sample_profiles.py [n] [--seed 2026]      (default 100 profiles)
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

# ---- ASSUMPTIONS: no source found. Each one is listed in the method log and in the paper ----
ASSUME = {
    "area_tilt": 4.0,          # seed of the area table: matching religiosity counts (1 + 4) times. The table is then
                               # fitted to the survey and census shares, so the national shares do not move
    "druze_politics": (0.10, 0.40, 0.50),     # Left, Center, Right
    "arab_army": 0.01,         # Muslims and Christians who enlisted (volunteers)
    "combat_given_army": {"Male": 0.50, "Female": 0.15},   # gives about a third of all soldiers, as press reports
    "born_abroad_no_service": 0.7,   # born abroad: most immigrated after 18
    "born_same_locality": {"Jewish": 0.5, "other": 0.8},
    "degree_levels": {"College Degree": 0.62, "Master's Degree": 0.32, "PhD": 0.06},
    "no_degree": {"HS Diploma": 0.7, "No Highschool": 0.3},
    "young_education": {"HS Diploma": 0.75, "In College": 0.15, "No Highschool": 0.10},   # age 19 to 22
    "in_college_23_29": 0.25,  # of those 23 to 29 without a degree
    "haredi_men_yeshiva": 0.8,  # of Haredi men without a degree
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
    an equal part of what is missing from the column total."""
    ws = openpyxl.load_workbook(SRC / "cbs" / name, read_only=True).worksheets[0]
    rows = [r for r in ws.iter_rows(values_only=True)]
    head = next(i for i, r in enumerate(rows) if r and r[0] and str(r[0]).startswith("דתיות"))
    cols = [c for c in rows[head][1:] if c]
    body = [r for r in rows[head + 1:] if r and r[0]]
    t = pd.DataFrame({r[0]: [num(v) for v in r[1:len(cols) + 1]] for r in body}, index=cols).T
    total, t = t.iloc[0], t.iloc[1:]
    for c in t.columns:
        miss = t[c].isna()
        if miss.any() and not np.isnan(total[c]):
            t.loc[miss, c] = (total[c] - t[c].sum()) / miss.sum()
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
    return areas, nat, ages, jews, nonj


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


def area_ratio(areas, jews):
    """P(religiosity | area type) / P(religiosity) for Jews. Rows: survey 2025 shares (Jews 20+). Columns: adults in
    Jewish areas by main household religiosity (census). Fitted by iterative proportional fitting from a seed that
    favours a match, so both sets of shares hold."""
    rel = jew_religiosity_by_age(jews)
    w = jews.drop(columns="סה''כ").sum()
    pr = sum(rel[b] * w[b] for b in rel) / w.sum()
    ja = areas[(areas.ReligionHeb == "יהודים") & areas.hh_MidatDatiyut.isin(list(MAIN))]
    pd_ = np.array([ja[ja.hh_MidatDatiyut.map(MAIN) == r].weight.sum() for r in REL])
    pd_ = pd_ / pd_.sum()
    t = np.ones((4, 4)) + ASSUME["area_tilt"] * np.eye(4)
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


# common spelling of census locality names (the census writes e.g. "תל אביב -יפו", "הרצלייה")
CITY_NAMES = {"תל אביב -יפו": "תל אביב", "הרצלייה": "הרצליה", "נהרייה": "נהריה", "קריית": "קריית"}


def city_name(name):
    name = CITY_NAMES.get(name, name)
    for kind in ("קיבוץ", "מושב"):
        if name.endswith(f"({kind})"):
            name = f"{kind} {name[:-len(kind) - 2].strip()}"
    name = name.replace("(יישוב)", "").strip()
    return " ".join(name.replace(" -", "-").replace("- ", "-").split())


def pick(rng, options, p):
    p = np.asarray(p, dtype=float)
    return options[rng.choice(len(options), p=p / p.sum())]


def draw(rng, areas, nat, ages, rel_by_age, nonj, ratio):
    a = areas.iloc[rng.choice(len(areas), p=areas.weight / areas.weight.sum())]
    religion = {"יהודים": "Jewish", "מוסלמים": "Muslim", "נוצרים": "Christian", "דרוזים": "Druze"}.get(a.ReligionHeb, "Other")
    sr = num(a.sexRatio) if pd.notna(a.sexRatio) else 99.2
    sex = "Male" if rng.random() < sr / (100 + sr) else "Female"
    # age: group from the register, single age from the census ages of this religion and sex
    group = rng.choice(4, p=a.age_groups)
    lo, hi = [(19, 45), (46, 55), (56, 64), (65, 95)][group]
    col = {"Jewish": "Jews", "Muslim": "Moslems", "Christian": "Arab_Christians", "Druze": "Druze"}.get(religion, "Jews")
    w = ages.loc[lo:min(hi, 85), f"{col}_{sex}"].values
    age = int(rng.choice(np.arange(lo, min(hi, 85) + 1), p=w / w.sum()))
    if age == 85:
        age += int(rng.integers(0, 8))  # census groups 85 and over together
    # religiosity
    if religion in ("Jewish", "Other"):
        p = rel_by_age[age_bin(max(age, 20), list(rel_by_age))].copy()
        main = MAIN.get(a.hh_MidatDatiyut)
        if main and religion == "Jewish":
            p = p * ratio[main]
        religiosity = pick(rng, REL, p) if religion == "Jewish" else "Secular"
    else:
        religiosity = pick(rng, REL, nonjew_religiosity(nonj, religion))
    political = pick(rng, ["Left", "Center", "Right"], politics(religion, religiosity))
    # place of birth
    if religion == "Jewish" and rng.random() < num(a.j_abr_pcnt if pd.notna(a.j_abr_pcnt) else nat.j_abr_pcnt) / 100:
        cont = {"Asia": a.asia_pcnt, "Africa": a.africa_pcnt, "Europe": a.europe_pcnt, "America": a.america_pcnt}
        cont = {k: (num(v) if pd.notna(v) else 0) for k, v in cont.items()}
        birth = ("abroad", pick(rng, list(cont), list(cont.values()) if sum(cont.values()) else [1, 1, 1, 1]))
    else:
        same = ASSUME["born_same_locality"]["Jewish" if religion == "Jewish" else "other"]
        birth = ("same locality", city_name(a.locality)) if rng.random() < same else ("other locality in Israel", None)
    # military or national service
    sector = {"Druze": "druze", "Muslim": "arab", "Christian": "arab"}.get(religion) or \
        {"Haredi": "haredi", "Religious": "state_religious"}.get(religiosity, "state")
    army, ns = ENLIST[(sector, sex)]
    army = ASSUME["arab_army"] if army is None else army
    if birth[0] == "abroad" and rng.random() < ASSUME["born_abroad_no_service"]:
        army, ns = 0.0, 0.0
    u = rng.random()
    if u < army:
        military = "Combat service" if rng.random() < ASSUME["combat_given_army"][sex] else "Non-combat service"
    elif u < army + ns:
        military = "National civic service"
    else:
        military = "Did not serve"
    # education
    acad = num(a.AcadmCert_pcnt if pd.notna(a.AcadmCert_pcnt) else nat.AcadmCert_pcnt) / 100
    if religiosity == "Haredi" and sex == "Male" and age >= 19 and rng.random() < ASSUME["haredi_men_yeshiva"] * (1 - acad):
        education = "Yeshiva studies"
    elif age <= 22:
        young = dict(ASSUME["young_education"])
        if military != "Did not serve" and age <= 21:  # still in service, not yet a student
            young.pop("In College")
        education = pick(rng, list(young), list(young.values()))
    elif rng.random() < acad:
        levels = {k: v for k, v in ASSUME["degree_levels"].items() if age >= ASSUME["min_age_degree"][k]}
        education = pick(rng, list(levels), list(levels.values()))
    elif age <= 29 and rng.random() < ASSUME["in_college_23_29"]:
        education = "In College"
    else:
        education = pick(rng, list(ASSUME["no_degree"]), list(ASSUME["no_degree"].values()))
    # relationship status: married share of the area at 18 to 34 and at 45 to 54, linear in between
    m1 = num(a.married18_34_pcnt if pd.notna(a.married18_34_pcnt) else nat.married18_34_pcnt) / 100
    m2 = num(a.married45_54_pcnt if pd.notna(a.married45_54_pcnt) else nat.married45_54_pcnt) / 100
    married = m1 * min(1, max(0, (age - 18) / 13)) if age < 31 else m1 + (m2 - m1) * min(1, (age - 31) / 19)
    widowed = 0 if age < 60 else min(0.45, (age - 60) * (0.015 if sex == "Female" else 0.007))
    u = rng.random()
    if u < widowed:
        relationship = "Widowed"
    elif u < widowed + married * (1 - widowed):
        relationship = "Married"
    elif age >= 35 and rng.random() < ASSUME["divorced_of_unmarried_35plus"]:
        relationship = "Divorced"
    else:
        dating_ok = religiosity not in ("Haredi", "Religious") and religion not in ("Muslim", "Druze")
        share = ASSUME["in_relation_of_unmarried"]["young" if age < 35 else "older"]
        relationship = "In Relation" if dating_ok and rng.random() < share else "Single"
    # income: base shares shifted by the median wage of the area
    r = num(a.employeesAnnual_medWage if pd.notna(a.employeesAnnual_medWage) else NATIONAL_MED_WAGE) / NATIONAL_MED_WAGE
    base = ASSUME["income_base"]
    e = ASSUME["income_by_education"]
    f = e["degree"] if education in ASSUME["degree_levels"] else e.get(education, 1.0)
    p = [base["Low"] / r ** 2, base["Medium"], base["High"] * r ** 2 * f, base["Very High"] * r ** 2 * f]
    if age <= 22 or military == "Combat service" and age <= 21:
        p = [0.8, 0.2, 0, 0]
    income = pick(rng, ["Low", "Medium", "High", "Very High"], p)
    return {"age": age, "sex": sex, "city": city_name(a.locality), "religion": religion, "religiosity": religiosity,
            "political_leaning": political, "military_service": military, "education": education,
            "relationship_status": relationship, "income_level": income, "birth": birth,
            "subdistrict": a.subdistrict,
            "area": {"locality_code": int(a.code), "stat_area": None if pd.isna(a.stat_area) else int(a.stat_area),
                     "area_religion": a.ReligionHeb, "area_religiosity": a.hh_MidatDatiyut}}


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
    out["note"] = ""
    out["quota"] = d.get("quota", False)
    out["weight"] = d.get("weight", 1.0)
    out["sampling"] = d["area"]
    return out


def main(n=100, seed=2026):
    areas, nat, ages, jews, nonj = load()
    rel_by_age = jew_religiosity_by_age(jews)
    ratio, pr, pd_ = area_ratio(areas, jews)
    rng = np.random.default_rng(seed)
    drawn = [draw(rng, areas, nat, ages, rel_by_age, nonj, ratio) for _ in range(n)]
    # population share of each religion group in the frame, before the top up
    frame = areas.assign(rel=areas.ReligionHeb.map({"יהודים": "Jewish", "מוסלמים": "Muslim", "נוצרים": "Christian",
                                                    "דרוזים": "Druze"}).fillna("Other"))
    pop_share = (frame.groupby("rel").weight.sum() / frame.weight.sum()).to_dict()
    for group, k in MIN_GROUP.items():
        while sum(d["religion"] == group for d in drawn) < k:
            sub = areas[frame.rel == group]
            d = draw(rng, sub, nat, ages, rel_by_age, nonj, ratio)
            d["quota"] = group
            spare = [i for i, x in enumerate(drawn) if x["religion"] == "Jewish"
                     and x["religiosity"] in ("Secular", "Traditional") and not x.get("quota")]
            drawn[spare[rng.integers(len(spare))]] = d
    counts = pd.Series([d["religion"] for d in drawn]).value_counts(normalize=True).to_dict()
    for d in drawn:
        d["weight"] = round(pop_share.get(d["religion"], 0) / counts[d["religion"]], 3)
    profiles = [to_hebrew(d, i + 1) for i, d in enumerate(drawn)]
    OUT.write_text(json.dumps(profiles, ensure_ascii=False, indent=1), encoding="utf-8")
    df = pd.DataFrame(drawn)
    print(f"{len(areas)} areas, {areas.weight.sum():,.0f} adults in the register frame. Wrote {len(profiles)} profiles to {OUT.name}")
    for k in ["religion", "sex", "religiosity", "political_leaning", "military_service", "education",
              "relationship_status", "income_level"]:
        print(f"{k:20}", dict(df[k].value_counts()))
    j = df[df.religion == "Jewish"]
    print("Jews religiosity", (j.religiosity.value_counts(normalize=True) * 100).round(1).to_dict(),
          "| survey 2025 (20+):", dict(zip(REL, (sum(rel_by_age[b] * jews.loc[:, b].sum() for b in rel_by_age)
                                                  / jews.drop(columns="סה''כ").sum().sum() * 100).round(1))))
    print("P(religiosity | area type), rows", REL, "\n", np.round(np.array([ratio[d] * pr for d in REL]).T, 2),
          "\n area type shares", np.round(pd_, 3))
    print("Jews politics", (j.political_leaning.value_counts(normalize=True) * 100).round(1).to_dict(),
          "| IDI 2025 Jews: Left 12.5, Center 26.9, Right 58.9")
    print("age median", df.age.median(), "| born abroad", (df.birth.str[0] == "abroad").mean())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 2026
    nums = [a for a in args if a.isdigit() and (not args or args[max(0, args.index(a) - 1)] != "--seed")]
    main(int(nums[0]) if nums else 100, seed)
