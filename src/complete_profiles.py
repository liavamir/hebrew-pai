"""Complete the sampled profiles with the two free-text attributes the census cannot give, and check each profile.

Usage: python src/complete_profiles.py            (profiles that still have no occupation)
       python src/complete_profiles.py --occupation  (rewrite the occupation of every profile, see OCCUPATION)
The first pass (v1) gave about ten truck drivers, most of them Arab men, and many kindergarten aides and shop
assistants. The second pass asks again for the occupation only, shows the occupations already given, and asks for the
real spread of occupations in the person's group.
The generator model (the same one that writes the comments) gets the whole profile and returns, as JSON:
occupation (Hebrew, in the form of the pilot profiles), the exact place of birth (following the sampled hint) and a
consistency note. The note only flags combinations that look unlikely. Nothing else in the profile is changed: the
human review of the profile table decides.
"""
import json
import re
import sys
from pathlib import Path

from llm import ask_claude

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "profiles" / "sampled_profiles.json"
GENERATOR = "fable"
FIELDS = ["age", "sex", "city", "subdistrict", "education", "income_level", "relationship_status", "religion",
          "religiosity", "political_leaning", "military_service"]

SYSTEM = ("You help build realistic synthetic profiles of adults living in Israel for an academic study. You know "
          "Israeli society, its sectors, localities, occupations and immigration history well. You answer with one JSON "
          "object and nothing else.")

PROMPT = """Profile (values in Hebrew):
{profile}
Place of birth, sampled: {hint}

Fill in:
1. "occupation": the person's occupation in Hebrew, a short noun phrase in the person's grammatical gender, e.g.
   "מורה לחינוך גופני", "סטודנטית לפסיכולוגיה ומלצרית", "גמלאית, לשעבר סייעת בגן ילדים", "אברך בכולל",
   "חייל בשירות סדיר בחטיבת חי\\"ר". It must fit age, sex, education, income level, religion, religiosity, locality and
   military or national service (a person aged 18 to 21 who served is most likely still serving). Prefer common
   occupations of people like this one in Israel over rare or striking ones.
2. "birth_place": in the form "<locality>, <country>" in Hebrew, e.g. "חיפה, ישראל", "קייב, אוקראינה".
   If the hint is "same locality", repeat the place of living. If it is "Israel, other locality", choose a real Israeli
   locality that fits the person's sector (a Muslim or Druze person: an Arab or Druze locality, a Haredi person: a
   locality with a Haredi community, and so on), usually not far from the place of living. If it is "abroad, <continent>",
   choose a country and city on that continent that fits the person's age and the main immigration waves to Israel.
3. "check": an empty string if the profile is plausible. Otherwise one short English sentence naming the combination
   that is unlikely in Israel. Do not change any value of the profile.

Answer only with: {{"occupation": "...", "birth_place": "...", "check": "..."}}"""


OCCUPATION = """Profile (values in Hebrew):
{profile}
- place of birth: {birth}

Occupations already given to other profiles in this data set:
{used}

Give this person's occupation in Hebrew, a short noun phrase in the person's grammatical gender (examples of the form:
"מורה לחינוך גופני", "סטודנטית לפסיכולוגיה ומלצרית", "גמלאית, לשעבר סייעת בגן ילדים", "אברך בכולל",
"חייל בשירות סדיר בחטיבת חי\"ר"). It must fit age, sex, education, income level, religion, religiosity, locality and
military or national service (a person aged 18 to 21 who served is most likely still serving).
Draw from the real spread of occupations in the person's group in Israel, not from the most typical one. For example,
Arab men with a high school diploma work in construction, transport, retail, services, industry, maintenance, health
support and small businesses, and Arab women work in education, health, retail, offices and care. Avoid repeating an
occupation from the list above unless nothing else fits, and avoid stereotypes.

Answer only with: {{"occupation": "..."}}"""


def rewrite_occupations():
    profiles = json.load(open(PATH, encoding="utf-8"))
    used = []
    for p in profiles:
        lines = "\n".join(f"- {k}: {p[k]}" for k in FIELDS)
        listed = "\n".join(f"- {o}" for o in used) or "- (none yet)"
        answer = ask_claude(SYSTEM, OCCUPATION.format(profile=lines, birth=p["birth_place"], used=listed), GENERATOR)
        p["occupation_v1"] = p.get("occupation_v1") or p["occupation"]
        p["occupation"] = json.loads(re.search(r"\{.*\}", answer, re.S).group(0))["occupation"].strip()
        used.append(p["occupation"])
        json.dump(profiles, open(PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(p["id"], p["occupation_v1"], "->", p["occupation"], flush=True)


def main():
    profiles = json.load(open(PATH, encoding="utf-8"))
    for p in profiles:
        if p.get("occupation"):
            continue
        lines = "\n".join(f"- {k}: {p[k]}" for k in FIELDS)
        answer = ask_claude(SYSTEM, PROMPT.format(profile=lines, hint=p["birth_hint"]), GENERATOR)
        m = re.search(r"\{.*\}", answer, re.S)
        got = json.loads(m.group(0))
        p["occupation"] = got["occupation"].strip()
        p["birth_place"] = got["birth_place"].strip()
        p["check"] = got.get("check", "").strip()
        p["completed_by"] = GENERATOR
        json.dump(profiles, open(PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)  # save after each
        print(p["id"], p["occupation"], "|", p["birth_place"], "|", p["check"], flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rewrite_occupations() if "--occupation" in sys.argv else main()
