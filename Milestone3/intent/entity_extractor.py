"""Entity extraction: message -> slot values (graph IDs) for the Cypher templates.

Accepts full names, surnames, first names, nicknames ("Checo"), team short names / aliases ("redbull",
"mercedes amg", "the Bulls"), team families ("Lotus"), circuits by name or city ("Monza", "Montreal"),
Grand Prix names ("British GP"), seasons ("2019", "'92"), ranges ("2014 to 2021", "the 80s", "since 2010")
and, for predictions, a grid slot ("P3", "starts 5th", "from pole") or a pit-lane start.

A name that matches several drivers or teams is narrowed by the season / race in the question; if more than
one is still possible the result carries an `ambiguous` issue and the assistant asks instead of guessing.
"""
import re

from kgdata import kg
from lexicon import COUNTRY_DEMONYM, _pattern, lexicon
from text_norm import normalize

# Policy for a name that matches several drivers. The brief: "if a name matches more than one driver, ask the user
# instead of guessing". Default = strict: always ask. The season / race in the question only SHORTENS the list of
# options (and a single remaining option becomes a yes/no confirmation); it never picks silently.
CONFIRM_WHEN_NARROWED = True   # False would use the only namesake who raced then, and state it
ASSUME_DOMINANT = False        # True would take a namesake with >= DOMINANT_SHARE of the starts ("Hamilton" -> Lewis)
DOMINANT_SHARE = 0.9

BACK_OF_GRID = 20         # "starts last / from the back" (a typical modern field; the form shows it and lets the user edit)

ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
           "ninth": 9, "tenth": 10, "last": None}


# ---------------------------------------------------------------------------------------------- raw mentions
def mentions(t):
    """[(start, term, {(type, key)})] in normalised text, in order of appearance."""
    t = t.replace("'s", "").replace("’s", "")
    return [(m.start(), m.group(1), lexicon()[m.group(1)]) for m in _pattern().finditer(t)], t


def parse_seasons(t):
    """-> {"season": y} or {"season_from": a, "season_to": b} or {} (text already normalised)."""
    lo, hi = kg().min_year, kg().max_year
    yr = r"(19[5-9]\d|20[0-4]\d)"
    m = re.search(rf"\b(between|from)\s+{yr}\s+(and|to|until|-)\s+{yr}\b", t) or re.search(rf"\b{yr}\s*(-|to|until)\s*{yr}\b", t)
    if m:
        ys = [int(g) for g in m.groups() if g and g.isdigit()]
        return {"season_from": min(ys), "season_to": max(ys)}
    decades = [int(x) for x in re.findall(r"\b(19[5-9]0|20[0-2]0)'?s\b", t)] + \
        [1900 + int(x) for x in re.findall(r"(?<![\d])'?([5-9]0)'?s\b", t)]
    if decades:                                       # "the 80s" -> 1980-1989; "the 60s and 70s" -> 1960-1979
        return {"season_from": min(decades), "season_to": min(max(decades) + 9, hi)}
    m = re.search(rf"\b(since|after|from)\s+{yr}\b", t)
    if m:
        a = int(m.group(2)) + (1 if m.group(1) == "after" else 0)
        return {"season_from": a, "season_to": hi}
    m = re.search(rf"\b(before|until|up to)\s+{yr}\b", t)
    if m:
        b = int(m.group(2)) - (1 if m.group(1) == "before" else 0)
        return {"season_from": lo, "season_to": b}
    m = re.search(r"\b(last|past)\s+(\d+|two|three|four|five|ten)\s+(seasons|years)\b", t)
    if m:                                             # relative to the last season in the data
        n = {"two": 2, "three": 3, "four": 4, "five": 5, "ten": 10}.get(m.group(2)) or int(m.group(2))
        return {"season_from": hi - n + 1, "season_to": hi}
    years = [int(y) for y in re.findall(rf"\b{yr}\b", t)]
    years += [(1900 if int(y) >= 50 else 2000) + int(y)
              for y in re.findall(r"(?:'|’|\bin |\bthe )(\d\d)\b(?!\w)(?!\s*(?:laps?|races?|drivers?|points?|wins?))", t)]
    if len(years) >= 2:
        return {"season_from": min(years), "season_to": max(years), "_years": years}
    if years:
        return {"season": years[0]}
    return {}


def parse_grid(t):
    """Pre-race grid slot for predictions -> {"grid": n} / {"pit_lane": True} / {}."""
    if re.search(r"\bpit[- ]?lane\b", t):
        return {"pit_lane": True}
    start = r"(?:starts?|starting|started|lines? up|qualif\w*|grid|from)\s+(?:in\s+|from\s+|on\s+)?"
    if re.search(start + r"(?:last|the back|the rear)\b|\b(?:back|rear) of the grid\b", t):
        return {"grid": BACK_OF_GRID}
    if re.search(r"\b(from|on|takes?|took|gets?|got|in) pole\b|\bpole position\b", t):
        return {"grid": 1}
    # a slot tied to a start word comes first: "starts last ... any shot at P3" -> P3 is the target, not the grid
    m = re.search(r"\b" + start + r"p(\d{1,2})\b", t) or \
        re.search(r"\b" + start + r"(\d{1,2})(?:st|nd|rd|th)\b", t) or \
        re.search(r"\b(?:grid|slot|position)\s*(\d{1,2})\b", t) or re.search(r"\bp(\d{1,2})\b", t)
    if m:
        return {"grid": int(m.group(1))}
    m = re.search(r"\b(?:starts?|starting|lines? up|qualif\w*)\s+(?:in\s+|from\s+)?(first|second|third|fourth|fifth|sixth|"
                  r"seventh|eighth|ninth|tenth)\b", t)
    if m:
        return {"grid": ORDINAL[m.group(1)]}
    return {}


# ------------------------------------------------------------------------------------------------- extraction
def extract(text):
    """Raw, unresolved entities of one message."""
    t = normalize(text)
    ms, t = mentions(t)
    raw = {"drivers": [], "constructors": [], "circuits": [], "races": [], "nationalities": [], "countries": [],
           "text": t}
    for start, term, senses in ms:
        types = {typ for typ, _ in senses}
        keys = lambda typ: sorted({k for ty, k in senses if ty == typ})
        if "race" in types:
            raw["races"].append(keys("race")[0])
        elif "circuit" in types:
            raw["circuits"].append({"term": term, "refs": keys("circuit")})
        elif "driver" in types and "constructor" in types:       # McLaren, Williams, Brabham, Prost ...
            team_context = re.search(r"\b(at|for|with|drove for|raced for|driving for)\s+" + re.escape(term), t)
            if team_context:
                raw["constructors"].append({"term": term, "refs": keys("constructor")})
            else:
                raw["drivers"].append({"term": term, "refs": keys("driver"), "kind": "name",
                                       "team_refs": keys("constructor")})
        elif "driver" in types:
            raw["drivers"].append({"term": term, "refs": keys("driver"), "kind": "name"})
        elif "constructor" in types:
            raw["constructors"].append({"term": term, "refs": keys("constructor")})
        elif "forename" in types:
            raw["drivers"].append({"term": term, "refs": keys("forename"), "kind": "forename"})
        elif "nationality" in types:
            raw["nationalities"].append(keys("nationality")[0])
        elif "country" in types:
            raw["countries"].append(term)
    # a driver-or-team name ("Williams", "Brabham", "Hill", "Prost"): the team if no plain driver is named and the
    # team has at least as many race entries as the drivers of that name (Williams team >> Jonathan Williams;
    # Damon/Graham/Phil Hill >> the Hill team)
    k = kg()
    plain = [d for d in raw["drivers"] if "team_refs" not in d]
    for d in [d for d in raw["drivers"] if "team_refs" in d]:
        team_w = sum(k.team_entries[r] for r in d["team_refs"])
        drv_w = sum(k.starts[r] for r in d["refs"])
        if not plain and team_w >= drv_w:
            raw["drivers"].remove(d)
            raw["constructors"].append({"term": d["term"], "refs": d["team_refs"]})
        else:
            del d["team_refs"]
    raw.update(parse_seasons(t))
    raw.update(parse_grid(t))
    return raw


# ------------------------------------------------------------------------------------------------- resolution
def _years_of(slots):
    if slots.get("season"):
        return {slots["season"]}
    if slots.get("season_from"):
        return set(range(slots["season_from"], slots["season_to"] + 1))
    return set()


def narrow_drivers(refs, slots):
    """Keep drivers who raced in the race / seasons the question names (if it names any)."""
    k = kg()
    if slots.get("race_id"):
        keep = [r for r in refs if r in k.drivers_by_race[slots["race_id"]]]
    elif _years_of(slots):
        keep = [r for r in refs if any(r in k.drivers_by_year[y] for y in _years_of(slots))]
    else:
        return refs, False
    return keep, True


def narrow_constructors(refs, slots):
    k = kg()
    years = _years_of(slots)
    if not years:
        return refs, False
    return [r for r in refs if any(r in k.constructors_by_year[y] for y in years)], True


def resolve(raw, carried=None):
    """Turn raw mentions into slots. `carried` = slots kept from the session (used to narrow ambiguous names).
    Returns (slots, issues). slots hold IDs and labels; issues are 'ambiguous' / 'unknown' notes."""
    k = kg()
    slots, issues = {}, []
    for key in ("season", "season_from", "season_to", "grid", "pit_lane"):
        if key in raw:
            slots[key] = raw[key]
    context = {**(carried or {}), **slots}

    # races: a Grand Prix name, or a circuit / country + a season
    circuits = set().union(*[set(c["refs"]) for c in raw["circuits"]]) if raw["circuits"] else set()
    season = context.get("season")
    if raw["races"]:
        slots["race_name"] = raw["races"][0]
        if season:
            found = k.find_races(season, name=raw["races"][0])
            if found:
                slots["race_id"] = found[0]["id"]
    elif season and (circuits or raw["countries"]):
        found = k.find_races(season, circuits=circuits, country=raw["countries"][0] if raw["countries"] else None)
        if len(found) == 1:
            slots["race_id"], slots["race_name"] = found[0]["id"], found[0]["name"]
    if raw["circuits"]:
        c = raw["circuits"][0]
        if len(c["refs"]) == 1:
            slots["circuit_id"] = k.circuits[c["refs"][0]]["id"]
        else:
            issues.append({"type": "ambiguous", "slot": "circuit", "term": c["term"],
                           "options": [(r, k.circuits[r]["name"]) for r in c["refs"]]})
    elif "race_id" not in slots:
        # no circuit named and no single race found: a Grand Prix or a country that only ever used ONE circuit
        # gives that circuit ("the Argentine GP" -> Buenos Aires, "in Hungary" -> Hungaroring); several -> left open
        if raw["races"]:
            used = k.circuits_of_race_name.get(raw["races"][0], set())
        elif raw["countries"]:
            used = {r for r, c in k.circuits.items() if c["country"].lower() == raw["countries"][0]
                    and any(rc["circuit"] == r for rc in k.races)}
        else:
            used = set()
        if len(used) == 1:
            slots["circuit_id"] = k.circuits[next(iter(used))]["id"]
    if raw["nationalities"]:
        slots["nationality"] = raw["nationalities"][0]
    if raw["countries"]:
        term = raw["countries"][0]
        slots["country"] = next((c["country"] for c in k.circuits.values() if c["country"].lower() == term), term.title())
        demonym = COUNTRY_DEMONYM.get(term)
        if demonym and "nationality" not in slots:
            slots["country_demonym"] = demonym
    context = {**(carried or {}), **slots}

    for i, d in enumerate(raw["drivers"][:2]):
        slot = "driver" if i == 0 else "driver2"
        refs, narrowed = narrow_drivers(d["refs"], context)
        total = sum(k.starts[r] for r in d["refs"]) or 1
        top = max(d["refs"], key=lambda r: k.starts[r])
        if len(d["refs"]) == 1:
            slots[slot] = d["refs"][0]
        elif ASSUME_DOMINANT and not narrowed and d["kind"] == "name" and k.starts[top] / total >= DOMINANT_SHARE:
            slots[slot] = top                          # optional: "Hamilton" = Lewis (356 of 361 starts), stated
            issues.append({"type": "assumed", "slot": slot, "term": d["term"],
                           "note": f"assumed {k.drivers[top]['name']} ({k.starts[top]} of {total} starts by drivers "
                                   f"named '{d['term']}')"})
        elif len(refs) == 1 and d["kind"] == "name" and not CONFIRM_WHEN_NARROWED:
            slots[slot] = refs[0]                      # only one namesake raced then: use him and say so
            issues.append({"type": "assumed", "slot": slot, "term": d["term"],
                           "note": f"assumed {k.drivers[refs[0]]['name']} (the only driver named '{d['term']}' in that "
                                   f"race/season)"})
        elif len(refs) == 1:
            # strict reading of the brief, or a first name only: ask a yes/no confirmation
            issues.append({"type": "confirm", "slot": slot, "term": d["term"],
                           "options": [(refs[0], k.drivers[refs[0]]["name"])]})
        else:
            opts = refs if len(refs) > 1 else d["refs"]
            note = "" if refs or not narrowed else "none of them raced then"
            issues.append({"type": "ambiguous", "slot": slot, "term": d["term"], "note": note,
                           "options": [(r, k.drivers[r]["name"]) for r in opts]})
    for i, c in enumerate(raw["constructors"][:2]):
        slot = "constructor" if i == 0 else "constructor2"
        exact = [r for r in c["refs"] if r == c["term"].replace(" ", "_") or k.constructors[r]["name"].lower() == c["term"]]
        refs, narrowed = narrow_constructors(c["refs"], context)
        if exact and (not narrowed or exact[0] in refs):
            refs = exact[:1]                           # "McLaren" is McLaren, not McLaren-Ford, unless the season says so
        # a team is a LIST of constructor refs: a family name covers its engine variants
        # ("Lotus" in 1965 = Lotus-BRM + Lotus-Climax + Lotus-Ford); never asked, but stated
        group = refs if refs else (exact[:1] or c["refs"])
        slots[slot] = group
        if len(group) > 1:
            issues.append({"type": "assumed", "slot": slot, "term": c["term"],
                           "note": "counted together: " + ", ".join(k.constructors[r]["name"] for r in group)})
    return slots, issues


def label(slot, value):
    """Human-readable value for the cache display and clarifying questions."""
    k = kg()
    if slot in ("driver", "driver2"):
        return k.drivers[value]["name"]
    if slot in ("constructor", "constructor2"):
        return " / ".join(k.constructors[r]["name"] for r in value)
    if slot == "circuit_id":
        return next(c["name"] for c in k.circuits.values() if c["id"] == value)
    if slot == "race_id":
        return k.race_label(value)
    return str(value)


def to_params(slots):
    """Slots -> Cypher parameters (graph IDs)."""
    k = kg()
    p = {}
    for s in ("driver", "driver2"):
        if s in slots:
            p[f"{s}_id"] = k.drivers[slots[s]]["id"]
    for s in ("constructor", "constructor2"):
        if s in slots:                                                  # a list: Cypher uses  c.constructorId IN $...
            p[f"{s}_ids"] = [k.constructors[r]["id"] for r in slots[s]]
    for s in ("circuit_id", "race_id", "season", "season_from", "season_to", "nationality", "grid", "pit_lane",
              "race_name", "country", "country_demonym"):
        if s in slots:
            p[s] = slots[s]
    if "season" in slots and "season_from" not in p:                    # one season = a range of one
        p["season_from"] = p["season_to"] = slots["season"]
    return p
