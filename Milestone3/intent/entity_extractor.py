"""Entity extraction: message -> slot values (graph IDs) for the Cypher templates.

Accepts full names, surnames, first names, nicknames ("Checo"), team short names / aliases ("redbull",
"mercedes amg", "the Bulls"), team families ("Lotus"), circuits by name or city ("Monza", "Montreal"),
Grand Prix names ("British GP"), seasons ("2019", "'92"), ranges ("2014 to 2021", "the 80s", "since 2010")
and, for predictions, a grid slot ("P3", "starts 5th", "from pole") or a pit-lane start.

A name that matches several drivers or teams is narrowed by the season / race in the question; if more than
one is still possible the result carries an `ambiguous` issue and the assistant asks instead of guessing.
A name that is both a driver and a team ("Williams", "Prost") is decided by context, intent and season, else asked
(`team_or_driver` issue). Names / countries that are not in the data are reported by `not_in_data()`.
"""
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache

from kgdata import kg
from lexicon import CIRCUIT_GENERIC, COUNTRY_DEMONYM, _pattern, fold, lexicon
from text_norm import english_rank, known_word, normalize

# Policy for a name that matches several drivers. The brief: "if a name matches more than one driver, ask the user
# instead of guessing". Default = strict: always ask. The season / race in the question only SHORTENS the list of
# options (and a single remaining option becomes a yes/no confirmation); it never picks silently.
CONFIRM_WHEN_NARROWED = True   # False would use the only namesake who raced then, and state it
ASSUME_DOMINANT = False        # True would take a namesake with >= DOMINANT_SHARE of the starts ("Hamilton" -> Lewis)
DOMINANT_SHARE = 0.9
# A name that is both a driver and a team ("Williams", "Prost", "McLaren", "Hill"). False = decide it by team context,
# a driver-only intent or who raced in the season asked, otherwise ASK. True = the old rule: the side with more race
# entries, silently (unless "at / for / with" says team).
GUESS_SHARED_NAMES = False
DRIVER_ONLY_INTENTS = {"driver_profile", "head_to_head", "podium_prediction"}
TEAM_ONLY_INTENTS = {"constructor_profile"}          # a shared name ("Williams", "Brabham") is the team here
TEAM_WORDS = re.compile(r"\b(teams?|constructors?|reliab\w*|cars?(?!\s*(number|#))|drove for|raced for)\b")
# "which teams did Prost drive for": the name is the one who drove
DRIVER_SUBJECT = r"\s+(drove|drive|drives|driving|raced|race|races|racing)\s+for\b"
# a team marker right before a name: "with Brabham", "for McLaren", "at Williams", "drove for Prost"
TEAM_BEFORE = r"\b(at|for|with|drove for|raced for|driving for)\s+(the\s+)?$"
# a name that is both a driver and a circuit (Villeneuve, Rodriguez, Galvez) is the place only after a place marker
# ("at Villeneuve", "in Rodriguez") or with a place word in the message; otherwise it is the driver(s)
PLACE_BEFORE = r"\b(at|in|around|to|circuit|autodromo|autodromo hermanos)\s+(the\s+)?$"
PLACE_WORDS = re.compile(r"\b(circuits?|tracks?|hosted|held|located|venue|where)\b")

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
    m = re.search(rf"\b(between|from)\s+{yr}\s+(and|to|until|into|-)\s+{yr}\b", t) or re.search(rf"\b{yr}\s*(-|to|until|into)\s*{yr}\b", t)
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
        elif "circuit" in types and "driver" in types and not re.search(PLACE_BEFORE, t[:start]) \
                and not PLACE_WORDS.search(t):                    # "Villeneuve's wins" = the drivers (asked: Gilles
            raw["drivers"].append({"term": term, "refs": keys("driver"), "kind": "name", "pos": start})  # or Jacques)
        elif "circuit" in types:
            raw["circuits"].append({"term": term, "refs": keys("circuit")})
        elif "driver" in types and "constructor" in types:       # McLaren, Williams, Brabham, Prost ...
            # decided for THIS occurrence of the name, so "Brabham's wins with Brabham" is the driver, then the team
            team_context = re.search(TEAM_BEFORE, t[:start])
            drove = re.match(re.escape(term) + DRIVER_SUBJECT, t[start:])
            other_is_team = any(re.search(TEAM_BEFORE, t[:s]) for s, term2, _ in ms if term2 == term and s != start)
            if not GUESS_SHARED_NAMES and not team_context and not drove and not other_is_team:
                team_context = TEAM_WORDS.search(t)               # "How reliable was Williams", "Williams team points"
            if team_context:
                raw["constructors"].append({"term": term, "refs": keys("constructor"), "pos": start})
            else:                                                 # undecided: resolve() decides with intent + season
                raw["drivers"].append({"term": term, "refs": keys("driver"), "kind": "name", "pos": start,
                                       "team_refs": keys("constructor"),
                                       "context": "driver" if drove or other_is_team else None})
        elif "driver" in types:
            raw["drivers"].append({"term": term, "refs": keys("driver"), "kind": "name", "pos": start})
        elif "constructor" in types:                              # "the Merc driver" is a driver of that team
            raw["constructors"].append({"term": term, "refs": keys("constructor"), "pos": start,
                                        "driver_of": bool(re.search(rf"\bthe {re.escape(term)} driver\b", t))})
        elif "forename" in types:
            raw["drivers"].append({"term": term, "refs": keys("forename"), "kind": "forename", "pos": start})
        elif "nationality" in types:
            raw["nationalities"].append(keys("nationality")[0])
        elif "country" in types:
            raw["countries"].append(term)
    if GUESS_SHARED_NAMES:
        # old rule: the team if no plain driver is named and the team has at least as many race entries as the
        # drivers of that name (Williams team >> Jonathan Williams; Damon/Graham/Phil Hill >> the Hill team)
        plain = [d for d in raw["drivers"] if "team_refs" not in d]
        for d in [d for d in raw["drivers"] if "team_refs" in d]:
            if _count_side(d, plain) == "team":
                raw["drivers"].remove(d)
                raw["constructors"].append({"term": d["term"], "refs": d["team_refs"], "pos": d["pos"]})
            else:
                del d["team_refs"]
    raw.update(parse_seasons(t))
    raw.update(parse_grid(t))
    return raw


# ---------------------------------------------------------------------------------- driver-or-team names
def _count_side(d, plain):
    """The old entries-count rule (only with GUESS_SHARED_NAMES)."""
    k = kg()
    team_w = sum(k.team_entries[r] for r in d["team_refs"])
    drv_w = sum(k.starts[r] for r in d["refs"])
    return "team" if not plain and team_w >= drv_w else "driver"


def shown_name(d):
    """'mclaren' -> 'McLaren': the team's own spelling when the term is a team name, else title case."""
    k = kg()
    return next((k.constructors[r]["name"] for r in d.get("team_refs", [])
                 if fold(k.constructors[r]["name"]) == d["term"]), d["term"].title())


def _span(ctx):
    if ctx.get("season"):
        return str(ctx["season"])
    if ctx.get("season_from"):
        return f"{ctx['season_from']}-{ctx['season_to']}"
    return "that race"


def shared_side(d, raw, ctx, intent=None, chosen=None):
    """A name that is both a driver and a team -> (side, reason, driver refs); side = 'driver' | 'team' | 'ask'.
    Team context ("at / for Williams", team words) was already applied by extract(). Then, in order:
      the name is the subject of "drove / raced for"                  -> driver
      team-only intent (constructor profile)                          -> team
      driver-only intent (profile, head-to-head, prediction)          -> driver (team if none of them raced then,
                                                                         or if it is compared with a team)
      the user picked a side for this name earlier in the session     -> that side (if it raced in the season asked)
      a season / race given: only the driver(s) or only the team raced -> that side; both or neither -> ask
      no season                                                       -> ask"""
    name = shown_name(d)
    timed = bool(_years_of(ctx) or ctx.get("race_id"))
    drivers_then = narrow_drivers(d["refs"], ctx)[0] if timed else d["refs"]
    team_then = narrow_constructors(d["team_refs"], ctx)[0] if timed else d["team_refs"]
    if d.get("context") == "driver":
        return "driver", f"'{name}' is the one who drove", d["refs"]
    if intent in TEAM_ONLY_INTENTS:
        return "team", f"{intent} is about teams", []
    if intent in DRIVER_ONLY_INTENTS:
        plain = [x for x in raw["drivers"] if "team_refs" not in x]
        if intent == "head_to_head" and raw["constructors"] and not plain:
            return "team", "compared with a team", []
        if timed and not drivers_then:
            return "team", f"no driver named {name} raced in {_span(ctx)}", []
        return "driver", f"{intent} is about drivers", d["refs"]
    side, ref = (chosen or {}).get(d["term"], (None, None))
    if side == "team" and (not timed or team_then):
        return "team", "team chosen earlier in this session", []
    if side == "driver" and (not timed or ref is None or ref in drivers_then):
        return "driver", "driver chosen earlier in this session", [ref] if ref else d["refs"]
    if timed and drivers_then and not team_then:
        return "driver", f"only the driver raced in {_span(ctx)}", d["refs"]
    if timed and team_then and not drivers_then:
        return "team", f"only the team raced in {_span(ctx)}", []
    if timed:
        return "ask", ("both the team and a driver raced in " if team_then else "neither raced in ") + _span(ctx), []
    return "ask", "no season given", []


def routing_side(d, raw):
    """'driver' / 'team' / 'ask' for the intent classifier, which runs before the intent is known. A name that will
    be asked counts on both sides; the session fits the intent to the answer (driver or team performance)."""
    return shared_side(d, raw, raw)[0] if "team_refs" in d else "driver"


def _last_season(ref):
    return max((y for y, ds in kg().drivers_by_year.items() if ref in ds), default=0)


def _place_shared(raw, ctx, intent, chosen, issues):
    """Moves every undecided driver-or-team name to the drivers or the constructors, or adds a team_or_driver issue."""
    k = kg()
    drivers, constructors = [], list(raw["constructors"])
    for d in raw["drivers"]:
        if "team_refs" not in d:
            drivers.append(d)
            continue
        side, why, refs = shared_side(d, raw, ctx, intent, chosen)
        if side == "driver":
            drivers.append({"term": d["term"], "refs": refs, "kind": "name", "pos": d["pos"]})
        elif side == "team":
            constructors.append({"term": d["term"], "refs": d["team_refs"], "pos": d["pos"]})
        else:
            timed = bool(_years_of(ctx) or ctx.get("race_id"))
            then = narrow_drivers(d["refs"], ctx)[0] if timed else []
            named = sorted(then or d["refs"], key=_last_season, reverse=True)[:5]       # most recent first
            team = _team_group({"term": d["term"], "refs": d["team_refs"]}, ctx)
            issues.append({"type": "team_or_driver", "slot": "shared", "term": d["term"], "name": shown_name(d),
                           "team": team, "note": why,
                           "options": [("team", label("constructor", team))] +
                                      [(r, k.drivers[r]["name"]) for r in named]})
            continue
        issues.append({"type": "shared", "term": d["term"], "side": side,
                       "note": f"shared name '{shown_name(d)}': {side} ({why})"})
    constructors.sort(key=lambda c: c.get("pos", 0))
    return {**raw, "drivers": drivers, "constructors": constructors}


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


def _team_group(c, context, family=False):
    """Constructor refs a team name stands for in the seasons asked. family=True (a team's whole history, constructor
    profile) keeps every entry of the family (raced in the seasons asked): "Brabham" = Brabham + Brabham-Repco + ..."""
    k = kg()
    exact = [r for r in c["refs"] if r == c["term"].replace(" ", "_") or k.constructors[r]["name"].lower() == c["term"]]
    refs, narrowed = narrow_constructors(c["refs"], context)
    if family:
        return (refs or c["refs"]) if narrowed else c["refs"]
    if exact and (not narrowed or exact[0] in refs):
        refs = exact[:1]                           # "McLaren" is McLaren, not McLaren-Ford, unless the season says so
    # a team is a LIST of constructor refs: a family name covers its engine variants
    # ("Lotus" in 1965 = Lotus-BRM + Lotus-Climax + Lotus-Ford); never asked, but stated
    return refs if refs else (exact[:1] or c["refs"])


def resolve(raw, carried=None, intent=None, chosen=None):
    """Turn raw mentions into slots. `carried` = slots kept from the session (used to narrow ambiguous names).
    `intent` and `chosen` (term -> (side, driver ref) the user picked earlier) decide driver-or-team names.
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
        refs = c["refs"]
        years = _years_of(context)
        if len(refs) > 1 and years:            # "Barcelona in 2010": only the circuits that held a race then
            refs = [r for r in refs if any(rc["circuit"] == r and rc["year"] in years for rc in k.races)] or refs
        if len(refs) == 1:
            slots["circuit_id"] = k.circuits[refs[0]]["id"]
        else:
            issues.append({"type": "ambiguous", "slot": "circuit", "term": c["term"],
                           "options": [(r, k.circuits[r]["name"]) for r in refs]})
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
    for c in [c for c in raw["constructors"] if c.get("driver_of") and _years_of(context)]:
        team = _team_group(c, context)                  # "the Merc driver" in 2018: who drove for that team then
        refs = sorted({d for y in _years_of(context) for r in team for d in k.team_drivers[y, r]}, key=lambda r: (-k.starts[r], r))
        raw = {**raw, "constructors": [x for x in raw["constructors"] if x is not c],
               "drivers": raw["drivers"] + [{"term": c["term"], "refs": refs, "kind": "name", "pos": c["pos"],
                                             "team_name": label("constructor", team)}]}
    if not GUESS_SHARED_NAMES:
        raw = _place_shared(raw, context, intent, chosen, issues)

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
        elif len(refs) == 1 and d.get("team_name"):
            slots[slot] = refs[0]                      # the only driver of that team then
        elif len(refs) == 1:
            # strict reading of the brief, or a first name only: ask a yes/no confirmation
            issues.append({"type": "confirm", "slot": slot, "term": d["term"],
                           "options": [(refs[0], k.drivers[refs[0]]["name"])]})
        else:
            opts = refs if len(refs) > 1 else d["refs"]
            note = "" if refs or not narrowed else "none of them raced then"
            issues.append({"type": "ambiguous", "slot": slot, "term": d["term"], "note": note,
                           "options": [(r, k.drivers[r]["name"]) for r in opts], "team_name": d.get("team_name")})
    for i, c in enumerate(raw["constructors"][:2]):
        slot = "constructor" if i == 0 else "constructor2"
        # a team's history: only the message's own seasons narrow the family, not ones cached from earlier questions
        family = intent in TEAM_ONLY_INTENTS
        group = _team_group(c, slots if family else context, family=family)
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
    if "circuit" in slots and "circuit_id" not in slots:                 # a circuit picked in a clarification
        p["circuit_id"] = k.circuits[slots["circuit"]]["id"]
    for s in ("circuit_id", "race_id", "season", "season_from", "season_to", "nationality", "grid", "pit_lane",
              "race_name", "country", "country_demonym"):
        if s in slots:
            p[s] = slots[s]
    if "season" in slots and "season_from" not in p:                    # one season = a range of one
        p["season_from"] = p["season_to"] = slots["season"]
    return p


# ---------------------------------------------------------------------------- names that are not in the data
# A question that names something F1-like the graph does not hold ("Messi", "Egypt", "the Cairo Grand Prix") is not
# out of scope: we know every driver, team, circuit and race, so the answer is "not in my data" + the closest names.
COMMON_RANK = 5000          # the 5000 most frequent English words never count as a name, even before "Grand Prix"
DID_YOU_MEAN = 78           # fuzzy score (0-100) from which a close real name is offered as "Did you mean ...?"
PARTIAL_MIN = 4             # a 4+ letter word that starts / ends a word of a real name also asks ("clerc" -> Leclerc)
TIE = 2                     # names within 2 points of the best are offered together (at most 3)
STRONG = ("driver", "constructor", "circuit", "race")
CONTEXT_WORDS = {"driver": r"\bdrivers?\b", "constructor": r"\b(teams?|constructors?)\b",
                 "race": r"\b(grand prix|grands prix|gp)\b", "circuit": r"\b(circuits?|tracks?)\b"}

# similarity = 100 * (1 - edit distance / longer length): a changed letter costs one edit, so "messi" is as close
# to "massa" as to "moss" (the frequency tiebreak then ranks them)
try:
    from rapidfuzz.distance import Levenshtein

    def _score(a, b):
        return 100 * Levenshtein.normalized_similarity(a, b)
except ImportError:                                       # pragma: no cover
    def _score(a, b):
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return 100 * (1 - prev[-1] / max(len(a), len(b), 1))


def _core(term):
    return re.sub(r"\s+", " ", re.sub(r"\b(grand prix|gp)\b", " ", term)).strip()


def display(typ, key):
    k = kg()
    return {"driver": lambda: k.drivers[key]["name"], "constructor": lambda: k.constructors[key]["name"],
            "circuit": lambda: k.circuits[key]["name"], "race": lambda: key}[typ]()


@lru_cache(maxsize=1)
def _name_index():
    """[(type, display name, forms, words, weight)], one entry per real driver / team / circuit / Grand Prix.
    forms = every lexicon term of it (surname, full name, short / city / alias names; "Grand Prix" dropped);
    words = the single words of those terms (4+ letters, not generic like 'circuit');
    weight = how often it is in the data (starts, race entries, races held), used only to break ties."""
    k = kg()
    generic = set(re.findall(r"[a-z]+", CIRCUIT_GENERIC))
    held = defaultdict(int)
    for r in k.races:
        held[r["circuit"]] += 1
        held[r["name"]] += 1
    weight = {"driver": lambda key: k.starts[key], "constructor": lambda key: k.team_entries[key],
              "circuit": lambda key: held[key], "race": lambda key: held[key]}
    by = {}
    for term, senses in lexicon().items():
        core = _core(term)
        for typ, key in senses:
            if typ in STRONG and core:
                e = by.setdefault((typ, display(typ, key)), [set(), set(), 0])
                e[0].add(core)
                e[1].update(w for w in re.findall(r"[a-z]+", core) if len(w) >= PARTIAL_MIN and w not in generic)
                e[2] = max(e[2], weight[typ](key))
    return [(typ, disp, tuple(f), tuple(w), wt) for (typ, disp), (f, w, wt) in by.items()]


def closest_names(phrase, typ=None, n=3):
    """[(type, display, score, partial)] best first (ties: the name more often in the data); one entry per real
    name. score = best similarity to any form or word of the name; partial = the phrase (4+ letters) starts or ends
    one of its words."""
    out = []
    for t, disp, forms, words, wt in _name_index():
        if typ and t != typ:
            continue
        score = max(_score(phrase, f) for f in forms + words)
        partial = len(phrase) >= PARTIAL_MIN and any(w != phrase and (w.startswith(phrase) or w.endswith(phrase))
                                                     for w in words)
        out.append((-score, -wt, disp, t, partial))
    out.sort()
    return [(t, d, -s, p) for s, _, d, t, p in out[:n]]


def suggestions(phrase, typ=None):
    """'Did you mean ...?' candidates for an unknown word: real names scoring >= DID_YOU_MEAN, else names it is the
    start / end of ("clerc" -> Charles Leclerc). The best one, plus up to 2 more within TIE points of it."""
    ranked = closest_names(phrase, typ, n=None)
    close = [c for c in ranked if c[2] >= DID_YOU_MEAN] or [c for c in ranked if c[3]]
    return [c for c in close if c[2] >= close[0][2] - TIE][:3] if close else []


def countries_with_circuits():
    """Countries of the circuits that hosted a race in the data, one name per country."""
    k = kg()
    out, seen = [], set()
    for c in sorted({k.circuits[r["circuit"]]["country"] for r in k.races}):
        key = COUNTRY_DEMONYM.get(fold(c), fold(c))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _has_drivers(country):
    """a driver in the data comes from the country: its demonym, or a nationality that starts like its name (Chilean)"""
    nats = {fold(d["nationality"]) for d in kg().drivers.values()}
    demonym = COUNTRY_DEMONYM.get(country)
    return bool(demonym and fold(demonym) in nats) or len(country) > 3 and any(n.startswith(country[:-1]) for n in nats)


def _has_circuit(term):
    k = kg()
    names = {fold(c) for c in countries_with_circuits()} | {fold(c["country"]) for c in k.circuits.values()}
    demonyms = {COUNTRY_DEMONYM.get(c) for c in names} - {None}
    return term in names or COUNTRY_DEMONYM.get(term) in demonyms or \
        any(term in fold(r["name"]) for r in k.races)                 # "Luxembourg GP", "San Marino GP"


@lru_cache(maxsize=4096)
def _misspelt_english(w):
    """An English word with one letter missing ('clinchd', 'finshes') or two neighbours swapped ('finsihed').
    An extra or a changed letter is NOT taken as a typo: many names are a word plus a letter ('messi')."""
    for e in english_rank():
        if e[0] != w[0]:
            continue
        if len(e) == len(w) + 1 and any(e[:i] + e[i + 1:] == w for i in range(len(e))):
            return True
        if len(e) == len(w) and e != w:
            diff = [i for i in range(len(w)) if e[i] != w[i]]
            if len(diff) == 2 and diff[1] == diff[0] + 1 and e[diff[0]] == w[diff[1]] and e[diff[1]] == w[diff[0]]:
                return True
    return False


def _frame(tokens, i, j):
    """Type of the phrase tokens[i:j] from the word next to it: 'X Grand Prix', 'team X', 'driver X', 'X circuit'."""
    before, after = tokens[i - 1] if i else "", tokens[j:j + 2]
    if after[:2] == ["grand", "prix"] or after[:1] == ["gp"]:
        return "race"
    if before in ("team", "constructor") or after[:1] == ["team"]:
        return "constructor"
    if before == "driver":
        return "driver"
    if before in ("circuit", "track") or after[:1] in (["circuit"], ["track"]):
        return "circuit"
    return None


def not_in_data(text, raw=None, skip=()):
    """Issues for things the question names that the data does not hold, most important first:
      no_data       a real country with no circuit in the data            ("Which circuits are in Egypt?")
      not_found     a name-like word that is no driver / team / circuit / GP, with the closest real names
      did_you_mean  an unknown word close to a real name: score >= DID_YOU_MEAN, or the start / end of one of its
                    words ("Monako" -> Monaco, "Clerc" -> Charles Leclerc); `fallback` = the names to offer on "no"
    A word the text_norm fixer already corrected ("Britsh" -> british) is NOT an issue: the session answers and
    adds a note (text_norm.corrections). `skip` = extra words that are never names (the session's filler words)."""
    raw = raw or extract(text)
    t = normalize(text)
    issues = []
    # 1. a nationality word made from a country name that no driver has ("Egyptian drivers"); a country no driver
    #    comes from ("drivers from Egypt"); a country with no circuit ("Which circuits are in Egypt?")
    countries = [c for c, senses in lexicon().items() if len(c) > 3 and any(typ == "country" for typ, _ in senses)]
    for w in re.findall(r"[a-z]+", fold(text)) if re.search(r"\bdrivers?\b", t) else ():
        c = next((c for c in countries if re.fullmatch(rf"{re.escape(c[:-1])}\w?(an|ian|ese|ish|i)s?", w)), None)
        if c and w not in lexicon() and not _has_drivers(c):
            issues.append({"type": "no_data", "slot": "nationality", "term": w,
                           "message": f"There are no {w.title()} drivers in my data."})
    for term in raw["countries"]:
        origin = re.search(rf"\b(from|born in)\s+(the\s+)?{re.escape(term)}\b", t)
        if origin and not _has_drivers(term):
            issues.append({"type": "no_data", "slot": "nationality", "term": term,
                           "message": f"There are no drivers from {term.title()} in my data."})
        elif not origin and not _has_circuit(term):
            issues.append({"type": "no_data", "slot": "country", "term": term, "options": countries_with_circuits()})
    ms, _ = mentions(t)
    named = {w for _, term, senses in ms if any(typ in STRONG for typ, _ in senses) for w in re.findall(r"[a-z]+", term)}
    filled = {typ for _, _, senses in ms for typ, _ in senses if typ in STRONG}
    words = re.findall(r"[a-z]+", t)
    # 2. unknown words
    plain = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    shape = re.findall(r"[A-Za-z]+", plain) if len(re.findall(r"[A-Za-z]+", plain)) == len(words) else [""] * len(words)
    upper = [x[:1].isupper() for x in shape]
    caps = [u and i > 0 and not re.search(r"[.?!]\s*$", " ".join(shape[:i])) for i, u in enumerate(upper)]
    from scope_guard import F1_WORDS
    rank = english_rank()
    cap_style = any(caps)          # the writer capitalises names ("for Norris at Silverstone"): a name must be too

    def unknown(i):
        w = words[i]
        return not (len(w) < 3 or w in named or w in skip or known_word(w) or F1_WORDS.fullmatch(w))

    def name_like(i):              # enough evidence for "not found"
        w = words[i]
        if not unknown(i):
            return False
        if not rank or cap_style:                  # English word list missing, or a capitalising writer
            return caps[i] and (w not in rank or rank[w] >= COMMON_RANK)
        framed = _frame(words, i, i + 1) is not None
        if not framed and i and words[i - 1] in ("the", "a", "an"):
            return False                           # "the xyz pit stop": a word after an article is no name
        if w not in rank:
            return not _misspelt_english(w)
        return (caps[i] or framed) and rank[w] >= COMMON_RANK

    def maybe_name(i):             # weaker evidence, enough only when a real name is close ("Did you mean ...?"):
        w = words[i]               # a capitalised word (also the first one) that is no common English word, or
        if not unknown(i):         # any word that is no English word at all
            return False
        return (upper[i] and (w not in rank or rank[w] >= COMMON_RANK)) or (bool(rank) and w not in rank)

    i = 0
    while i < len(words):
        if not (name_like(i) or maybe_name(i)):
            i += 1
            continue
        j = i + 1                                  # only name-like words form a phrase ("abu simbel")
        while name_like(i) and j < len(words) and name_like(j):
            j += 1
        phrase = " ".join(words[i:j])
        typ = _frame(words, i, j)
        if typ is None:
            # a context word counts only if no real name of that type is named ("checc waldo ... the 2010 canadian gp")
            said = [ty for ty, rx in CONTEXT_WORDS.items() if re.search(rx, t) and ty not in filled]
            typ = said[0] if len(said) == 1 else None
        close = suggestions(phrase, typ)
        if close or all(name_like(x) for x in range(i, j)):
            if typ is None:                        # no context word: the type most of the 5 closest names have
                top = [ty for ty, _, _, _ in (close or closest_names(phrase, n=5))]
                typ = max(top, key=lambda ty: (top.count(ty), ty == top[0])) if top else "driver"
            others = [(d, d) for _, d, _, _ in closest_names(phrase, typ, n=3 + len(close))
                      if d not in {c[1] for c in close}][:3]
            if close:
                issues.append({"type": "did_you_mean", "slot": typ, "term": phrase, "score": close[0][2],
                               "options": [(d, d) for _, d, _, _ in close], "fallback": others})
            else:
                issues.append({"type": "not_found", "slot": typ, "term": phrase, "options": others})
        i = j
    order = {"no_data": 0, "not_found": 1, "did_you_mean": 2}
    return sorted(issues, key=lambda x: order[x["type"]])
