"""Build docs/QUERY_GUIDE.md (+ docs/diagrams/*.svg): every intent, its generic join pattern, what each question type
adds to it, a plain-language explanation of each Cypher template and how many test questions each intent matches.

  python docs/build_query_guide.py

The diagrams are drawn from the Cypher text in graph/templates.py (not by hand), so they follow the templates.
Match counts come from results/intent/match_by_intent.csv (see results/intent/README in the guide).
"""
import json
import re
import sys
from collections import Counter
from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "graph"))
import templates as tpl  # noqa: E402

DOCS = ROOT / "docs"
DIAG = DOCS / "diagrams"
GENERIC_SHARE = 0.6        # a join is "generic" for an intent when at least 60% of its question types use it

# ------------------------------------------------------------------------------------------------ explanations
INTENT_TEXT = {
    "driver_performance": "Starts at one Driver (fixed by `$driver_id`) and walks to every Result row of that driver, "
    "then to the Race and its Season. One Result row is one car entry, so wins = rows with position 1, podiums = "
    "position 1–3 and points = the sum of `points`.",
    "constructor_performance": "Starts at the team: every Constructor whose id is in `$constructor_ids` (a list, so a "
    "team family such as Lotus-Climax + Lotus-Ford counts together) and walks to its Results, Races and Seasons.",
    "head_to_head": "Two drivers (or two teams) are compared. Either both Results meet at the **same Race** (shared "
    "races only), or the same single-entity path is run once per side with `UNWIND` and returns one row each.",
    "race_circuit_facts": "Starts at one Race (`$race_id`, the Grand Prix of that year) or one Circuit "
    "(`$circuit_id`) and reads the Results attached to it.",
    "qualifying_grid": "Uses the starting grid stored on Result (`grid = 1` = started from pole) or the Qualifying "
    "nodes (`position`, `q3` time), linked to the Race like a Result.",
    "pit_stops": "Starts at PitStop nodes (2011+), linked to their Race and Driver. PitStop has no team link, so team "
    "questions reach the Constructor through the driver's Result in the same race.",
    "season_history": "Starts at a Season and aggregates over every Driver or Constructor that has a Result in its "
    "Races.",
    "driver_profile": "Reads properties stored on the Driver node itself (birth date, nationality, number, code); "
    "age questions add the Driver's Races to get the race date.",
    "home_advantage": "Compares `Driver.nationality` with `Circuit.circuit_country` along Result → Race → Circuit. "
    "Which countries count as home for a nationality is passed in `$home_countries`; the Indianapolis 500 is excluded.",
    "constructor_profile": "Who a team *is* rather than how it raced: every question starts from `Constructor` "
    "(`constructorId IN $constructor_ids`, a team family when the name is shared) and walks back to its Results and "
    "their Races. A name that is both a driver and a team (Williams, Brabham) is always the team here.",
}

QTYPE_TEXT = {
    "dp_season_stats": "Generic path only, with the season filter set to one year (`$season_from = $season_to`). "
    "Returns entries, points, wins, podiums, pole starts and best finish. **Same template as career totals.**",
    "dp_career_totals": "The same template with no season, so the filter keeps every year: whole-career totals.",
    "dp_at_circuit": "**Adds** Race → Circuit (fixed by `$circuit_id`) and Result → Status, to drop non-starters "
    "(did not qualify, withdrew…). Returns starts, average finish (`positionOrder`), wins, podiums, best finish and "
    "the seasons raced there. An optional season range answers \"before 2020\".",
    "dp_with_constructor": "**Adds** Result → Constructor, filtered by `$constructor_ids`. Only the races the driver "
    "drove for that team are counted.",
    "dp_race_result": "The Race is fixed by `$race_id`, so no Season hop is needed. **Adds** Status and Constructor. "
    "Returns grid, finish, points and status for that one race (LIMIT 1).",
    "cp_season_stats": "Generic path, one season. Aggregates in a `WITH` and keeps the row only if the team raced "
    "(`car_entries > 0`); otherwise no row, which becomes \"no data\".",
    "cp_reliability": "**Adds** Result → Status. Finished = `Finished` or `+N Laps`; non-starters are dropped. Returns "
    "starts, classified finishes, retirements, finish rate % and the 6 most common retirement reasons.",
    "cp_driver_lineup": "**Adds** Result → Driver and groups by driver: who drove for the team in that season, "
    "sorted by race entries (LIMIT 20).",
    "cp_at_circuit": "**Adds** Race → Circuit (`$circuit_id`). Returns races there, wins, podiums and the winning "
    "seasons.",
    "cp_all_time": "Generic path with every filter optional. With a team: one row of all-time totals. Without one: "
    "groups by constructor and ranks the top 10 by the statistic asked (`$rank_by`: wins, podiums, races or points, "
    "set by the session from the question; wins when none is named). The row-order note given to the language model "
    "names the same statistic.",
    "hh_finish_ahead": "Driver ← Result → **Race ← Result** → Driver2: only races both drivers entered. **Adds** both "
    "Constructors (for \"at McLaren\" and to count races as teammates) and Season. Counts who was classified ahead.",
    "hh_season_points": "`UNWIND [$driver_id, $driver2_id]` runs the driver-season path once per driver: two rows "
    "sorted by points. **Same template as career head-to-head.**",
    "hh_career": "The same `UNWIND` template with no season: career wins / podiums / points side by side.",
    "hh_qualifying": "Like finish-ahead, but through **Qualifying** nodes instead of Results: qualifying position "
    "compared in every session both drivers took part in.",
    "hh_constructors": "`UNWIND` over the two team id lists (side A / side B) runs the team-season path twice: two rows "
    "with points, wins and podiums.",
    "rc_winner_podium": "Race (`$race_id`) ← Result → Driver, **adds** Constructor and Circuit, keeps "
    "`position <= 3`: the three podium rows in order.",
    "rc_races_at_circuit": "Circuit (`$circuit_id`) ← Race → Season: how many Grands Prix were held there, their "
    "names, and the first and last season.",
    "rc_circuit_location": "0 hops: only the Circuit node's own properties (city, country, latitude, longitude).",
    "rc_circuit_top_winners": "Circuit ← Race ← **Result {position: 1}** → Driver: winners at the circuit, top 5 by "
    "wins; optional season range.",
    "rc_fastest_lap": "Race ← Result with `rank = 1` (fastest lap of the race) → Driver and Constructor: lap time, "
    "lap number and average speed (2004+).",
    "qg_race_pole": "Race ← **Result {grid: 1}** → Driver and Constructor: who started from pole. An "
    "`OPTIONAL MATCH` on Qualifying {position: 1} adds who was fastest in qualifying (it can differ after penalties).",
    "qg_driver_poles": "The driver-season path, counting `grid = 1` (pole starts) and pole starts converted into wins.",
    "qg_grid_gains": "Race ← Result → Driver; places gained = `grid − position` for classified finishers. Returns the "
    "top 5 gainers and top 3 losers.",
    "qg_q3_appearances": "Driver ← **Qualifying** → Race → Season, from 2006 (the Q1/Q2/Q3 format). Counts sessions "
    "with a Q3 time.",
    "qg_pole_conversion": "Result {grid 1} → Race → Circuit / Season, and → Driver. Driver, circuit and seasons are "
    "all optional filters, so one template answers \"overall\", \"at Barcelona\" or \"for Hamilton\".",
    "ps_fastest_in_race": "Race (`$race_id`) ← PitStop → Driver: the 5 shortest stops by milliseconds.",
    "ps_avg_stops_driver": "Driver ← PitStop → Race → Season: stops counted per race, then averaged.",
    "ps_team_stop_times": "PitStop → Driver ← **Result** → the **same** Race, and Result → Constructor: the stop is "
    "credited to the team the driver raced for that day. Stops over 60 s (red flags) are excluded. Returns the median, "
    "fastest and mean stop per team.",
    "ps_stops_in_race": "Race ← PitStop → Driver: number of stops and the laps for each driver (one or two drivers "
    "optional).",
    "sh_points_leader": "Driver ← Result → Race → Season: points summed per driver, top 5.",
    "sh_constructor_leader": "Constructor ← Result → Race → Season: points summed per team, top 5.",
    "sh_driver_count": "**Adds** Status: drivers entered vs drivers who actually started (non-starters excluded), "
    "and the number of races.",
    "sh_team_changes": "For the two seasons: Driver ← Result → Race → Season and Result → Constructor. Each driver's "
    "main team per season = most entries; returns drivers whose main team differs.",
    "sh_driver_teams": "One Driver (`$driver_id`) with Result → Constructor and the Season: the teams for each season.",
    "pf_bio": "0 hops: Driver properties only (date of birth, nationality, age today, number, code).",
    "pf_number_code": "0 hops: permanent number and three-letter code from the Driver node.",
    "pf_debut_age": "**Adds** Driver ← Result → Race: the earliest race date; age = birth date → that date.",
    "pf_youngest_in_season": "All drivers of the season(s): age at their first race that season; youngest 3 and "
    "oldest 3.",
    "pf_by_nationality": "Drivers whose nationality is in `$nationalities` and who have Results: first and last "
    "season, entries (up to 40 listed).",
    "ha_home_vs_away": "One driver; **adds** Status (non-starters out). Every start is split into home / away by "
    "the circuit's country; returns starts, wins, podiums and rates for each.",
    "ha_nationality_at_venue": "Winners (`Result {position: 1}`) at a circuit or Grand Prix name, grouped by the "
    "winner's nationality.",
    "ha_most_home_wins": "Winners whose circuit country is a home country of their nationality, ranked by home wins.",
    "ha_last_home_win": "The same home-win filter for one nationality, newest first: the most recent 3 home wins.",
    "ha_nationality_home_record": "**Adds** Status: every home start of drivers of one nationality, with home wins, "
    "podiums and podium rate.",
    "cf_bio": "Generic path + Season: the team's nationality, first and last season, seasons and races entered.",
    "cf_debut": "**Adds** Driver: the team's earliest race by date (`LIMIT 1`) with each of its drivers' grid and "
    "finish that day.",
    "cf_first_win": "**Adds** Driver and a `{position: 1}` Result: all wins ordered by date; returns the count, the "
    "first and the latest (0 wins is a real answer).",
    "cf_winning_drivers": "**Adds** Driver and Season: the team's race winners grouped by driver, with wins and first "
    "and last winning season (optional season range).",
    "cf_by_nationality": "Generic path + Season, but filtered on `trim(constructor_nationality) IN $nationalities` "
    "instead of one team: how many teams of that nationality raced and a list by races entered.",
}

NO_TEMPLATE = {
    "podium_prediction": "No Cypher template. The message opens the prediction view: the pre-race features are "
    "computed from the graph by `prediction/features.py`, and the saved Milestone 1 model scores them.",
    "out_of_scope": "No Cypher template. The scope guard refuses the message (\"Sorry, I don't have the knowledge to "
    "answer that…\") and no query is run.",
}

# ------------------------------------------------------------------------------------------------ Cypher parsing
NODE = r"(?<![\w.\]])\((?P<var>\w*)(?::(?P<label>\w+))?\s*(?P<props>\{[^}]*\})?\)"
REL = r"(?P<left><-|-)\[(?P<rvar>\w*)(?::(?P<types>[\w|]+))?\](?P<right>->|-)"
TOKEN = re.compile(f"(?P<node>{NODE})|(?P<rel>{REL})")


def parse(cypher):
    """-> nodes {var: {label, notes}}, edges [(src_var, REL, dst_var, optional)] read from the MATCH patterns."""
    nodes, edges, anon = {}, [], 0
    opt_starts = [m.start() for m in re.finditer(r"OPTIONAL MATCH", cypher)]
    match_starts = sorted([m.start() for m in re.finditer(r"(?<!OPTIONAL )\bMATCH\b", cypher)] + opt_starts)
    is_opt = lambda pos: max((s for s in match_starts if s <= pos), default=-1) in opt_starts  # noqa: E731
    prev, prev_end, rel = None, -1, None
    for m in TOKEN.finditer(cypher):
        gap = cypher[prev_end:m.start()] if prev_end >= 0 else "x"
        adjacent = gap.strip() == ""
        if m.group("node"):
            var, label, props = m.group("var"), m.group("label"), m.group("props")
            if not label and var not in nodes:
                prev, prev_end, rel = None, m.end(), None      # not a node pattern we know (e.g. "(x)")
                continue
            if not var:
                anon += 1
                var = f"_anon{anon}"
            n = nodes.setdefault(var, {"label": label, "notes": []})
            if props:
                for k, v in re.findall(r"(\w+)\s*:\s*([^,}]+)", props):
                    note = f"{k}: {v.strip()}"
                    if note not in n["notes"]:
                        n["notes"].append(note)
            if rel and adjacent and prev:
                src, dst = (prev, var) if rel["right"] == "->" else (var, prev)
                edges.append((src, rel["types"], dst, is_opt(m.start())))
            prev, rel = var, None
        else:
            rel = m.groupdict() if (adjacent and prev) else None
        prev_end = m.end()
    # filters in WHERE clauses only (not CASE WHEN counters in RETURN): var.prop IN/= $param, var.prop <op> literal
    wheres = re.findall(r"\bWHERE\b(.*?)(?=\b(?:WITH|RETURN|OPTIONAL|MATCH|ORDER|UNWIND|CALL)\b|$)", cypher, re.S)
    for clause in wheres:
      for var, prop, op, val in re.findall(r"(?<![\w.])(\w+)\.(\w+)\s*(IN|=|>=|<=|<>|<|>)\s*(\$\w+|\d+|'[^']*')", clause):
        if var in nodes:
            before = clause[:clause.find(f"{var}.{prop} {op} {val}")]
            optional = val.startswith("$") and re.search(re.escape(val) + r" IS NULL OR\s*\(?\s*$", before[-80:])
            note = f"{prop} {op} {val}" + (" (optional)" if optional else "")
            if prop == "year" and op in (">=", "<="):
                note = "year in $season range (optional)" if optional else "year in $season range"
            if note not in nodes[var]["notes"]:
                nodes[var]["notes"].append(note)
    return nodes, edges


def instances(nodes, edges):
    """label-level keys: each var -> (label, k) where k counts vars of the same label in order of appearance."""
    order, seen = {}, Counter()
    for v, n in nodes.items():
        seen[n["label"]] += 1
        order[v] = (n["label"], seen[n["label"]])
    ekeys = Counter()
    keyed = []
    for s, t, d, opt in edges:
        base = (order[s], t, order[d])
        ekeys[base] += 1
        keyed.append((base + (ekeys[base],), s, t, d, opt))
    return order, keyed


# ------------------------------------------------------------------------------------------------ drawing
SLOT = {"Driver": (165, 85), "Constructor": (165, 265), "Result": (410, 160), "Qualifying": (410, 45),
        "Status": (410, 300), "Race": (640, 160), "Season": (780, 60), "Circuit": (780, 265), "PitStop": (640, 305)}
OFFSET = [(0, 0), (0, 62), (0, -62), (60, 31)]
RED, GREY = "#c8102e", "#4a4a4a"


def _box(label):
    return max(84, 9 * len(label) + 26), 34


def _clip(x1, y1, x2, y2, w, h):
    """point where the segment (x1,y1)->(x2,y2) enters the w x h box centred on (x2,y2)"""
    dx, dy = x1 - x2, y1 - y2
    if dx == 0 and dy == 0:
        return x2, y2
    s = min((w / 2 + 3) / abs(dx) if dx else 1e9, (h / 2 + 3) / abs(dy) if dy else 1e9)
    return x2 + dx * s, y2 + dy * s


def svg(nodes, edges, added_vars=(), added_edges=(), caption=None):
    order, keyed = instances(nodes, edges)
    pos = {}
    for v, (label, k) in order.items():
        x, y = SLOT.get(label, (350, 160))
        dx, dy = OFFSET[min(k - 1, len(OFFSET) - 1)]
        pos[v] = (x + dx, y + dy)
    W = 900
    # crop the canvas to what is drawn: node boxes plus room for the notes above / below and the caption
    ys = [y for _, y in pos.values()]
    Y0 = min(ys) - 17 - 42
    Y1 = max(ys) + 17 + 42 + (18 if caption else 0)
    H = Y1 - Y0
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {Y0} {W} {H}" width="{W}" height="{H}" '
           'font-family="Segoe UI, Arial, sans-serif">',
           '<defs>'
           f'<marker id="aG" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0,0 L10,5 L0,10 z" fill="{GREY}"/></marker>'
           f'<marker id="aR" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0,0 L10,5 L0,10 z" fill="{RED}"/></marker></defs>',
           f'<rect y="{Y0}" width="{W}" height="{H}" fill="white"/>']
    labels = []
    for key, s, t, d, opt in keyed:
        red = key in added_edges
        c, mk = (RED, "aR") if red else (GREY, "aG")
        (x1, y1), (x2, y2) = pos[s], pos[d]
        sx, sy = _clip(x2, y2, x1, y1, *_box(nodes[s]["label"]))
        ex, ey = _clip(x1, y1, x2, y2, *_box(nodes[d]["label"]))
        dash = ' stroke-dasharray="6 4"' if opt else ""
        out.append(f'<line x1="{sx:.0f}" y1="{sy:.0f}" x2="{ex:.0f}" y2="{ey:.0f}" stroke="{c}" '
                   f'stroke-width="{2.4 if red else 1.6}"{dash} marker-end="url(#{mk})"/>')
        mx, my = (sx + ex) / 2, (sy + ey) / 2
        txt = (":" + t) + (" (optional)" if opt else "")
        labels.append(f'<rect x="{mx - 4.3 * len(txt) - 4:.0f}" y="{my - 9:.0f}" width="{8.6 * len(txt) + 8:.0f}" '
                      f'height="15" rx="3" fill="white" opacity="0.92"/>'
                      f'<text x="{mx:.0f}" y="{my + 3:.0f}" font-size="10.5" text-anchor="middle" fill="{c}" '
                      f'font-family="Consolas, monospace">{escape(txt)}</text>')
    out += labels
    for v, n in nodes.items():
        x, y = pos[v]
        w, h = _box(n["label"])
        red = v in added_vars
        fill, stroke = ("#fde8eb", RED) if red else ("#eef2f7", "#7a8aa0")
        name = v if not v.startswith("_anon") else ""
        out.append(f'<rect x="{x - w / 2:.0f}" y="{y - h / 2:.0f}" width="{w}" height="{h}" rx="8" fill="{fill}" '
                   f'stroke="{stroke}" stroke-width="{2 if red else 1.3}"/>'
                   f'<text x="{x:.0f}" y="{y + 5:.0f}" font-size="13" font-weight="600" text-anchor="middle" '
                   f'fill="#1a1a1a">{escape((name + ":") if name else ":")}{escape(n["label"])}</text>')
        notes = n["notes"][:3]
        for i, note in enumerate(notes):
            note = note if len(note) < 44 else note[:42] + "…"
            # nodes near the top get their notes above the box, so the notes do not sit on the edges below
            ny = y - h / 2 - 6 - 12 * (len(notes) - 1 - i) if y < 100 else y + h / 2 + 13 + 12 * i
            out.append(f'<text x="{x:.0f}" y="{ny:.0f}" font-size="10" text-anchor="middle" '
                       f'fill="{RED if red else "#555"}" font-family="Consolas, monospace">{escape(note)}</text>')
    if caption:
        out.append(f'<text x="12" y="{Y1 - 8}" font-size="11.5" fill="#555" font-style="italic">{escape(caption)}</text>')
    out.append("</svg>")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ guide
def main():
    DIAG.mkdir(exist_ok=True)
    intents = json.loads((ROOT / "data/intents.json").read_text(encoding="utf-8"))["intents"]
    match = pd.read_csv(ROOT / "results/intent/match_by_intent.csv")
    detail = pd.read_csv(ROOT / "results/intent/match_by_intent_detail.csv")
    tot = match.groupby("intent")[["n", "rules", "llm", "qtype"]].sum()
    out_cnt = detail.groupby("intent").qtype_outcome.value_counts().unstack(fill_value=0)

    L = ["# Milestone 3: intents, their Cypher joins and how many questions each one matches", "",
         "For every intent this guide shows the **generic join pattern** (the joins most of its question types share), "
         "then for each question type the diagram of its template with **what it adds in red**, a plain explanation "
         "and the template itself. The diagrams are drawn from the Cypher in `graph/templates.py` by "
         "`docs/build_query_guide.py`, so they always match the code.", "",
         "**How a question reaches a template.** The classifier picks the intent; inside the intent the entities the "
         "user named choose the question type (driver + season → season stats, driver + circuit → record at the "
         "circuit, two drivers → head-to-head…), plus a few keywords (\"pole\", \"Q3\", \"reliable\"). Each question "
         "type has exactly one template, and the entities go in as `$parameters`.", "",
         "**Legend.** Grey = the intent's generic joins. Red = joins and nodes this question type adds. "
         "Dashed = `OPTIONAL MATCH`. Text under a node = the filter applied to it (`$name` = an extracted entity).", "",
         "## How many questions each intent matches", "",
         "449 test questions: set #1 (90) and the constructor-profile set (24) written by us; set #2 (109, "
         "gpt-oss-120b), set #3 (107, qwen3.8-27b) and set #4 (119, Gemini) written blind by other models. "
         "*Intent matched* = the classifier gave the right intent. *Question type matched* = with the right intent, "
         "the session picked the right question type (for out of scope: the message was refused). *Asked first* = "
         "the session asked a clarifying question (a namesake, a typo, a missing entity) before a question type "
         "could be chosen; that is the required behaviour, not an error.", "",
         "| Intent | Question types | Test questions | Intent matched: rules | Intent matched: LLM (deployed) | "
         "Question type matched | Asked first | Wrong type |",
         "|---|---|---|---|---|---|---|---|"]
    T = {"n": 0, "rules": 0, "llm": 0, "qtype": 0, "asked": 0, "wrong": 0, "types": 0}
    for it in intents:
        name = it["name"]
        r = tot.loc[name]
        asked = int(out_cnt.loc[name].get("asked first", 0))
        wrong = int(out_cnt.loc[name].get("wrong", 0))
        nt = len(it["question_types"])
        pct = lambda x: f"{int(x)} ({100 * x / r.n:.0f}%)"  # noqa: E731
        L.append(f"| {name} | {nt} | {int(r.n)} | {pct(r.rules)} | {pct(r.llm)} | {pct(r.qtype)} | {asked} | {wrong} |")
        for k, v in (("n", r.n), ("rules", r.rules), ("llm", r.llm), ("qtype", r.qtype), ("asked", asked),
                     ("wrong", wrong), ("types", nt)):
            T[k] += int(v)
    p = lambda x: f"{x} ({100 * x / T['n']:.0f}%)"  # noqa: E731
    L += [f"| **all** | **{T['types']}** | **{T['n']}** | **{p(T['rules'])}** | **{p(T['llm'])}** | "
          f"**{p(T['qtype'])}** | **{T['asked']}** | **{T['wrong']}** |", "",
          "Set #1, set #2 and the constructor-profile set were used to write and fix the rules, so the rules column is "
          "optimistic; sets #3 and #4 give the honest score (rules 81% / 84%, LLM 92% / 98%). The per-question results "
          "are in "
          "`results/intent/match_by_intent_detail.csv`.", ""]

    for it in intents:
        name = it["name"]
        qts = it["question_types"]
        L += [f"## {name}", "", it["description"], ""]
        parsed = {q["id"]: parse(tpl.T[q["id"]]) for q in qts if q["id"] in tpl.T}
        r = tot.loc[name]
        L += [f"**Matched:** {int(r.n)} test questions; intent right {int(r.llm)} times with the deployed LLM "
              f"({int(r.rules)} with rules); question type right {int(r.qtype)} times.", ""]
        if not parsed:
            L += [NO_TEMPLATE[name], ""]
            for q in qts:
                L.append(f"- **{q['id']}**: {q['desc']}. Example: \"{q['example']}\"")
            L.append("")
            continue
        # generic: label-level edges / nodes used by >= GENERIC_SHARE of the question types
        ecount, ncount = Counter(), Counter()
        for nodes, edges in parsed.values():
            order, keyed = instances(nodes, edges)
            ecount.update({k[0] for k in keyed})
            ncount.update(set(order.values()))
        need = max(2, round(GENERIC_SHARE * len(parsed) + 1e-9))
        g_edges = {k for k, c in ecount.items() if c >= need}
        g_nodes = {k for k, c in ncount.items() if c >= need}
        # generic diagram: from the first template that holds the most generic joins, generic parts only
        best = max(parsed, key=lambda q: len({k[0] for k in instances(*parsed[q])[1]} & g_edges))
        nodes, edges = parsed[best]
        order, keyed = instances(nodes, edges)
        keep_v = {v for v, key in order.items() if key in g_nodes}
        g_nodes_d = {v: {"label": nodes[v]["label"], "notes": []} for v in nodes if v in keep_v}
        g_edges_d = [(s, t, d, o) for (key, s, t, d, o) in keyed if key in g_edges and s in keep_v and d in keep_v]
        (DIAG / f"{name}__generic.svg").write_text(
            svg(g_nodes_d, g_edges_d, caption=f"generic joins of {name}: used by at least {need} of its "
                                              f"{len(parsed)} templates"), encoding="utf-8")
        L += ["### Generic join pattern", "", INTENT_TEXT.get(name, ""), "",
              f"![{name} generic](diagrams/{name}__generic.svg)", ""]
        for q in qts:
            qid = q["id"]
            if qid not in parsed:
                continue
            nodes, edges = parsed[qid]
            order, keyed = instances(nodes, edges)
            added_v = {v for v, key in order.items() if key not in g_nodes}
            added_e = {k[0] for k in keyed if k[0] not in g_edges}
            cap = "runs once per side (UNWIND)" if tpl.T[qid].strip().startswith("UNWIND") else None
            (DIAG / f"{qid}.svg").write_text(svg(nodes, edges, added_v, added_e, cap), encoding="utf-8")
            sub = detail[(detail.intent == name) & (detail.gold_qtype == qid)]
            got = int(sub.qtype_ok.sum())
            req = ", ".join(q["required"]) or "none"
            opt = ", ".join(q["optional"]) or "none"
            added_txt = ", ".join(sorted({f"{nodes[v]['label']}" for v in added_v})) or "nothing (generic joins only)"
            L += [f"### {qid}: {q['desc']}", "",
                  f"- **Example:** \"{q['example']}\"",
                  f"- **Entities:** required {req}; optional {opt}. **Hops:** {q.get('hops')}",
                  f"- **Adds to the generic pattern:** {added_txt}",
                  f"- **Test questions of this type:** {len(sub)}, question type matched {got}", "",
                  QTYPE_TEXT.get(qid, ""), "",
                  f"![{qid}](diagrams/{qid}.svg)", "",
                  "<details><summary>Cypher</summary>", "", "```cypher", tpl.T[qid].strip(), "```", "", "</details>",
                  ""]
    (DOCS / "QUERY_GUIDE.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", DOCS / "QUERY_GUIDE.md", "and", len(list(DIAG.glob("*.svg"))), "diagrams")


if __name__ == "__main__":
    main()
