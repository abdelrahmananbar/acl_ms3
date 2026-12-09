"""Entity-extraction accuracy on the labelled sets (single questions, no conversation).

For every gold entity of a question the outcome is one of:
  correct  - the extractor produced the same value
  asked    - the extractor found the name ambiguous and would ask the user (correct when the gold says '?name')
  wrong    - a different value
  missed   - nothing extracted for that slot
Extra values the gold does not list are counted separately (precision).

Set #1 and the constructor-profile set use exact IDs (driverRef / constructorRef / circuitRef / Grand Prix name) -> strict comparison.
Sets #2 / #3 / #4 gold is the generator's free-text names, not reviewed -> lenient name matching; read as approximate.

  python eval_entities.py      -> per-slot table per set + results/entities/<set>.csv
"""
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from entity_extractor import extract, resolve
from kgdata import kg
from lexicon import fold

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = Path(__file__).resolve().parent.parent / "results" / "entities"
GENERIC = {"racing", "team", "grand", "prix", "circuit", "international", "the", "de", "f1", "scuderia", "formula"}


def parse_gold(s):
    return {k.strip(): v.strip() for k, v in (kv.split("=", 1) for kv in s.split(";") if "=" in kv) if v.strip()}


def toks(s):
    return {w for w in re.findall(r"[a-z0-9]+", fold(s)) if len(w) >= 3 and w not in GENERIC}


def predicted(text, intent=None):
    """The question's intent is passed as in the session: it decides a driver-or-team name ("Prost" in a
    head-to-head is the driver). A driver-or-team name that would be asked counts as asked for both."""
    slots, issues = resolve(extract(text), intent=intent)
    asked = {i["slot"] for i in issues if i["type"] in ("ambiguous", "confirm")}
    if any(i["type"] == "team_or_driver" for i in issues):
        asked |= {"driver", "constructor"}
    return slots, asked


def driver_names(slots):
    return {k: kg().drivers[slots[k]] for k in ("driver", "driver2") if k in slots}


def race_matches(gold_name, slots, strict):
    k = kg()
    names = {slots.get("race_name", "")}
    if "race_id" in slots:
        r = k.race_by_id[slots["race_id"]]
        names.add(r["name"])
        if r["circuit"] in k.circuits_of_race_name.get(gold_name, set()):      # renamed race at the same venue
            return True
    if strict:
        return gold_name in names
    return any(toks(gold_name) & toks(n) for n in names if n)


def circuit_matches(gold, slots, strict):
    k = kg()
    refs = set()
    if "circuit_id" in slots:
        refs |= {r for r, c in k.circuits.items() if c["id"] == slots["circuit_id"]}
    if "race_id" in slots:
        refs.add(k.race_by_id[slots["race_id"]]["circuit"])
    if strict:
        return gold in refs
    return any(toks(gold) & toks(" ".join([k.circuits[r]["name"], k.circuits[r]["location"], r.replace("_", " ")]))
               for r in refs)


def score_question(gold, slots, asked, strict):
    """-> {slot_type: outcome}"""
    out = {}
    k = kg()
    # drivers (order-free: driver / driver2 compared as a set)
    gold_drivers = [gold[s] for s in ("driver", "driver2") if s in gold]
    if gold_drivers:
        pred = driver_names(slots)
        for g in gold_drivers:
            if g.startswith("?"):
                out[f"driver:{g}"] = "correct" if asked & {"driver", "driver2"} else "wrong"
                continue
            if strict:
                hit = any(d["ref"] == g for d in pred.values())
            else:
                hit = any(toks(g) and (toks(g) & {d["surname"], *toks(d["name"])}) and
                          (fold(g).split()[-1] in toks(d["name"]) or d["surname"] in toks(g)) for d in pred.values())
            out[f"driver:{g}"] = "correct" if hit else "asked" if asked & {"driver", "driver2"} else \
                "wrong" if pred else "missed"
    for s in ("constructor", "constructor2"):
        if s in gold:
            g = gold[s]
            pred = [r for key in ("constructor", "constructor2") for r in slots.get(key, [])]
            if strict:
                hit = g in pred
            else:
                hit = any(toks(g) & toks(k.constructors[r]["name"] + " " + r.replace("_", " ")) for r in pred)
            out[s] = "correct" if hit else "asked" if s in asked else "wrong" if pred else "missed"
    if "race" in gold:
        out["race"] = "correct" if race_matches(gold["race"], slots, strict) else \
            "wrong" if ("race_name" in slots or "race_id" in slots) else "missed"
    if "circuit" in gold:
        out["circuit"] = "correct" if circuit_matches(gold["circuit"], slots, strict) else \
            "wrong" if ("circuit_id" in slots or "race_id" in slots) else "missed"
    if "season" in gold:
        try:
            g = int(re.sub(r"\D", "", gold["season"])[:4])
        except ValueError:
            g = None
        p = slots.get("season") or (slots.get("season_from") if slots.get("season_from") == slots.get("season_to") else None)
        out["season"] = "correct" if p == g else "wrong" if ("season" in slots or "season_from" in slots) else "missed"
    if "season_from" in gold:
        gf, gt = gold["season_from"], gold.get("season_to", gold["season_from"])
        pf = slots.get("season_from", slots.get("season"))          # one season = a range of one
        pt = slots.get("season_to", slots.get("season"))
        ok = str(pf) == re.sub(r"\D", "", gf)[:4] and str(pt) == re.sub(r"\D", "", gt)[:4]
        out["season_range"] = "correct" if ok else "wrong" if "season_from" in slots or "season" in slots else "missed"
    if "nationality" in gold:
        p = slots.get("nationality") or slots.get("country_demonym") or ""
        out["nationality"] = "correct" if fold(p) == fold(gold["nationality"]) or toks(p) & toks(gold["nationality"]) \
            else "wrong" if p else "missed"
    if "grid" in gold:
        out["grid"] = "correct" if str(slots.get("grid")) == re.sub(r"\D", "", gold["grid"]) else \
            "wrong" if "grid" in slots else "missed"
    if "pit_lane" in gold:
        out["pit_lane"] = "correct" if slots.get("pit_lane") else "missed"
    return out


def evaluate(file, strict):
    d = pd.read_csv(DATA / file, keep_default_na=False)
    d = d[d.intent != "out_of_scope"]
    rows, tally, extra = [], defaultdict(Counter), 0
    for r in d.itertuples():
        gold = parse_gold(r.entities)
        slots, asked = predicted(r.text, r.intent)
        res = score_question(gold, slots, asked, strict)
        for key, outcome in res.items():
            tally[key.split(":")[0]][outcome] += 1
        gold_types = {g.split(":")[0] for g in res} | ({"driver"} if any(k.startswith("driver") for k in res) else set())
        pred_types = {"driver" if s.startswith("driver") else s for s in slots
                      if s in ("driver", "driver2", "constructor", "constructor2")}
        extra += len(pred_types - gold_types)
        rows.append({"id": r.id, "text": r.text, "gold": r.entities,
                     "predicted": {k: v for k, v in slots.items()}, "asked": sorted(asked),
                     "outcome": res, "all_correct": all(v in ("correct",) for v in res.values())})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{Path(file).stem}.csv", index=False)
    table = pd.DataFrame(tally).T.fillna(0).astype(int)
    for c in ("correct", "asked", "wrong", "missed"):
        if c not in table:
            table[c] = 0
    table = table[["correct", "asked", "wrong", "missed"]]
    table["accuracy"] = (table["correct"] / table.sum(axis=1)).round(3)
    total = table[["correct", "asked", "wrong", "missed"]].sum()
    q_ok = sum(r["all_correct"] for r in rows)
    return table, total, q_ok, len(rows), extra


if __name__ == "__main__":
    for f, strict in (("labelled_eval.csv", True), ("labelled_constructor_profile.csv", True), ("labelled_eval2.csv", False),
                      ("labelled_eval3.csv", False), ("labelled_eval4.csv", False)):
        table, total, q_ok, n, extra = evaluate(f, strict)
        print(f"\n=== {f}  ({'strict IDs' if strict else 'lenient names, generator gold'})")
        print(table.to_string())
        print(f"all entities right in {q_ok}/{n} questions ({q_ok / n:.1%}); entity-level accuracy "
              f"{total['correct'] / total.sum():.1%}; asked {total['asked']}; extra unrequested driver/team values {extra}")
