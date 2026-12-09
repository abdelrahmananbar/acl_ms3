"""Grounded answers: the language model turns the retrieved graph rows into a sentence, using only that context.

Prompt in three parts (brief 3.a; prompt-engineering practice from Lab 7):
  Persona  - who the assistant is (system message)
  Context  - the user's question, detected intent, extracted entities, the retrieved rows, scope notes (user message)
  Task     - answer only from the context, quote numbers exactly, say when the context is insufficient, state the
             scope of the figures, add no count or name that is not in the context (system message)
Zero-shot = the prompt alone. Few-shot = the same prompt plus worked example answers (built from real graph rows).

If no Groq key works or the call fails, the caller still gets `fallback_answer`: wording taken straight from the
retrieved rows (no model), and the error is reported only as "API connection error".
"""
import json
import time
from pathlib import Path

from groq_client import GroqError, pool

LOG_FILE = Path(__file__).resolve().parents[1] / "logs" / "turns.jsonl"
NO_DATA = "The knowledge graph has no data for that."

# models compared (different families and sizes, all on Groq's free tier)
MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "allam-2-7b"]
MODEL_PARAMS = {  # reasoning models: think briefly and hide it (Lab 7: reasoning_effort="low", hidden reasoning)
    "openai/gpt-oss-20b": {"reasoning_effort": "low", "include_reasoning": False},
    "openai/gpt-oss-120b": {"reasoning_effort": "low", "include_reasoning": False},
    "qwen/qwen3.8-27b": {"reasoning_effort": "none"},
}

PERSONA = ("You are Pit Wall, a Formula 1 statistics assistant. You answer fans' questions about World Championship "
           "Formula 1 (1950-2024) using only the facts retrieved for you from a Formula 1 knowledge graph.")

TASK = """How to answer:
1. Use ONLY the facts in the CONTEXT. Do not use your own knowledge of Formula 1, even if you think the data is wrong or incomplete.
2. Quote every number exactly as it appears in the results (same digits, same decimals). You may compare numbers that are in the results, but do not compute new totals, percentages or rankings.
3. Do not add any name, count, date or record that is not in the results. Never count the rows yourself or state a total that is not a value in the results; never add a fact the results do not state (titles, championships, other races).
4. If the results are empty or do not answer the question, reply exactly: "The knowledge graph has no data for that." and add one short sentence on what was searched.
5. End with one short sentence on the scope of the figures, using the SCOPE notes (what the data covers or excludes).
6. Read rankings in the order the NOTES describe. If the NOTES say something was assumed or grouped (for example several team names counted together), say so.
7. Be conversational but precise: 2 to 4 sentences, plain text, no tables, no bullet points, no markdown. Answer in this order: (1) the direct answer, (2) the other rows, if any, (3) a last sentence on the scope from the SCOPE notes."""

# what the figures cover / exclude, per question type (falls back to the intent, then to GENERAL)
GENERAL = "Data covers World Championship races from 1950 to the end of 2024."
SCOPE = {
    "points": "Points are the Grand Prix points stored per race (including fastest-lap bonus points where awarded); "
              "sprint races and dropped scores are not in the data, so totals can differ from official championship tables.",
    "dp_race_result": "Finishing position and status are for this one race.",
    "cp_reliability": "Starts exclude cars that did not qualify, did not pre-qualify, failed the 107% rule or withdrew; "
                      "a car is a finisher if classified as Finished or a number of laps down.",
    "cp_driver_lineup": "Lists every driver with at least one race entry for the team in that period.",
    "hh_finish_ahead": "Only races both drivers entered are compared. 'Finished ahead' counts races where both were "
                       "classified; 'ahead in finishing order' also counts races where the other driver retired "
                       "(official finishing order, the Milestone 2 convention).",
    "hh_qualifying": "Qualifying positions are recorded from 1994 onwards.",
    "rc_fastest_lap": "Fastest-lap data is recorded from 2004 onwards.",
    "qualifying_grid": "Pole means starting from grid slot 1 (after any penalties); qualifying sessions are recorded "
                       "from 1994, Q3 from 2006.",
    "qg_grid_gains": "Only classified finishers who started from the grid are compared; pit-lane starters are excluded.",
    "pit_stops": "Pit-stop data covers 2011 to 2024; a stop's duration is the time spent in the pit lane (entry to "
                 "exit), not the stationary time.",
    "ps_team_stop_times": "Pit-stop data covers 2011 to 2024; durations are time in the pit lane, and stops longer "
                          "than 60 seconds (red-flag stoppages, repairs) are excluded.",
    "sh_points_leader": "Points are Grand Prix points as stored; sprint points and dropped scores are not included, so "
                        "the leader here is not always the official champion.",
    "sh_constructor_leader": "Points are summed over the team's cars as stored; there was no constructors' "
                             "championship before 1958, and sprint points are not included.",
    "sh_team_changes": "A driver's team in a season is the team he raced for most often that year.",
    "driver_profile": "Biographical data as stored for each driver; car numbers and codes exist mainly for recent drivers.",
    "pf_youngest_in_season": "Ages are measured at the driver's first race of that season.",
    "home_advantage": "Home means a race in the country matching the driver's nationality; the Indianapolis 500 is "
                      "excluded; non-starters are excluded from starts.",
    "constructor_profile": "Active seasons and races count Grand Prix entries stored for the team name in the data; a "
                           "team that changed its name (Toleman to Benetton, Jordan to Midland) counts as separate teams; "
                           "the Indianapolis 500 of 1950-1960 counts as a race.",
    "cf_by_nationality": "Nationality is the team's registered nationality as stored, not where its drivers come from.",
}
POINTS_TYPES = {"dp_season_stats", "dp_career_totals", "dp_with_constructor", "cp_season_stats", "hh_season_points",
                "hh_career", "hh_constructors"}


def scope_notes(intent, qtype):
    notes = [SCOPE.get(qtype) or SCOPE.get(intent)]
    if qtype in POINTS_TYPES:
        notes.append(SCOPE["points"])
    return " ".join(n for n in notes if n) + " " + GENERAL


# ----------------------------------------------------------------------------------------------- few-shot examples
# worked answers written from REAL rows of the graph (exact numbers), covering: a single figure, a comparison,
# a list, and the empty-result case
FEW_SHOT = [
    {"question": "In 2021, how many times did Lando Norris stand on the podium?",
     "intent": "driver_performance", "qtype": "dp_season_stats", "entities": {"driver": "Lando Norris", "season": "2021"},
     "rows": [{"driver": "Lando Norris", "first_season": 2021, "last_season": 2021, "race_entries": 22, "points": 160.0,
               "wins": 0, "podiums": 4, "pole_starts": 1, "best_finish": 2}],
     "answer": "Lando Norris finished on the podium 4 times in 2021, from 22 race entries, without a win; his best "
               "finish was 2nd and he scored 160.0 points. Points are the Grand Prix points stored per race; sprint races "
               "are not in the data, so totals can differ from the official championship table."},
    {"question": "Between Leclerc and Sainz, who came out on top in races they both finished?",
     "intent": "head_to_head", "qtype": "hh_finish_ahead",
     "entities": {"driver": "Charles Leclerc", "driver2": "Carlos Sainz"},
     "rows": [{"driver_a": "Charles Leclerc", "driver_b": "Carlos Sainz", "first_season": 2018, "last_season": 2024,
               "shared_races": 148, "as_teammates": 89, "both_classified": 109, "driver_a_finished_ahead": 66,
               "driver_b_finished_ahead": 43}],
     "answer": "Charles Leclerc came out on top: in the 109 races where both were classified, he finished ahead 66 "
               "times and Carlos Sainz 43 times. They shared 148 races between 2018 and 2024, 89 of them as "
               "teammates. Only races both drivers entered are compared, and 'ahead' counts races where both were "
               "classified."},
    {"question": "Who made the fastest pit stop in the 2019 Hungarian Grand Prix?",
     "intent": "pit_stops", "qtype": "ps_fastest_in_race",
     "entities": {"race": "2019 Hungarian Grand Prix"},
     "rows": [{"season": 2019, "race": "Hungarian Grand Prix", "driver": "Max Verstappen", "lap": 67, "stop_number": 2,
               "duration": "21.164", "milliseconds": 21164},
              {"season": 2019, "race": "Hungarian Grand Prix", "driver": "George Russell", "lap": 16, "stop_number": 1,
               "duration": "21.333", "milliseconds": 21333},
              {"season": 2019, "race": "Hungarian Grand Prix", "driver": "Lewis Hamilton", "lap": 48, "stop_number": 2,
               "duration": "21.390", "milliseconds": 21390},
              {"season": 2019, "race": "Hungarian Grand Prix", "driver": "Lance Stroll", "lap": 50, "stop_number": 2,
               "duration": "21.563", "milliseconds": 21563},
              {"season": 2019, "race": "Hungarian Grand Prix", "driver": "Charles Leclerc", "lap": 27, "stop_number": 1,
               "duration": "21.575", "milliseconds": 21575}],
     "answer": "Max Verstappen made the fastest pit stop of the 2019 Hungarian Grand Prix: 21.164 seconds, on his "
               "second stop on lap 67, ahead of George Russell (21.333 seconds, lap 16), Lewis Hamilton (21.390 seconds, "
               "lap 48), Lance Stroll (21.563 seconds, lap 50) and Charles Leclerc (21.575 seconds, lap 27). Pit-stop "
               "data covers 2011 to 2024, and a stop's time is the time spent in the pit lane, from entry to exit, not "
               "the stationary time."},
    {"question": "How many wins did Oscar Piastri have in 2025?",
     "intent": "driver_performance", "qtype": "dp_season_stats", "entities": {"driver": "Oscar Piastri", "season": "2025"},
     "rows": [],
     "answer": "The knowledge graph has no data for that. I looked for Oscar Piastri's results in the 2025 season. "
               "The data covers World Championship races from 1950 to the end of 2024."},
]


# only for results with more than one row, placed before SCOPE so the scope sentence stays last; "if these rows answer
# the question" keeps the model free to say "no data" when the rows are about something else
LIST_LINE = "LIST: if these rows answer the question, name every row, each with the value the question asks about, in the order given."

def context_block(question, intent, qtype, entities, rows, notes=()):
    return (f"CONTEXT\nQuestion: {question}\nDetected intent: {intent} (question type: {qtype})\n"
            f"Entities: {json.dumps(entities, ensure_ascii=False)}\n"
            f"Results ({len(rows)} row{'s' if len(rows) != 1 else ''}): {json.dumps(rows, ensure_ascii=False)}\n"
            + (LIST_LINE + "\n" if len(rows) > 1 else "")
            + f"SCOPE: {scope_notes(intent, qtype)}\n"
              f"NOTES: {'; '.join(notes) if notes else 'none'}")


def build_messages(question, intent, qtype, entities, rows, notes=(), few_shot=False):
    system = PERSONA + "\n\n" + TASK
    msgs = [{"role": "system", "content": system}]
    if few_shot:
        for ex in FEW_SHOT:
            msgs.append({"role": "user", "content": context_block(ex["question"], ex["intent"], ex["qtype"],
                                                                  ex["entities"], ex["rows"])})
            msgs.append({"role": "assistant", "content": ex["answer"]})
    msgs.append({"role": "user", "content": context_block(question, intent, qtype, entities, rows, notes)})
    return msgs


def no_rows_answer(intent, qtype, entities):
    """brief 2b: the template returned no rows -> say the graph has no data; the language model is not asked, so it
    cannot fill the gap. Fixed wording: what was searched, then the scope of the data."""
    ents = dict(entities or {})
    if ents.get("race_name"):                   # "race id 1998 Monaco Grand Prix" repeats season + race name
        ents.pop("race_id", None)
    label = {"race_name": "race", "race_id": "race", "circuit_id": "circuit"}
    searched = ", ".join(f"{label.get(k, k.replace('_', ' '))} {', '.join(map(str, v)) if isinstance(v, (list, tuple)) else v}"
                         for k, v in ents.items() if v not in (None, "", [], ()))
    note = " ".join(scope_notes(intent, qtype).split())
    return f"{NO_DATA}{f' I searched for: {searched}.' if searched else ''}{' ' + note if note else ''}"


def fallback_answer(question, rows):
    """Wording taken straight from the retrieved rows, shown when the model call fails (no language model used)."""
    if not rows:
        return NO_DATA
    parts = []
    for row in rows[:5]:
        parts.append(", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in row.items() if v not in (None, [], "")))
    more = f" (+{len(rows) - 5} more rows)" if len(rows) > 5 else ""
    return "From the knowledge graph: " + " | ".join(parts) + more


def generate(model, messages, max_tokens=500, temperature=0.2, budget=None):
    """-> {"answer", "latency_s", "prompt_tokens", "completion_tokens", "error"}. The app uses 0.2; evaluation runs 0."""
    params = {"temperature": temperature, "max_tokens": max_tokens, **MODEL_PARAMS.get(model, {})}
    t0 = time.perf_counter()
    try:
        out = pool().chat(model, messages, budget=budget, **params)
        u = out["usage"]
        # latency_s = wall time the user waits (rate-limit waits included); request_s = the successful request alone
        return {"answer": out["content"].strip(), "latency_s": round(time.perf_counter() - t0, 3),
                "request_s": out["latency_s"],
                "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"), "error": None}
    except (GroqError, Exception) as e:                       # missing key, rate limit, network, bad model ...
        return {"answer": None, "latency_s": round(time.perf_counter() - t0, 3), "request_s": None, "prompt_tokens": None,
                "completion_tokens": None, "error": f"API connection error ({type(e).__name__})"}


def answer(question, nlu, retrieval, model, few_shot=False, log=True, budget=None, message=None):
    """nlu = Session.handle(...) result; retrieval = templates.retrieve(...) result. Returns a full turn record.
    message = what the user typed, when the question is longer (a reply to a clarifying question); logged as is."""
    entities = nlu.get("slots", {})
    notes = list(nlu.get("notes", ())) + ([retrieval["order"]] if retrieval.get("order") else [])
    msgs = build_messages(question, nlu["intent"], nlu["qtype"], entities, retrieval["rows"], notes, few_shot)
    if not retrieval["rows"]:                   # no rows: fixed "no data" answer, the model is not called (brief 2b)
        gen = {"answer": None, "latency_s": None, "request_s": None, "prompt_tokens": None, "completion_tokens": None,
               "error": None}
        shown = no_rows_answer(nlu["intent"], nlu["qtype"], entities)
    else:
        gen = generate(model, msgs, budget=budget)
        shown = gen["answer"] if gen["answer"] else fallback_answer(question, retrieval["rows"])
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "message": message or question, "question": question,
              "intent": nlu["intent"],
              "question_type": nlu["qtype"], "entities": entities, "template": retrieval["template"],
              "cypher": retrieval["cypher"], "params": retrieval["params"], "results": retrieval["rows"],
              "graph_seconds": retrieval["seconds"], "prompt": msgs, "model": model, "few_shot": few_shot,
              "answer": shown, "llm_answer": gen["answer"], "error": gen["error"], "latency_s": gen["latency_s"],
              "prompt_tokens": gen["prompt_tokens"], "completion_tokens": gen["completion_tokens"],
              "no_rows": not retrieval["rows"]}
    if log:
        write_log(record)
    return record


def write_log(record):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def log_turn(question, nlu):
    """a turn with no answer from a model (clarify, out of scope, rephrase, no data, opening the prediction view):
    logged too ("log every turn"), with what the session decided and the message the user saw"""
    write_log({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "message": question, "action": nlu["action"],
               "intent": nlu.get("intent"), "question_type": nlu.get("qtype"), "entities": nlu.get("slots", {}),
               "params": nlu.get("params"), "reply": nlu.get("message"), "trace": nlu.get("trace")})
