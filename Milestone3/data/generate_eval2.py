"""Generate a BLIND second evaluation set (labelled_eval2.csv) with an LLM.

Blind means the generator sees only the intent names, their descriptions and the question-type descriptions
from intents.json. It never sees classifier_examples.csv, labelled_eval.csv or the rules, so the questions
are not shaped by what the classifiers were built on. Near-copies of existing questions are dropped.

The labels are the generator's: a human must review them (column `reviewed`) before the set is used.
Caveat for the report: the generator model is also one of the LLM classifiers compared.

  python generate_eval2.py [--model openai/gpt-oss-120b] [--per-intent 10]
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "llm"))
from groq_client import GroqError, pool  # noqa: E402

STYLE = """Vary the style a lot, like real fans typing into a chat box:
- some short and casual (lower case, no question mark, slang, abbreviations like GP, quali, P1, DNF), some long and formal
- a few with small typos, some with nicknames or short team names (e.g. "Checo", "Merc", "the Bulls"), circuits by city or country
- different sentence shapes: questions, commands ("tell me...", "show..."), statements ending in "?"
- different drivers, teams, circuits and seasons across the whole history 1950-2024, not only famous recent ones
- do not reuse the same opening words twice
Do not copy any wording from the descriptions."""

OOS_EXTRA = """For out_of_scope write a mix of: (a) F1 questions the graph cannot answer (tyres, weather, sprint races,
lap-by-lap positions, overtakes, safety cars, penalties, salaries, contracts, team bosses, car design, news, the future
beyond predicting a podium), (b) other motorsport or other sports, (c) non-sport questions. At least half should be
the tricky F1-sounding kind (a)."""


def intent_block(it):
    qts = "\n".join(f"  - {q['id']}: {q['desc']} (needs: {', '.join(q['required']) or 'nothing'})" for q in it["question_types"])
    return f"Intent `{it['name']}`: {it['description']}\nQuestion types:\n{qts}"


def ask(p, model, intents, it, n):
    others = "\n".join(f"- {o['name']}: {o['description']}" for o in intents if o["name"] != it["name"])
    system = ("You write test questions for an intent classifier of a Formula 1 statistics chatbot. The chatbot answers "
              "from a knowledge graph of World Championship Grands Prix 1950-2024: drivers, teams, circuits, races, results, "
              "qualifying (1994+, Q3 2006+), pit stops (2011+), fastest laps (2004+), finishing status. "
              "No sprint races, lap-by-lap data, tyres, weather, money or news.")
    user = (f"{intent_block(it)}\n\nThe other intents (your questions must NOT belong to them):\n{others}\n\n"
            f"Write {n} different questions that clearly belong to `{it['name']}`. Cover every question type at least once; "
            f"they must ask for different information, not paraphrases of one question.\n{STYLE}\n"
            + (OOS_EXTRA + "\n" if it["name"] == "out_of_scope" else "")
            + 'Return JSON only: {"questions": [{"text": "...", "qtype": "<question type id>", "entities": "key=value;...", '
              '"style": "casual|formal|typo|nickname|command|tricky"}]}. Entities use keys driver, driver2, constructor, '
              'constructor2, circuit, race, season, season_from, season_to, nationality, grid, pit_lane (empty for out_of_scope).')
    out = p.chat(model, [{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=0.9,
                 max_tokens=4000, response_format={"type": "json_object"},
                 **({"reasoning_effort": "medium", "include_reasoning": False} if "gpt-oss" in model else
                    {"reasoning_effort": "none"} if "qwen3" in model else {}))
    return json.loads(out["content"])["questions"]


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--per-intent", type=int, default=10)
    ap.add_argument("--out", default="labelled_eval2", help="output name (csv + _raw.json)")
    ap.add_argument("--id-prefix", default="B")
    args = ap.parse_args()
    intents = json.loads((HERE / "intents.json").read_text(encoding="utf-8"))["intents"]
    qtypes = {i["name"]: {q["id"] for q in i["question_types"]} for i in intents}
    seen = []
    for f in ("classifier_examples.csv", "labelled_eval.csv", "labelled_eval2.csv", "labelled_eval3.csv"):
        if f == args.out + ".csv" or not (HERE / f).exists():
            continue
        with open(HERE / f, encoding="utf-8") as fh:
            seen += [words(r["text"]) for r in csv.DictReader(fh)]

    raw_file = HERE / f"{args.out}_raw.json"          # generated questions per intent, kept between runs
    raw = json.loads(raw_file.read_text(encoding="utf-8")) if raw_file.exists() else {}
    p, rows, dropped = pool(), [], 0
    for it in intents:
        for attempt in range(6):
            if it["name"] in raw:
                break
            try:
                raw[it["name"]] = ask(p, args.model, intents, it, args.per_intent)
                raw_file.write_text(json.dumps(raw, indent=1, ensure_ascii=False), encoding="utf-8")
            except GroqError as e:                    # rate limit shared with other runs: wait and retry
                print(f"  {it['name']}: {e}; retry in 30s")
                time.sleep(30)
        qs = raw[it["name"]]
        for q in qs:
            w = words(q["text"])
            if not w or any(len(w & s) / len(w | s) > 0.6 for s in seen):
                dropped += 1
                continue
            seen.append(w)
            qt = q.get("qtype", "")
            rows.append({"id": f"{args.id_prefix}{len(rows) + 1:03d}", "text": q["text"].strip(), "intent": it["name"],
                         "qtype": qt if qt in qtypes[it["name"]] else "", "entities": q.get("entities", ""),
                         "tag": q.get("style", ""), "source": args.model, "reviewed": "no", "review_note": ""})
        print(f"{it['name']:<24} {len(qs)} generated")
    out = HERE / f"{args.out}.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} questions -> {out.name} ({dropped} dropped as near-copies)")


if __name__ == "__main__":
    main()
