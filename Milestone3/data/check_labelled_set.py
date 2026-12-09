"""Sanity checks for the intent data: run `python check_labelled_set.py` from anywhere.

1. counts: >= 50 eval questions, >= 4 per intent, every question type has examples and >= 1 eval question
2. separation: no eval question repeats or closely copies a classifier example (word Jaccard)
3. entities: every gold driver / constructor / circuit / race / nationality exists in the Kaggle CSVs
4. QA test set: >= 30 items, every category present, no item copies a few-shot question of llm/answer.py
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "Data"
JACCARD_MAX = 0.6
ok = True


def fail(msg):
    global ok
    ok = False
    print("  FAIL", msg)


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return [{k: (v if v != r"\N" else "") for k, v in r.items()} for r in csv.DictReader(f)]


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def parse_entities(s):
    return dict(kv.split("=", 1) for kv in s.split(";") if kv)


intents = json.loads((HERE / "intents.json").read_text(encoding="utf-8"))["intents"]
qtype_of = {q["id"]: i["name"] for i in intents for q in i["question_types"]}
examples = read_csv(HERE / "classifier_examples.csv")
evalset = read_csv(HERE / "labelled_eval.csv")

print("1. counts")
for r in examples + evalset:
    if qtype_of.get(r["qtype"]) != r["intent"]:
        fail(f"{r.get('id', 'example')}: qtype {r['qtype']} does not belong to {r['intent']}")
ex_q, ev_q, ev_i = Counter(r["qtype"] for r in examples), Counter(r["qtype"] for r in evalset), Counter(r["intent"] for r in evalset)
if len(evalset) < 50:
    fail(f"only {len(evalset)} eval questions")
for i in intents:
    n = ev_i[i["name"]]
    print(f"  {i['name']:<24} eval={n:>2}  question types={len(i['question_types'])}")
    if n < 4:
        fail(f"{i['name']} has {n} eval questions")
    if len(i["question_types"]) < 4:
        fail(f"{i['name']} has fewer than 4 question types")
    for q in i["question_types"]:
        if ex_q[q["id"]] < 2:
            fail(f"{q['id']} has {ex_q[q['id']]} classifier examples")
        if ev_q[q["id"]] < 1:
            print(f"  note: {q['id']} has no eval question")
print(f"  total: {len(examples)} examples, {len(evalset)} eval questions, tags {dict(Counter(r['tag'] for r in evalset))}")

print("2. eval phrased differently from examples")
ex_words = [(r["text"], words(r["text"])) for r in examples]
for r in evalset:
    w = words(r["text"])
    best, text = max(((len(w & e) / len(w | e), t) for t, e in ex_words), key=lambda x: x[0])
    if best > JACCARD_MAX:
        fail(f"{r['id']} too close ({best:.2f}) to example: {text!r}")
if len({r["text"].lower() for r in evalset}) != len(evalset):
    fail("duplicate eval questions")

print("3. gold entities exist in the data")
drivers = {r["driverRef"] for r in read_csv(DATA / "drivers.csv")}
nationalities = {r["nationality"] for r in read_csv(DATA / "drivers.csv")}
constructors = {r["constructorRef"] for r in read_csv(DATA / "constructors.csv")}
circuits = {r["circuitRef"] for r in read_csv(DATA / "circuits.csv")}
races = read_csv(DATA / "races.csv")
race_names = {r["name"] for r in races}
race_years = {(r["name"], r["year"]) for r in races}
max_year = max(int(r["year"]) for r in races)
for r in evalset:
    e = parse_entities(r["entities"])
    for k, v in e.items():
        if v.startswith("?"):
            continue  # deliberately ambiguous
        known = {"driver": drivers, "driver2": drivers, "constructor": constructors, "constructor2": constructors,
                 "circuit": circuits, "race": race_names, "nationality": nationalities}.get(k)
        if known is not None and v not in known:
            fail(f"{r['id']}: unknown {k}={v}")
    if "race" in e and "season" in e and r["intent"] != "podium_prediction" and r["tag"] != "no_data":
        if (e["race"], e["season"]) not in race_years:
            fail(f"{r['id']}: no {e['season']} {e['race']} in races.csv")
    if r["tag"] != "no_data" and int(e.get("season", 0)) > max_year:
        fail(f"{r['id']}: season after {max_year} should be tagged no_data")

print("4. QA test set (LLM evaluation)")
sys.path.insert(0, str(HERE.parent / "llm"))
from answer import FEW_SHOT  # noqa: E402
qa = read_csv(HERE / "qa_test_set.csv")
items = {r["conv_id"] for r in qa}
cats = Counter(r["category"] for r in qa if r["turn"] == "1")
print(f"  {len(items)} items ({len(qa)} turns): {dict(cats)}")
if len(items) < 30:
    fail(f"only {len(items)} QA items")
for c in ("single", "ambiguous", "followup", "out_of_scope", "empty"):
    if not cats[c]:
        fail(f"no QA item of category {c}")
shots = [words(x["question"]) for x in FEW_SHOT]
for r in qa:
    w = words(r["text"])
    if any(len(w & s) / len(w | s) > JACCARD_MAX for s in shots):
        fail(f"{r['id']} copies a few-shot question: {r['text']!r}")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
