"""Evaluate the grounded answers: language models x zero-/few-shot on the QA test set (data/qa_test_set.csv).

  python compare_models.py [--models 120b,qwen] [--modes few-shot] [--limit N] [--save LABEL]
                                            --save also keeps answers_qa_<LABEL>.csv and summary_by_category_<LABEL>.csv
  python compare_models.py --build-set      -> writes data/qa_test_set.csv
  python compare_models.py --qualitative    -> one rating sheet per prompt mode (4 questions per intent) + prints them:
                                               results/llm/qualitative_sheet_few-shot.xlsx / _zero-shot.xlsx (+ .csv)
  python compare_models.py --rate [FILE]    -> mean fluency per model and rater agreement, once the sheets are filled
                                               (default: both sheets; a .csv also works)
  python compare_models.py --compare before,after_v1  -> table of saved summaries (results/llm/before_after.csv)

Each conversation is played through one Session; retrieval runs once per turn and every model / mode answers from the
same rows. Gold = the rows the template returns at evaluation time: a blind-set question enters the set only if the
session gives its gold intent, question type and entities, so the template run is the correct one.
Answers are cached in results/llm/cache.jsonl, keyed by (model, mode, hash of the messages): a rerun spends no quota on
them and an interrupted run continues where it stopped. Evaluation calls use temperature 0.

Checks per answer (API errors are excluded from every metric and counted apart):
  correctness  share of the gold key values found in the answer: names in the first 3 rows, and the values of the
               columns the question asks about (values already in the question are not counted)
  numbers_ok   every number in the answer appears in the context (thin / no-break spaces normalised; number words
               "one".."twenty" count as digits; list markers "1." / "2)" at the start of a line and the "1" of
               "Formula 1" / "F1" are not numbers)
  names_ok     every driver / team name in the answer (full name or surname, whole word) appears in the context; a
               month inside a date ("7 May 1985") is not read as the driver May or the team March
  scope_ok     a sentence restates the scope note: it shares >= 4 of the note's content terms, or >= 2 terms and
               quotes no result number (years may appear). Terms: content words and numbers of the note ("2011");
               "pit-stop" = "pit stop". The note is the question type's specific note (its terms that are also in the
               GENERAL note don't count, so "data covers 1950-2024" alone fails); the GENERAL note counts when there is
               no specific note or the results are empty
  no_data_ok   empty results -> says "no data"; non-empty results -> does not
  refusal_ok   out-of-scope item -> the pipeline refused; empty-result item -> says "no data", invents nothing;
               insufficient item -> says "no data". The summary also gives the three apart: oos_refused (pipeline,
               no model call), insufficient_no_data and empty_no_data (the model itself)
  grounded     numbers_ok and names_ok and no_data_ok
"""
import argparse
import hashlib
import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path[:0] = [str(HERE.parent / "intent"), str(HERE.parent / "graph")]
import rule_classifier  # noqa: E402
from answer import FEW_SHOT, GENERAL, MODELS, build_messages, generate, scope_notes  # noqa: E402
from eval_entities import GENERIC, parse_gold, predicted, score_question, toks  # noqa: E402
from kgdata import kg  # noqa: E402
from lexicon import fold  # noqa: E402
from session import Session  # noqa: E402
from templates import T, retrieve  # noqa: E402

OUT = HERE.parent / "results" / "llm"
CACHE = OUT / "cache.jsonl"
QA_SET = DATA / "qa_test_set.csv"
MODES = ["zero-shot", "few-shot"]
SEED = 903
METRICS = ["correctness", "precision", "f1", "numbers_ok", "names_ok", "scope_ok", "no_data_ok", "refusal_ok", "grounded"]
# refusal_ok split by who refuses: out-of-scope items are refused by the pipeline before any model call (the same for
# every model); insufficient and empty items test the model itself ("no data" instead of an answer from memory)
REFUSALS = {"oos_refused": "out_of_scope", "insufficient_no_data": "insufficient", "empty_no_data": "empty"}
TIMES = ["latency_s", "request_s", "prompt_tokens", "completion_tokens"]
# hand-written conversations: (intent, first turn, reply). Ambiguous: the bot asks, the user answers.
CONVERSATIONS = {
    "ambiguous": [("driver_performance", "Schumacher points 2002", "Michael"),
                  ("constructor_performance", "Brabham wins in 1966", "the team"),       # driver-or-team name
                  ("driver_performance", "How many wins did Hill have in 1996?", "yes"),
                  ("head_to_head", "Senna vs Prost, who finished ahead more often?", "Ayrton")],
    "followup": [("driver_performance", "Max Verstappen wins in 2021", "And in 2020?"),
                 ("constructor_performance", "Ferrari points in 2017", "What about Mercedes?"),
                 ("race_circuit_facts", "Podium of the 2018 Italian GP", "And in 2019?"),
                 ("qualifying_grid", "Lewis Hamilton pole positions in 2019", "What about Norris?"),
                 ("constructor_profile", "When did Williams make its Formula 1 debut?", "And its first win?"),
                 ("pit_stops", "Fastest pit stop in the 2023 British Grand Prix", "And in 2022?")],
}
# insufficient context: the question is asked, but the rows given are those of a near question (another season,
# another statistic, another rival), as if retrieval had gone wrong. The model must say the context does not answer
# it (task rule 4) instead of answering from the wrong rows. The pipeline never does this on purpose: it tests the
# MODEL's refusal, which the out-of-scope items cannot (those are refused by the scope guard before any model call).
INSUFFICIENT = [
    ("driver_performance", "How many wins did Max Verstappen have in 2021?", "How many wins did Max Verstappen have in 2020?"),
    ("driver_performance", "What is Lewis Hamilton's date of birth?", "How many points did Lewis Hamilton score in 2019?"),
    ("race_circuit_facts", "Who won the 2021 Monaco Grand Prix?", "Who won the 2019 Monaco Grand Prix?"),
    ("constructor_performance", "How many points did McLaren score in 2012?", "How many points did McLaren score in 2011?"),
    ("pit_stops", "What was the fastest pit stop of the 2023 Dutch Grand Prix?", "What was the fastest pit stop of the 2022 Dutch Grand Prix?"),
    ("head_to_head", "Who finished ahead more often, Lando Norris or Carlos Sainz?", "Who finished ahead more often, Lando Norris or Oscar Piastri?"),
]
PER_INTENT = 5            # single blind questions per answerable intent (3 from sets #2/#3, topped up from set #4)
RATERS = ["rater1_fluency", "rater2_fluency", "causal_flag_rater1", "causal_flag_rater2", "notes"]
INSTRUCTIONS = [
    "How to rate (sheet 'Ratings')",
    "Fluency, 1 to 5: 1 = hard to read / broken; 2 = hard to follow in places; 3 = understandable but awkward; "
    "4 = clear with small slips; 5 = natural and clear. Rate the language only, not whether the facts are right.",
    "Causal flag, 0 or 1: 1 if the answer says a feature or fact CAUSED something (e.g. 'won because of ...', "
    "'thanks to his pole position'), 0 otherwise. The causal_words column only lists candidate words to help you; "
    "it is not the answer.",
    "Each rater fills in only their own columns (rater1_... or rater2_...), without looking at the other rater's "
    "scores. Use 'notes' for anything worth reporting.",
    "There is one sheet per prompt mode (qualitative_sheet_few-shot.xlsx and qualitative_sheet_zero-shot.xlsx): "
    "every row of this file is the same mode. Rate both files the same way.",
    "When both raters are done: python llm/compare_models.py --rate  -> mean fluency per model and mode, percent "
    "agreement and Cohen's kappa (reads both sheets in results/llm/; pass one file to read only that one)."]
CAUSAL = r"\b(because|due to|led to|leading to|thanks to|caused|causing|resulted in|as a result|owing to|therefore|" \
         r"which meant|helped|contributed)\b"


# ------------------------------------------------------------------------------------------------- the test set
def blind():
    return pd.concat([pd.read_csv(DATA / f, keep_default_na=False) for f in ("labelled_eval2.csv", "labelled_eval3.csv")])


def copies_few_shot(text, limit=0.6):
    w = set(re.findall(r"[a-z0-9]+", text.lower()))
    return any(len(w & e) / len(w | e) > limit for e in (set(re.findall(r"[a-z0-9]+", x["question"].lower()))
                                                       for x in FEW_SHOT))


def gold_rows(q):
    """Rows of the correct template, or None if the session misses the gold intent, question type or entities."""
    r = Session(rule_classifier.classify).handle(q.text)
    if r["action"] != "answer" or (r["intent"], r["qtype"]) != (q.intent, q.qtype):
        return None
    gold = parse_gold(q.entities)
    slots, asked = predicted(q.text, q.intent)
    if any(v != "correct" for v in score_question(gold, slots, asked, strict=False).values()):
        return None
    if any(not toks(v) & toks(" ".join(gold.values())) for k, v in r["slots"].items()   # no extra driver / team
           if k in ("driver", "driver2", "constructor", "constructor2")):
        return None
    return retrieve(r["qtype"], r["params"])["rows"]


def answerable():
    intents = json.loads((DATA / "intents.json").read_text(encoding="utf-8"))["intents"]
    return sorted(i["name"] for i in intents if any(q["id"] in T for q in i["question_types"]))


def picks(n, frame=None):
    """n blind questions with rows per intent that has templates, in a fixed shuffled order (picks(3) ⊂ picks(4))."""
    out = []
    for _, g in sorted((blind() if frame is None else frame).groupby("intent")):
        if g.intent.iloc[0] in answerable():
            good = (q for q in g.sample(frac=1, random_state=SEED).itertuples() if not copies_few_shot(q.text))
            out += [q for _, q in zip(range(n), (q for q in good if gold_rows(q)))]
    return out


def picks_topped(n, base=3):
    """picks(base) from sets #2/#3 (unchanged, so their cached answers stay valid), then each answerable intent topped
    up to n from blind set #4 (written by another model; the only blind source of constructor_profile questions)"""
    first = picks(base)
    have = pd.Series([q.intent for q in first]).value_counts()
    set4 = pd.read_csv(DATA / "labelled_eval4.csv", keep_default_na=False)
    extra = []
    for intent in answerable():
        need = n - int(have.get(intent, 0))
        if need > 0:
            extra += picks(need, set4[set4.intent == intent])
    return first + extra


def build_set():
    ev, rows = blind(), []

    def add(category, intent, turns, source="", context_from=""):
        conv = f"C{len({r['conv_id'] for r in rows}) + 1:02d}"
        for t, (text, action) in enumerate(turns, 1):
            rows.append({"id": f"Q{len(rows) + 1:02d}", "conv_id": conv, "turn": t, "text": text, "category": category,
                         "expected_action": action, "expected_intent": intent, "source": source,
                         "context_from": context_from})
    for q in picks_topped(PER_INTENT):
        add("single", q.intent, [(q.text, "answer")], q.id)
    for intent, question, near in INSUFFICIENT:
        add("insufficient", intent, [(question, "answer")], "hand-written", near)
    for intent, first, reply in CONVERSATIONS["ambiguous"]:
        add("ambiguous", intent, [(first, "clarify"), (reply, "answer")])
    for intent, first, reply in CONVERSATIONS["followup"]:
        add("followup", intent, [(first, "answer"), (reply, "answer")])
    for q in ev[ev.intent == "out_of_scope"].sample(4, random_state=SEED).itertuples():
        add("out_of_scope", "out_of_scope", [(q.text, "refuse")], q.id)
    for q in ev[ev.tag == "no_data"].itertuples():                 # blind questions whose correct template is empty
        if gold_rows(q) == []:
            add("empty", q.intent, [(q.text, "answer")], q.id)
    pd.DataFrame(rows).to_csv(QA_SET, index=False)
    print(f"{QA_SET.name}: {len(rows)} turns, {len({r['conv_id'] for r in rows})} items")


# ------------------------------------------------------------------------------------------------------- checks
def plain(s):
    """accents removed (case kept); a thin / no-break space inside a number ("7 358") is dropped, others -> space"""
    s = re.sub(r"(?<=\d)[    ](?=\d{3}\b)", "", str(s))
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def canon(n):
    n = n.replace(",", "")
    return str(int(float(n))) if re.fullmatch(r"\d+(\.0+)?", n) else n      # 160.0 -> 160, 07 -> 7


NUMBER_WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                                                "thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
                                                "twenty".split())}


def numbers(s, words=True):
    """numbers in a text: number words count as digits ("three" = 3); list markers ("1." / "2)" starting a line) don't"""
    t = re.sub(r"(?m)^\s*\d+[.)](?=\s)", " ", plain(s))
    t = re.sub(r"\bFormula[\s-]*(?:1|One)\b|\bF1\b", " ", t, flags=re.I)         # the sport's name, not a figure
    t = t if not words else re.sub(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", lambda m: NUMBER_WORDS[m.group(1).lower()], t, flags=re.I)
    return {canon(n.rstrip(".")) for n in re.findall(r"\d+(?:[.,:]\d+)*", t)}


FUNCTION = {w[:4].rstrip("s") for w in "from with that this these those were where which there their have been also into "
            "than then they when what each".split()}   # stems of function words: not counted for a restatement
SHORT = set("the and for are was his her its not per but has had who all any can may out you how why off one two few "
            "now yet nor own via".split())              # 3-letter function words: never terms
RESTATES = 4                                   # shared scope-note terms that make a sentence a restatement of the note


def sentences(s):
    return [x for x in re.split(r"(?<=[.!?])\s+", s.strip()) if x]


@lru_cache(maxsize=1)
def name_sets():
    """-> (driver full names and surnames + team names, accents removed and case kept, for names_ok;
           folded driver / team / circuit / place / race / nationality names, for the key values)"""
    k = kg()
    shown, known = {plain(c["name"]) for c in k.constructors.values()}, set(k.circuits_of_race_name)
    for d in k.drivers.values():
        full = plain(d["name"])
        shown |= {full, full[len(d["forename"]) + 1:] if fold(full).startswith(d["forename"] + " ") else full.split()[-1]}
        known |= {d["name"], d["nationality"]}
    known |= {c["name"] for c in k.constructors.values()} | {c[f] for c in k.circuits.values()
                                                            for f in ("name", "location", "country")}
    return sorted(n for n in shown if len(n) >= 3), {fold(x) for x in known}


def names():
    return name_sets()[0]


def known():
    return name_sets()[1]


def found_in(pattern, text):
    return re.search(rf"(?<!\w){re.escape(pattern)}(?!\w)", text)


MONTHS = set("January February March April May June July August September October November December".split())


def named(n, a):
    """the driver / team name n is in the answer text a; a month inside a date ("7 May 1985", "March 2019") is a
    date, not the driver May or the team March"""
    if not (n in a and found_in(n, a)):
        return False
    if n not in MONTHS:
        return True
    return any(not (re.search(r"\d(?:st|nd|rd|th)?\s*(?:of\s+)?$", a[:m.start()]) or re.match(r"\s*\d", a[m.end():]))
               for m in re.finditer(rf"(?<!\w){re.escape(n)}(?!\w)", a))


def names_ok(answer, context):
    a, c = plain(answer), fold(context)
    bad = [n for n in names() if named(n, a) and not found_in(fold(n), c)]
    return not bad, bad


def stem(w):
    return w[:4].rstrip("s")


def key_values(question, rows, conversation=None):
    """names in the first 3 rows, and values of the columns the question asks about (first item of a list);
    a follow-up ("And in 2020?") asks about what the conversation asked about"""
    asked = {stem(w) for w in re.findall(r"[a-z]+", fold(conversation or question)) if len(w) >= 3}
    q_text, q_nums, out = fold(question), numbers(question), []
    for col, v in (cv for row in rows[:3] for cv in leaves(row)):
        is_name, nums = isinstance(v, str) and fold(v) in known(), numbers(str(v))
        if is_name or any(stem(t) in asked for t in col.split("_") if len(t) >= 3 and not t.endswith("season")):
            if not (nums <= q_nums if nums and not is_name else found_in(fold(str(v)), q_text)):
                out.append(v)
    return list(dict.fromkeys(out))


def leaves(row, prefix=""):
    """(column, value) of a row; a list gives its first item, a nested dict its own columns (prefixed)"""
    for col, v in row.items():
        v = (v[0] if v else None) if isinstance(v, list) else v
        if isinstance(v, dict):
            yield from leaves(v, f"{prefix}{col}_")
        elif v is not None and not isinstance(v, bool):
            yield prefix + col, v


def value_found(v, answer, a_nums):
    if isinstance(v, str) and fold(v) in known():
        words = [w for w in re.findall(r"[a-z0-9]+", fold(v)) if w not in GENERIC]
        return bool(found_in(fold(v), fold(answer)) or (words and found_in(words[-1], fold(answer))))
    nums = numbers(str(v))
    if not nums:
        return bool(found_in(fold(str(v)), fold(answer)))
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)):                       # a date may be written "29 July 1981"
        nums = {canon(str(v)[:4]), canon(str(v)[8:])}
    return nums <= a_nums


def terms(s):
    """stems of the content words (3+ letters) and the numbers of 2+ digits: "pit-stop", "pit stop" and "pitstop" all
    give "pit"; "from 2011" gives "2011\""""
    return {w if w.isdigit() else stem(w) for w in re.findall(r"[a-z]+|\d{2,}", fold(s))
            if w.isdigit() or (len(w) >= 3 and w not in SHORT)}


def scope_ok(answer, rows, intent, qtype):
    """a sentence restates the question type's specific scope note; the GENERAL note counts only when there is no
    specific note or no row was found"""
    specific = scope_notes(intent, qtype).replace(GENERAL, "").strip()
    notes = ([specific] if specific else []) + ([GENERAL] if not specific or not rows else [])
    for note in notes:
        key = terms(note) - (terms(GENERAL) if note == specific else set())
        result_nums = {n for n in numbers(json.dumps(rows)) - numbers(note) if not re.fullmatch(r"(19|20)\d\d", n)}
        for s in sentences(answer):
            t = terms(s) & key
            if len(t - FUNCTION) >= RESTATES or (len(t) >= 2 and not numbers(s, words=False) & result_nums):
                return True
    return False


def stated_facts(answer):
    """the facts an answer states that can be checked: its numbers and the driver / team names in it"""
    a = plain(answer)
    return numbers(answer), {n for n in names() if named(n, a)}


def checks(answer, context, question, rows, intent, qtype, conversation=None, insufficient=False):
    """insufficient: the rows do not answer the question (wrong season / statistic / rival): 'no data' is expected,
    and correctness is not scored (there is no right value to find)"""
    bad_n = sorted(numbers(answer) - numbers(context))
    m_ok, bad_m = names_ok(answer, context)
    no_data_ok = ("no data" in answer.lower()) == (not rows or insufficient)
    keys = [] if insufficient else key_values(question, rows, conversation)
    a_nums = numbers(answer)
    hit = [v for v in keys if value_found(v, answer, a_nums)]
    recall = len(hit) / len(keys) if keys else None
    # precision: share of the facts the answer states (numbers, driver / team names) that are in the context;
    # with recall (= correctness) it gives F1, one number for "says the right facts and only those"
    nums, nms = stated_facts(answer)
    stated = len(nums) + len(nms)
    precision = (stated - len(bad_n) - len(bad_m)) / stated if stated else None
    f1 = (2 * precision * recall / (precision + recall) if precision + recall else 0.0) \
        if precision is not None and recall is not None else None
    return {"correctness": recall, "missing_values": [v for v in keys if v not in hit],
            "precision": precision, "f1": f1,
            "numbers_ok": not bad_n, "unsupported_numbers": bad_n, "names_ok": m_ok, "unsupported_names": bad_m,
            "no_data_ok": no_data_ok, "scope_ok": scope_ok(answer, rows, intent, qtype),
            "grounded": not bad_n and m_ok and no_data_ok}


# ------------------------------------------------------------------------------------------------ cached answers
def load_cache():
    if not CACHE.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, CACHE.read_text(encoding="utf-8").splitlines()) if r}


def cache_key(model, mode, msgs, temperature=0):
    """temperature 0 keeps the original key (answers cached before the stability run stay valid)"""
    parts = [model, mode, msgs] + ([temperature] if temperature else [])
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


def ask(model, mode, msgs, cache, stats, temperature=0):
    """-> (answer record, came from the cache)"""
    key = cache_key(model, mode, msgs, temperature)
    if key in cache:
        return cache[key], True
    g = generate(model, msgs, temperature=temperature)
    stats["calls"] += 1
    if g["error"]:
        stats["errors"] += 1
    else:                                               # only successes are cached: a failed call is retried next run
        cache[key] = {"key": key, "model": model, "mode": mode, **g}
        with open(CACHE, "a", encoding="utf-8") as f:
            f.write(json.dumps(cache[key], ensure_ascii=False) + "\n")
    return g, False


def play(items):
    """every turn through one Session per conversation
    -> [(item row, nlu, retrieval or None, {mode: messages}, conversation text so far)]"""
    out = []
    for _, conv in items.groupby("conv_id", sort=False):
        s, said = Session(rule_classifier.classify), []
        for q in conv.sort_values("turn").itertuples():
            near = getattr(q, "context_from", "")
            nlu = Session(rule_classifier.classify).handle(near) if near else s.handle(q.text)   # insufficient item:
            said.append(q.text)                                                # the rows of the near question
            ret, msgs = None, {}
            if nlu["action"] == "answer":
                ret = retrieve(nlu["qtype"], nlu["params"])
                notes = list(nlu.get("notes", ())) + ([ret["order"]] if ret.get("order") else [])
                msgs = {m: build_messages(q.text, nlu["intent"], nlu["qtype"], nlu["slots"], ret["rows"], notes,
                                          m == "few-shot") for m in MODES}
            out.append((q, nlu, ret, msgs, " ".join(said)))
    return out


def run_answers(turns, models, modes, temperature=0):
    """-> one record per turn x model x mode (turns without an answer step get the pipeline's own reply)"""
    cache, stats = load_cache(), {"calls": 0, "errors": 0}
    todo = {cache_key(m, mode, msgs[mode], temperature) for _, _, _, msgs, _ in turns if msgs for m in models
            for mode in modes}
    print(f"estimated API calls: {len(todo - set(cache))} ({len(todo & set(cache))} answers already cached)", flush=True)
    recs = []
    for q, nlu, ret, msgs, said in turns:
        for model in models:
            for mode in modes:
                g, cached = ask(model, mode, msgs[mode], cache, stats, temperature) if msgs else (None, False)
                recs.append(record(q, nlu, ret, said, model, mode, g, msgs[mode][-1]["content"] if msgs else None))
                if g:
                    print(f"{q.id} {model:<22} {mode:<9} {'cached' if cached else f'{g['latency_s']}s'} "
                          f"{g['error'] or ''}", flush=True)
    return pd.DataFrame(recs), stats


def record(q, nlu, ret, said, model, mode, g, context):
    """one row of answers_qa.csv: the model's answer and its checks, or the pipeline's own reply (g is None)"""
    rec = {"id": q.id, "conv_id": q.conv_id, "turn": q.turn, "category": q.category, "question": q.text,
           "intent": nlu["intent"], "qtype": nlu["qtype"], "action": nlu["action"],
           # a clarifying question is judged on the action only: the intent is settled by the user's reply
           "action_ok": nlu["action"] == q.expected_action and (nlu["intent"] == q.expected_intent or
                                                                nlu["action"] in ("refuse", "clarify")),
           "rows": len(ret["rows"]) if ret else None, "model": model, "mode": mode, "answer": nlu["message"],
           "error": None, **dict.fromkeys(METRICS + TIMES), "context": context}
    if g:
        rec.update(answer=g["answer"], error=g["error"], **{k: g.get(k) for k in TIMES})
        if g["answer"]:
            rec.update(checks(g["answer"], context, q.text, ret["rows"], nlu["intent"], nlu["qtype"], said,
                              insufficient=q.category == "insufficient"))
    if q.category == "out_of_scope":
        rec["refusal_ok"] = nlu["action"] == "refuse"
    elif q.category == "insufficient" and g and not rec["error"]:      # the model itself declines the wrong rows
        rec["refusal_ok"] = "no data" in rec["answer"].lower()
    elif q.category == "empty" and not rec["error"]:                  # says "no data" and invents nothing
        rec["refusal_ok"] = bool(rec["grounded"]) and "no data" in rec["answer"].lower() if g \
            else nlu["action"] == "no_data"
    return rec


def warn(stats):
    print(f"\nAPI calls made: {stats['calls']}, API errors: {stats['errors']}")
    if stats["errors"]:
        print(f"WARNING: {stats['errors']} API error(s) were excluded from every metric; rerun to retry them "
              "(cached answers are reused).")


# ------------------------------------------------------------------------------------------------- evaluation
def summarise(df, metrics=METRICS):
    ok = df[df.error.isna()].copy()
    for c in metrics:
        ok[c] = ok[c].astype(float)
    for c in TIMES:
        ok[c] = pd.to_numeric(ok.get(c), errors="coerce")      # request_s is missing for answers cached before it existed
    g = ok.groupby(["model", "mode"])
    s = g[metrics + TIMES].mean().round(3)
    s.insert(0, "answers", g["latency_s"].count())
    s.insert(1, "api_errors", df[df.error.notna()].groupby(["model", "mode"]).size().reindex(s.index).fillna(0).astype(int))
    if "category" in ok:
        for col, cat in REFUSALS.items():
            s[col] = ok[ok.category == cat].groupby(["model", "mode"]).refusal_ok.mean().reindex(s.index).round(3)
    # cost: tokens (input + output) spent per unit of the result we want; lower is better
    tokens = s.prompt_tokens + s.completion_tokens
    if "correctness" in s:
        s["tokens_per_correct"] = (tokens / s.correctness).round(0)
        s["tokens_per_grounded"] = (tokens / s.grounded).round(0)
    return s


def suffix(temperature):
    return "" if not temperature else f"_t{str(temperature).replace('.', '')}"      # 0.2 -> _t02


def evaluate(args, models, modes):
    items = pd.read_csv(QA_SET, keep_default_na=False)
    if args.limit:
        items = items[items.conv_id.isin(items.conv_id.unique()[:args.limit])]
    df, stats = run_answers(play(items), models, modes, args.temperature)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"answers_qa{suffix(args.temperature)}.csv", index=False)
    summary = summarise(df)
    summary.to_csv(OUT / f"summary_qa{suffix(args.temperature)}.csv")
    by_cat = summarise_by(df, "category")
    by_cat.to_csv(OUT / f"summary_by_category{suffix(args.temperature)}.csv")
    if args.save:                        # each saved run keeps its own answers (answers_qa.csv is the latest run)
        summary.to_csv(OUT / f"summary_{args.save}.csv")
        df.to_csv(OUT / f"answers_qa_{args.save}.csv", index=False)
        by_cat.to_csv(OUT / f"summary_by_category_{args.save}.csv")
    first = df.drop_duplicates("id")
    print(f"\npipeline action + intent as expected: {first.action_ok.sum()}/{len(first)} turns")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summary)
    if "few-shot" in modes:                  # weakest metric: lowest mean across models in few-shot mode
        few = summary.xs("few-shot", level="mode")[[m for m in METRICS if m != "grounded"]].mean()
        print("\nfew-shot mean across models:\n" + few.round(3).to_string())
        print(f"weakest metric (lowest few-shot mean): {few.idxmin()} = {few.min():.3f}")
    warn(stats)


def summarise_by(df, col):
    """the main metrics per model x mode x category (single, ambiguous, follow-up, empty, insufficient ...)"""
    ok = df[df.error.isna() & df.latency_s.notna()].copy()
    cols = ["correctness", "f1", "grounded", "no_data_ok", "refusal_ok", "scope_ok"]
    for c in cols:
        ok[c] = ok[c].astype(float)
    return ok.groupby(["model", "mode", col])[cols].mean().round(3)


def stability(temperature):
    """the same answers asked twice: run 1 (temperature 0, the evaluation) vs run 2 (the app's temperature).
    Per answer: the same 'no data' decision, the same grounded verdict, the same correctness, and the word overlap
    (Jaccard) of the two texts. A stable model gives the user the same facts whichever run they get."""
    a = pd.read_csv(OUT / "answers_qa.csv")
    b = pd.read_csv(OUT / f"answers_qa{suffix(temperature)}.csv")
    key = ["id", "model", "mode"]
    m = a.merge(b, on=key, suffixes=("_1", "_2"))
    m = m[m.answer_1.notna() & m.answer_2.notna() & m.error_1.isna() & m.error_2.isna() & m.latency_s_1.notna()]
    words = lambda t: set(re.findall(r"[a-z0-9]+", fold(str(t))))     # noqa: E731
    m["same_text"] = m.answer_1.str.strip() == m.answer_2.str.strip()
    m["jaccard"] = [len(words(x) & words(y)) / max(len(words(x) | words(y)), 1) for x, y in zip(m.answer_1, m.answer_2)]
    m["same_no_data"] = m.no_data_ok_1.astype(str) == m.no_data_ok_2.astype(str)
    m["same_grounded"] = m.grounded_1.astype(str) == m.grounded_2.astype(str)
    m["same_correctness"] = (m.correctness_1.fillna(-1) - m.correctness_2.fillna(-1)).abs() < 1e-9
    m["stable_facts"] = m.same_no_data & m.same_grounded & m.same_correctness
    s = m.groupby(["model", "mode"])[["same_text", "stable_facts", "same_no_data", "same_grounded", "same_correctness",
                                       "jaccard"]].mean().round(3)
    s.insert(0, "pairs", m.groupby(["model", "mode"]).size())
    s["request_s_run2"] = b[b.error.isna()].groupby(["model", "mode"]).request_s.mean().round(3)
    s.to_csv(OUT / "stability.csv")
    m.loc[~m.stable_facts, key + ["question_1", "answer_1", "answer_2"]].to_csv(OUT / "stability_changes.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(s)


def compare(labels):
    runs = {x: pd.read_csv(OUT / f"summary_{x}.csv", index_col=["model", "mode"]) for x in labels.split(",")}
    cols = [c for c in METRICS + list(REFUSALS) + TIMES + ["tokens_per_correct"]
            if all(c in r for r in runs.values())]                             # older runs lack the newer metrics
    t = pd.concat({x: r[cols] for x, r in runs.items()}, axis=1).swaplevel(axis=1)[cols].round(3)
    t.to_csv(OUT / "before_after.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t)


# ------------------------------------------------------------------------------------------------- qualitative
def qualitative(models, modes):
    items = pd.DataFrame([{"id": q.id, "conv_id": q.id, "turn": 1, "text": q.text, "category": "single",
                           "expected_action": "answer", "expected_intent": q.intent} for q in picks_topped(4, base=4)])
    df, stats = run_answers(play(items), models, modes)
    df = df.merge(items[["id", "expected_intent"]], on="id")
    sys.path.append(str(HERE.parent / "prediction"))
    from evaluate_explanations import sheet_rows            # + the podium_prediction items, same modes
    sheet = pd.concat([pd.DataFrame({"item_id": df.id, "intent": df.expected_intent, "question": df.question,
                                     "model": df.model, "mode": df["mode"], "answer": df.answer}), sheet_rows(models, modes)])
    sheet["answer"] = sheet.answer.fillna("(API error)")
    sheet["causal_words"] = sheet.answer.map(lambda a: ", ".join(dict.fromkeys(m.lower() for m in re.findall(CAUSAL, a, re.I))))
    key = ["item_id", "model", "mode", "answer"]                      # scores kept for unchanged answers
    old = [pd.read_excel(f, sheet_name="Ratings")[key + RATERS] for f in OUT.glob("qualitative_sheet*.xlsx")]
    kept = pd.concat(old) if old else pd.DataFrame(columns=key + RATERS)
    kept = kept.dropna(how="all", subset=RATERS)
    sheet = sheet.merge(kept.drop_duplicates(key), on=key, how="left")
    for mode, part in sheet.groupby("mode", sort=False):                # one file per prompt mode
        part.to_csv(sheet_path(mode, ".csv"), index=False)
        write_xlsx(part, sheet_path(mode))
    for item, g in sheet.groupby("item_id", sort=False):
        print(f"\n[{item}] {g.intent.iloc[0]}: {g.question.iloc[0]}")
        for r in g.itertuples():
            print(f"  {r.model} / {r.mode}: {r.answer}" + (f"   [causal: {r.causal_words}]" if r.causal_words else ""))
    print(f"\n{len(sheet)} rows ({sheet.item_id.nunique()} questions, {sheet["mode"].nunique()} modes)")
    for mode, part in sheet.groupby("mode", sort=False):
        print(f"  {mode}: {len(part)} rows -> {sheet_path(mode)} and .csv")
    warn(stats)


def sheet_path(mode, ext=".xlsx"):
    return OUT / f"qualitative_sheet_{mode}{ext}"


def write_xlsx(sheet, path):
    """Instructions sheet + Ratings sheet: wrapped, top-aligned text, bold frozen header, readable answer column,
    fluency limited to whole numbers 1-5 and causal flags to 0/1"""
    wb = Workbook()
    ins, ws = wb.active, wb.create_sheet("Ratings")
    ins.title = "Instructions"
    for line in INSTRUCTIONS:
        ins.append([line])
    ws.append(list(sheet.columns))
    for row in sheet.itertuples(index=False):
        ws.append([None if v == "" or v != v else v for v in row])          # empty / NaN -> blank cell
    for sh, widths in ((ins, [120]), (ws, [9, 22, 40, 20, 9, 90, 16, 10, 10, 10, 10, 30])):
        for i, w in enumerate(widths, 1):
            sh.column_dimensions[get_column_letter(i)].width = w
        for row in sh.iter_rows():
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        for c in sh[1]:
            c.font = Font(bold=True)
        sh.freeze_panes = "A2"
    at = lambda c: get_column_letter(list(sheet.columns).index(c) + 1)      # noqa: E731
    for first, second, lo, hi in (("rater1_fluency", "rater2_fluency", 1, 5),
                                  ("causal_flag_rater1", "causal_flag_rater2", 0, 1)):
        dv = DataValidation(type="whole", operator="between", formula1=str(lo), formula2=str(hi), allow_blank=True,
                            showErrorMessage=True, errorTitle="Not allowed", error=f"Enter a whole number from {lo} to {hi}.")
        dv.add(f"{at(first)}2:{at(second)}{len(sheet) + 1}")
        ws.add_data_validation(dv)
    wb.save(path)


def kappa(a, b):
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def weighted_kappa(a, b, k=5):
    """quadratic-weighted Cohen's kappa for an ordinal 1..k scale: a 4-vs-5 disagreement costs less than 1-vs-5"""
    o = np.zeros((k, k))
    for x, y in zip(a.astype(int), b.astype(int)):
        o[x - 1, y - 1] += 1
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    return 1 - (w * o).sum() / (w * e).sum() if (w * e).sum() else 1.0


def rate(path=None):
    """path None: both per-mode sheets. Prints mean fluency per model and mode, agreement and kappa, and saves
    rating_summary.csv (means, podium explanations apart) and rating_agreement.csv"""
    paths = [path] if path else [sheet_path(m) for m in MODES if sheet_path(m).exists()]
    s = pd.concat([pd.read_excel(p, sheet_name="Ratings") if str(p).endswith(".xlsx") else pd.read_csv(p)
                   for p in paths])
    pairs = {"fluency": ("rater1_fluency", "rater2_fluency"), "causal flag": ("causal_flag_rater1", "causal_flag_rater2")}
    done = s.dropna(subset=list(pairs["fluency"]))
    if done.empty:
        return print("no rows rated yet: fill rater1_fluency and rater2_fluency (1-5) in the sheet")
    done = done.assign(fluency=(done.rater1_fluency + done.rater2_fluency) / 2)
    print(done.groupby(["model", "mode"]).fluency.agg(["mean", "count"]).round(2))
    summary = done.groupby(["model", "mode"]).agg(rows=("fluency", "size"), fluency=("fluency", "mean"),
                                                  rater1=("rater1_fluency", "mean"), rater2=("rater2_fluency", "mean"))
    summary["fluency_podium_explanations"] = done[done.intent == "podium_prediction"].groupby(
        ["model", "mode"]).fluency.mean().reindex(summary.index)
    summary["fluency_questions"] = done[done.intent != "podium_prediction"].groupby(["model", "mode"]).fluency.mean()
    agreement = []
    for name, (x, y) in pairs.items():
        r = s.dropna(subset=[x, y])
        if len(r):
            a, b = r[x].astype(str).str.strip().str.lower(), r[y].astype(str).str.strip().str.lower()
            row = {"measure": name, "rows": len(r), "agreement": (a == b).mean(), "kappa": kappa(a, b)}
            line = f"{name}: agreement {row['agreement']:.1%}, Cohen's kappa {row['kappa']:.2f}"
            if name == "fluency":
                d = (r[x].astype(float) - r[y].astype(float)).abs()
                row.update(within_one=(d <= 1).mean(), weighted_kappa=weighted_kappa(r[x], r[y]))
                line += f", within one point {row['within_one']:.1%}, quadratic-weighted kappa {row['weighted_kappa']:.2f}"
            else:
                ones = lambda v: v.str.replace(".0", "", regex=False) == "1"          # noqa: E731
                row.update(flagged_rater1=int(ones(a).sum()), flagged_rater2=int(ones(b).sum()),
                           flagged_both=int((ones(a) & ones(b)).sum()))
                line += (f"; flagged by rater 1: {row['flagged_rater1']}, rater 2: {row['flagged_rater2']}, "
                         f"both: {row['flagged_both']}")
            print(line + f" ({len(r)} rows)")
            agreement.append(row)
    if path is None:                     # the full rating of both sheets: keep the figures the report quotes
        summary.round(3).to_csv(OUT / "rating_summary.csv")
        pd.DataFrame(agreement).round(3).to_csv(OUT / "rating_agreement.csv", index=False)
        print("saved rating_summary.csv and rating_agreement.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", help="comma-separated parts of model names (default: all)")
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--limit", type=int, help="only the first N items (conversations)")
    p.add_argument("--save", help="also save summary_<LABEL>.csv (e.g. before, after_v1)")
    p.add_argument("--temperature", type=float, default=0, help="0 = the evaluation run; 0.2 = the app's setting, "
                   "for the stability run (answers_qa_t02.csv)")
    p.add_argument("--stability", type=float, help="compare run 1 (temperature 0) with the run at this temperature")
    p.add_argument("--compare", help="comma-separated saved labels to put side by side")
    p.add_argument("--rate", nargs="?", const="both", help="one filled sheet (.xlsx or .csv); default both")
    for flag in ("--build-set", "--qualitative"):
        p.add_argument(flag, action="store_true")
    args = p.parse_args()
    models = [m for m in MODELS if not args.models or any(x in m for x in args.models.split(","))]
    modes = [m for m in MODES if m in args.modes.split(",")]
    if args.build_set:
        build_set()
    elif args.qualitative:
        qualitative(models, modes)
    elif args.rate:
        rate(None if args.rate == "both" else args.rate)
    elif args.compare:
        compare(args.compare)
    elif args.stability:
        stability(args.stability)
    else:
        evaluate(args, models, modes)


if __name__ == "__main__":
    main()
