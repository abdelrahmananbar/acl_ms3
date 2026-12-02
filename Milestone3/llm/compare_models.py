"""Compare language models (and zero-shot vs few-shot) on the SAME prompts and the SAME retrieved context.

  python compare_models.py            -> results/llm/answers.csv (every answer) + results/llm/summary.csv

Retrieval runs once per question; every model / mode then answers from identical rows. Automatic checks:
  numbers_ok   every number in the answer appears in the context (question, entities, results, scope, notes)
  names_ok     no driver / team name in the answer that is absent from the context
  no_data_ok   empty results -> says "no data"; non-empty results -> does not
  scope_ok     a scope sentence is present (what the figures cover / exclude)
  length_ok    at most 5 sentences
  grounded     numbers_ok and names_ok and no_data_ok
The checks are conservative heuristics; the answers file is also read by hand for the report.
None of the test questions is one of the few-shot examples.
"""
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "intent"), str(HERE.parent / "graph")]
import rule_classifier  # noqa: E402
from answer import FEW_SHOT, MODELS, build_messages, generate, scope_notes  # noqa: E402
from kgdata import kg  # noqa: E402
from lexicon import fold  # noqa: E402
from session import Session  # noqa: E402
from templates import retrieve  # noqa: E402

OUT = HERE.parent / "results" / "llm"
QUESTIONS = ["E003", "E007", "E013", "E015", "E023", "E027", "E030", "E032", "E035", "E039", "E041", "E044",
             "E048", "E050", "E056", "E061", "E067"]


def numbers(s):
    return {n.rstrip(".").replace(",", "") for n in re.findall(r"\d+(?:[.,:]\d+)*", s)}


def num_ok(answer, context):
    ctx = numbers(context)
    ctx |= {n.split(".")[0] for n in ctx if n.endswith(".0")}             # 160.0 may be written 160
    bad = [n for n in numbers(answer) if n not in ctx and not (len(n) <= 2 and int(n.split(":")[0]) <= 5)]
    return not bad, bad                                                     # tiny integers ("2 to 4 sentences") pass


def name_list():
    k = kg()
    names = {fold(d["name"]) for d in k.drivers.values()} | {fold(c["name"]) for c in k.constructors.values()}
    return sorted((n for n in names if len(n) > 5), key=len, reverse=True)


NAMES = None


def names_ok(answer, context):
    global NAMES
    NAMES = NAMES or name_list()
    a, c = fold(answer), fold(context)
    bad = [n for n in NAMES if re.search(rf"\b{re.escape(n)}\b", a) and n not in c]
    return not bad, bad


def checks(answer, context, rows):
    n_ok, n_bad = num_ok(answer, context)
    m_ok, m_bad = names_ok(answer, context)
    says_no = "no data" in answer.lower()
    nd_ok = says_no if not rows else not says_no
    scope = bool(re.search(r"\b(cover|exclud|includ|only|recorded|stored|data|counted|measured|from \d{4})", answer.lower()))
    sentences = len([s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s])
    return {"numbers_ok": n_ok, "unsupported_numbers": n_bad, "names_ok": m_ok, "unsupported_names": m_bad,
            "no_data_ok": nd_ok, "scope_ok": scope, "length_ok": sentences <= 5,
            "grounded": n_ok and m_ok and nd_ok}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(HERE.parent / "data" / "labelled_eval.csv", keep_default_na=False).set_index("id")
    assert not {ev.loc[q, "text"] for q in QUESTIONS} & {e["question"] for e in FEW_SHOT}
    rows_out = []
    for qid in QUESTIONS:
        q = ev.loc[qid, "text"]
        nlu = Session(rule_classifier.classify).handle(q)
        ret = retrieve(nlu["qtype"], nlu["params"])
        notes = list(nlu.get("notes", ())) + ([ret["order"]] if ret.get("order") else [])
        for model in MODELS:
            for few in (False, True):
                msgs = build_messages(q, nlu["intent"], nlu["qtype"], nlu["slots"], ret["rows"], notes, few)
                context = msgs[-1]["content"]
                g = generate(model, msgs)
                ans = g["answer"] or ""
                rec = {"id": qid, "question": q, "qtype": nlu["qtype"], "rows": len(ret["rows"]), "model": model,
                       "mode": "few-shot" if few else "zero-shot", "answer": ans, "error": g["error"],
                       "latency_s": g["latency_s"], "prompt_tokens": g["prompt_tokens"],
                       "completion_tokens": g["completion_tokens"]}
                rec.update(checks(ans, context, ret["rows"]) if ans else {"grounded": False})
                rows_out.append(rec)
                print(f"{qid} {model:<22} {rec['mode']:<9} grounded={rec['grounded']!s:<5} {g['latency_s']}s "
                      f"{g['error'] or ''}", flush=True)
    df = pd.DataFrame(rows_out)
    df.to_csv(OUT / "answers.csv", index=False)
    ok = df[df.error.isna()]
    summary = ok.groupby(["model", "mode"]).agg(
        answers=("answer", "size"), grounded_pct=("grounded", "mean"), numbers_ok_pct=("numbers_ok", "mean"),
        names_ok_pct=("names_ok", "mean"), no_data_ok_pct=("no_data_ok", "mean"), scope_pct=("scope_ok", "mean"),
        length_ok_pct=("length_ok", "mean"), latency_s=("latency_s", "median"), prompt_tokens=("prompt_tokens", "mean"),
        completion_tokens=("completion_tokens", "mean")).round(3)
    summary["errors"] = df[df.error.notna()].groupby(["model", "mode"]).size().reindex(summary.index).fillna(0).astype(int)
    summary.to_csv(OUT / "summary.csv")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(summary)


if __name__ == "__main__":
    main()
