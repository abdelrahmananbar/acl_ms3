"""End-to-end check of the Cypher templates on the live graph: question -> session (intent, entities) -> template.

  python run_templates.py                 # every answerable question of labelled_eval.csv (set #1)
  python run_templates.py "Who won the 2019 German Grand Prix?"   # one question

Reports per question: template, parameters, rows returned (first row shown), time. Flags Cypher errors, and
questions tagged no_data that unexpectedly return rows (or answerable ones that return none).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "intent"))
import rule_classifier  # noqa: E402
from session import Session  # noqa: E402
from templates import retrieve  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


def ask(question):
    s = Session(rule_classifier.classify)
    r = s.handle(question)
    if r["action"] != "answer":
        return r, None
    return r, retrieve(r["qtype"], r["params"])


def main():
    if len(sys.argv) > 1:
        r, res = ask(" ".join(sys.argv[1:]))
        print(r["action"], r["intent"], r["qtype"], r["params"], r["message"] or "")
        if res:
            print(res["cypher"], "\nparams:", res["params"], f"\n{len(res['rows'])} row(s) in {res['seconds']}s")
            for row in res["rows"][:10]:
                print("  ", row)
        return
    ev = pd.read_csv(DATA / "labelled_eval.csv", keep_default_na=False)
    ev = ev[~ev.intent.isin(["out_of_scope", "podium_prediction"])]
    errors, surprises, n = 0, 0, 0
    for q in ev.itertuples():
        try:
            r, res = ask(q.text)
        except Exception as e:                        # a Cypher error is a bug in the template
            errors += 1
            print(f"ERROR {q.id} {q.text}\n      {type(e).__name__}: {str(e)[:300]}")
            continue
        if res is None:
            print(f"--    {q.id} {r['action']}: {r['message']}")
            continue
        n += 1
        expect_empty = q.tag == "no_data"
        flag = "  " if res["no_data"] == expect_empty else "!!"
        surprises += flag == "!!"
        first = res["rows"][0] if res["rows"] else "NO DATA"
        print(f"{flag}    {q.id} {res['template']:<24} {len(res['rows']):>2} rows {res['seconds']:>5}s | {q.text}\n"
              f"         {str(first)[:160]}")
    print(f"\n{n} questions run, {errors} Cypher errors, {surprises} unexpected empty/non-empty results")


if __name__ == "__main__":
    main()
