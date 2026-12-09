"""How many test questions each intent matches, on the three labelled sets and the constructor-profile set.

  python intent/match_by_intent.py

Per question: intent matched by the rules and by the deployed LLM (qwen3.8-27b, read from the saved prediction files,
no API call), and the question type the session picks when given the gold intent (offline). Writes
results/intent/match_by_intent.csv (per intent and set) and match_by_intent_detail.csv (per question).
"""
import sys, json
from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "intent"))
from session import Session
R = root / "results" / "intent"
sets = {"labelled_eval.csv": R, "labelled_eval2.csv": R / "labelled_eval2", "labelled_eval3.csv": R / "labelled_eval3",
        "labelled_constructor_profile.csv": R / "labelled_constructor_profile", "labelled_eval4.csv": R / "labelled_eval4"}
intents = [i["name"] for i in json.loads((root / "data/intents.json").read_text(encoding="utf-8"))["intents"]]
rows, detail = [], []
for f, folder in sets.items():
    ev = pd.read_csv(root / "data" / f, keep_default_na=False)
    rules = pd.read_csv(folder / "predictions_rules.csv", keep_default_na=False).set_index("id")
    llm = pd.read_csv(folder / "predictions_llm_groq_qwen3.8-27b.csv", keep_default_na=False).set_index("id")
    for _, q in ev.iterrows():
        gold = q["intent"]
        s = Session(lambda t, g=gold: (g, "gold intent"))
        r = s.handle(q["text"])
        if gold == "out_of_scope":
            qt_ok = r["action"] == "refuse"          # out of scope: the right outcome is a refusal
        else:
            qt_ok = r.get("qtype") == q["qtype"]
        detail.append({"set": f, "id": q["id"], "intent": gold, "gold_qtype": q["qtype"], "text": q["text"],
                       "rules_ok": rules.loc[q["id"], "pred"] == gold, "llm_ok": float(llm.loc[q["id"], "pred"] == gold) if q["id"] in llm.index else float("nan"),   # not run yet
                       "session_qtype": r.get("qtype"), "action": r["action"], "qtype_ok": qt_ok,
                       "qtype_outcome": "matched" if qt_ok else ("asked first" if r["action"] == "clarify" and not r.get("qtype") else "wrong")})
d = pd.DataFrame(detail)
d.to_csv(root / "results" / "intent" / "match_by_intent_detail.csv", index=False)
g = d.groupby(["intent", "set"]).agg(n=("id", "size"), rules=("rules_ok", "sum"), llm=("llm_ok", "sum"),
                                     qtype=("qtype_ok", "sum"), qtypes_tested=("gold_qtype", "nunique")).reset_index()
g.to_csv(root / "results" / "intent" / "match_by_intent.csv", index=False)
tot = d.groupby("intent").agg(n=("id", "size"), rules=("rules_ok", "sum"), llm=("llm_ok", "sum"), qtype=("qtype_ok", "sum"), asked=("qtype_outcome", lambda x: (x == "asked first").sum()),
                              wrong=("qtype_outcome", lambda x: (x == "wrong").sum()), qtypes_tested=("gold_qtype", "nunique")).reindex(intents)
print(tot.to_string()); print(tot.sum(numeric_only=True).to_string())
print(d[~d.qtype_ok][["set", "id", "intent", "gold_qtype", "session_qtype", "action", "text"]].to_string(max_colwidth=60))
