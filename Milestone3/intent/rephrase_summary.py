"""Rephrase as a decision, over all four labelled sets (run evaluate.py on each set first).

  python rephrase_summary.py

Sets #1-#4 hold only answerable or out-of-scope questions, so every "please rephrase" there is unnecessary.
data/labelled_rephrase.csv holds vague F1 messages whose gold label is "rephrase", so asking there is justified and
giving an intent is a guess. Per classifier:
  rephrase precision = justified rephrases / all rephrases (5 sets)    did it ask only when it should?
  rephrase recall    = justified rephrases / vague messages            did it catch the vague messages?
  accuracy (5 sets)  = correct / all questions, a rephrase being correct only on a vague message
Writes results/intent/rephrase_summary.csv.
"""
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results" / "intent"
SETS = {"set1": R / "summary.csv", "set2": R / "labelled_eval2" / "summary.csv",
        "set3": R / "labelled_eval3" / "summary.csv", "set4": R / "labelled_eval4" / "summary.csv",
        "vague": R / "labelled_rephrase" / "summary.csv"}
FILES = {"set1": "labelled_eval.csv", "set2": "labelled_eval2.csv", "set3": "labelled_eval3.csv", "set4": "labelled_eval4.csv",
         "vague": "labelled_rephrase.csv"}
SIZE = {k: len(pd.read_csv(Path(__file__).resolve().parents[1] / "data" / f)) for k, f in FILES.items()}   # questions per set


def main():
    frames = {k: pd.read_csv(p).set_index("method") for k, p in SETS.items() if p.exists()}
    if "vague" not in frames:
        raise SystemExit("run: python evaluate.py --best-embeddings --eval labelled_rephrase.csv")
    rows = []
    for m in frames["vague"].index:
        if not all(m in f.index for f in frames.values()):
            continue                                          # a method not run on every set
        unnecessary = sum(int(frames[k].loc[m, "rephrase"]) for k in ("set1", "set2", "set3", "set4"))
        v = frames["vague"].loc[m]
        justified = int(v["rephrase"])                        # on the vague set every rephrase is justified
        total = unnecessary + justified
        correct = sum(round(float(frames[k].loc[m, "accuracy"]) * SIZE[k]) for k in frames)
        rows.append({"method": m, "rephrase_unnecessary (sets 1-4)": unnecessary,
                     "rephrase_justified (vague set)": f"{justified}/{SIZE['vague']}",
                     "rephrase_precision": round(justified / total, 3) if total else None,
                     "rephrase_recall": round(justified / SIZE["vague"], 3),
                     "accuracy_set3": float(frames["set3"].loc[m, "accuracy"]),
                     "accuracy_set4": float(frames["set4"].loc[m, "accuracy"]),
                     "accuracy_all_5_sets": round(correct / sum(SIZE.values()), 3)})
    out = pd.DataFrame(rows).sort_values("accuracy_all_5_sets", ascending=False)
    out.to_csv(R / "rephrase_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
