"""Compare intent classifiers on the held-out labelled set (Milestone3/data/labelled_eval.csv).

  python evaluate.py                      # rules + every embedding model (max and centroid scoring)
  python evaluate.py --llm local          # also the LLM classifier (local model on D:)
  python evaluate.py --llm groq           # also the LLM classifier via Groq (needs GROQ_API_KEY)

Writes to Milestone3/results/intent/: summary.csv, predictions_<method>.csv, confusion_<method>.csv/.png
Accuracy counts "ask to rephrase" as not correct; it is reported separately from wrong answers. An LLM API error is
no answer: it is counted in api_errors and left out of every accuracy.
"""
import argparse
import csv
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE.parent / "results" / "intent"
REPHRASE = "(rephrase)"
API_ERROR = "(api error)"


def load(eval_file="labelled_eval.csv"):
    ex = pd.read_csv(DATA / "classifier_examples.csv")
    ev = pd.read_csv(DATA / eval_file, keep_default_na=False)
    return ex, ev


def score(name, ev, preds, details, seconds, raw=None):
    """an API error is no answer of the classifier: counted apart, left out of every accuracy"""
    pred = [p if p else API_ERROR if str(d).startswith("API connection error") else REPHRASE for p, d in zip(preds, details)]
    # gold "rephrase" (data/labelled_rephrase.csv): a vague message the classifier SHOULD ask about. Asking is then
    # correct; giving an intent is a guess. On the other sets every rephrase is unnecessary (not correct).
    gold = [REPHRASE if g == "rephrase" else g for g in ev["intent"]]
    df = ev[["id", "text", "intent", "tag"]].assign(pred=pred, detail=details, correct=[p == g for p, g in zip(pred, gold)])
    errors = sum(p == API_ERROR for p in pred)
    if errors:
        print(f"WARNING: {name}: {errors} API error(s), left out of the accuracy")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    df.to_csv(OUT / f"predictions_{safe}.csv", index=False)
    cm = confusion(gold, pred)
    cm.to_csv(OUT / f"confusion_{safe}.csv")
    plot_confusion(cm, name, OUT / f"confusion_{safe}.png")
    df = df[df.pred != API_ERROR]
    n = len(df)
    rephrase = sum(p == REPHRASE for p in pred)
    acc = df["correct"].mean()
    answered = n - rephrase
    should = int((df.intent == "rephrase").sum())                       # gold: should ask to rephrase
    justified = int(((df.intent == "rephrase") & (df.pred == REPHRASE)).sum())
    answered_ok = int((df["correct"] & (df.pred != REPHRASE)).sum())
    return {"method": name, "accuracy": round(acc, 3), "wrong": int(answered - answered_ok),
            "rephrase": rephrase, "api_errors": errors,
            "acc_when_answered": round(answered_ok / max(answered, 1), 3),
            # rephrase as a decision: precision = asked when it should; recall = caught the vague messages
            "rephrase_justified": justified, "rephrase_should": should,
            "rephrase_recall": round(justified / should, 3) if should else None,
            "near_miss_acc": round(df[df.tag == "near_miss"]["correct"].mean(), 3),
            "raw_top1_acc": round(np.mean([r == g for r, g in zip(raw, gold)]), 3) if raw else None,
            "ms_per_question": round(1000 * seconds / n, 1)}


def confusion(gold, pred):
    """gold x predicted counts. Rows and columns cover every label that occurs as gold OR as a prediction (an intent
    the set has no question of, or "(rephrase)" on a set that never asks for it, would otherwise be dropped and the
    matrix would no longer sum to the number of questions). API errors are left out, as in the accuracy."""
    keep = [i for i, p in enumerate(pred) if p != API_ERROR]
    gold, pred = [gold[i] for i in keep], [pred[i] for i in keep]
    labels = sorted((set(gold) | set(pred)) - {REPHRASE})
    rows = labels + ([REPHRASE] if REPHRASE in gold else [])
    cols = labels + [REPHRASE]
    cm = pd.crosstab(pd.Categorical(gold, rows), pd.Categorical(pred, cols), dropna=False,
                     rownames=["gold"], colnames=["predicted"])
    assert int(cm.values.sum()) == len(gold), "confusion matrix lost predictions"
    return cm


def rebuild_confusions():
    """Rewrite every saved confusion matrix (CSV + PNG) from its saved predictions file; no classifier is re-run."""
    n = 0
    for f in sorted(OUT.rglob("predictions_*.csv")):
        pr = pd.read_csv(f, keep_default_na=False)
        gold = [REPHRASE if g == "rephrase" else g for g in pr["intent"]]
        name = f.stem[len("predictions_"):]
        cm = confusion(gold, list(pr["pred"]))
        cm.to_csv(f.parent / f"confusion_{name}.csv")
        plot_confusion(cm, name, f.parent / f"confusion_{name}.png")
        n += 1
    print(f"rebuilt {n} confusion matrices from the saved predictions")


def plot_confusion(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(cm.shape[1]), cm.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(cm.shape[0]), cm.index, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v > cm.values.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("gold"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["local", "groq"], help="also evaluate the LLM classifier")
    ap.add_argument("--llm-model", help="override the LLM model id")
    ap.add_argument("--no-embeddings", action="store_true")
    ap.add_argument("--eval", default="labelled_eval.csv", help="eval file in Milestone3/data")
    ap.add_argument("--best-embeddings", action="store_true", help="only the masked embedding variants")
    ap.add_argument("--rebuild-confusion", action="store_true",
                    help="rewrite all saved confusion matrices from the saved predictions, then stop")
    args = ap.parse_args()
    if args.rebuild_confusion:
        rebuild_confusions()
        return
    global OUT
    if args.eval != "labelled_eval.csv":                      # each extra eval set gets its own results folder
        OUT = OUT / Path(args.eval).stem
    OUT.mkdir(parents=True, exist_ok=True)
    ex, ev = load(args.eval)
    texts = ev["text"].tolist()
    rows = []

    import rule_classifier
    t0 = time.perf_counter()
    res = [rule_classifier.classify(t) for t in texts]
    rows.append(score("rules", ev, [r[0] for r in res], [r[1] for r in res], time.perf_counter() - t0))
    print(rows[-1])

    if not args.no_embeddings:
        from embedding_classifier import MODELS, EmbeddingClassifier
        for model in MODELS:
            variants = [("max", True), ("centroid", True)] if args.best_embeddings else                 [("max", False), ("centroid", False), ("max", True), ("centroid", True)]
            for mode, mask in variants:
                clf = EmbeddingClassifier(model, mode=mode, mask=mask).fit(ex["text"], ex["intent"])
                ms, mg = clf.calibrate()
                t0 = time.perf_counter()
                res = clf.classify_many(texts)
                r = score(f"emb_{model.split('/')[-1]}_{mode}{'_masked' if mask else ''}", ev, [x[0] for x in res], [x[1] for x in res],
                          time.perf_counter() - t0, raw=[x[2] for x in res])
                r.update(min_score=round(ms, 3), margin=round(mg, 3), loo_acc=round(clf.loo_accuracy, 3))
                rows.append(r)
                print(r["method"], r["accuracy"], r["raw_top1_acc"])

    if args.llm:
        from llm_classifier import LLMClassifier
        clf = LLMClassifier(args.llm, model=args.llm_model, examples=ex)
        t0 = time.perf_counter()
        res = [clf.classify(t) for t in texts]
        rows.append(score(f"llm_{args.llm}_{clf.model.split('/')[-1]}", ev, [r[0] for r in res], [r[1] for r in res],
                          time.perf_counter() - t0))
        print(rows[-1])

    summary = pd.DataFrame(rows)
    old = OUT / "summary.csv"
    if old.exists():                                   # keep earlier runs of other methods
        prev = pd.read_csv(old)
        summary = pd.concat([prev[~prev.method.isin(summary.method)], summary], ignore_index=True)
    summary.sort_values("accuracy", ascending=False).to_csv(old, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.sort_values("accuracy", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
