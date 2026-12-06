"""Resumable LLM evaluation: ask the LLM only the questions that have no answer yet (API errors or never run),
keeping every saved answer unchanged, and save after each question.

  python retry_api_errors.py --eval labelled_eval3.csv [--llm-model qwen/qwen3.8-27b]          # retry API errors once
  python retry_api_errors.py --eval labelled_eval4.csv --until-done --max-hours 30             # run / resume a whole set

Why: rerunning a whole set re-asks questions that were already answered (an LLM can answer differently the second
time), and a long run that is stopped by a daily token quota (Groq: 200k tokens/day per organisation) loses
everything when results are only written at the end. Here results/intent/<set>/predictions_llm_groq_<model>.csv is
written after every answered question; a missing file starts as "never run" (all questions to ask). With
--until-done it keeps making passes, waiting --pause seconds after a pass that answered nothing (quota exhausted),
until every question is answered or --max-hours runs out. At the end the set is rescored with evaluate.score() and
that method's row of summary.csv is updated. ms_per_question is the mean latency of the calls made here when the
row is new (quota waits excluded), else the original value is kept. A question still failing stays an API error.
"""
import argparse
import time
from pathlib import Path

import pandas as pd

import evaluate
from llm_classifier import LLMClassifier

NOT_RUN = "API connection error (not run yet)"


def load_saved(path, ev):
    if path.exists():
        saved = pd.read_csv(path, keep_default_na=False).set_index("id")
        saved = saved.reindex(ev["id"])
        missing = saved["pred"].isna()
        saved.loc[missing, "pred"], saved.loc[missing, "detail"] = evaluate.API_ERROR, NOT_RUN
    else:
        saved = pd.DataFrame({"pred": evaluate.API_ERROR, "detail": NOT_RUN}, index=ev["id"])
    return saved


def write(path, ev, saved):
    out = ev[["id", "text", "intent", "tag"]].copy()
    out["pred"], out["detail"] = saved["pred"].values, saved["detail"].values
    out["correct"] = [p == g for p, g in zip(out.pred, out.intent)]
    out.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="eval file in Milestone3/data")
    ap.add_argument("--llm-model", default="qwen/qwen3.8-27b")
    ap.add_argument("--until-done", action="store_true", help="keep retrying until every question is answered")
    ap.add_argument("--pause", type=int, default=300, help="seconds to wait after a pass that answered nothing")
    ap.add_argument("--max-hours", type=float, default=30)
    args = ap.parse_args()
    if args.eval != "labelled_eval.csv":
        evaluate.OUT = evaluate.OUT / Path(args.eval).stem
    evaluate.OUT.mkdir(parents=True, exist_ok=True)
    ex, ev = evaluate.load(args.eval)
    name = f"llm_groq_{args.llm_model.split('/')[-1]}"
    path = evaluate.OUT / f"predictions_{name}.csv"
    saved = load_saved(path, ev)
    clf = LLMClassifier("groq", model=args.llm_model, examples=ex)

    end, latencies = time.time() + 3600 * args.max_hours, []
    while True:
        todo = [q for q in ev.itertuples() if saved.loc[q.id, "pred"] == evaluate.API_ERROR]
        answered = 0
        for q in todo:
            if time.time() > end:
                break
            t0 = time.perf_counter()
            pred, detail = clf.classify(q.text)
            if str(detail).startswith("API connection error"):
                break                                          # quota / API down: stop this pass, wait, try again
            latencies.append(time.perf_counter() - t0)
            saved.loc[q.id, "pred"], saved.loc[q.id, "detail"] = pred if pred else evaluate.REPHRASE, detail
            write(path, ev, saved)                              # saved after every answer: a stop loses nothing
            answered += 1
        left = int((saved["pred"] == evaluate.API_ERROR).sum())
        print(f"{time.strftime('%H:%M:%S')} {args.eval} {name}: pass answered {answered}, {left} left", flush=True)
        if not left or not args.until_done or time.time() > end:
            break
        if not answered:
            time.sleep(args.pause)                              # quota exhausted: wait for the rolling window
    write(path, ev, saved)

    preds = [None if p == evaluate.REPHRASE else p for p in saved["pred"]]   # score() turns None into a rephrase
    details = list(saved["detail"])
    summary_path = evaluate.OUT / "summary.csv"
    summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    old = summary[summary.method == name].iloc[0] if len(summary) and (summary.method == name).any() else None
    ms = float(old["ms_per_question"]) if old is not None else round(1000 * sum(latencies) / max(len(latencies), 1), 1)
    row = evaluate.score(name, ev, preds, details, seconds=ms * len(ev) / 1000)
    row["ms_per_question"] = ms
    if old is not None:
        for k, v in row.items():
            summary.loc[summary.method == name, k] = v
    else:
        summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True)
    summary.sort_values("accuracy", ascending=False).to_csv(summary_path, index=False)
    print(f"{args.eval} {name}: accuracy {row['accuracy']}, api_errors {row['api_errors']}"
          + (f" (was accuracy {old['accuracy']}, api_errors {old['api_errors']})" if old is not None else ""))


if __name__ == "__main__":
    main()
