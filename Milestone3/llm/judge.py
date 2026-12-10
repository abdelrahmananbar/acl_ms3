"""LLM as judge + the basic RAG evaluation, on the answers of compare_models.py (results/llm/answers_qa.csv).

  python llm/judge.py [--until-done] [--pause 60]     -> results/llm/judge_answers.csv, judge_contexts.csv,
                                                         judge_summary.csv, judge_rag.csv, judge_vs_checks.csv
  python llm/judge.py --answers original_83 --modes few-shot
                       -> judges results/llm/answers_qa_original_83.csv instead; every output gets the suffix
                          _original_83 (for a before/after of two prompt versions judged the same way)

Why a judge: the automatic checks in compare_models.py are lexical. They catch a number or a name that is not in the
rows, but not a wrong claim built from right values ("Leclerc finished ahead" when the rows say Sainz did). A model
reads the claim.

Judge: Gemini (gemini-3.8-flash, temperature 0), a model family that is NOT among the compared models, so no model
judges itself. It sees only the question, the context the answering model saw (rows, scope notes, notes) and the
answers; it is told to ignore its own F1 knowledge. One call per test item judges:
  - the CONTEXT (retrieval):  sufficient = the rows contain what is needed to answer the question (context recall)
                              relevant_rows = how many rows are needed or useful (context precision = relevant / rows)
  - every ANSWER to that item (4 models x 2 modes, shuffled and labelled A..H so the judge does not know the model):
                              faithful = every claim is supported by the context (faithfulness)
                              relevance 1-5 = it answers the question that was asked (answer relevance)
                              unsupported_claims = the claims it could not support
These are the four basic RAG measures (as in RAGAS: faithfulness, answer relevance, context precision, context
recall), with the template's rows as the retrieved context.

The judge is itself checked: judge_vs_checks.csv lists the answers where it disagrees with the lexical grounded
check, for reading by hand; the agreement rate is in judge_summary.csv.
Calls are cached (results/llm/judge_cache.jsonl): a rerun or a run stopped by the quota costs nothing twice.
"""
import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "data")]
from generate_eval2 import gemini_chat  # noqa: E402
from groq_client import GroqError  # noqa: E402

OUT = HERE.parent / "results" / "llm"
CACHE = OUT / "judge_cache.jsonl"
JUDGE = "gemini-3.8-flash"
LABELS = "ABCDEFGHIJ"
WORKERS = 4                     # items judged at the same time (one Gemini call takes about a minute)
_lock = threading.Lock()

SYSTEM = """You are a strict evaluator for a Formula 1 statistics assistant built on a knowledge graph.
You judge ONLY against the CONTEXT shown: the results retrieved from the graph, the SCOPE notes and the NOTES.
Never use your own knowledge of Formula 1: if the context says something, it is true for this evaluation; if it does not, a claim is unsupported, even if you believe it is true.
Return JSON only."""

TASK = """Judge the retrieved context, then each answer.

CONTEXT JUDGEMENT
- "sufficient": 1 if the results contain the facts needed to answer the question as asked (right season, right driver or team, right statistic), else 0. Empty results are 0.
- "relevant_rows": how many of the result rows are needed or useful to answer the question (0 to the number of rows).

ANSWER JUDGEMENT, for each answer label
- "unsupported_claims": the factual claims of the answer that the context does not support (numbers, names, dates, rankings, comparisons, "who finished ahead"). A sentence restating the SCOPE notes is supported. Saying "The knowledge graph has no data for that" is supported when the results are empty or do not answer the question.
- "faithful": 1 if there are no unsupported claims, else 0.
- "relevance": 1 to 5, how well the answer addresses the question that was asked. 5 = answers it directly; 3 = partly or with irrelevant material; 1 = does not address it. If the results do not answer the question, an answer that says so clearly is the right answer (5); an answer that answers from the wrong rows as if they were right is 1.

Return: {"sufficient": 0 or 1, "relevant_rows": n, "answers": {"A": {"unsupported_claims": [...], "faithful": 0 or 1, "relevance": 1-5}, ...}}"""


def load_cache():
    if not CACHE.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, CACHE.read_text(encoding="utf-8").splitlines()) if r}


def item_prompt(question, context, answers):
    shown = "\n\n".join(f"ANSWER {lab}:\n{a}" for lab, a in answers.items())
    return f"QUESTION: {question}\n\n{context}\n\n{shown}\n\n{TASK}"


def judge_item(question, context, answers, cache):
    """answers: {label: text}. -> (parsed judgement, from cache)"""
    prompt = item_prompt(question, context, answers)
    key = hashlib.sha1(json.dumps([JUDGE, SYSTEM, prompt]).encode("utf-8")).hexdigest()
    if key in cache:
        return cache[key]["judgement"], True
    raw = gemini_chat(JUDGE, SYSTEM, prompt, temperature=0)
    j = json.loads(re.sub(r"^```(json)?|```$", "", raw.strip()).strip())
    with _lock:
        cache[key] = {"key": key, "judgement": j}
        with open(CACHE, "a", encoding="utf-8") as f:
            f.write(json.dumps(cache[key], ensure_ascii=False) + "\n")
    return j, False


def n_rows(context):
    m = re.search(r"Results \((\d+) rows?\)", context)
    return int(m.group(1)) if m else 0


def run(df, cache, until_done, pause, max_hours):
    """one judge call per test turn that has a context; returns (answer rows, context rows)"""
    have = df[df.context.notna() & df.answer.notna() & df.error.isna() & df.latency_s.notna()]
    end = time.time() + 3600 * max_hours
    def one(item):
        tid, g = item
        g = g.sort_values(["model", "mode"])
        order = list(range(len(g)))
        random.Random(tid).shuffle(order)                       # fixed per item, so the cache key is stable
        lab = {LABELS[i]: g.iloc[k] for i, k in enumerate(order)}
        try:
            j, cached = judge_item(g.question.iloc[0], g.context.iloc[0], {k: r.answer for k, r in lab.items()}, cache)
        except Exception as e:      # quota, a dropped connection, or a reply that is not the JSON asked for: retried next pass
            print(f"{tid}: judge failed ({type(e).__name__}: {str(e)[:120]})", flush=True)
            return None
        if not cached:
            print(f"{tid}: judged", flush=True)
        return tid, g, lab, j

    while True:
        a_rows, c_rows = [], []
        with ThreadPoolExecutor(WORKERS) as ex:                 # failed items are retried on the next pass
            done = [r for r in ex.map(one, list(have.groupby("id", sort=False))) if r]
        for tid, g, lab, j in done:
            rows = n_rows(g.context.iloc[0])
            c_rows.append({"id": tid, "category": g.category.iloc[0], "question": g.question.iloc[0], "rows": rows,
                           "sufficient": j.get("sufficient"), "relevant_rows": j.get("relevant_rows"),
                           "context_precision": min(j.get("relevant_rows", 0), rows) / rows if rows else None})
            for k, r in lab.items():
                v = j.get("answers", {}).get(k, {})
                a_rows.append({"id": tid, "category": r.category, "model": r.model, "mode": r["mode"],
                               "judge_faithful": v.get("faithful"), "judge_relevance": v.get("relevance"),
                               "unsupported_claims": json.dumps(v.get("unsupported_claims", []), ensure_ascii=False),
                               "grounded": r.grounded, "correctness": r.correctness, "answer": r.answer})
        left = have.id.nunique() - len(c_rows)
        print(f"{time.strftime('%H:%M:%S')} judged {len(c_rows)} items, {left} left", flush=True)
        if not left or not until_done or time.time() > end:
            return pd.DataFrame(a_rows), pd.DataFrame(c_rows)
        time.sleep(pause)


def as_bool(s):
    return s.map(lambda v: None if pd.isna(v) else str(v).lower() in ("true", "1", "1.0"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until-done", action="store_true")
    ap.add_argument("--pause", type=int, default=60)
    ap.add_argument("--max-hours", type=float, default=12)
    ap.add_argument("--answers", help="label of a saved run: judge answers_qa_<LABEL>.csv; outputs get _<LABEL>")
    ap.add_argument("--modes", help="comma-separated prompt modes to judge (default: all in the file)")
    args = ap.parse_args()
    sfx = f"_{args.answers}" if args.answers else ""
    df = pd.read_csv(OUT / f"answers_qa{sfx}.csv")
    if args.modes:
        df = df[df["mode"].isin(args.modes.split(","))]
    a, c = run(df, load_cache(), args.until_done, args.pause, args.max_hours)
    a.to_csv(OUT / f"judge_answers{sfx}.csv", index=False)
    c.to_csv(OUT / f"judge_contexts{sfx}.csv", index=False)

    a["grounded_b"] = as_bool(a.grounded)
    both = a[a.judge_faithful.notna() & a.grounded_b.notna()].copy()
    both["agree"] = both.judge_faithful.astype(int).astype(bool) == both.grounded_b.astype(bool)
    s = a.groupby(["model", "mode"]).agg(judged=("id", "size"), judge_faithfulness=("judge_faithful", "mean"),
                                         answer_relevance=("judge_relevance", "mean")).round(3)
    s["agreement_with_grounded_check"] = both.groupby(["model", "mode"]).agree.mean().round(3)
    s.to_csv(OUT / f"judge_summary{sfx}.csv")
    both.loc[~both.agree, ["id", "model", "mode", "grounded", "judge_faithful", "unsupported_claims", "answer"]] \
        .to_csv(OUT / f"judge_vs_checks{sfx}.csv", index=False)
    # retrieval side, per category (single / follow-up / ambiguous / empty / insufficient)
    rag = c.groupby("category").agg(items=("id", "size"), context_recall=("sufficient", "mean"),
                                    context_precision=("context_precision", "mean")).round(3)
    rag.to_csv(OUT / f"judge_rag{sfx}.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(s, "\n", rag, f"\n\njudge vs grounded check: {both.agree.mean():.3f} agreement on {len(both)} answers "
              f"({(~both.agree).sum()} disagreements in judge_vs_checks{sfx}.csv)")


if __name__ == "__main__":
    main()
