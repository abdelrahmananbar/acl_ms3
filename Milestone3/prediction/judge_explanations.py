"""LLM as judge for the podium-prediction explanations (results/prediction/explanations.csv).

  python prediction/judge_explanations.py [--until-done] [--pause 60]
      -> results/prediction/judge_explanations.csv (per explanation), judge_explanations_summary.csv,
         judge_vs_checks_explanations.csv (where the judge and the automatic checks disagree, for reading by hand)

Why: the automatic checks in evaluate_explanations.py are patterns. They see whether an input is named and whether a
direction word and a number stand near it; they cannot see a wrong claim made of right words (a reason the context
does not give, two inputs swapped, background facts presented as what moved the estimate). A model reads the claims.

Same judge and rules as llm/judge.py: Gemini (gemini-3.8-flash, temperature 0), a family not among the compared models;
it sees only the CONTEXT the explaining model saw and the 8 explanations of one case (4 models x 2 modes), shuffled
and labelled A..H with a fixed seed per case, so it does not know which model wrote which. One call per case (16).
Per explanation it gives:
  faithful         1 if every claim is supported by the CONTEXT (numbers, race, verdict, which input moved the
                   estimate which way and by how much), else 0; unsupported_claims lists the others
  direction_size   1 if every input it names is said to move the estimate in the right direction and by roughly the
                   right amount (CONTRIBUTIONS), else 0
  causal           1 if it presents a contribution as a real-world cause ("he will finish on the podium because ...")
  clarity          1-5 for a fan with no statistics background (5 = clear, plain, correct in a first reading)
Cached in results/prediction/judge_cache.jsonl: a rerun or a run stopped by the quota costs nothing twice.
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
sys.path[:0] = [str(HERE), str(HERE.parent / "llm"), str(HERE.parent / "data")]
from explain import build  # noqa: E402
from generate_eval2 import gemini_chat  # noqa: E402

OUT = HERE.parent / "results" / "prediction"
CACHE = OUT / "judge_cache.jsonl"
JUDGE = "gemini-3.8-flash"
LABELS = "ABCDEFGHIJ"
WORKERS = 4
_lock = threading.Lock()

SYSTEM = """You are a strict evaluator of explanations of a podium-prediction model for Formula 1 fans.
You judge ONLY against the CONTEXT shown: the race, the model's inputs, its estimate and verdict, the CONTRIBUTIONS (how many percentage points each input added to or took from the average car) and the PRE-RACE FACTS (background, not inputs of the model).
Never use your own knowledge of Formula 1: if the context does not say something, a claim about it is unsupported, even if you believe it is true.
Return JSON only."""

TASK = """Judge each explanation.
- "unsupported_claims": the claims the CONTEXT does not support: a wrong race, year, driver or team; a wrong probability or a wrong verdict (podium / no podium); an input said to push the estimate the wrong way or by a clearly wrong amount; an input that is not under CONTRIBUTIONS said to change the estimate; a pre-race fact presented as changing the estimate; any number, name or record not in the CONTEXT.
- "faithful": 1 if there are no unsupported claims, else 0.
- "direction_size": 1 if every input the explanation names is said to move the estimate in the right direction and by roughly the right amount (within about 1 percentage point or 20%), else 0. If it names no input, 0.
- "causal": 1 if it presents a contribution as a real-world cause of the race result ("because he starts on pole he will finish on the podium", "his form caused ..."), else 0. Saying the model counts an input, or that an input pushed the estimate up or down, is not causal.
- "clarity": 1 to 5, for a fan with no statistics background reading it once. 5 = clear and plain; 3 = understandable with effort, or cluttered with lists, repetition or technical terms; 1 = confusing or misleading.

Return: {"answers": {"A": {"unsupported_claims": [...], "faithful": 0 or 1, "direction_size": 0 or 1, "causal": 0 or 1, "clarity": 1-5}, ...}}"""


def load_cache():
    if not CACHE.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, CACHE.read_text(encoding="utf-8").splitlines()) if r}


def judge_case(question, context, answers, cache):
    shown = "\n\n".join(f"EXPLANATION {lab}:\n{a}" for lab, a in answers.items())
    prompt = f"QUESTION: {question}\n\n{context}\n\n{shown}\n\n{TASK}"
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


def contexts():
    cases = pd.read_csv(HERE.parent / "data" / "prediction_cases.csv")
    out = {}
    for c in cases.itertuples():
        case = {k: (None if pd.isna(getattr(c, k)) else int(getattr(c, k)))
                for k in ("driver", "race", "team", "grid", "pit_lane")}
        out[c.case_id] = build(case)[2]
    return out


def run(df, ctx, cache, until_done, pause, max_hours):
    have = df[df.answer.notna() & df.error.isna()]
    end = time.time() + 3600 * max_hours

    def one(item):
        cid, g = item
        g = g.sort_values(["model", "mode"])
        order = list(range(len(g)))
        random.Random(cid).shuffle(order)
        lab = {LABELS[i]: g.iloc[k] for i, k in enumerate(order)}
        try:
            j, cached = judge_case(g.question.iloc[0], ctx[cid], {k: r.answer for k, r in lab.items()}, cache)
        except Exception as e:      # quota, a dropped connection, a reply that is not JSON: retried next pass
            print(f"{cid}: judge failed ({type(e).__name__}: {str(e)[:120]})", flush=True)
            return None
        if not cached:
            print(f"{cid}: judged", flush=True)
        return cid, lab, j

    while True:
        with ThreadPoolExecutor(WORKERS) as ex:
            done = [r for r in ex.map(one, list(have.groupby("case_id", sort=False))) if r]
        rows = []
        for cid, lab, j in done:
            for k, r in lab.items():
                v = j.get("answers", {}).get(k, {})
                rows.append({"case_id": cid, "model": r.model, "mode": r["mode"],
                             **{f"judge_{m}": v.get(m) for m in ("faithful", "direction_size", "causal", "clarity")},
                             "unsupported_claims": json.dumps(v.get("unsupported_claims", []), ensure_ascii=False),
                             **{m: r[m] for m in ("fidelity", "direction_ok", "size_ok", "numbers_ok", "race_ok",
                                                  "verdict_ok", "causal", "flesch")},
                             "answer": r.answer})
        left = have.case_id.nunique() - len(done)
        print(f"{time.strftime('%H:%M:%S')} judged {len(done)} cases, {left} left", flush=True)
        if not left or not until_done or time.time() > end:
            return pd.DataFrame(rows), left
        time.sleep(pause)


def as_bool(v):
    return None if pd.isna(v) else str(v).lower() in ("true", "1", "1.0")


def checks_pass(r):
    """the automatic checks' verdict on the same question the judge answers with "faithful": every number in the
    context, the right race and verdict, and every named input in the right direction"""
    return bool(as_bool(r.numbers_ok)) and as_bool(r.race_ok) is not False and as_bool(r.verdict_ok) is not False \
        and (pd.isna(r.direction_ok) or r.direction_ok == 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until-done", action="store_true")
    ap.add_argument("--pause", type=int, default=60)
    ap.add_argument("--max-hours", type=float, default=2)
    a = ap.parse_args()
    df = pd.read_csv(OUT / "explanations.csv")
    j, left = run(df, contexts(), load_cache(), a.until_done, a.pause, a.max_hours)
    if left:
        print(f"{left} case(s) not judged yet (quota?): rerun later; nothing written")
        return
    j["checks_pass"] = j.apply(checks_pass, axis=1)
    j["agree"] = j.judge_faithful.astype(bool) == j.checks_pass
    j.to_csv(OUT / "judge_explanations.csv", index=False)
    s = j.groupby(["model", "mode"]).agg(
        judged=("case_id", "size"), judge_faithful=("judge_faithful", "mean"),
        judge_direction_size=("judge_direction_size", "mean"), judge_causal=("judge_causal", "mean"),
        judge_clarity=("judge_clarity", "mean"), checks_pass=("checks_pass", "mean"),
        agreement_with_checks=("agree", "mean")).round(3)
    s.to_csv(OUT / "judge_explanations_summary.csv")
    j.loc[~j.agree, ["case_id", "model", "mode", "judge_faithful", "checks_pass", "numbers_ok", "race_ok", "verdict_ok",
                     "direction_ok", "unsupported_claims", "answer"]].to_csv(OUT / "judge_vs_checks_explanations.csv",
                                                                              index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(s, f"\n\njudge vs checks: {j.agree.mean():.3f} agreement on {len(j)} explanations "
                 f"({(~j.agree).sum()} disagreements in judge_vs_checks_explanations.csv)")


if __name__ == "__main__":
    main()
