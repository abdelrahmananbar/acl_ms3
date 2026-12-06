"""Edge cases of the all-time team ranking (cp_all_time), before and after the fix that sorts by the statistic asked.

  python intent/eval_cp_all_time.py [--llm]   -> results/intent/cp_all_time_edge.csv (+ printed table)

Why: the LLM judge found that "ranking of constructors by total podiums ever" got the top 10 teams by WINS (the
template always sorted by wins). In all our labelled sets 6 of the 8 all-time questions rank by wins, one asks for the
top team only (Ferrari leads on both), so only one question could show the bug; rankings by race entries or points,
and rankings within a season range, were never tested. data/labelled_cp_all_time.csv adds them. It was written after
the bug was found: a targeted test of the fix, not a blind score.

Each question is scored at three stages:
  intent   the classifier gives constructor_performance and the session picks cp_all_time (rules; qwen with --llm)
  stat     the session reads the statistic to rank by (gold column rank_by) and the season range (gold entities)
  rows     the template's ranking equals a reference ranking: the same aggregate written separately, sorted by the
           gold statistic within the gold seasons. Compared on the values of that statistic, top 10 in order (ties
           between teams with equal values cannot change the score).
"before" = the template as it was: sorted by wins whatever the question asked, and no points column.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "intent"), str(ROOT / "graph"), str(ROOT / "llm")]
import rule_classifier  # noqa: E402
from db import run  # noqa: E402
from session import Session  # noqa: E402
from templates import retrieve  # noqa: E402

REFERENCE = """
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH c.constructor_name AS team, count(DISTINCT ra) AS races, count(CASE WHEN r.position = 1 THEN 1 END) AS wins,
     count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, sum(r.points) AS points
RETURN team, races, wins, podiums, points"""


def gold_seasons(entities):
    e = dict(kv.split("=", 1) for kv in entities.split(";") if kv)
    return (int(e["season_from"]) if "season_from" in e else None, int(e["season_to"]) if "season_to" in e else None)


def reference(stat, season_from, season_to):
    rows = run(REFERENCE, {"season_from": season_from, "season_to": season_to})[0]
    return [r[stat] for r in sorted(rows, key=lambda r: -r[stat])[:10]]


def ranking_ok(rows, stat, ref):
    """the template's ranking (top 10) equals the reference on the gold statistic, in order"""
    if not rows or stat not in rows[0]:
        return False                                # e.g. "before": no points column
    return [r[stat] for r in rows] == ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also classify with the deployed LLM (qwen3.8-27b; 10 calls)")
    args = ap.parse_args()
    qs = pd.read_csv(ROOT / "data" / "labelled_cp_all_time.csv", keep_default_na=False)
    llm = None
    if args.llm:
        from llm_classifier import LLMClassifier
        ex = pd.read_csv(ROOT / "data" / "classifier_examples.csv")
        llm = LLMClassifier("groq", model="qwen/qwen3.8-27b", examples=ex)
    out = []
    for q in qs.itertuples():
        g_from, g_to = gold_seasons(q.entities)
        ref = reference(q.rank_by, g_from, g_to)
        row = {"id": q.id, "tag": q.tag, "text": q.text, "gold_rank_by": q.rank_by}
        for name, clf in [("rules", rule_classifier.classify)] + ([("qwen", llm.classify)] if llm else []):
            r = Session(clf).handle(q.text)
            p = r["params"]
            intent_ok = r["action"] == "answer" and r["intent"] == q.intent and r["qtype"] == q.qtype
            stat_ok = intent_ok and p.get("rank_by") == q.rank_by and \
                (p.get("season_from"), p.get("season_to")) == (g_from, g_to)
            after = retrieve(r["qtype"], p)["rows"] if intent_ok else []
            row |= {f"{name}_intent": r["intent"], f"{name}_qtype": r["qtype"], f"{name}_rank_by": p.get("rank_by"),
                    f"{name}_intent_ok": intent_ok, f"{name}_stat_ok": stat_ok,
                    f"{name}_rows_after": intent_ok and ranking_ok(after, q.rank_by, ref)}
        # the template alone, given the gold intent and seasons: before (sorted by wins, no points column) and after
        gold = {"season_from": g_from, "season_to": g_to}
        before = [{k: v for k, v in b.items() if k != "points"}
                  for b in retrieve("cp_all_time", {**gold, "rank_by": "wins"})["rows"]]
        row["template_before"] = ranking_ok(before, q.rank_by, ref)
        row["template_after"] = ranking_ok(retrieve("cp_all_time", {**gold, "rank_by": q.rank_by})["rows"], q.rank_by, ref)
        out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "results" / "intent" / "cp_all_time_edge.csv", index=False)
    cols = [c for c in df.columns if c.endswith(("_ok", "_after", "_before"))]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print(df[["id", "tag", "gold_rank_by", "rules_intent", "rules_rank_by"] + cols].to_string(index=False))
        print("\n" + df[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
