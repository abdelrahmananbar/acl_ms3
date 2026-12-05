"""Evaluate the podium-prediction explanations: language models x zero-/few-shot on data/prediction_cases.csv.

  python evaluate_explanations.py [--models 120b,qwen] [--limit N]  -> results/prediction/explanations.csv, summary.csv
The cases marked `qualitative` (few-shot) go into the rating sheet: python llm/compare_models.py --qualitative.

Same cache (results/llm/cache.jsonl) and API rules as llm/compare_models.py: temperature 0, API errors excluded from
the metrics and counted apart. Checks per explanation:
  fidelity      share of the top-3 inputs by |SHAP| (those with a non-zero contribution) the text mentions
  extra_named   the text names an input whose contribution rounds to 0.0 points (not meaningful for this row)
  numbers_ok    every number in the text is in the context, or a rounding of a context number
  causal        the text uses causal wording (compare_models.CAUSAL)
  words, sentences
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "llm")]
from compare_models import CAUSAL, MODES, ask, load_cache, numbers, sentences, summarise, warn  # noqa: E402
from explain import FEW_SHOT, MODELS, build, few_shot_turns, messages  # noqa: E402

CASES = HERE.parent / "data" / "prediction_cases.csv"
OUT = HERE.parent / "results" / "prediction"
METRICS = ["fidelity", "extra_named", "numbers_ok", "causal", "words", "sentences"]
TIMES = ["latency_s", "prompt_tokens", "completion_tokens"]
MENTIONS = {  # how a text can refer to each model input (design column); "unknown rate" refers to the rate itself
    "grid_eff": r"grid|pole|front row|qualif|start(s|ing)? (from |about |around )?(p\d|position|slot|spot|place|\d)",
    "pit_lane": r"pit[- ]?lane",
    "drv_pod_20": r"last (20|twenty) races|(driver'?s?|his|her|their) (own )?(recent )?(form|podium)",
    "team_pod_3": r"last (3|three)|(team'?s?|\bits|constructor'?s?) (recent )?(form|podium)|rate of [\d.]+% in its",
    "log_prior_starts": r"experience|(previous|prior) starts|rookie|debut|first (race|start)|newcomer|veteran",
    "drv_pod_20 (filled)": r"missing-data|marker", "team_pod_3 (filled)": r"missing-data|marker"}


def mentioned(feature, text):
    return bool(re.search(MENTIONS[feature], text, re.I))


def numbers_ok(text, ctx):
    have = numbers(ctx)
    vals = [float(c) for c in have if re.fullmatch(r"\d+(\.\d+)?", c)]
    near = lambda n: any(abs(float(n) - v) <= 0.5 * 10 ** -len(n.partition(".")[2]) for v in vals)  # noqa: E731
    return all(n in have or (re.fullmatch(r"\d+(\.\d+)?", n) and near(n)) for n in numbers(text))


def checks(text, ex, ctx):
    shown = [c["feature"] for c in ex["contributions"] if round(100 * c["shap"], 1)]
    top = shown[:3]
    return {"fidelity": sum(mentioned(f, text) for f in top) / len(top) if top else 1.0,
            "extra_named": any(mentioned(c["feature"], text) for c in ex["contributions"] if c["feature"] not in shown),
            "numbers_ok": numbers_ok(text, ctx), "causal": bool(re.search(CAUSAL, text, re.I)),
            "words": len(text.split()), "sentences": len(sentences(text))}


def run_cases(cases, models, modes):
    cache, stats, rows = load_cache(), {"calls": 0, "errors": 0}, []
    for c in cases.itertuples():
        case = {k: (None if pd.isna(getattr(c, k)) else int(getattr(c, k)))
                for k in ("driver", "race", "team", "grid", "pit_lane")}
        ff, ex, ctx = build(case)
        assert ex and ex["ok"], f"{c.case_id}: {ctx}"
        for model in models:
            for mode in modes:
                g, cached = ask(model, mode, messages(ctx, mode == "few-shot"), cache, stats)
                rows.append({"case_id": c.case_id, "kind": c.kind, "question": c.question, "model": model, "mode": mode,
                             "probability": round(ex["probability"], 4), "prediction": ex["prediction"],
                             "top_shap": ", ".join(x["feature"] for x in ex["contributions"][:3]),
                             "lime_top2_agree": ex["agreement"]["top2"], "rank_corr": ex["agreement"]["spearman"],
                             "answer": g["answer"], "error": g["error"], "cached": cached,
                             **{k: g.get(k) for k in TIMES}, **(checks(g["answer"], ex, ctx) if g["answer"] else {})})
    return pd.DataFrame(rows), stats


def sheet_rows(models):
    """the cases marked `qualitative`, few-shot: rows for the rating sheet (llm/compare_models.py --qualitative)"""
    cases = pd.read_csv(CASES)
    df = run_cases(cases[cases.qualitative.eq(1)], models, ["few-shot"])[0]
    return pd.DataFrame({"item_id": df.case_id, "intent": "podium_prediction", "question": df.question,
                         "model": df.model, "mode": df["mode"], "answer": df.answer})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", help="comma-separated parts of model names (default: all)")
    p.add_argument("--limit", type=int, help="only the first N cases")
    a = p.parse_args()
    cases = pd.read_csv(CASES)
    cases = cases.head(a.limit) if a.limit else cases
    for (case, said), turn in zip(FEW_SHOT, few_shot_turns()[::2]):   # the worked examples pass their own checks
        assert numbers_ok(said, turn["content"]) and not re.search(CAUSAL, said, re.I), case
    models = [m for m in MODELS if not a.models or any(x in m for x in a.models.split(","))]
    df, stats = run_cases(cases, models, MODES)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "explanations.csv", index=False)
    summary = summarise(df, METRICS)
    summary.to_csv(OUT / "summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summary)
    warn(stats)
