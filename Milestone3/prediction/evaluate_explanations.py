"""Evaluate the podium-prediction explanations: language models x zero-/few-shot on data/prediction_cases.csv.

  python evaluate_explanations.py [--models 120b,qwen] [--limit N]  -> results/prediction/explanations.csv, summary.csv
The cases marked `qualitative` (few-shot) go into the rating sheet: python llm/compare_models.py --qualitative.

Same cache (results/llm/cache.jsonl) and API rules as llm/compare_models.py: temperature 0, API errors excluded from
the metrics and counted apart. Checks per explanation:
  fidelity      share of the top-3 inputs by |SHAP| (those with a non-zero contribution) the text mentions
  direction_ok  of those mentioned: the clause naming the input says up / down in the sign of its contribution
  size_given    of those mentioned: the clause gives a size (a number that is not a %)
  size_ok       of the sizes given: within 1 point or 20% of the contribution ("by roughly how much", brief 4c)
  flesch        Flesch reading ease (higher = easier; 60-70 plain English), jargon (statistics words), points_word
                (a size not written as "percentage points": a bare "16.8 points" reads as championship points, "pp" is jargon)
  extra_named   the text names an input whose contribution rounds to 0.0 points (not meaningful for this row)
  numbers_ok    every number in the text is in the context, or a rounding of a context number
  race_ok       the first race the text names is the race asked about (year and name)
  verdict_ok    the first verdict the text states ("predicts a podium" / "does not predict a podium") is the model's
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
METRICS = ["fidelity", "direction_ok", "size_given", "size_ok", "extra_named", "numbers_ok", "race_ok", "verdict_ok",
           "causal", "flesch",
           "jargon", "points_word", "words", "sentences"]
TIMES = ["latency_s", "request_s", "prompt_tokens", "completion_tokens"]
MENTIONS = {  # how a text can refer to each model input (design column); "unknown rate" refers to the rate itself
    "grid_eff": r"grid|pole|front row|qualif|start(s|ing)? (from )?(an? )?(estimated |about |around )?"
                r"(p\d|position|slot|spot|place|\d)",
    "pit_lane": r"pit[- ]?lane",
    "drv_pod_20": r"last (20|twenty) races|(driver'?s?|his|her|their) (own )?(recent )?(form|podium)",
    "team_pod_3": r"last (3|three)|(team'?s?|\bits|constructor'?s?) (recent )?(form|podium)|rate of [\d.]+% in its",
    "log_prior_starts": r"experience|(previous|prior) starts|rookie|debut|first (race|start)|newcomer|veteran",
    # the "filled" markers: the rate was unknown and filled by the model ("the missing team podium rate")
    "drv_pod_20 (filled)": r"missing-data|marker|(missing|unknown) (driver'?s? |personal |own )(recent )?podium rate",
    "team_pod_3 (filled)": r"missing-data|marker|(missing|unknown) (team'?s? )(recent )?podium rate"}


def mentioned(feature, text, team=None):
    """team: the team's name from the context ("Ferrari's recent podium rate" is the team form)"""
    text = text.replace("’", "'")                        # gpt-oss writes curly apostrophes: "team’s"
    text = re.sub("[‐‑‒–]", "-", text)   # and non-breaking hyphens: "pit‑lane"
    if feature == "team_pod_3" and team and re.search(re.escape(team) + r"'s (recent |own )?(form|podium)", text, re.I):
        return True
    return bool(re.search(MENTIONS[feature], text, re.I))


def team_of(ctx):
    m = re.search(r"^Driver: .*? \((.+?)\) \| Race", ctx, re.M)
    return m.group(1) if m and not m.group(1).startswith("a hypothetical") else None


def numbers_ok(text, ctx):
    have = numbers(ctx)
    vals = [float(c) for c in have if re.fullmatch(r"\d+(\.\d+)?", c)]
    near = lambda n: any(abs(float(n) - v) <= 0.5 * 10 ** -len(n.partition(".")[2]) for v in vals)  # noqa: E731
    return all(n in have or (re.fullmatch(r"\d+(\.\d+)?", n) and near(n)) for n in numbers(text))


UP = r"\b(push\w*|rais\w*|lift\w*|boost\w*|add\w*|help\w*|increas\w*|improv\w*|up|higher|positive)\b"
DOWN = r"\b(lower\w*|reduc\w*|down|cut\w*|took|tak\w*|drag\w*|decreas\w*|subtract\w*|cost\w*|hurt\w*|" \
       r"weigh\w*|held|hold\w*|against|negative)\b"
JARGON = r"\b(shap|lime|mice|imput\w*|features?|drv_pod_20|team_pod_3|log_prior_starts|grid_eff|pit_lane|threshold|" \
         r"baseline|base value|contributions?|coefficients?|log)\b"


def clauses(text):
    """sentences cut at ', but' / ';' / ' while ' / ' whereas ' / ', and': one clause usually talks about one input"""
    return [c for s in sentences(text) for c in re.split(r";|\n|,\s*(?:but|and|while|whereas)\s|\s(?:and|while|whereas)\s", s)
            if c]


def direction(cl):
    """(up, down) said by a clause: the first direction word decides ("pushed the estimate down": "push" alone says
    nothing, "down" does); without one, a signed number ("grid position: +23.8") also says it"""
    u = re.search(UP.replace(r"push\w*|", ""), cl, re.I)
    d = re.search(DOWN, cl, re.I)
    if u or d:
        return bool(u) and (not d or u.start() < d.start()), bool(d) and (not u or d.start() < u.start())
    return bool(re.search(r"\+\s?\d", cl)), bool(re.search(r"[-−‑]\s?\d", cl))


def direction_size(text, ex, team=None):
    """for each top-3 input (non-zero SHAP) the text mentions: does the clause naming it give the right direction (up /
    down words vs the sign of its contribution), and a size within ~1 point or 20% of it ("by roughly how much")?
    -> shares over the mentioned inputs: direction_ok, size_given, size_ok (of those given)"""
    shown = [c for c in ex["contributions"] if round(100 * c["shap"], 1)][:3]
    dir_ok, given, size_ok, n = 0, 0, 0, 0
    for c in shown:
        hits = [cl for cl in clauses(text) if mentioned(c["feature"], cl, team)]
        if not hits:
            continue
        n += 1
        cl, v = hits[0], 100 * c["shap"]
        # the direction word after the input's name belongs to it ("this boost was offset by his podium rate, which
        # lowered ..."); without one, the clause as a whole ("lowered the estimate the most: starting 14th")
        at = next((m.start() for m in re.finditer(MENTIONS[c["feature"]], cl.replace("’", "'"), re.I)), 0)
        up, down = direction(cl[at:])
        if not up and not down:
            up, down = direction(cl)
        if not up and not down:          # "X and Y each took off ...": the verb comes after the next input's name
            sent = next(s for s in sentences(text) if cl.strip() in s)
            up, down = direction(sent[sent.find(cl.strip()):])
            cl = sent[sent.find(cl.strip()):]
        dir_ok += (up and v > 0) or (down and v < 0)
        nums = [float(x) for x in re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.]*%)", cl)]   # sizes, not the % values
        if nums:
            given += 1
            size_ok += any(abs(x - abs(v)) <= max(1.0, 0.2 * abs(v)) for x in nums)
    return {"direction_ok": dir_ok / n if n else None, "size_given": given / n if n else None,
            "size_ok": size_ok / given if given else None}


def syllables(word):
    groups = re.findall(r"[aeiouy]+", word.lower())
    return max(len(groups) - (word.lower().endswith("e") and len(groups) > 1), 1)


def flesch(text):
    """Flesch reading ease (0-100, higher = easier; 60-70 = plain English for a 13-15 year old)"""
    words = re.findall(r"[A-Za-z]+", text)
    if not words:
        return None
    return round(206.835 - 1.015 * len(words) / max(len(sentences(text)), 1)
                 - 84.6 * sum(map(syllables, words)) / len(words), 1)


RACE = r"\b(\d{4}) ((?:[A-Z][\w'.-]*\s){1,4}Grand Prix)"
NO_PODIUM = r"\b(does not|doesn't|do not|don't|would not|wouldn't|not) (predict|expect|forecast)\w*( a| any)? podium" \
            r"|\b(predicts?|predicted|predicting|forecasts?) (no|a non-)\s?podium|\bno podium\b|\bnot (a )?podium\b" \
            r"|\b(below|under) the [\d.]+\s?%? (podium )?threshold"
# "the threshold required for the model to predict a podium", "it would predict a podium only from 33.4%": not verdicts
PODIUM = r"(?<!to )(?<!would )(?<!could )(?<!will )\b(predicts?|predicted|predicting|expects?|forecasts?) (a |the )?podium" \
         r"|\b(above|over) the [\d.]+\s?%? (podium )?threshold"


def race_ok(text, ctx):
    """the first race the text names (year + "... Grand Prix") is the race asked about. A text that names no race in
    that form is not wrong for it: True if it names the race's place, None (not stated) otherwise. None for a manual
    input (no race in the context)"""
    m = re.search(r"\| Race: (\d{4}) (.+?) \(", ctx)
    if not m:
        return None
    year, name = m.groups()
    text = re.sub(r"\s+", " ", text)                     # gpt-oss writes narrow no-break spaces: "Emilia Romagna"
    first = re.search(RACE, text)
    if first:
        return first.group(1) == year and first.group(2).strip().lower() == re.sub(r"\s+", " ", name).lower()
    return True if name.replace(" Grand Prix", "").lower() in text.lower() else None


def verdict_ok(text, prediction):
    """the first verdict the text states (podium / no podium) is the model's; None if it states none"""
    neg = [(m.start(), m.end()) for m in re.finditer(NO_PODIUM, text, re.I)]
    pos = [m.start() for m in re.finditer(PODIUM, text, re.I) if not any(s <= m.start() < e for s, e in neg)]
    said = sorted([(s, "no podium") for s, _ in neg] + [(s, "podium") for s in pos])
    return said[0][1] == prediction if said else None


def checks(text, ex, ctx):
    shown = [c["feature"] for c in ex["contributions"] if round(100 * c["shap"], 1)]
    top = shown[:3]
    team = team_of(ctx)
    return {"fidelity": sum(mentioned(f, text, team) for f in top) / len(top) if top else 1.0,
            **direction_size(text, ex, team),
            "extra_named": any(mentioned(c["feature"], text, team) for c in ex["contributions"] if c["feature"] not in shown),
            "numbers_ok": numbers_ok(text, ctx), "race_ok": race_ok(text, ctx),
            "verdict_ok": verdict_ok(text, ex["prediction"]), "causal": bool(re.search(CAUSAL, text, re.I)),
            "flesch": flesch(text), "jargon": len(re.findall(JARGON, text, re.I)),
            # a size not written in full: a bare "16.8 points" reads as championship points to an F1 fan, "pp" is jargon
            "points_word": bool(re.search(r"\b\d+(\.\d+)? (more )?(points?|pp)\b", text, re.I)),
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


def sheet_rows(models, modes=("few-shot",)):
    """the cases marked `qualitative`, in the given prompt modes: rows for the rating sheet
    (llm/compare_models.py --qualitative)"""
    cases = pd.read_csv(CASES)
    df = run_cases(cases[cases.qualitative.eq(1)], models, list(modes))[0]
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
