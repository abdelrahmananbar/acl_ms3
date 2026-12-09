"""Podium prediction explainer: the MS1 model's probability for one feature row, explained live with SHAP and LIME
(the MS1 setup, Part C §11), then put into words by a language model from those numbers and pre-race graph facts.
  explain({"driver": 1, "race": 1010, "grid": 2})   -> the full turn (features, prediction, SHAP/LIME, text), logged
"""
import json
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "llm")]
from answer import LOG_FILE, MODELS, PERSONA, generate  # noqa: E402
from features import META, features_for, ordinal, run, validate, whole  # noqa: E402
from podium_model import ARTIFACTS, FEATURES, FLAG_FEATURES, feature_names, load_artifacts, predict_matrix, \
    predict_record  # noqa: E402

NAMES = feature_names()
READABLE = {f: META[f][0] for f in FEATURES} | {f + " (filled)": f"missing-data marker for the {META[f][0]}"
                                                 for f in FLAG_FEATURES}
GLOBAL = json.loads((ARTIFACTS / "global_importance.json").read_text(encoding="utf-8"))
TEAM_CARS = 20                                   # constructor reliability: finish rate of its last 20 cars

NAMES_Q = """OPTIONAL MATCH (d:Driver {driverId: $driver}) OPTIONAL MATCH (k:Constructor {constructorId: $team})
RETURN d.forename + ' ' + d.surname AS driver, k.constructor_name AS team"""
FACTS_Q = """MATCH (:Race {raceId: $race})-[:AT_CIRCUIT]->(c:Circuit)
OPTIONAL MATCH (c)<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(:Driver {driverId: $driver})
WHERE ra.date < date($before)
WITH c, count(r) AS races, count(CASE WHEN r.position = 1 THEN 1 END) AS wins,
     count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, min(r.position) AS best
RETURN c.circuit_name AS circuit, races, wins, podiums, best,
  COLLECT { MATCH (:Driver {driverId: $driver})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race) WHERE ra.date < date($before)
            RETURN ra.year + ' ' + ra.name + ' ' + coalesce(toString(r.position), 'not classified') ORDER BY ra.date DESC
            LIMIT 5 } AS recent,
  COLLECT { MATCH (:Constructor {constructorId: $team})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)
            WHERE ra.date < date($before) RETURN r.position IS NOT NULL ORDER BY ra.date DESC LIMIT $n } AS team"""

TASK = """How to explain:
1. Use ONLY the facts in the CONTEXT. Do not use your own knowledge of Formula 1.
2. Say that this is a model estimate, give the podium probability exactly as written and whether the model predicts a podium.
3. Say which inputs pushed the estimate up and which pushed it down, and roughly by how much, using the percentage points under CONTRIBUTIONS. Write every size in full as "percentage points" (for example "by about 6.9 percentage points"): never "pp", and never a bare "points", which to a fan means championship points. Only name inputs listed there, biggest first.
4. A contribution is not a cause. Write "pushed the estimate up", "lowered the estimate", "the model counts ..."; never "because", "due to", "thanks to", "led to", "helped", "caused" or "contributed".
5. PRE-RACE FACTS are background, not inputs of the model: you may mention one, but never say it changed the estimate.
6. Quote numbers as written; add no number, name or record that is not in the CONTEXT.
7. Write for a fan with no statistics background: no "SHAP", "LIME", "feature", "log", "coefficient". 3 to 5 sentences, plain text, no lists, no markdown."""

FEW_SHOT = [  # real rows, not used in data/prediction_cases.csv: 2019 Australian GP from P2, 2018 Belgian GP from P14
    ({"driver": 1, "race": 1010, "grid": 2},
     "This is a model estimate, not a forecast: it gives Lewis Hamilton a 69.5% chance of a podium at the 2019 "
     "Australian Grand Prix, so it predicts a podium. Starting from grid position 2 pushed the estimate up the most, by "
     "about 33.7 percentage points above the average car's 12.5%, and his podium rate of 80.0% over his last 20 races "
     "added about 19.6 percentage points. Mercedes' podium rate of 33.3% in its last 3 races raised it by a smaller 3.0 percentage points. As background, "
     "he had 8 podiums in 12 previous races at Albert Park Grand Prix Circuit."),
    ({"driver": 825, "race": 1001, "grid": 14},
     "This is a model estimate: it gives Kevin Magnussen a 1.7% chance of a podium at the 2018 Belgian Grand Prix, so "
     "it does not predict a podium. Starting 14th lowered the estimate the most, by about 6.9 percentage points from the "
     "average car's 12.5%, and his podium rate of 0.0% over his last 20 races took off about 2.4 percentage points more. Haas F1 Team's podium "
     "rate of 0.0% in its last 3 races lowered it by another 1.5 percentage points. As background, the team finished 17 of its "
     "last 20 cars."),
]


def lime_weights(art, Ztr, z):
    """MS1 LIME setup; weights turned to the podium direction when the explained (top) label is 'no podium'.
    -> (weights, rules): rules[j] is LIME's bracket for this car's value of feature j, e.g. "grid_eff <= 6.00\""""
    from lime.lime_tabular import LimeTabularExplainer

    def proba(Z):
        p = predict_matrix(art, Z)
        return np.c_[1 - p, p]
    ex = LimeTabularExplainer(Ztr, feature_names=NAMES, class_names=["no podium", "podium"], discretize_continuous=True,
                              mode="classification", random_state=42)
    e = ex.explain_instance(z, proba, num_features=len(NAMES), top_labels=1)
    w, rules, label = np.zeros(len(NAMES)), [""] * len(NAMES), e.top_labels[0]
    for (j, v), (rule, _) in zip(e.as_map()[label], e.as_list(label)):     # same order: largest |weight| first
        w[j], rules[j] = (v if label == 1 else -v), rule
    return w, rules


def _bounds(rule, feature):
    """"4.00 < grid_eff <= 9.00" -> (4.0, 9.0); "grid_eff <= 6.00" -> (None, 6.0); "x > 0.20" -> (0.2, None)"""
    r, num = rule.replace(feature, "X"), r"(-?\d+(?:\.\d+)?)"
    if m := re.fullmatch(rf"\s*{num}\s*<=?\s*X\s*<=?\s*{num}\s*", r):
        return float(m[1]), float(m[2])
    if m := re.fullmatch(rf"\s*X\s*(<=?|>=?)\s*{num}\s*", r):
        return (float(m[2]), None) if m[1].startswith(">") else (None, float(m[2]))
    return None, None


def rule_text(feature, rule):
    """LIME's bracket in words for a fan: "grid_eff <= 6.00" -> "starts in the top 6\""""
    if not rule:
        return ""
    base = feature.replace(" (filled)", "")
    lo, hi = _bounds(rule, feature)
    if feature.endswith("(filled)"):
        who = "driver's" if base == "drv_pod_20" else "team's"
        return f"the {who} recent form is known" if hi is not None and hi <= 0.5 else \
               f"the {who} recent form is missing (filled in by the model)"
    if base == "pit_lane":
        return "does not start from the pit lane" if hi is not None and hi < 1 else "starts from the pit lane"
    if base == "grid_eff":
        a, b = (None if lo is None else int(lo) + 1), (None if hi is None else int(hi))
        return f"starts in the top {b}" if a is None else f"starts P{a} or further back" if b is None else \
               f"starts between P{a} and P{b}"
    if base == "log_prior_starts":
        a, b = (None if lo is None else round(np.expm1(lo))), (None if hi is None else round(np.expm1(hi)))
        return f"{b} or fewer previous starts" if a is None else f"more than {a} previous starts" if b is None else \
               f"between {a} and {b} previous starts"
    what = "driver's podium rate (last 20 races)" if base == "drv_pod_20" else "team's podium rate (last 3 races)"
    a, b = (None if lo is None else f"{100 * lo:.0f}%"), (None if hi is None else f"{100 * hi:.0f}%")
    if lo is None and hi is not None and hi <= 0:
        return f"{what} of 0%"
    return f"{what} {b} or lower" if a is None else f"{what} above {a}" if b is None else f"{what} between {a} and {b}"


@lru_cache(None)
def setup():
    art, d = load_artifacts(), np.load(ARTIFACTS / "explainer_data.npz")
    return art, d["shap_background"], d["lime_training"]


def predict_and_explain(row, field=None, unknown=None):
    """row: {feature: value} (a form value may be None: filled by MICE). -> {"ok": False, "messages"} or the probability,
    class, SHAP + LIME contributions (podium direction, largest |SHAP| first), top up / down and their agreement."""
    import shap
    ok, msgs = validate(row, field, unknown)
    if not ok:
        return {"ok": False, "messages": msgs}
    art, bg, Ztr = setup()
    pr = predict_record(art, {k: v for k, v in row.items() if v is not None})
    z = pr["design_row"]
    explainer = shap.Explainer(lambda Z: predict_matrix(art, Z), shap.maskers.Independent(bg), feature_names=NAMES,
                               algorithm="permutation", seed=0)        # seed: same row -> same explanation
    sv = explainer(z[None, :], max_evals=2 * len(z) + 1, silent=True)
    s, base = sv.values[0], float(sv.base_values[0])
    assert abs(base + s.sum() - pr["probability"]) < 1e-9, "SHAP values do not add up to the probability"
    lw, rules = lime_weights(art, Ztr, z)
    contrib = [{"feature": NAMES[j], "label": READABLE[NAMES[j]], "shap": float(s[j]), "lime": float(lw[j]),
                "rule": rule_text(NAMES[j], rules[j]), "value": float(z[j])} for j in np.argsort(-np.abs(s))]
    top2 = lambda v: set(np.argsort(-np.abs(v))[:2])                    # noqa: E731
    return {"ok": True, **{k: pr[k] for k in ("probability", "prediction", "threshold", "filled")}, "base": base,
            "contributions": contrib, "up": [c for c in contrib if c["shap"] > 0][:2],
            "down": [c for c in contrib if c["shap"] < 0][:2],
            "agreement": {"top2": top2(s) == top2(lw), "spearman": round(float(spearmanr(s, lw).statistic), 2)}}


def pct(x):
    return f"{100 * x:.1f}%"


def pp(x):
    return f"{100 * x:+.1f}"


def value_text(k, v, src):
    if v is None:
        return "unknown (filled by the model)"
    if k == "grid_eff" and src == "default":
        return f"about {ordinal(whole(v))} (default: not given, estimated by the model)"
    shown = {"grid_eff": f"{v:g}", "pit_lane": "yes" if v else "no", "log_prior_starts": f"{round(np.expm1(v))} previous starts"}
    return shown.get(k, pct(v)) + {"user": "", "graph": "", "default": " (default)"}[src]


def facts(ff):
    """pre-race graph facts (races strictly before the scored race)"""
    if not ff.get("race") or not ff["race"].get("race_id"):
        return "none (manual input)"
    p = {"driver": ff["driver"], "team": ff["team"], "race": ff["race"]["race_id"], "before": ff["race"]["date"],
         "n": TEAM_CARS}
    c, out = run(FACTS_Q, p)[0][0], []
    if ff["driver"] is not None:
        out.append(f"At {c['circuit']}: {c['races']} previous races, {c['wins']} wins, {c['podiums']} podiums"
                   + (f", best finish {c['best']}." if c["best"] else "."))
        out.append("Last finishes: " + "; ".join(c["recent"]) + "." if c["recent"] else "No previous race.")
    if c["team"]:
        k, n = sum(c["team"]), len(c["team"])
        out.append(f"The team finished {k} of its last {n} cars ({pct(k / n)}).")
    return " ".join(out) or "none"


def context(ff, ex):
    names = run(NAMES_Q, {"driver": ff["driver"], "team": ff["team"]})[0][0]
    race = ff.get("race") or {}
    head = (f"Driver: {names['driver'] or 'a hypothetical driver'} ({names['team'] or 'a hypothetical team'}) | Race: "
            f"{race.get('year', '')} {race.get('name', 'a race')} ({race.get('date', 'date not given')}), "
            f"{ff['field']} cars on the grid") if race else "Manual input" + (f", {ff['field']} cars on the grid" if ff["field"] else "")
    inputs = "\n".join(f"- {META[k][0]}: {value_text(k, ff['features'][k], ff['source'][k])}" for k in FEATURES)
    shown = [c for c in ex["contributions"] if round(100 * c["shap"], 1)]
    zero = [c["label"] for c in ex["contributions"] if c not in shown]
    contribs = "\n".join(f"- {c['label']}: {pp(c['shap'])}" for c in shown) + (f"\n(about 0: {', '.join(zero)})" if zero else "")
    g = GLOBAL["mean_abs_shap"]
    learned = ", ".join(f"{META[k][0]} {100 * g[k]:.1f}" for k in sorted(FEATURES, key=lambda k: -g[k]))
    a = ex["agreement"]
    return (f"CONTEXT\n{head}\nINPUTS:\n{inputs}\n"
            f"MODEL ESTIMATE: podium probability {pct(ex['probability'])} -> predicted: {ex['prediction']} (the model "
            f"predicts a podium from {pct(ex['threshold'])} up). Average car: {pct(ex['base'])}.\n"
            f"CONTRIBUTIONS (percentage points each input added to or took from the average car, largest first):\n"
            f"{contribs}\n"
            f"CHECK: a second explanation method {'agrees' if a['top2'] else 'does not agree'} on the two biggest inputs "
            f"(rank agreement {a['spearman']:.2f}).\n"
            f"WHAT THE MODEL LEARNED OVERALL (average size of each input's contribution in percentage points, test seasons "
            f"2022-2024): {learned}.\n"
            f"PRE-RACE FACTS (knowledge graph, races before this one): {facts(ff)}")


def build(case):
    """case: features_for arguments -> (features, explanation, context) or a refusal message"""
    ff = features_for(**case)
    if "message" in ff:
        return ff, None, ff["message"]
    ex = predict_and_explain(ff["features"], ff["field"])
    return (ff, ex, context(ff, ex)) if ex["ok"] else (ff, ex, " ".join(ex["messages"]))


@lru_cache(None)
def few_shot_turns():
    turns = []
    for case, said in FEW_SHOT:
        turns += [{"role": "user", "content": build(case)[2]}, {"role": "assistant", "content": said}]
    return turns


def messages(ctx, few_shot=False):
    return ([{"role": "system", "content": PERSONA + " Here you explain a podium prediction model's estimate to a fan."
              "\n\n" + TASK}] + (few_shot_turns() if few_shot else []) + [{"role": "user", "content": ctx}])


def fallback(ex):
    """direct reading of the model's numbers, shown when the language-model call fails (the view adds the error box)"""
    say = lambda cs: " and ".join(f"{c['label']} ({pp(c['shap'])} percentage points)"  # noqa: E731
                                  for c in cs if round(100 * c["shap"], 1)) or "nothing"   # ~0 inputs left out
    return (f"Model estimate: {pct(ex['probability'])} chance of a podium ({ex['prediction']}). "
            f"Pushed the estimate up: {say(ex['up'])}; pushed it down: {say(ex['down'])}.")


def explain(case, model=MODELS[0], few_shot=True, log=True):
    """the full turn: features -> prediction + SHAP/LIME -> language-model explanation; logged to logs/turns.jsonl"""
    return explain_row(*build(case), model, few_shot, log, case)


def explain_row(ff, ex, ctx, model=MODELS[0], few_shot=True, log=True, case=None, budget=None):
    """explain(), from already built features / explanation / context (e.g. a row edited in the app's form)"""
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "intent": "podium_prediction", "case": case, "features": ff,
           "explanation": ex, "model": model, "few_shot": few_shot}
    if not ex or not ex["ok"]:                       # refused: no probability
        rec |= {"answer": ctx, "llm_answer": None, "error": None}
    else:
        msgs = messages(ctx, few_shot)
        g = generate(model, msgs, budget=budget)
        # **g first: its "answer" is None when the call failed, and must not overwrite the fallback reading
        rec |= {"prompt": msgs, **g, "answer": g["answer"] or fallback(ex), "llm_answer": g["answer"]}
    if log:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rec

