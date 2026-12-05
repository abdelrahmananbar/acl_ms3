"""F1 Graph-RAG assistant (brief 5): chat view (two models, retrieval trace, entity cache) and prediction view.
  streamlit run Milestone3/app.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from pyvis.network import Network

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / d) for d in ("intent", "graph", "llm", "prediction")]
from answer import MODELS, answer  # noqa: E402
from db import run  # noqa: E402
from explain import context, explain_row, predict_and_explain  # noqa: E402
from features import FEATURES, META, RANGES, features_for, validate  # noqa: E402
from groq_client import APP_BUDGET  # noqa: E402
from session import Session, deployed_classifier  # noqa: E402
from subgraph import graphical, subgraph  # noqa: E402
from templates import retrieve  # noqa: E402

PALETTE = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a", "#f4a261", "#8d99ae", "#6a4c93", "#90be6d"]
WHOLE = {"grid_eff": ("grid slot", RANGES["grid_eff"], float),                    # form label, range, form -> model
         "log_prior_starts": ("previous starts", RANGES["prev_races"], np.log1p)}
FINISH = """MATCH (:Driver {driverId: $driver})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race {raceId: $race})
RETURN r.positionText AS finish, r.position AS position"""
st.set_page_config("F1 Graph-RAG assistant", layout="wide")
ss = st.session_state


@st.cache_resource
def classifier():
    return deployed_classifier()


@st.cache_data
def choices():
    d = run("MATCH (d:Driver) RETURN d.driverId AS id, d.forename + ' ' + d.surname AS name ORDER BY name", {})[0]
    r = run("MATCH (ra:Race) RETURN ra.raceId AS id, ra.year + ' ' + ra.name AS name ORDER BY ra.date DESC", {})[0]
    return {x["id"]: x["name"] for x in d}, {x["id"]: x["name"] for x in r}


def reset():
    ss.sess, ss.turns = Session(classifier()), []


if "sess" not in ss:
    reset()
    ss.pred = {}


# ------------------------------------------------------------------------------------------------------ chat view
def ask(q, models, few):
    before = ss.sess.snapshot()["entities"]
    r = ss.sess.handle(q)
    carried = next((x.split(": ", 1)[1].split(", ") for x in r["trace"] if x.startswith("carried from cache")), [])
    t = {"q": q, "r": r, "cache": {k: v for k, v in r["slots"].items() if k in carried and before.get(k) == v}}
    if r["action"] == "answer":
        ret = retrieve(r["qtype"], r["params"])
        # both models failed before: no API call (budget 0, rows shown) until the user changes Model A / B
        recs = [answer(q, r, ret, m, few, budget=0 if ss.get("stopped") == models else APP_BUDGET) for m in models]
        ok = [x for x in recs if not x["error"]]
        recs = [x if not x["error"] or not ok else {**ok[0], "model": x["model"], "error": x["error"], "by": ok[0]["model"]}
                for x in recs]                                  # a failed model: the other one answers for it
        ss.stopped = None if ok else models
        t |= {"ret": ret, "answers": recs, "graph": subgraph(r["qtype"], r["params"]) if graphical(ret["rows"]) else None}
    elif r["action"] == "predict":
        p = r["params"]
        ss.pred = {"case": {"driver": p.get("driver_id"), "race": p.get("race_id"), "grid": p.get("grid"),
                            "pit_lane": p.get("pit_lane"), "team": (p.get("constructor_ids") or [None])[0],
                            "season": p.get("season")}}
        ss.goto = "Prediction"                       # the view switch happens on the next run
    ss.turns.append(t)


def draw(g):
    n = len(g["nodes"])
    st.caption(f"Subgraph: showing {n} of {g['total']} nodes" if g["total"] > n else f"Subgraph: {n} nodes")
    net, labels = Network(height="420px", width="100%", directed=True, cdn_resources="in_line"), \
        sorted({x["label"] for x in g["nodes"]})
    for x in g["nodes"]:
        net.add_node(x["id"], label=x["name"] or x["label"], title=f"{x['label']} {x['key']}",
                     color=PALETTE[labels.index(x["label"]) % len(PALETTE)])
    for e in g["edges"]:
        net.add_edge(e["_s"], e["_e"], label=e["relationship"])
    st.iframe(net.generate_html(), height=440)
    for col, rows in zip(st.columns(2), (g["nodes"], g["edges"])):   # an empty table (a lone node) is skipped
        if rows:
            col.dataframe(pd.DataFrame(rows).drop(columns=["id", "_s", "_e"], errors="ignore"), hide_index=True)
    if g["statements"]:
        st.code("\n".join(f"{s}   x{c}" for s, c in g["statements"].items()), language="cypher")


def trace(t):
    r, ret = t["r"], t["ret"]
    with st.expander("Retrieval trace"):
        st.markdown(f"Intent **{r['intent']}**, question type `{r['qtype']}`")
        if r["slots"]:
            st.dataframe(pd.DataFrame(r["slots"].items(), columns=["entity", "value"]), hide_index=True)
        if t["graph"] and t["graph"]["nodes"]:
            draw(t["graph"])
        elif ret["rows"] and not graphical(ret["rows"]):
            st.markdown("Value: " + ", ".join(f"**{k}** = {v}" for row in ret["rows"] for k, v in row.items()))
        elif ret["rows"]:
            st.caption("No subgraph to draw for these rows; they are below.")
        st.code(ret["cypher"], language="cypher")
        st.json(ret["params"])
        if ret["rows"]:
            st.dataframe(pd.DataFrame(ret["rows"]), hide_index=True)
        else:
            st.caption("No rows returned.")


def show(t):
    st.chat_message("user").write(t["q"])
    r = t["r"]
    with st.chat_message("assistant"):
        for x in r["notes"]:
            st.caption(x)
        if t["cache"]:
            st.caption("from cache: " + ", ".join(f"{k} = {v}" for k, v in t["cache"].items()))
        if "answers" not in t:                       # clarify / refuse / rephrase / no_data / predict: no trace
            st.write(r["message"] or "Opening the prediction view with: "
                     + ", ".join(f"{k} = {v}" for k, v in r["slots"].items()))
            return
        for col, rec in zip(st.columns(2), t["answers"]):
            col.markdown(f"**`{rec['model']}`**")
            col.write(rec["answer"])
            if rec["error"]:
                col.error("API connection error" + (f": answer by {rec['by']}" if rec.get("by") else
                                                    ": both models failed, API calls stopped until you change Model A or B"))
        trace(t)


def chat():
    sb = st.sidebar
    models = [sb.selectbox("Model A", MODELS, 0), sb.selectbox("Model B", MODELS, 1)]
    few = sb.toggle("Few-shot prompt", True)
    if sb.button("New conversation"):
        reset()
    sb.subheader("Entity cache")
    sb.json(ss.sess.snapshot())
    for t in ss.turns:
        show(t)
    if q := st.chat_input("Ask about Formula 1, 1950-2024"):
        with st.spinner("Thinking ..."):
            ask(q, models, few)
        st.rerun()


# ------------------------------------------------------------------------------------------------ prediction view
def bars(vals, title, fmt):
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(vals) + 1.2))
    k, v = list(vals)[::-1], list(vals.values())[::-1]
    ax.bar_label(ax.barh(k, v, color=["#2a9d8f" if x > 0 else "#e63946" for x in v]), fmt=fmt, padding=3, fontsize=11)
    ax.axvline(0, color="grey", lw=0.8)
    ax.tick_params(labelsize=12)
    ax.margins(x=0.2)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    return fig


def load(case):
    ff = features_for(**case)
    ss.pred = {"case": case, "ff": ff}
    ss.sel_driver, ss.sel_race = case.get("driver"), case.get("race")
    shown = ff.get("shown") or {"grid_eff": case.get("grid"), "pit_lane": case.get("pit_lane")}  # race not in the data:
    for k in FEATURES:                                                                      # keep the chat's grid
        v = shown.get(k)
        ss[f"in_{k}"] = bool(v) if k == "pit_lane" else None if v is None else \
            int(round(np.expm1(v))) if k == "log_prior_starts" else int(v) if k == "grid_eff" else float(v)


def actual(ff):
    if not ff:
        return "race not given"
    if ff["driver"] is None:
        return "none (hypothetical driver)"
    rows = run(FINISH, {"driver": ff["driver"], "race": ff["race"]["race_id"]})[0]
    if not rows:
        return "did not take part"
    return rows[0]["finish"] + (" (podium)" if (rows[0]["position"] or 99) <= 3 else " (no podium)")


def prediction():
    drivers, races = choices()
    if ss.pred.get("case") and "ff" not in ss.pred:
        load(ss.pred["case"])
    ff = ss.pred.get("ff")
    a, b, c = st.columns([2, 3, 1])
    d = a.selectbox("Driver", [None, *drivers], key="sel_driver", format_func=lambda k: drivers.get(k, "hypothetical"))
    r = b.selectbox("Race", [None, *races], key="sel_race", format_func=lambda k: races.get(k, "not given (manual)"))
    if c.button("Load from graph", disabled=r is None):
        ss.pred = {"case": {"driver": d, "race": r, "team": (ss.pred.get("case") or {}).get("team")}}
        st.rerun()
    if ff and "message" in ff:
        st.warning(ff["message"])
        ff = None
    row = {}
    for col, k in zip(st.columns(5), FEATURES):
        label, unit, help_ = META[k]
        ss.setdefault(f"in_{k}", False if k == "pit_lane" else None)
        if k == "pit_lane":
            row[k] = float(col.checkbox(label, key=f"in_{k}", help=help_))
        elif k in WHOLE:                                    # whole numbers; the model gets float / log(1 + starts)
            name, rng, to_model = WHOLE[k]
            n = col.number_input(f"{label} ({name})", int(rng["min"]), int(rng["max"]), step=1, key=f"in_{k}",
                                 help=f"{help_}; whole number {int(rng['min'])}-{int(rng['max'])}")
            row[k] = None if n is None else float(to_model(n))
        else:
            row[k] = col.number_input(f"{label} ({unit})", float(RANGES[k]["min"]), float(RANGES[k]["max"]),
                                      step=1.0 if k == "grid_eff" else 0.05, key=f"in_{k}", help=help_)
        if ff and ff["source"][k] == "default" and row[k] == ff["shown"][k]:
            col.caption(":gray[default]")
            row[k] = ff["features"][k]                          # the model keeps the exact (unrounded) value
    model = st.sidebar.selectbox("Explanation model", MODELS, 0)
    few = st.sidebar.toggle("Few-shot prompt", True)
    if st.button("Predict", type="primary"):
        field = ff["field"] if ff else None
        ok, msgs = validate(row, field)
        if not ok:
            ss.pred["out"] = None
            for m in msgs:
                st.error(m)
            return
        ex = predict_and_explain(row, field)
        src = {k: ff["source"][k] if ff and row[k] == ff["features"][k] else "user" for k in FEATURES}
        f2 = {**(ff or {"race": None, "team": None, "driver": None, "field": None}), "features": row, "source": src}
        ss.pred["out"] = (ex, explain_row(f2, ex, context(f2, ex), model, few, budget=APP_BUDGET), actual(ff))
    if ss.pred.get("out"):
        ex, rec, fin = ss.pred["out"]
        a, b, c = st.columns(3)
        a.metric("Podium probability", f"{ex['probability']:.1%}")
        b.metric("Predicted", ex["prediction"], help=f"podium from {ex['threshold']:.1%} up (MS1 threshold)")
        c.metric("Actual finish", fin)
        left, right = st.columns(2)
        t1, t2 = left.tabs(["SHAP", "LIME"])                   # missing-data markers with ~0 contribution are hidden
        shown = [x for x in ex["contributions"] if "(filled)" not in x["feature"] or round(100 * x["shap"], 1)]
        t1.pyplot(bars({x["label"]: 100 * x["shap"] for x in shown},
                       f"Percentage points added to the average car ({ex['base']:.1%})", "%+.1f"))
        t2.pyplot(bars({x["label"]: x["lime"] for x in shown}, "LIME weights (towards a podium)", "%+.3f"))
        t2.caption("LIME is a second opinion; SHAP is what the explanation uses.")
        right.markdown(f"**`{rec['model']}`**")
        right.write(rec["answer"])
        if rec.get("error"):
            right.error("API connection error")


if "goto" in ss:
    ss.view = ss.pop("goto")
view = st.sidebar.radio("View", ["Chat", "Prediction"], key="view")
st.title("F1 Graph-RAG assistant" if view == "Chat" else "Podium prediction")
if view == "Chat":
    chat()
else:
    prediction()
