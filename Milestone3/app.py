"""F1 Graph-RAG assistant (brief 5): chat view (two models, retrieval trace, entity cache) and prediction view.
  streamlit run Milestone3/app.py          (from the repository root, so .streamlit/config.toml sets the theme)
Look and shared components: ui.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE / d) for d in ("intent", "graph", "llm", "prediction"))]
import ui  # noqa: E402
from answer import MODELS, answer, log_turn  # noqa: E402
from db import run  # noqa: E402
from explain import context, explain_row, predict_and_explain  # noqa: E402
from features import FEATURES, META, RANGES, features_for, validate  # noqa: E402
from groq_client import APP_BUDGET  # noqa: E402
from session import QTYPES, Session, deployed_classifier  # noqa: E402
from subgraph import graphical, subgraph  # noqa: E402
from templates import retrieve  # noqa: E402

WHOLE = {"grid_eff": ("grid slot", RANGES["grid_eff"], float),                    # form label, range, form -> model
         "log_prior_starts": ("previous starts", RANGES["prev_races"], np.log1p)}
FINISH = """MATCH (:Driver {driverId: $driver})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race {raceId: $race})
RETURN r.positionText AS finish, r.position AS position"""
EXAMPLES = ["How many podiums did Leclerc get in 2022?", "Who won the 2019 German Grand Prix?",
            "Who finished ahead more often, Norris or Ricciardo at McLaren?",
            "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
            "Which drivers changed teams between 2020 and 2021?", "Predict Norris at the 2024 Miami Grand Prix from P5"]
st.set_page_config("F1 Graph-RAG assistant", page_icon="🏁", layout="wide")
ui.inject()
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
def ask(q, models, few, status):
    before = ss.sess.snapshot()["entities"]
    status.update(label="Lights out: reading the question (intent and entities) ...")
    replying = bool(ss.sess.pending)
    r = ss.sess.handle(q)
    # a reply to a clarifying question ("yes", "Monza") completes the question asked before it: the models get both,
    # not "yes" alone; a new message (not a reply) starts a new question. A follow-up sent instead of a reply ("And in
    # 2020?") is not glued on either: taken as yes, it is its own question; asked again, the open question stays
    during = next((x for x in r["trace"] if x.startswith("follow-up sent during")), "")
    if not during.endswith("asked again"):
        ss.asked = f"{ss.asked} (clarified: {q})" if replying and not during and not ss.sess._after_clarify \
            and ss.get("asked") else r.get("question", q)
    carried = next((x.split(": ", 1)[1].split(", ") for x in r["trace"] if x.startswith("carried from cache")), [])
    t = {"q": q, "r": r, "cache": {k: v for k, v in r["slots"].items() if k in carried and before.get(k) == v}}
    if r["action"] == "answer":
        status.update(label="Box, box: pulling the data from the knowledge graph ...")
        ret = retrieve(r["qtype"], r["params"])
        status.update(label=f"Pit wall to {' and '.join(m.split('/')[-1] for m in models)}: writing the answers ...")
        # a failed call keeps answer()'s wording taken from the retrieved rows (brief 5.2), in its own column;
        # both models failed before: no API call (budget 0, rows shown) until the user changes Model A / B
        recs = [answer(ss.asked, r, ret, m, few, budget=0 if ss.get("stopped") == models else APP_BUDGET, message=q)
                for m in models]
        ss.stopped = None if any(not x["error"] for x in recs) else models
        t |= {"ret": ret, "answers": recs, "graph": subgraph(r["qtype"], r["params"], ret["rows"]) if graphical(ret["rows"], r["qtype"]) else None}
    else:
        log_turn(q, r)                               # clarify / refuse / rephrase / no data / predict
    if r["action"] == "predict":
        p = r["params"]
        ss.pred = {"case": {"driver": p.get("driver_id"), "race": p.get("race_id"), "grid": p.get("grid"),
                            "pit_lane": p.get("pit_lane"), "team": (p.get("constructor_ids") or [None])[0],
                            "season": p.get("season")}}
        # grid / pit lane taken from the previous question ("what about Sainz?"): kept, but marked on the form
        ss.pred["carried"] = {f: (int(p[s]) if s == "grid" else bool(p[s]), before.get("driver") or "another driver")
                              for s, f in (("grid", "grid_eff"), ("pit_lane", "pit_lane")) if s in carried and p.get(s)}
        ss.goto = "Prediction"                       # the view switch happens on the next run
    ss.turns.append(t)


def draw(g, key):
    n = len(g["nodes"])
    st.caption(f"Subgraph: showing {n} of {g['total']} nodes" if g["total"] > n else f"Subgraph: {n} nodes")
    ui.graph(g, key)
    for col, (name, rows) in zip(st.columns(2), (("Nodes", g["nodes"]), ("Edges", g["edges"]))):
        if rows:                                     # an empty table (a lone node) is skipped
            col.markdown(f"**{name}**")
            col.dataframe(pd.DataFrame(rows).drop(columns=["id", "_s", "_e"], errors="ignore"), hide_index=True)
    if g["statements"]:
        st.markdown("**Relationships**")
        st.code("\n".join(f"{s}   x{c}" for s, c in g["statements"].items()), language="cypher")


def trace(t, i):
    r, ret = t["r"], t["ret"]
    with st.expander("Retrieval trace"):
        desc = QTYPES.get(r["qtype"], {}).get("desc")
        st.markdown(f"**{(r['intent'] or '').replace('_', ' ').capitalize()}**" + (f" · {desc}" if desc else "")
                    + f"  \nintent `{r['intent']}` · question type `{r['qtype']}`")
        if r["slots"]:
            st.dataframe(pd.DataFrame(r["slots"].items(), columns=["entity", "value"]), hide_index=True)
        g_tab, q_tab, r_tab = st.tabs(["Graph", "Cypher", f"Results ({len(ret['rows'])})"])
        with g_tab:
            if t["graph"] and t["graph"]["nodes"]:
                draw(t["graph"], f"graph{i}")
            elif ret["rows"] and not graphical(ret["rows"], r["qtype"]):
                cells = [{k: v if isinstance(v, (int, float, str)) or v is None else str(v) for k, v in row.items()}
                         for row in ret["rows"]]                  # a list / map cell shown as text
                st.dataframe(pd.DataFrame([(k, str(v)) for k, v in cells[0].items()], columns=["field", "value"])
                             if len(cells) == 1 else pd.DataFrame(cells), hide_index=True)   # one row: field / value
            elif ret["rows"]:
                st.caption("No subgraph to draw for these rows: see Results.")
            else:
                st.caption("No rows returned.")
        with q_tab:
            st.code(ret["cypher"], language="cypher")
            st.json(ret["params"])
        with r_tab:
            if ret["rows"]:
                df = pd.DataFrame(ret["rows"])
                st.dataframe(df, hide_index=True)
                st.download_button("Download CSV", df.to_csv(index=False), f"results_{i + 1}.csv", "text/csv",
                                   key=f"csv{i}")
            else:
                st.caption("No rows returned.")


def quick_replies():
    """buttons for the open clarifying question; each sends a reply the session already understands"""
    p = getattr(ss.sess, "pending", None)
    if not p:
        return []
    if p["kind"] == "confirm_all" or (p["kind"] == "choice" and p.get("confirm")):
        return [("Yes", "yes"), ("No", "no")]
    if p["kind"] == "choice":
        names = [n for _, n in p["options"]]
        ordinal = ["first", "second", "third", "fourth", "fifth"]
        same = len(set(names)) < len(names)          # two options with one name: reply with their position
        return [(n, ordinal[i] if same else n) for i, n in enumerate(names) if i < len(ordinal)]
    if p["kind"] == "team_or_driver":
        return [(f"The team {p['options'][0][1]}", "team")] + [(f"The driver {n}", n) for _, n in p["options"][1:]]
    return []


def show(t, i, last):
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
            if last and r["action"] == "clarify":
                opts = quick_replies()
                for col, (label, reply) in zip(st.columns(max(len(opts), 1)), opts):
                    if col.button(label, key=f"qr{i}_{label}"):
                        ss.queued = reply
                        st.rerun()
            return
        for col, rec in zip(st.columns(2, gap="large"), t["answers"]):
            card = col.container(border=True)
            ui.chip(rec["model"], card)
            if rec["error"]:
                card.error("API connection error")
            card.write(rec["answer"])
            if not rec["error"] and rec.get("latency_s") is not None:
                ui.meta(f"{rec['latency_s']:.1f} s · {rec['prompt_tokens'] or 0:,} tokens in · "
                        f"{rec['completion_tokens'] or 0:,} out", card)
        trace(t, i)


def sidebar_cache(sb):
    snap = ss.sess.snapshot()
    sb.subheader("Entity cache")
    if not snap["intent"] and not snap["entities"]:
        sb.caption("Empty: ask a question.")
    else:
        sb.caption(f"Intent **{snap['intent'] or '-'}** · `{snap['question_type'] or '-'}`")
        if snap["entities"]:
            ui.kv_rows(snap["entities"].items(), sb)
    if snap["pending"]:
        sb.caption(f"Waiting for: {snap['pending']}")
    with sb.expander("Raw cache"):
        st.json(snap)


def welcome():
    st.markdown('<div class="welcome">' + ui.START_LIGHTS + '<h4>Ask about Formula 1, 1950–2024</h4><p>Answers come only from the knowledge '
                'graph; open the retrieval trace under an answer to see the query and the rows. Try one:</p></div>',
                unsafe_allow_html=True)
    cols = st.columns(3)
    for k, q in enumerate(EXAMPLES):
        if cols[k % 3].button(q, key=f"ex{k}", width="stretch"):
            ss.queued = q
            st.rerun()


def chat():
    sb = st.sidebar
    sb.subheader("Models")
    models = [sb.selectbox("Model A", MODELS, 0), sb.selectbox("Model B", MODELS, 1)]
    few = sb.toggle("Few-shot prompt", True)
    if ss.get("stopped") == models:
        sb.caption("Both models failed on the last question: answers come from the retrieved rows until you change "
                   "Model A or B.")
    if sb.button("New conversation", width="stretch"):
        reset()
    sidebar_cache(sb)
    if not ss.turns:
        welcome()
    for i, t in enumerate(ss.turns):
        show(t, i, i == len(ss.turns) - 1)
    typed = st.chat_input("Ask about Formula 1, 1950-2024")
    if q := typed or ss.pop("queued", None):
        with st.status("On the grid ...", expanded=False) as status:
            ask(q, models, few, status)
        st.rerun()


# ------------------------------------------------------------------------------------------------ prediction view
def load(case):
    ff = features_for(**case)
    ss.pred = {"case": case, "ff": ff, "carried": ss.pred.get("carried", {})}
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


def field(col, k, ff, errors):
    """one input of the form; its own validation messages appear under it"""
    label, unit, help_ = META[k]
    ss.setdefault(f"in_{k}", False if k == "pit_lane" else None)
    if k == "pit_lane":
        v = float(col.checkbox(label, key=f"in_{k}", help=help_))
    elif k in WHOLE:                                    # whole numbers; the model gets float / log(1 + starts)
        name, rng, to_model = WHOLE[k]
        n = col.number_input(f"{label} ({name})", int(rng["min"]), int(rng["max"]), step=1, key=f"in_{k}",
                             help=f"{help_}; whole number {int(rng['min'])}-{int(rng['max'])}")
        v = None if n is None else float(to_model(n))
    else:
        v = col.number_input(f"{label} ({unit})", float(RANGES[k]["min"]), float(RANGES[k]["max"]),
                             step=1.0 if k == "grid_eff" else 0.05, key=f"in_{k}", help=help_)
    was, who = ss.pred.get("carried", {}).get(k, (None, None))
    if was is not None and ss.get(f"in_{k}") == was:
        col.caption(f":orange[from your previous question ({who}): check it]")
    elif ff and ff["source"][k] == "default" and v == ff["shown"][k]:
        col.caption(":gray[default]")
        v = ff["features"][k]                              # the model keeps the exact (unrounded) value
    elif ff and ff["source"][k] == "graph" and v == ff["shown"][k]:
        col.caption(":gray[from the graph]")
    for m in errors:
        if m.lower().startswith(label.lower()):
            col.error(m)
    return v


def prediction():
    drivers, races = choices()
    if ss.pred.get("case") and "ff" not in ss.pred:
        load(ss.pred["case"])
    ff = ss.pred.get("ff")
    if ss.turns and st.sidebar.button("← Back to chat", width="stretch"):
        ss.goto = "Chat"
        st.rerun()
    a, b, c = st.columns([2, 3, 1], vertical_alignment="bottom")
    d = a.selectbox("Driver", [None, *drivers], key="sel_driver", format_func=lambda k: drivers.get(k, "hypothetical"))
    r = b.selectbox("Race", [None, *races], key="sel_race", format_func=lambda k: races.get(k, "not given (manual)"))
    if c.button("Load from graph", disabled=r is None, width="stretch"):
        # keep the grid / pit lane the user entered (typed, or given in the chat): only a grey default is recomputed
        # for the new driver / race, with experience and the form rates (brief 4a: the user can edit any value)
        src, shown = (ff or {}).get("source", {}), (ff or {}).get("shown", {})
        given = {k: v for k in ("grid_eff", "pit_lane") if (v := ss.get(f"in_{k}")) is not None
                 and not (src.get(k) == "default" and v == shown.get(k))}
        ss.pred = {"case": {"driver": d, "race": r, "team": (ss.pred.get("case") or {}).get("team"),
                            "grid": given.get("grid_eff"), "pit_lane": given.get("pit_lane")},
                   "carried": ss.pred.get("carried", {})}       # still marked until the user changes it
        st.rerun()
    if ff and "message" in ff:
        st.warning(ff["message"])
        ff = None
    errors = ss.pred.get("errors", [])
    row = {}
    top, bottom = st.columns(3), st.columns(3)       # two rows: grid / pit lane / experience, then the form rates
    for col, k in zip([*top, *bottom], ["grid_eff", "pit_lane", "log_prior_starts", "drv_pod_20", "team_pod_3"]):
        row[k] = field(col, k, ff, errors)
    row = {k: row[k] for k in FEATURES}
    st.markdown('<div class="legend"><span><b>from the graph</b> computed from races before this one</span>'
                '<span><b>default</b> not given: the model\'s estimate, edit it if you know better</span>'
                '<span><b>no mark</b> your value</span>'
                + ('<span><b>orange</b> carried from your previous question, not given for this driver</span>'
                   if ss.pred.get("carried") else '') + '</div>', unsafe_allow_html=True)
    for m in errors:                                 # a message about no single field (e.g. the grid of this race)
        if not any(m.lower().startswith(META[k][0].lower()) for k in FEATURES):
            st.error(m)
    st.sidebar.subheader("Model")
    model = st.sidebar.selectbox("Explanation model", MODELS, 0)
    few = st.sidebar.toggle("Few-shot prompt", True)
    if st.button("Predict", type="primary"):
        fld = ff["field"] if ff else None
        ok, msgs = validate(row, fld)
        if not ok:                                   # refused: no probability; messages under the fields
            ss.pred |= {"out": None, "errors": msgs}
            st.rerun()
        ss.pred["errors"] = []
        with st.spinner("Strategy room: scoring with the Milestone 1 model, then explaining ..."):
            ex = predict_and_explain(row, fld)
            src = {k: ff["source"][k] if ff and row[k] == ff["features"][k] else "user" for k in FEATURES}
            f2 = {**(ff or {"race": None, "team": None, "driver": None, "field": None}), "features": row, "source": src}
            ss.pred["out"] = (ex, explain_row(f2, ex, context(f2, ex), model, few, budget=APP_BUDGET), actual(ff))
    if ss.pred.get("out"):
        ex, rec, fin = ss.pred["out"]
        st.divider()
        a, b, c = st.columns(3)
        a.metric("Podium probability", f"{ex['probability']:.1%}")
        b.metric("Predicted", ex["prediction"], help=f"podium from {ex['threshold']:.1%} up (MS1 threshold)")
        c.metric("Actual finish", fin)
        ui.prob_bar(ex["probability"], ex["threshold"])
        left, right = st.columns([3, 2], gap="large")
        t1, t2 = left.tabs(["SHAP", "LIME"])                   # missing-data markers with ~0 contribution are hidden
        shown = [x for x in ex["contributions"] if "(filled)" not in x["feature"] or round(100 * x["shap"], 1)]
        t1.altair_chart(ui.bars({x["label"]: 100 * x["shap"] for x in shown},
                                f"What moved the estimate: percentage points vs the average car ({ex['base']:.1%})",
                                1, "percentage points"), width="stretch")
        t1.caption("Blue pushed the estimate up, orange pushed it down. The model relies on these inputs; they are "
                   "not causes.")
        t2.altair_chart(ui.bars({x["label"]: x["lime"] for x in shown}, "LIME weights towards a podium (no unit)", 3),
                        width="stretch")
        t2.caption("LIME is a second opinion; SHAP is what the explanation uses.")
        if not ex["agreement"]["top2"]:
            left.caption(f"SHAP and LIME rank the two biggest inputs differently here (rank agreement "
                         f"{ex['agreement']['spearman']:.2f}).")
        with right:
            st.markdown("**Explanation**")
            ui.chip(rec["model"])
            if rec.get("error"):
                st.error("API connection error")
            st.write(rec["answer"])


if "goto" in ss:
    ss.view = ss.pop("goto")
view = st.sidebar.radio("View", ["Chat", "Prediction"], key="view", horizontal=True)
if view == "Chat":
    ui.header("Graph-RAG · Formula 1 · 1950–2024", "F1 Graph-RAG assistant",
              "Questions answered from the knowledge graph, by two language models side by side.")
    chat()
else:
    ui.header("Milestone 1 model · live SHAP & LIME", "Podium prediction",
              "Pre-race inputs from the graph, the model's estimate, and what moved it.")
    prediction()
