"""F1 Graph-RAG assistant (brief 5): chat view (two models, retrieval trace, entity cache) and prediction view.
  streamlit run Milestone3/app.py          (from the repository root, so .streamlit/config.toml sets the theme)
Look and shared components: ui.py.
"""
import sys
from pathlib import Path

import html

import numpy as np
import pandas as pd
import streamlit as st
from neo4j.exceptions import DriverError, Neo4jError

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE / d) for d in ("intent", "graph", "llm", "prediction"))]
import ui  # noqa: E402
from answer import MODELS, answer, log_turn  # noqa: E402
from db import run  # noqa: E402
from explain import context, explain_row, predict_and_explain  # noqa: E402
from features import FEATURES, FILLABLE, META, RANGES, features_for, ordinal, validate  # noqa: E402
from groq_client import APP_BUDGET  # noqa: E402
from session import QTYPES, Session, deployed_classifier  # noqa: E402
from subgraph import FULL_CAP, FULL_PATHS, graphical, subgraph  # noqa: E402
from templates import retrieve  # noqa: E402

WHOLE = {"grid_eff": ("grid slot", RANGES["grid_eff"], float),                    # form label, range, form -> model
         "log_prior_starts": ("previous starts", RANGES["prev_races"], np.log1p)}
FINISH = """MATCH (:Driver {driverId: $driver})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race {raceId: $race})
RETURN r.positionText AS finish, r.position AS position"""
GRAPH_DOWN = ("The knowledge graph is not reachable right now (Neo4j did not answer), so I cannot look that up. "
              "Please try again in a moment.")
GRAPH_ERRORS = (DriverError, Neo4jError, RuntimeError, OSError)   # Neo4j down / timeout / no settings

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
    try:
        reset()                                      # the classifier reads the data range from the graph once
    except GRAPH_ERRORS:                             # Neo4j down at start-up: a message; the next run tries again
        st.error(GRAPH_DOWN)
        st.stop()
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
        try:
            ret = retrieve(r["qtype"], r["params"])
        except GRAPH_ERRORS:                     # Neo4j unreachable: a message, not a traceback; no model call
            t["r"] = {**r, "action": "graph_error", "message": GRAPH_DOWN}
            log_turn(q, t["r"])
            ss.turns.append(t)
            return
        status.update(label=f"Pit wall to {' and '.join(m.split('/')[-1] for m in models)}: writing the answers ...")
        # a failed call keeps answer()'s wording taken from the retrieved rows (brief 5.2), in its own column;
        # both models failed before: no API call (budget 0, rows shown) until the user changes Model A / B
        recs = [answer(ss.asked, r, ret, m, few, budget=0 if ss.get("stopped") == models else APP_BUDGET, message=q)
                for m in models]
        ss.stopped = None if any(not x["error"] for x in recs) else models
        drawn = graphical(ret["rows"], r["qtype"])
        # a computed value (a count, a total) is shown as the value (brief 5.3); the nodes it was computed over are
        # still fetched, to show where the number comes from. Only names are ringed then: a count's digits ("22")
        # would ring unrelated nodes that happen to hold that number
        hl = ret["rows"] if drawn else [{k: v for k, v in row.items() if isinstance(v, str)} for row in ret["rows"]]
        try:
            graph = subgraph(r["qtype"], r["params"], hl) if ret["rows"] else None
        except GRAPH_ERRORS:                     # the rows are in; only the drawing is missing
            graph = None
        t |= {"ret": ret, "answers": recs, "value_only": not drawn, "hl_rows": hl, "graph": graph}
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


def retry(few):
    """the last answer again, for the model(s) whose call failed, on the same question and the same retrieved rows
    (an answer that worked is kept). Like asking a chat assistant to "go again" once its limit or the network is back"""
    t = ss.turns[-1]
    t["answers"] = [answer(ss.asked, t["r"], t["ret"], rec["model"], few, budget=APP_BUDGET, message=t["q"])
                    if rec["error"] else rec for rec in t["answers"]]
    ss.stopped = None if any(not x["error"] for x in t["answers"]) else [x["model"] for x in t["answers"]]


def tables(g):
    for col, (name, rows) in zip(st.columns(2), (("Nodes", g["nodes"]), ("Edges", g["edges"]))):
        if rows:                                     # an empty table (a lone node) is skipped
            col.markdown(f"**{name}** · {len(rows)}")
            df = pd.DataFrame(rows).drop(columns=["id", "_s", "_e"], errors="ignore")
            if "detail" in df:                       # position, points, lap ... as one readable column
                df["detail"] = df["detail"].map(lambda d: ", ".join(f"{k} {v}" for k, v in (d or {}).items()))
            if "answer" in df:
                df["answer"] = df["answer"].map({True: "✓", False: ""})
                df = df.rename(columns={"answer": "in answer"})
            col.dataframe(df, hide_index=True)
    if g["statements"]:
        st.markdown("**Relationships**")
        st.code("\n".join(f"{s}   x{c}" for s, c in g["statements"].items()), language="cypher")


def draw(g, key, kind="Subgraph"):
    """one graph view. The brief's minimum (5.3), always on screen: the drawing, the node table, the edge table and
    the relationship statements. Extras below them, folded: the graph written out fact by fact, and the query that
    fetched it"""
    n = len(g["nodes"])
    st.caption(f"{kind}: showing {n} of {g['total']} nodes" if g["total"] > n else f"{kind}: all {n} nodes")
    ui.story(g, full=kind != "Subgraph")
    ui.legend(g)
    ui.graph(g, key)
    st.caption("Big circles are drivers and teams, small ones single race records (\"Leclerc · P3\" = Leclerc "
               "finished 3rd). Ringed circles hold a value from the answer. Each arrow is labelled with its relationship "
               "(FOR_RACE, BY_DRIVER, ...). Scroll to zoom, drag to move, click a circle for its details.")
    tables(g)                                        # node table, edge table, relationship statements
    with st.expander("Written out, fact by fact", icon=":material/article:"):
        ui.written(g)
    with st.expander("The query that fetched this graph", icon=":material/code:"):
        st.caption("The template's own MATCH clauses and filters, each pattern returned as a path; paths that "
                   "show the answer's values come first.")
        st.code(g["cypher"], language="cypher")


def graph_views(t, i):
    """the answer subgraph (the nodes behind the answer, capped at 40) or the full graph (every node and edge the
    template matched, up to FULL_CAP); the full graph is queried the first time it is opened, then kept in the turn"""
    r, g = t["r"], t["graph"]
    pick = st.segmented_control("Graph view", ["Answer subgraph", "Full graph"], default="Answer subgraph",
                                key=f"gv{i}", label_visibility="collapsed")
    if pick == "Full graph":
        if "full" not in t:
            with st.spinner("Loading every node and edge the query matched ..."):
                try:
                    t["full"] = subgraph(r["qtype"], r["params"], t.get("hl_rows", t["ret"]["rows"]), FULL_CAP,
                                         FULL_PATHS)
                except GRAPH_ERRORS:
                    st.warning(GRAPH_DOWN)
                    return
        draw(t["full"], f"full{i}", "Full graph")
    else:
        draw(g, f"graph{i}")


def trace(t, i):
    r, ret = t["r"], t["ret"]
    n = len(ret["rows"])
    what = (r["intent"] or "").replace("_", " ")
    with st.expander(f"Retrieval trace · {what} · {n} row{'' if n == 1 else 's'} from the graph", icon=":material/route:"):
        desc = QTYPES.get(r["qtype"], {}).get("desc")
        st.markdown(f"**{(r['intent'] or '').replace('_', ' ').capitalize()}**" + (f" · {desc}" if desc else "")
                    + f"  \nintent `{r['intent']}` · question type `{r['qtype']}`")
        if r["slots"]:
            st.dataframe(pd.DataFrame(r["slots"].items(), columns=["entity", "value"]), hide_index=True)
        g_tab, q_tab, r_tab = st.tabs(["Graph", "Cypher", f"Results ({len(ret['rows'])})"])
        with g_tab:
            value_only = t.get("value_only", ret["rows"] and not graphical(ret["rows"], r["qtype"]))
            if ret["rows"] and value_only:                        # the value first (brief 5.3) ...
                cells = [{k: v if isinstance(v, (int, float, str)) or v is None else str(v) for k, v in row.items()}
                         for row in ret["rows"]]                  # a list / map cell shown as text
                if len(cells) == 1:                               # one row: a timing board of its values
                    ui.board(cells[0])
                else:
                    st.dataframe(pd.DataFrame(cells), hide_index=True)
                if t.get("graph") and t["graph"]["nodes"]:        # ... the nodes it was computed over: an extra,
                    with st.expander("Where this value comes from (the nodes it was computed over)",   # folded
                                     icon=":material/hub:"):
                        st.caption("The value above was computed by the query (a count or a total), so it is not "
                                   "a node itself. These are the nodes and links it was computed over.")
                        graph_views(t, i)
            elif t.get("graph") and t["graph"]["nodes"]:
                graph_views(t, i)
            elif ret["rows"]:
                st.caption("No subgraph to draw for these rows: see Results.")
            else:
                st.caption("No rows returned.")
        with q_tab:
            st.code(ret["cypher"], language="cypher")
            st.json(ret["params"])                             # every $parameter the query reads (null = not used)
            if ret.get("fixed_params"):                        # the conventions' constants, also passed as $params
                st.caption("Fixed parameters (the same for every question): non-starters, home countries, "
                           "the 60 s pit-stop cap")
                st.json(ret["fixed_params"], expanded=False)
        with r_tab:
            if ret["rows"]:
                df = pd.DataFrame(ret["rows"])
                st.dataframe(df, hide_index=True)
                with st.expander("Raw JSON", icon=":material/data_object:"):
                    st.json(ret["rows"])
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
        ui.tags([("note", x) for x in r["notes"]]
                + [("from cache", f"{k} = {v}") for k, v in t["cache"].items()])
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
        for col, slot, rec in zip(st.columns(2, gap="large"), "AB", t["answers"]):
            card = col.container(border=True)
            if rec["error"]:
                card.error("API connection error")
            meta = "no rows returned: fixed answer, the model was not asked" if rec.get("no_rows") else \
                "" if rec["error"] or rec.get("latency_s") is None else (
                f"{rec['latency_s']:.1f} s · {rec['prompt_tokens'] or 0:,} tokens in · {rec['completion_tokens'] or 0:,} out")
            ctx = "" if rec.get("no_rows") else \
                (rec.get("prompt") or [{}])[-1].get("content", "")    # what the model was given: rows + notes
            ui.answer_card(slot, rec["model"], rec["answer"], ctx, meta, card)
        if last and any(x["error"] for x in t["answers"]):
            if st.button("Try the models again", icon=":material/refresh:", key=f"retry{i}",
                         help="Asks the model(s) that failed again, on the same question and the same rows"):
                ss.retry = True
                st.rerun()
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
        sb.caption("Both models failed on the last question: answers come from the retrieved rows until you press "
                   "\"Try the models again\" or change Model A or B.")
    if sb.button("New conversation", width="stretch"):
        reset()
    sidebar_cache(sb)
    if ss.pop("retry", False) and ss.turns and "answers" in ss.turns[-1]:
        with st.status("Pit wall: asking the models again ...", expanded=False):
            retry(few)
        st.rerun()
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
        if k in FILLABLE:                         # no previous race / new team in the graph: "unknown" ticked
            ss[f"unk_{k}"] = "features" in ff and v is None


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
    label = label[:1].upper() + label[1:]
    ss.setdefault(f"in_{k}", False if k == "pit_lane" else None)
    if k == "pit_lane":
        v = float(col.checkbox(label, key=f"in_{k}", help=help_))
    elif k in WHOLE:                                    # whole numbers; the model gets float / log(1 + starts)
        name, rng, to_model = WHOLE[k]
        n = col.number_input(f"{label} ({name})", int(rng["min"]), int(rng["max"]), step=1, key=f"in_{k}",
                             help=f"{help_}; whole number {int(rng['min'])}-{int(rng['max'])}")
        v = None if n is None else float(to_model(n))
    else:
        unk = k in FILLABLE and ss.get(f"unk_{k}", False)
        v = col.number_input(f"{label} ({unit})", float(RANGES[k]["min"]), float(RANGES[k]["max"]),
                             step=1.0 if k == "grid_eff" else 0.05, key=f"in_{k}", help=help_, disabled=unk)
        if k in FILLABLE:                         # brief 4a: an empty rate is refused unless marked unknown
            col.checkbox("unknown (first race)" if k == "drv_pod_20" else "unknown (new team)", key=f"unk_{k}",
                         help="No previous race to compute it from: the model fills it in, as in Milestone 1")
            if unk:
                col.caption(":gray[unknown: filled in by the model]")
                return None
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
    try:
        drivers, races = choices()
        if ss.pred.get("case") and "ff" not in ss.pred:
            load(ss.pred["case"])
    except GRAPH_ERRORS:                             # Neo4j down: a message, not a traceback (S5-03)
        st.warning(GRAPH_DOWN)
        return
    ff = ss.pred.get("ff")
    if ss.turns and st.sidebar.button("← Back to chat", width="stretch"):
        ss.goto = "Chat"
        st.rerun()
    a, b, c = st.columns([2, 3, 1], vertical_alignment="bottom")
    d = a.selectbox("Driver", [None, *drivers], key="sel_driver", format_func=lambda k: drivers.get(k, "hypothetical"))
    r = b.selectbox("Race", [None, *races], key="sel_race", format_func=lambda k: races.get(k, "not given (manual)"))
    case = ss.pred.get("case") or {}
    if case and (d, r) != (case.get("driver"), case.get("race")):
        # the driver or race was changed but not loaded: the form no longer describes the race loaded before, so it
        # becomes a manual entry (the values stay, as the user's): no facts, no actual finish, no field check of that
        # race, and the old result goes. "Load from graph" fetches the new driver / race (S5-01)
        ss.pred, ff = {}, None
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
    left, right = st.columns([2, 3], gap="medium")   # the start (grid, pit lane) | the driver's and team's form
    with left.container(border=True):
        st.markdown('<span class="slant">Lights out</span> &nbsp;**Where the car starts**', unsafe_allow_html=True)
        a, b = st.columns([3, 2], vertical_alignment="center")
        row["grid_eff"], row["pit_lane"] = field(a, "grid_eff", ff, errors), field(b, "pit_lane", ff, errors)
    with right.container(border=True):
        st.markdown('<span class="slant">Form guide</span> &nbsp;**Driver and team coming into the race**',
                    unsafe_allow_html=True)
        for col, k in zip(st.columns(3), ["drv_pod_20", "team_pod_3", "log_prior_starts"]):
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
    if st.button("Predict", type="primary", icon=":material/sports_score:", width="stretch"):
        fld = ff["field"] if ff else None
        unknown = {k for k in FILLABLE if ss.get(f"unk_{k}")}
        ok, msgs = validate(row, fld, unknown)
        if not ok:                                   # refused: no probability; messages under the fields
            ss.pred |= {"out": None, "errors": msgs}
            st.rerun()
        ss.pred["errors"] = []
        with st.spinner("Strategy room: scoring with the Milestone 1 model, then explaining ..."):
            ex = predict_and_explain(row, fld, unknown)
            src = {k: ff["source"][k] if ff and row[k] == ff["features"][k] else "user" for k in FEATURES}
            f2 = {**(ff or {"race": None, "team": None, "driver": None, "field": None}), "features": row, "source": src}
            try:                                     # the pre-race facts and the actual finish come from the graph
                ss.pred["out"] = (ex, explain_row(f2, ex, context(f2, ex), model, few, budget=APP_BUDGET), actual(ff))
            except GRAPH_ERRORS:
                st.warning(GRAPH_DOWN)
                return
    if ss.pred.get("out"):
        results(*ss.pred["out"], drivers.get(d) or "A hypothetical driver", races.get(r))


SHORT = {"grid_eff": "Starting grid position", "pit_lane": "Pit-lane start", "drv_pod_20": "Driver's recent form",
         "team_pod_3": "Team's recent form", "log_prior_starts": "Driver's experience",
         "drv_pod_20 (filled)": "Driver's form was missing", "team_pod_3 (filled)": "Team's form was missing"}


def value_words(c, ex):
    """what this input is for this car, in words (the value the model used, after filling a missing one)"""
    k, v = c["feature"], c["value"]
    filled = k in ex["filled"]
    if k == "grid_eff":
        return f"starts P{int(v + 0.5)}" if v == int(v) else f"about P{int(v + 0.5)} (estimated: no grid given)"
    if k == "pit_lane":
        return "starts from the pit lane" if v else "starts from the grid, not the pit lane"
    if k == "drv_pod_20":
        return f"podium in {v:.0%} of the driver's last 20 races" + (" (unknown: filled in by the model)" if filled else "")
    if k == "team_pod_3":
        return f"podium with {v:.0%} of its cars in the last 3 races" + (" (unknown: filled in by the model)" if filled else "")
    if k == "log_prior_starts":
        n = round(np.expm1(v))
        return "first start" if n == 0 else f"{n} previous start{'s' if n != 1 else ''}"
    return "yes: the model filled it in" if v else "no"


def subject(c, ex):
    """the start of a plain sentence about one input: "Starting around 14th" + " lowered the chance ..." """
    k, v = c["feature"], c["value"]
    if k == "grid_eff":
        n = int(v + 0.5)
        return f"starting {ordinal(n)} on the grid" if v == int(v) else f"starting around {ordinal(n)} (a guess: no grid given)"
    if k == "pit_lane":
        return "starting from the pit lane" if v else "starting from the grid rather than the pit lane"
    if k == "drv_pod_20":
        return (f"a podium in {v:.0%} of the driver's last 20 races" if k not in ex["filled"]
                else f"an unknown recent record (the model assumed {v:.0%} podiums)")
    if k == "team_pod_3":
        return (f"the team putting {v:.0%} of its cars on the podium in the last 3 races" if k not in ex["filled"]
                else f"an unknown team record (the model assumed {v:.0%})")
    if k == "log_prior_starts":
        n = round(np.expm1(v))
        return "this being the driver's first race" if n == 0 else f"having {n} previous race{'s' if n != 1 else ''}"
    return "the driver's record being unknown" if "drv" in k else "the team's record being unknown"


MODEL_CARD = """
| | |
|---|---|
| Model | Milestone 1 final model: logistic regression with z-score scaling (`artifacts/podium_model.joblib`) |
| Training data | 1950–2021, cars on the grid only |
| Inputs | 5 pre-race inputs + 2 "(filled)" missing-data markers; empty form rates filled by MICE |
| Threshold | 0.334 (best F1 on validation in Milestone 1) |
| Test 2022–2024 | PR-AUC 0.7093 · ROC-AUC 0.9338 · F1 0.6652 |
| SHAP | permutation explainer, independent masker on 100 background rows, seed 0 |
| LIME | LimeTabularExplainer on the training matrix, discretised, random_state 42 |
"""


def analyst(ex, rec, shown):
    """SHAP / LIME for an analyst: every number. Base, threshold, margin; a SHAP waterfall, this car against what the
    model relies on overall, LIME with its rules and the rank comparison, the inputs and where they came from, and the
    model card with the exact context the language model was given"""
    p, th, base, a = ex["probability"], ex["threshold"], ex["base"], ex["agreement"]
    ff = rec.get("features") or {}
    c = st.columns(2) + st.columns(2)
    c[0].metric("Base value", f"{base:.1%}", help="SHAP expected value: the average prediction on the background rows")
    c[1].metric("Probability", f"{p:.1%}")
    c[2].metric("Threshold", f"{th:.1%}")
    c[3].metric("Margin", f"{100 * (p - th):+.1f} pp", help="probability minus threshold, in percentage points")

    tabs = st.tabs(["SHAP waterfall", "LIME", "Inputs", "Model & context"])
    with tabs[0]:
        st.altair_chart(ui.waterfall([(x["label"], x["shap"]) for x in shown], base, p, th), width="stretch")
        st.caption(f"Base {base:.4f} + Σ SHAP {sum(x['shap'] for x in ex['contributions']):+.4f} = {p:.4f} "
                   "(additive by construction). Blue raised the probability, orange lowered it.")
    with tabs[1]:
        left, right = st.columns([3, 2], gap="large")
        left.altair_chart(ui.bars({x["label"]: x["lime"] for x in shown}, "LIME weights towards a podium (no unit)", 3),
                          width="stretch")
        rank_s = {x["feature"]: i + 1 for i, x in enumerate(sorted(shown, key=lambda x: -abs(x["shap"])))}
        rank_l = {x["feature"]: i + 1 for i, x in enumerate(sorted(shown, key=lambda x: -abs(x["lime"])))}
        right.dataframe(pd.DataFrame([{"input": x["label"], "SHAP rank": rank_s[x["feature"]],
                                       "LIME rank": rank_l[x["feature"]]} for x in shown]), hide_index=True)
        right.metric("Spearman rank agreement", f"{a['spearman']:.2f}")
        right.metric("Same top-2 inputs", "yes" if a["top2"] else "no")
        st.dataframe(pd.DataFrame([{"input": x["feature"], "LIME rule (this car's bracket)": x["rule"],
                                    "LIME weight": round(x["lime"], 4)} for x in ex["contributions"]]),
                     hide_index=True)
    with tabs[2]:
        src = ff.get("source", {})
        st.dataframe(pd.DataFrame([{"input": x["feature"], "meaning": x["label"], "value used": round(x["value"], 4),
                                    "in words": value_words(x, ex), "source": src.get(x["feature"].replace(" (filled)", ""), ""),
                                    "SHAP (pp)": round(100 * x["shap"], 2), "LIME weight": round(x["lime"], 4)}
                                   for x in ex["contributions"]]), hide_index=True)
        st.caption("source: graph = computed from races before this one · default = not given, estimated by the "
                   "model · user = typed in the form. Filled inputs: " + (", ".join(ex["filled"]) or "none") + ".")
        ctx = (rec.get("prompt") or [{}])[-1].get("content", "")
        facts = next((l.split(":", 1)[1].strip() for l in ctx.splitlines() if l.startswith("PRE-RACE FACTS")), "")
        if facts:
            st.markdown("**Pre-race facts from the knowledge graph** (background for the explanation, not model inputs)")
            st.info(facts)
    with tabs[3]:
        st.markdown(MODEL_CARD)
        ctx = (rec.get("prompt") or [{}])[-1].get("content", "")
        if ctx:
            st.markdown("**The exact context the language model was given**")
            st.code(ctx, language="text")


def results(ex, rec, fin, who, race):
    p, th, base = ex["probability"], ex["threshold"], ex["base"]
    shown = [x for x in ex["contributions"] if "(filled)" not in x["feature"] or round(100 * x["shap"], 1)]
    place = fin.split(" (")[0]
    place = {"R": "Retired", "D": "Disqualified", "N": "Not classified", "W": "Withdrew", "F": "Did not qualify",
             "E": "Excluded"}.get(place, place)
    right = None if "podium)" not in fin else (("(podium)" in fin) == (ex["prediction"] == "podium"))
    st.divider()
    ui.verdict(p, th, ex["prediction"], f"{who}" + (f" · {race}" if race else ""),
               (f"P{place}" if place.isdigit() else place) if "podium)" in fin else (fin if race else None), right)

    # brief 5, prediction view 3: the local explanation plot (SHAP or LIME) BESIDE the language-model explanation
    plot, words = st.columns([3, 2], gap="large")
    with words:
        ui.section("In words", "What the model sees",
                   "Written by a language model from the SHAP / LIME numbers beside it, and nothing else.")
        with st.container(border=True):
            if rec.get("error"):
                st.error("API connection error")
            ui.tags([("explained by", rec["model"])])
            st.write(rec["answer"])
    with plot:
        st.markdown('<div class="sec-title"><span class="slant">SHAP · LIME</span><h3>What moved the estimate</h3>'
                    '</div>', unsafe_allow_html=True)
        reader = st.segmented_control("Explain for", ["Plain", "Analyst"], default="Plain", key="reader",
                                      help="Plain: sentences and a chance meter, no statistics needed. Analyst: every "
                                      "SHAP and LIME number, chart and table.")
        if reader == "Analyst":
            return analyst(ex, rec, shown)
        lead = max(shown, key=lambda x: abs(x["shap"]))
        name = who if who != "A hypothetical driver" else "this car"
        t1, t2, t3 = st.tabs([":material/leaderboard: Why this chance? (SHAP)", ":material/science: A second check (LIME)",
                              ":material/help: How to read this"])
        with t1:
            down_up = "pulled it down" if lead["shap"] < 0 else "pushed it up"
            ui.section("SHAP", "Why this chance?",
                       f"The model starts from a typical car (<b>{base:.1%}</b>) and looks at one thing at a time. "
                       f"Each thing makes a podium more likely (▲ blue) or less likely (▼ orange). Read it top to bottom: "
                       f"the last row is {html.escape(name)}'s chance. What {down_up} most: "
                       f"<b>{SHORT[lead['feature']].lower()}</b>.")
            ui.tower([(SHORT[c["feature"]], value_words(c, ex), subject(c, ex), c["shap"]) for c in shown],
                     base, p, th, name)
            after = base + lead["shap"] if lead is shown[0] else None
            example = (f" ({base:.1%} → {after:.1%} is {abs(100 * lead['shap']):.1f} points)" if after is not None else "")
            st.caption(f"\"Points\" here means percentage points of chance{example}, not championship "
                       "points. The model finds patterns, not causes: starting near the front does not win you a podium, "
                       "it is just where podium finishers usually start.")
        with t2:
            rules = sorted([c for c in shown if c["rule"]], key=lambda c: -abs(c["lime"]))
            ui.section("LIME", "A second check, as simple rules",
                       "A different method asks the model about thousands of made-up cars that look like this one, and "
                       "writes down simple rules that describe its answers. Every rule below is true for this car. "
                       "The bar shows how much the rule matters, compared with the most important one.")
            ui.lime_rules([(c["rule"], value_words(c, ex), c["lime"]) for c in rules])
            agree = f"rank agreement {ex['agreement']['spearman']:.2f} out of 1"
            top_s = [SHORT[c["feature"]].lower() for c in sorted(shown, key=lambda c: -abs(c["shap"]))[:2]]
            top_l = [SHORT[c["feature"]].lower() for c in rules[:2]]
            if ex["agreement"]["top2"]:
                ui.callout(f"✓ <b>Both checks agree</b>: {top_s[0]} and {top_s[1]} matter most for this car. "
                           f"When two different methods say the same thing, you can trust the picture more. <small>({agree})</small>")
            else:
                ui.callout(f"! <b>The two checks do not fully agree.</b> The first one picks {' and '.join(top_s)}; this "
                           f"one picks {' and '.join(top_l)}. Go with the first one (\"Why this chance?\"): its numbers "
                           f"add up exactly to the final chance, these rules only describe it roughly. <small>({agree})</small>", ok=False)
        with t3:
            st.markdown(
                f"""
    **What is this number?** The Milestone 1 model gives {html.escape(name)} a **{p:.1%}** chance ({ui.odds(p)}) of
    finishing in the top 3. It says "podium" once the chance reaches **{th:.1%}** ({ui.odds(th)}). That line was picked
    on the 2014–2019 seasons as the best balance between missed podiums and false alarms, which is why it is well under 50%.

    **Why this chance? (SHAP)** Think of it as a bank balance. Every car starts with the same {base:.1%}. Each input then
    pays in (▲ blue) or takes out (▼ orange) some chance. After the last input you have the final chance. The amounts
    always add up exactly, so nothing is hidden.

    **A second check (LIME)** works differently. It invents thousands of cars just like this one but slightly changed
    (a few places further back, a better podium record...), asks the model about each, and sums up what it saw as a few
    simple rules such as "cars that start in the top 6 are much more likely to get a podium". It gives no exact amounts,
    only which rules matter more.

    **What it is not.** These are patterns the model learned from races between 1950 and 2021, not causes. The model only
    knows these five inputs: no weather, no car upgrades, no crashes, no strategy. In 2022–2024 the starting position was,
    by far, what it relied on most.""")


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
