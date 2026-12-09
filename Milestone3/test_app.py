"""App tests with Streamlit's AppTest (needs Neo4j).
  python Milestone3/test_app.py                               # single-node trace + prediction view + experience range
                                                              # (needs a working Groq key: see test_single_node_answer)
  GROQ_KEYS=none python Milestone3/test_app.py api_failure prediction_nokey   # no working key: fallback wording + error
  python Milestone3/test_app.py no_rows graph_down             # no rows -> fixed "no data" answer; Neo4j down -> message
  python Milestone3/test_app.py unknown                        # empty form rate refused unless marked "unknown"
  python Milestone3/test_app.py manual_after_chat retry prediction_down   # S5-01, S5-02, S5-03
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent / "app.py")


def test_single_node_answer():
    """driver profile (pf_bio): the subgraph is one Driver node, no edges; the trace renders without a crash.
    Needs a working Groq key: the deployed LLM classifier reads "Tell me about ..." as driver_profile, while the rules
    fallback (no key) reads it as driver_performance (career totals)."""
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.chat_input[0].set_value("Tell me about Lewis Hamilton").run()
    turn = at.session_state.turns[-1]
    assert not at.exception, [e.value for e in at.exception]
    assert turn["r"]["intent"] == "driver_profile", turn["r"]["intent"]
    g = turn["graph"]
    assert len(g["nodes"]) == 1 and not g["edges"] and not g["statements"], g
    assert any(c.value == "Subgraph: all 1 nodes" for c in at.caption)
    assert sum(e.label.startswith("Retrieval trace") for e in at.expander) == 1, [e.label for e in at.expander]


def test_api_failure():
    """brief 5.2: with no working key both columns still show the wording taken from the retrieved rows, and the
    failure is reported only as "API connection error". Run with GROQ_KEYS=none (no key matches)."""
    sys.path[:0] = [str(Path(APP).parent / "llm")]
    from answer import fallback_answer
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.chat_input[0].set_value("How many wins did Max Verstappen have in 2021?").run()
    assert not at.exception, [e.value for e in at.exception]
    turn = at.session_state.turns[-1]
    assert turn["r"]["action"] == "answer", turn["r"]["action"]
    rows = turn["ret"]["rows"]
    assert rows, "no rows retrieved"
    for rec in turn["answers"]:
        assert rec["error"], rec
        assert rec["answer"] == fallback_answer(turn["q"], rows), rec["answer"]
    assert [e.value for e in at.error] == ["API connection error"] * 2, [e.value for e in at.error]


def test_prediction_view():
    """brief 5, prediction view: the chat opens it with the fields pre-filled; Predict shows the probability, the
    class, the actual finish, the SHAP / LIME plot and the language-model explanation (1 API call)"""
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    at.chat_input[0].set_value("Will Lando Norris get a podium at the 2023 Monaco Grand Prix?").run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state.view == "Prediction", at.session_state.view
    assert at.session_state.in_grid_eff is not None, "grid not pre-filled"
    assert any("default" in c.value for c in at.caption), "no grey default marker"
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception, [e.value for e in at.exception]
    ex, rec, fin = at.session_state.pred["out"]
    assert ex["prediction"] in ("podium", "no podium") and fin.endswith("podium)"), (ex["prediction"], fin)
    assert rec["answer"], rec
    assert all(c["rule"] for c in ex["contributions"]), ex["contributions"]   # every input has a LIME rule in words
    html = " ".join(m.value for m in at.markdown)
    assert "Podium chance" in html and 'class="tower"' in html, "verdict card or SHAP timing tower missing"
    assert len(at.tabs) == 3, [t.label for t in at.tabs]                       # SHAP, LIME, how to read
    print(f"{ex['probability']:.1%} {ex['prediction']} | {fin} | {rec['model']} | {rec['answer'][:120]}")
    at.session_state["reader"] = "Analyst"                                   # the analyst view of the same result
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    m = {x.label: x.value for x in at.metric}
    assert {"Base value", "Probability", "Threshold", "Margin"} <= set(m), m
    assert "Podium chance" in " ".join(x.value for x in at.markdown), "the verdict card must stay in Analyst"
    assert [t.label for t in at.tabs][-4:] == ["SHAP waterfall", "LIME", "Inputs", "Model & context"],         [t.label for t in at.tabs]
    assert any("SHAP (pp)" in d.value.columns for d in at.dataframe), "no SHAP / LIME table"
    assert any("CONTRIBUTIONS" in c.value for c in at.code), "the language model's context is not shown"


def test_prediction_nokey():
    """brief 3a / 5.2 in the prediction view: when the language-model call fails, the explanation falls back to a
    direct reading of the model's numbers (it used to be None) and the failure shows only "API connection error".
    Run with GROQ_KEYS=none."""
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    at.chat_input[0].set_value("Will Lando Norris get a podium at the 2023 Monaco Grand Prix?").run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception, [e.value for e in at.exception]
    ex, rec, fin = at.session_state.pred["out"]
    assert rec["error"] and rec["llm_answer"] is None, rec
    assert rec["answer"] and rec["answer"].startswith("Model estimate:"), rec["answer"]
    assert [e.value for e in at.error] == ["API connection error"], [e.value for e in at.error]


def test_experience_range():
    """a driver with more previous starts than the training seasons had (Alonso, 403 before the 2024 Abu Dhabi GP)
    keeps his real value from the graph to the model: the form used to cap it at 350 and Streamlit reset it to 0"""
    import math
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    at.chat_input[0].set_value("Predict Alonso at the 2024 Abu Dhabi Grand Prix from P10").run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state.in_log_prior_starts == 403, at.session_state.in_log_prior_starts
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception, [e.value for e in at.exception]
    ex, rec, fin = at.session_state.pred["out"]
    sent = rec["features"]["features"]["log_prior_starts"]
    assert abs(sent - math.log1p(403)) < 1e-9 and rec["features"]["source"]["log_prior_starts"] == "graph", rec["features"]


def check_graph(g, cap):
    """brief 5.3: a drawable graph with a node table, an edge table and relationship statements that match"""
    ids = {n["id"] for n in g["nodes"]}
    assert g["nodes"] and len(g["nodes"]) <= cap, (len(g["nodes"]), cap)
    assert all(e["_s"] in ids and e["_e"] in ids for e in g["edges"]), "an edge points outside the drawn nodes"
    assert sum(g["statements"].values()) == len(g["edges"]), (g["statements"], len(g["edges"]))
    assert all(s.startswith("(") and ")-[:" in s and "]->(" in s for s in g["statements"]), g["statements"]
    assert any(n["answer"] for n in g["nodes"]), "no node holds a value of the answer"


def test_subgraph_and_full_graph():
    """the two graph views of one question (Ferrari's 2019 drivers: 67 nodes in all). The answer subgraph keeps 40
    nodes; the full graph keeps every node the template matched (up to FULL_CAP); both are valid graphs, and every
    node of the subgraph is also in the full graph"""
    sys.path[:0] = [str(Path(APP).parent / d) for d in ("intent", "graph", "llm")]
    import rule_classifier
    from session import Session
    from subgraph import CAP, FULL_CAP, FULL_PATHS, graphical, subgraph
    from templates import retrieve
    r = Session(rule_classifier.classify).handle("Who drove for Ferrari in 2019?")
    ret = retrieve(r["qtype"], r["params"])
    assert graphical(ret["rows"], r["qtype"]), r["qtype"]
    sub = subgraph(r["qtype"], r["params"], ret["rows"])
    full = subgraph(r["qtype"], r["params"], ret["rows"], FULL_CAP, FULL_PATHS)
    check_graph(sub, CAP)
    check_graph(full, FULL_CAP)
    assert sub["total"] == full["total"] > CAP, (sub["total"], full["total"])
    import ui
    cap = ui.captions(full)
    assert any(" · P" in c for c in cap.values()), "results are not captioned as 'Surname · P<n>'"
    facts = [x for _, x in ui.sentences(full)]
    assert any(x.startswith("Charles Leclerc finished") and "for Ferrari at the" in x for x in facts), facts[:5]
    assert len(full["nodes"]) == min(full["total"], FULL_CAP) > len(sub["nodes"]), (len(full["nodes"]), len(sub["nodes"]))
    assert {n["id"] for n in sub["nodes"]} <= {n["id"] for n in full["nodes"]}, "subgraph node missing from full graph"
    print(f"subgraph {len(sub['nodes'])} nodes / {len(sub['edges'])} edges; full graph {len(full['nodes'])} / "
          f"{len(full['edges'])} of {full['total']}")


def test_graph_views_in_app():
    """the retrieval trace shows the answer subgraph first; switching to "Full graph" queries and draws the full graph
    with its own caption, legend, node table, edge table and relationship statements"""
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.chat_input[0].set_value("Who drove for Ferrari in 2019?").run()
    assert not at.exception, [e.value for e in at.exception]
    turn = at.session_state.turns[-1]
    assert turn["graph"] and "full" not in turn, "subgraph missing, or the full graph was queried before it was opened"
    caps = [c.value for c in at.caption]
    assert any(c.startswith("Subgraph: showing 40 of") for c in caps), caps
    html = " ".join(m.value for m in at.markdown)
    assert 'class="g-legend"' in html and "g-story" in html, "no node-type legend or summary in words"
    at.session_state["gv0"] = "Full graph"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    turn = at.session_state.turns[-1]
    full = turn["full"]
    from subgraph import FULL_CAP
    check_graph(full, FULL_CAP)
    caps = [c.value for c in at.caption]
    assert any(c == f"Full graph: all {len(full['nodes'])} nodes" or c.startswith("Full graph: showing") for c in caps), caps
    html = " ".join(m.value for m in at.markdown)
    assert 'class="written"' in html and "Charles Leclerc finished" in html, "no written version of the graph"
    assert len(at.dataframe) >= 3, len(at.dataframe)               # entities, nodes, edges
    assert any("-[:" in c.value for c in at.code), "no relationship statements"
    assert any("MATCH" in c.value and "$paths" in c.value for c in at.code), "the graph query is not shown"


def test_value_only_answer():
    """a computed value (a count) is shown as the value first (brief 5.3); the nodes it was computed over follow, under
    "Where this value comes from", with only names (not the count's digits) ringed"""
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.chat_input[0].set_value("How many podiums did Leclerc get in 2022?").run()
    assert not at.exception, [e.value for e in at.exception]
    turn = at.session_state.turns[-1]
    assert turn["value_only"], "a count was treated as graphical"
    g = turn["graph"]
    assert g and g["nodes"], "no graph behind the value"
    ringed = {n["name"] for n in g["nodes"] if n["answer"]}
    assert ringed and all(not x.isdigit() for x in ringed), ringed     # Charles Leclerc, 2022 season ... not "3"
    html = " ".join(m.value for m in at.markdown)
    assert 'class="board"' in html, "the value is not shown"
    assert "Where this value comes from" in [e.label for e in at.expander][-1] or any(
        e.label.startswith("Where this value comes from") for e in at.expander), "the graph behind the value is not folded"
    assert all(rec["model"] in html for rec in turn["answers"]), "an answer card lacks its full model id (brief 5.2)"


def trace_minimum(at, turn):
    """brief 5.3, the four things every in-domain answer's retrieval trace must show"""
    md = " ".join(m.value for m in at.markdown)
    r, ret = turn["r"], turn["ret"]
    assert f"`{r['intent']}`" in md, "1. the detected intent is not shown"
    ents = [d for d in at.dataframe if list(d.value.columns) == ["entity", "value"]]
    assert ents and set(ents[0].value["entity"]) == set(r["slots"]), "1. the extracted entities are not shown"
    codes = [c.value for c in at.code]
    assert ret["cypher"] in codes, "3. the Cypher query is not shown"
    assert at.json and any(j.value for j in at.json), "3. the parameters are not shown"
    raw = [d for d in at.dataframe if len(d.value) == len(ret["rows"]) and set(d.value.columns) == set(ret["rows"][0])]
    assert raw, "4. the raw results are not shown"
    return md, codes


def test_trace_minimum():
    """the brief's minimum, met for both kinds of answer, with every extra on top:
    a graphical answer shows the drawing, node table, edge table and relationship statements; a value (a count) shows
    the value, with the graph behind it folded away"""
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.chat_input[0].set_value("Who drove for Ferrari in 2019?").run()
    assert not at.exception, [e.value for e in at.exception]
    turn = at.session_state.turns[-1]
    md, codes = trace_minimum(at, turn)
    g = turn["graph"]
    assert not turn["value_only"] and g["nodes"], "2. a graphical answer has no subgraph"
    cols = [list(d.value.columns) for d in at.dataframe]
    assert ["label", "key", "name", "detail", "in answer"] in cols, "2. no node table"
    assert ["from", "relationship", "to"] in cols, "2. no edge table"
    assert any(all(x in c for x in g["statements"]) for c in codes), "2. no relationship statements"
    assert "(Result)-[:BY_DRIVER]->(Driver)" in g["statements"], g["statements"]
    tops = [e.label for e in at.expander]
    assert not any(x.startswith(("Written out", "The query that fetched")) for x in tops[:1]), tops

    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.chat_input[0].set_value("How many podiums did Leclerc get in 2022?").run()
    assert not at.exception, [e.value for e in at.exception]
    turn = at.session_state.turns[-1]
    md, _ = trace_minimum(at, turn)
    assert turn["value_only"] and 'class="board"' in md and ">11<" in md, "2. the value (11 podiums) is not shown"


def test_chat_requirements():
    """brief 5, chat view: (1) the history stays in one thread, clarifying questions included; (4) an out-of-domain
    question, or one the graph cannot answer, gets a refusal and no retrieval trace; (5) the entity cache is shown, and
    a follow-up ("And in 2020?") visibly uses the previous driver"""
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.chat_input[0].set_value("How many wins did Schumacher have in 2001?").run()        # 1. clarifying question
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state.turns[-1]["r"]["action"] == "clarify"
    assert {b.label for b in at.button} >= {"Michael Schumacher", "Ralf Schumacher"}, [b.label for b in at.button]
    next(b for b in at.button if b.label == "Michael Schumacher").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.chat_message) == 4, len(at.chat_message)       # question, clarification, reply, answer: one thread
    assert at.session_state.turns[-1]["r"]["action"] == "answer"

    for q in ("What is the capital of France?", "What was Lewis Hamilton's salary in 2020?"):   # 4. refusals
        n = len(at.expander)
        at.chat_input[0].set_value(q).run()
        assert not at.exception, [e.value for e in at.exception]
        t = at.session_state.turns[-1]
        assert t["r"]["action"] in ("refuse", "no_data", "rephrase") and "ret" not in t, (q, t["r"]["action"])
        assert not any(e.label.startswith("Retrieval trace") for e in at.expander[n:]), f"trace shown for {q!r}"

    at = AppTest.from_file(APP, default_timeout=300)                                         # 5. entity cache
    at.run()
    at.chat_input[0].set_value("How many podiums did Leclerc get in 2022?").run()
    at.chat_input[0].set_value("And in 2020?").run()
    assert not at.exception, [e.value for e in at.exception]
    t = at.session_state.turns[-1]
    assert t["cache"].get("driver") == "Charles Leclerc", t["cache"]
    assert "<b>from cache</b> driver = Charles Leclerc" in " ".join(m.value for m in at.markdown), "cache use not shown"
    side = " ".join(m.value for m in at.sidebar.markdown)
    assert "Charles Leclerc" in side and "2020" in side, "the entity cache is not in the sidebar"


def test_no_rows():
    """brief 2b: a template that returns no rows gets the fixed "no data" answer in both columns; the language model is
    not called (it cannot fill the gap), and nothing is reported as an API error"""
    import re
    sys.path[:0] = [str(Path(APP).parent / "llm")]
    from answer import NO_DATA
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.chat_input[0].set_value("Who set the fastest lap at the 1998 Monaco Grand Prix?").run()   # fastest laps: 2004+
    assert not at.exception, [e.value for e in at.exception]
    turn = at.session_state.turns[-1]
    assert turn["r"]["action"] == "answer" and turn["ret"]["rows"] == [], (turn["r"]["action"], turn.get("ret"))
    for rec in turn["answers"]:
        assert rec["no_rows"] and rec["llm_answer"] is None and not rec["error"], rec
        assert rec["answer"].startswith(NO_DATA), rec["answer"]
    assert not [e.value for e in at.error], [e.value for e in at.error]
    used = set(re.findall(r"\$(\w+)", turn["ret"]["cypher"]))           # brief 5.3: every parameter is shown
    assert used == set(turn["ret"]["params"]) | set(turn["ret"]["fixed_params"]), (used, turn["ret"]["params"])


def test_graph_down():
    """Neo4j unreachable after start-up: the question gets a message, not a traceback, and no retrieval trace"""
    sys.path[:0] = [str(Path(APP).parent / "graph")]
    import db
    from neo4j.exceptions import ServiceUnavailable
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    real = db.driver

    def down():
        raise ServiceUnavailable("test: Neo4j stopped")
    db.driver = down
    try:
        at.chat_input[0].set_value("How many podiums did Leclerc get in 2022?").run()
    finally:
        db.driver = real
    assert not at.exception, [e.value for e in at.exception]
    turn = at.session_state.turns[-1]
    assert turn["r"]["action"] == "graph_error" and "answers" not in turn, turn["r"]["action"]
    assert any("not reachable" in m.value for m in at.markdown), "no message shown"
    assert not any(e.label.startswith("Retrieval trace") for e in at.expander), "trace shown without a retrieval"


def test_prediction_unknown():
    """brief 4a: a missing value is refused. A form rate may be empty only when "unknown" is ticked (a debut: ticked
    for you from the graph); untick it and leave the rate empty, and Predict refuses with a message, no probability"""
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    at.chat_input[0].set_value("Predict Oscar Piastri at the 2023 Bahrain Grand Prix from P18").run()   # his debut
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state.view == "Prediction", at.session_state.view
    assert at.session_state.unk_drv_pod_20 is True, "a debut's empty driver rate is not marked unknown"
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception, [e.value for e in at.exception]
    ex, rec, fin = at.session_state.pred["out"]
    assert ex["ok"] and "drv_pod_20" in ex["filled"], ex
    at.session_state["unk_drv_pod_20"] = False                      # untick: the rate is now just missing
    at.session_state["in_drv_pod_20"] = None
    at.run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state.pred["out"] is None, "a missing rate still got a probability"
    errs = at.session_state.pred["errors"]
    assert any("tick 'unknown'" in m for m in errs), errs


def test_manual_after_chat():
    """S5-01: after a chat prediction, picking "hypothetical" / "not given" without loading makes the form a manual
    entry: no actual finish, no facts of the race loaded before, the old result gone"""
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    at.chat_input[0].set_value("Predict Norris at the 2024 Miami Grand Prix from P5").run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert at.session_state.pred["out"][2].endswith("podium)"), at.session_state.pred["out"][2]
    at.selectbox(key="sel_driver").set_value(None).run()
    at.selectbox(key="sel_race").set_value(None).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.session_state.pred.get("out"), "the old result is still shown"
    at.session_state["in_grid_eff"] = 2
    at.run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception, [e.value for e in at.exception]
    ex, rec, fin = at.session_state.pred["out"]
    ctx = (rec.get("prompt") or [{}])[-1].get("content", "")
    assert fin == "race not given", fin
    assert "Norris" not in ctx and "Miami" not in ctx, ctx[:300]


def test_retry_models():
    """S5-02: a failed call can be tried again on the same question and rows; a call that worked is kept"""
    sys.path[:0] = [str(Path(APP).parent / "llm")]
    import groq_client as G
    real = G.GroqPool.chat

    def fail(models):
        def chat(pool, model, messages, budget=None, **p):
            if model in models:
                raise G.GroqError("test: simulated failure")
            return real(pool, model, messages, budget=budget, **p)
        return chat
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    a, b = [s.value for s in at.sidebar.selectbox[:2]]
    G.GroqPool.chat = fail({a, b})
    try:
        at.chat_input[0].set_value("Who won the 2019 German Grand Prix?").run()
    finally:
        G.GroqPool.chat = real
    assert all(x["error"] for x in at.session_state.turns[-1]["answers"]), "the simulated failure did not happen"
    assert at.session_state.stopped == [a, b]
    n = len(at.session_state.turns)
    next(x for x in at.button if x.label == "Try the models again").click().run()
    assert not at.exception, [e.value for e in at.exception]
    t = at.session_state.turns[-1]
    assert len(at.session_state.turns) == n and not any(x["error"] for x in t["answers"]), [x["error"] for x in t["answers"]]
    assert at.session_state.stopped is None and not [e.value for e in at.error], [e.value for e in at.error]
    G.GroqPool.chat = fail({b})                                       # only B fails: A's answer is kept on retry
    try:
        at.chat_input[0].set_value("Who won the 2020 Turkish Grand Prix?").run()
    finally:
        G.GroqPool.chat = real
    kept = at.session_state.turns[-1]["answers"][0]
    next(x for x in at.button if x.label == "Try the models again").click().run()
    t = at.session_state.turns[-1]
    assert t["answers"][0] is kept or t["answers"][0] == kept, "the answer that worked was asked again"
    assert not t["answers"][1]["error"], t["answers"][1]["error"]


def test_prediction_graph_down():
    """S5-03: Neo4j unreachable while the prediction view loads a race: a message, not a traceback"""
    sys.path[:0] = [str(Path(APP).parent / "graph")]
    import db
    from neo4j.exceptions import ServiceUnavailable
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    real = db.driver

    def down():
        raise ServiceUnavailable("test: Neo4j stopped")
    db.driver = down
    try:
        at.chat_input[0].set_value("Predict Leclerc at the 2022 Bahrain Grand Prix from P1").run()
    finally:
        db.driver = real
    assert not at.exception, [e.value for e in at.exception]
    assert any("not reachable" in w.value for w in at.warning), [w.value for w in at.warning]


if __name__ == "__main__":
    tests = {"single": test_single_node_answer, "api_failure": test_api_failure, "prediction": test_prediction_view,
             "prediction_nokey": test_prediction_nokey, "experience": test_experience_range,
             "graphs": test_subgraph_and_full_graph, "graph_views": test_graph_views_in_app,
             "value_only": test_value_only_answer, "minimum": test_trace_minimum,
             "chat": test_chat_requirements, "no_rows": test_no_rows, "graph_down": test_graph_down,
             "unknown": test_prediction_unknown, "manual_after_chat": test_manual_after_chat,
             "retry": test_retry_models, "prediction_down": test_prediction_graph_down}
    for name in sys.argv[1:] or ["single", "prediction", "experience", "graphs", "graph_views", "value_only", "minimum", "chat",
                                 "no_rows", "graph_down"]:
        tests[name]()
        print(f"{tests[name].__name__} passed")
