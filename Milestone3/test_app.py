"""App tests with Streamlit's AppTest (needs Neo4j).
  python Milestone3/test_app.py                               # single-node trace + prediction view + experience range
                                                              # (needs a working Groq key: see test_single_node_answer)
  GROQ_KEYS=none python Milestone3/test_app.py api_failure prediction_nokey   # no working key: fallback wording + error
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
    assert any(c.value == "Subgraph: 1 nodes" for c in at.caption)
    assert [e.label for e in at.expander].count("Retrieval trace") == 1, [e.label for e in at.expander]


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
    m = {x.label: x.value for x in at.metric}
    assert set(m) == {"Podium probability", "Predicted", "Actual finish"}, m
    assert m["Predicted"] in ("podium", "no podium") and m["Actual finish"].endswith("podium)"), m
    ex, rec, fin = at.session_state.pred["out"]
    assert rec["answer"], rec
    assert len(at.tabs) == 2, [t.label for t in at.tabs]                       # SHAP and LIME
    print(m, "|", rec["model"], "|", rec["answer"][:120])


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


if __name__ == "__main__":
    tests = {"single": test_single_node_answer, "api_failure": test_api_failure, "prediction": test_prediction_view,
             "prediction_nokey": test_prediction_nokey, "experience": test_experience_range}
    for name in sys.argv[1:] or ["single", "prediction", "experience"]:
        tests[name]()
        print(f"{tests[name].__name__} passed")
