"""App tests with Streamlit's AppTest (needs Neo4j; the Groq keys are optional).  python Milestone3/test_app.py"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent / "app.py")


def test_single_node_answer():
    """driver profile (pf_bio): the subgraph is one Driver node, no edges; the trace renders without a crash"""
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.chat_input[0].set_value("Tell me about Lewis Hamilton").run()
    turn = at.session_state.turns[-1]
    assert not at.exception, [e.value for e in at.exception]
    assert turn["r"]["intent"] == "driver_profile", turn["r"]["intent"]
    g = turn["graph"]
    assert len(g["nodes"]) == 1 and not g["edges"] and not g["statements"], g
    assert any(c.value == "Subgraph: 1 nodes" for c in at.caption)
    assert len(at.expander) == 1


if __name__ == "__main__":
    test_single_node_answer()
    print("test_single_node_answer passed")
