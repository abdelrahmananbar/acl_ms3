"""Multi-turn tests of the entity cache (brief 1.b). Runs offline with the rule classifier.

  python test_session.py          # prints every turn and checks the expected intent / slots / action
"""
import rule_classifier
from session import Session

# (message, expected action, expected intent, expected slot labels (subset), slot labels that must be absent)
CONVERSATIONS = {
    "brief follow-ups": [
        ("How many podiums did Leclerc get in 2022?", "answer", "driver_performance", {"driver": "Charles Leclerc", "season": "2022"}, []),
        ("And in 2020?", "answer", "driver_performance", {"driver": "Charles Leclerc", "season": "2020"}, []),
        ("What about Norris?", "answer", "driver_performance", {"driver": "Lando Norris", "season": "2020"}, []),
        ("2021?", "answer", "driver_performance", {"driver": "Lando Norris", "season": "2021"}, []),
        ("How many points did he score in 2019?", "answer", "driver_performance", {"driver": "Lando Norris", "season": "2019"}, []),
        ("What is the capital of France?", "refuse", None, {}, []),
        ("And in 2018?", "answer", "driver_performance", {"driver": "Lando Norris", "season": "2018"}, []),
    ],
    "ambiguous name": [
        ("How many wins did Schumacher get in 2002?", "clarify", "driver_performance", {"season": "2002"}, ["driver"]),
        ("Michael", "answer", "driver_performance", {"driver": "Michael Schumacher", "season": "2002"}, []),
        ("What about Ralf?", "answer", "driver_performance", {"driver": "Ralf Schumacher", "season": "2002"}, []),
    ],
    "narrowed to one -> confirm": [
        ("Hill wins in 1996", "clarify", "driver_performance", {"season": "1996"}, ["driver"]),
        ("yes", "answer", "driver_performance", {"driver": "Damon Hill", "season": "1996"}, []),
    ],
    "missing slot": [
        ("Who drove for Haas?", "clarify", "constructor_performance", {"constructor": "Haas F1 Team"}, ["season"]),
        ("2019", "answer", "constructor_performance", {"constructor": "Haas F1 Team", "season": "2019"}, []),
        ("And 2023?", "answer", "constructor_performance", {"constructor": "Haas F1 Team", "season": "2023"}, []),
    ],
    "race follow-ups": [
        ("Who won the 2019 German Grand Prix?", "answer", "race_circuit_facts", {"race_id": "2019 German Grand Prix"}, []),
        ("And in 2018?", "answer", "race_circuit_facts", {"race_id": "2018 German Grand Prix"}, []),
        ("Who was on pole there?", "answer", "qualifying_grid", {"race_id": "2018 German Grand Prix"}, []),
    ],
    "head to head": [
        ("Compare Hamilton and Rosberg's points in 2016", "clarify", "head_to_head", {}, ["driver", "driver2"]),
        ("yes", "answer", "head_to_head", {"driver": "Lewis Hamilton", "driver2": "Nico Rosberg", "season": "2016"}, []),
        ("and 2015?", "answer", "head_to_head", {"driver": "Lewis Hamilton", "season": "2015"}, []),
        ("what about Bottas?", "answer", "head_to_head", {"driver": "Lewis Hamilton", "driver2": "Valtteri Bottas"}, []),
    ],
    "team then pronoun": [
        ("How many points did McLaren score in 2023?", "answer", "constructor_performance", {"constructor": "McLaren", "season": "2023"}, []),
        ("Who drove for them that season?", "answer", "constructor_performance", {"constructor": "McLaren", "season": "2023"}, []),
    ],
    "prediction": [
        ("Predict Norris at the 2024 Miami Grand Prix from P3", "predict", "podium_prediction",
         {"driver": "Lando Norris", "race_id": "2024 Miami Grand Prix", "grid": "3"}, []),
        ("what if he starts from the pit lane?", "predict", "podium_prediction", {"driver": "Lando Norris", "pit_lane": "True"}, []),
    ],
}


def run():
    failures = 0
    for name, turns in CONVERSATIONS.items():
        s = Session(rule_classifier.classify)
        print(f"\n=== {name}")
        for msg, action, intent, want, absent in turns:
            r = s.handle(msg)
            ok = r["action"] == action and (intent is None or r["intent"] == intent) and \
                all(r["slots"].get(k) == v for k, v in want.items()) and all(k not in r["slots"] for k in absent)
            failures += not ok
            shown = r["message"] if r["action"] in ("clarify", "refuse", "rephrase") else f"{r['intent']} / {r['qtype']}"
            print(f"{'ok ' if ok else 'XX '} user: {msg}\n      -> {r['action']}: {shown}\n         slots {r['slots']}"
                  + ("" if ok else f"\n         expected {action} {intent} {want}\n         trace {r['trace']}"))
        print(f"   cache: {s.snapshot()}")
    print(f"\n{failures} failing turn(s)")
    return failures


if __name__ == "__main__":
    raise SystemExit(run())
