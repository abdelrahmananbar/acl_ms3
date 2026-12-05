"""Multi-turn tests of the entity cache (brief 1.b). Runs offline with the rule classifier.

  python test_session.py          # prints every turn and checks the expected intent / slots / action
"""
import rule_classifier
from session import Session

# (message, expected action, expected intent, expected slot labels (subset), slot labels that must be absent
#  [, text the reply message or its notes must contain, or NO_NOTES])
NO_NOTES = "<no notes>"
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
    # ---- a name that is both a driver and a team: decided by context / intent / season, otherwise asked
    # (data: Williams team 1975-2024, Jonathan Williams 1967; Prost team 1997-2001, Alain Prost 1980-1993;
    #  McLaren team from 1966 (McLaren from 1968), Bruce McLaren 1958-1970; Embassy Hill 1975, Damon / Graham / Phil Hill)
    "shared name: only the team raced that season": [
        ("How many wins did Williams get in 1997?", "answer", "constructor_performance",
         {"constructor": "Williams", "season": "1997"}, ["driver"]),
    ],
    "shared name: no season -> ask, answer 'the team', follow-up and later question keep it": [
        ("How did Williams do?", "clarify", None, {}, ["constructor", "driver"],
         "Do you mean the team Williams or the driver Jonathan Williams?"),
        ("the team", "answer", "constructor_performance", {"constructor": "Williams"}, ["driver"]),
        ("And in 2020?", "answer", "constructor_performance", {"constructor": "Williams", "season": "2020"}, []),
        ("How many points did Williams score?", "answer", "constructor_performance", {"constructor": "Williams"}, ["driver"]),
    ],
    "shared name: answer with an option number": [
        ("How did Williams do?", "clarify", None, {}, ["constructor", "driver"]),
        ("2", "answer", "driver_performance", {"driver": "Jonathan Williams"}, ["constructor"]),
    ],
    "shared name: unrelated reply is a new message": [
        ("How did Williams do?", "clarify", None, {}, ["constructor", "driver"]),
        ("What is the capital of France?", "refuse", None, {}, []),
        ("How many podiums did Leclerc get in 2022?", "answer", "driver_performance", {"driver": "Charles Leclerc"}, []),
    ],
    "shared name: team words": [
        ("How reliable was Williams in 1990?", "answer", "constructor_performance",
         {"constructor": "Williams", "season": "1990"}, ["driver"]),
    ],
    "shared name: driver-only intent": [
        ("Did Prost beat Senna in 1988?", "clarify", "head_to_head", {"driver": "Alain Prost", "season": "1988"},
         ["constructor"], "Ayrton Senna"),                 # Senna is confirmed (two Sennas), Prost is not asked
        ("yes", "answer", "head_to_head", {"driver": "Alain Prost", "driver2": "Ayrton Senna"}, []),
    ],
    "shared name: only the team raced (driver retired)": [
        ("Prost results in 1998", "answer", "constructor_performance", {"constructor": "Prost", "season": "1998"}, ["driver"]),
    ],
    "shared name: both raced in the range -> ask, 'the team'": [
        ("Prost results in 1990s", "clarify", None, {"season_from": "1990", "season_to": "1999"}, ["constructor", "driver"],
         "Do you mean the team Prost or the driver Alain Prost?"),
        ("the team", "answer", "constructor_performance", {"constructor": "Prost", "season_from": "1990"}, ["driver"]),
    ],
    "shared name: both raced that season -> ask, answer with a full name": [
        ("How many points did McLaren score in 1968?", "clarify", None, {"season": "1968"}, ["constructor", "driver"],
         "Do you mean the team McLaren or the driver Bruce McLaren?"),
        ("Bruce McLaren", "answer", "driver_performance", {"driver": "Bruce McLaren", "season": "1968"}, ["constructor"]),
        ("And in 1969?", "answer", "driver_performance", {"driver": "Bruce McLaren", "season": "1969"}, []),
    ],
    "shared name: several drivers -> 'the driver' -> which one": [
        ("Hill career", "clarify", None, {}, ["constructor", "driver"],
         "the team Embassy Hill or the driver Damon Hill, Graham Hill or Phil Hill"),
        ("the driver", "clarify", "driver_performance", {}, ["driver"], "Which one do you mean?"),
        ("Graham", "answer", "driver_performance", {"driver": "Graham Hill"}, []),
    ],
    # ---- names / places that are not in the data: say so (not out of scope, not rephrase), cache untouched
    "no data: country without a circuit": [
        ("Which circuits are in Egypt?", "no_data", None, {}, [], "There are no Formula 1 circuits in Egypt in my data."),
    ],
    "not found: driver, pick a suggestion": [
        ("How many wins does Messi have?", "clarify", None, {}, [], "I couldn't find a driver called Messi."),
        ("Stirling Moss", "answer", "driver_performance", {"driver": "Stirling Moss"}, []),
    ],
    "not found: lower case and possessive (lower case needs the English word list, data/english_words.txt)": [
        ("how many wins does messi have", "clarify", None, {}, [], "I couldn't find a driver called Messi."),
        ("What about Messi's podiums in 2010?", "clarify", None, {}, [], "I couldn't find a driver called Messi."),
        ("the first one", "answer", "driver_performance", {"season": "2010"}, []),
    ],
    "typo the fixer corrects: answered with a note, no question": [
        ("Britsh GP 2019 winner", "answer", "race_circuit_facts", {"race_name": "British Grand Prix", "season": "2019"},
         [], 'Assuming "Britsh" means "British".'),
    ],
    "typo fixed into a team name, sentence-first: asked, not assumed": [
        ("Toyta 2005 points", "clarify", None, {}, [], "Did you mean Toyota?"),
        ("yes", "answer", "constructor_performance", {"constructor": "Toyota", "season": "2005"}, []),
    ],
    "'Please' fixed into the driver Pease: asked; 'no' reads the question without it": [
        ("Please tell me who won the 2020 Turkish GP", "clarify", None, {}, [], "Did you mean Al Pease?"),
        ("no", "answer", "race_circuit_facts", {"race_name": "Turkish Grand Prix", "season": "2020"}, []),
    ],
    "not found: Grand Prix": [
        ("Results of the Cairo Grand Prix", "clarify", None, {}, [], "There is no Cairo Grand Prix in my data."),
    ],
    "not found: team, declined": [
        ("Points of team Zeus in 2010", "clarify", None, {}, [], "I couldn't find a team called Zeus."),
        ("no", "no_data", None, {}, []),
    ],
    "not found, then out of scope: cache unchanged": [
        ("How many podiums did Leclerc get in 2022?", "answer", "driver_performance", {"driver": "Charles Leclerc"}, []),
        ("How many wins does Messi have?", "clarify", None, {}, []),
        ("What is the capital of France?", "refuse", None, {}, []),
        ("And in 2020?", "answer", "driver_performance", {"driver": "Charles Leclerc", "season": "2020"}, []),
    ],
    "no F1 signal stays out of scope": [
        ("who is Messi", "refuse", None, {}, []),
    ],
    # ---- typos: 1. the text_norm fixer corrected it -> answer + note; 2. close to a real name -> "Did you mean";
    # 3. nothing close -> not found + the closest names
    "level 1: fixed typo is answered with a note": [
        ("Britsh GP 2020 winner", "answer", "race_circuit_facts", {"race_id": "2020 British Grand Prix"}, [],
         'Assuming "Britsh" means "British".'),
        ("And in 2019?", "answer", "race_circuit_facts", {"race_id": "2019 British Grand Prix"}, [], NO_NOTES),
    ],
    "level 2: close to a real name -> did you mean -> yes": [
        ("Monako 2019", "clarify", None, {}, [], "Did you mean Circuit de Monaco"),
        ("yes", "answer", "race_circuit_facts", {"race_id": "2019 Monaco Grand Prix"}, []),
    ],
    "level 2: end of a real name -> did you mean -> yes": [
        ("Clerc wins in 2022", "clarify", None, {}, [], "Did you mean Charles Leclerc?"),
        ("yes", "answer", "driver_performance", {"driver": "Charles Leclerc", "season": "2022"}, []),
    ],
    "level 2: no -> the other closest names -> no": [
        ("Clerc wins in 2022", "clarify", None, {}, [], "Did you mean Charles Leclerc?"),
        ("no", "clarify", None, {}, [], "I couldn't find a driver called Clerc."),
        ("no", "no_data", None, {}, []),
    ],
    "level 3: not found, closest names ranked surname to surname": [
        ("how many wins does Messi have", "clarify", None, {}, [], "Felipe Massa"),
        ("Felipe Massa", "answer", "driver_performance", {"driver": "Felipe Massa"}, []),
    ],
    "no typo: no note, no question": [
        ("How many podiums did Leclerc get in 2022?", "answer", "driver_performance",
         {"driver": "Charles Leclerc", "season": "2022"}, [], NO_NOTES),
    ],
}


def run():
    failures = 0
    for name, turns in CONVERSATIONS.items():
        s = Session(rule_classifier.classify)
        print(f"\n=== {name}")
        for msg, action, intent, want, absent, *says in turns:
            r = s.handle(msg)
            ok = r["action"] == action and (intent is None or r["intent"] == intent) and \
                all(r["slots"].get(k) == v for k, v in want.items()) and all(k not in r["slots"] for k in absent) and \
                all(not r["notes"] if x == NO_NOTES else x in (r["message"] or "") + " ".join(r["notes"]) for x in says)
            failures += not ok
            shown = r["message"] if r["action"] in ("clarify", "refuse", "rephrase", "no_data") else f"{r['intent']} / {r['qtype']}"
            print(f"{'ok ' if ok else 'XX '} user: {msg}\n      -> {r['action']}: {shown}\n         slots {r['slots']}"
                  + ("" if ok else f"\n         expected {action} {intent} {want}\n         trace {r['trace']}"))
        print(f"   cache: {s.snapshot()}")
    print(f"\n{failures} failing turn(s)")
    return failures


if __name__ == "__main__":
    raise SystemExit(run())
