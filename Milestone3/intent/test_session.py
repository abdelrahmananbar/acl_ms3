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
    "'Please' is an English word (data/english_words.txt): not read as the driver Pease": [
        ("Please tell me who won the 2020 Turkish GP", "answer", "race_circuit_facts",
         {"race_name": "Turkish Grand Prix", "season": "2020"}, []),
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
    "driver alias shared with real drivers: asked, not assumed (Max)": [
        ("When was Max born?", "clarify", None, {}, ["driver"], "'Max' matches several drivers"),
        ("Max Chilton", "answer", "driver_profile", {"driver": "Max Chilton"}, []),
    ],
    "driver alias narrowed by the season: yes/no confirmation (Verstappen 2021)": [
        ("How many wins did Verstappen have in 2021?", "clarify", None, {"season": "2021"}, ["driver"], "Max Verstappen"),
        ("yes", "answer", "driver_performance", {"driver": "Max Verstappen", "season": "2021"}, []),
    ],
    "driver alias, two namesakes in the season: asked (Mika 1999)": [
        ("How many podiums did Mika get in 1999?", "clarify", None, {"season": "1999"}, ["driver"], "Mika Salo"),
        ("Salo", "answer", "driver_performance", {"driver": "Mika Salo", "season": "1999"}, []),
    ],
    "unique nickname and team alias: resolved directly": [
        ("checo's wins in 2023", "answer", "driver_performance", {"driver": "Sergio Pérez", "season": "2023"}, []),
        ("How many points did redbull score in 2021?", "answer", "constructor_performance",
         {"constructor": "Red Bull", "season": "2021"}, []),
    ],
    "same name as driver and team in one sentence: driver first, team after 'with' (Brabham)": [
        ("How many wins did Brabham get with Brabham?", "clarify", None, {"constructor": "Brabham"}, ["driver"],
         "Jack Brabham"),
        ("Jack", "answer", "driver_performance", {"driver": "Jack Brabham", "constructor": "Brabham"}, []),
    ],
    "same name as driver and team, one driver of that name: answered (Prost with Prost)": [
        ("How many points did Prost score with Prost?", "answer", "driver_performance",
         {"driver": "Alain Prost", "constructor": "Prost"}, []),
    ],
    "a reply naming nothing, after a clarifying question: rephrase, not a random question type": [
        ("Who drove for Williams?", "clarify", "constructor_performance", {"constructor": "Williams"}, [], "Which season?"),
        ("no I mean the whole grid", "rephrase", None, {}, []),
    ],
    "circuit narrowed by the season (Barcelona 2010 = Catalunya); several left: asked as circuits": [
        ("How many wins did Ferrari get at Barcelona in 2010?", "answer", "constructor_performance",
         {"circuit_id": "Circuit de Barcelona-Catalunya", "season": "2010"}, []),
        ("How often does pole position turn into a win at Barcelona?", "clarify", None, {}, [],
         "matches several circuits"),
        ("Circuit de Barcelona-Catalunya", "answer", "qualifying_grid", {}, []),
    ],
    "constructor profile: a shared name is the team, follow-ups keep it": [
        ("When did Williams make its debut?", "answer", "constructor_profile", {"constructor": "Williams"}, ["driver"]),
        ("And its first win?", "answer", "constructor_profile", {"constructor": "Williams"}, ["driver"]),
        ("Which drivers have won races for Brabham?", "answer", "constructor_profile", {}, ["driver"], "Brabham-Repco"),
        ("Which Italian teams have raced in Formula 1?", "answer", "constructor_profile", {"nationality": "Italian"}, []),
    ],
    "constructor profile: a team family counts together and is stated": [
        ("Who won races for Brabham between 1960 and 1970?", "answer", "constructor_profile",
         {"season_from": "1960", "season_to": "1970"}, ["driver"], "Brabham-Repco"),
        ("When did McLaren win its first Grand Prix?", "answer", "constructor_profile", {}, ["driver"], "McLaren-Ford"),
        ("And when did it debut?", "answer", "constructor_profile", {}, ["driver"]),
    ],
    "constructor profile: question types and follow-ups": [
        ("Where is Sauber from?", "answer", "constructor_profile", {"constructor": "Sauber"}, []),
        ("What about Ferrari?", "answer", "constructor_profile", {"constructor": "Ferrari"}, []),
        ("Which drivers won races for them?", "answer", "constructor_profile", {"constructor": "Ferrari"}, []),
        ("Are there any Japanese constructors?", "answer", "constructor_profile", {"nationality": "Japanese"}, []),
        ("And French teams?", "answer", "constructor_profile", {"nationality": "French"}, []),
        ("How reliable was Williams between 2014 and 2021?", "answer", "constructor_performance", {}, []),
        ("Which teams has Alonso driven for?", "answer", "season_history", {"driver": "Fernando Alonso"}, []),
    ],
    "constructor profile: the team Prost, not the driver": [
        ("When did Prost make its debut as a team?", "answer", "constructor_profile", {"constructor": "Prost"}, ["driver"]),
        ("Where was Alain Prost born?", "answer", "driver_profile", {"driver": "Alain Prost"}, []),
    ],
    "no typo: no note, no question": [
        ("How many podiums did Leclerc get in 2022?", "answer", "driver_performance",
         {"driver": "Charles Leclerc", "season": "2022"}, [], NO_NOTES),
    ],
    # audit H1: a follow-up typed instead of answering the open question was refused as out of scope
    "follow-up during a yes/no confirmation: taken as yes (Hamilton)": [
        ("How many wins did Hamilton get in 2019?", "clarify", "driver_performance", {"season": "2019"}, ["driver"]),
        ("And in 2020?", "answer", "driver_performance", {"driver": "Lewis Hamilton", "season": "2020"}, [],
         "Taking that as a yes"),
    ],
    "follow-up during a yes/no confirmation: taken as yes (Hill)": [
        ("Hill wins in 1996", "clarify", "driver_performance", {"season": "1996"}, ["driver"]),
        ("And in 1995?", "answer", "driver_performance", {"driver": "Damon Hill", "season": "1995"}, []),
    ],
    "follow-up during a choice between namesakes: asked again, then answered": [
        ("How many wins did Schumacher get in 2002?", "clarify", "driver_performance", {"season": "2002"}, ["driver"]),
        ("And in 2003?", "clarify", "driver_performance", {"season": "2002"}, ["driver"], "Please answer this first"),
        ("Michael", "answer", "driver_performance", {"driver": "Michael Schumacher", "season": "2002"}, []),
    ],
    # Section 1 audit F-01: a name that is both drivers and a circuit is the drivers (asked), unless a place is meant
    "driver or circuit name: Villeneuve": [
        ("How many wins did Villeneuve get in his career?", "clarify", None, {}, ["circuit_id"],
         "Gilles Villeneuve or Jacques Villeneuve"),
        ("Jacques", "answer", None, {"driver": "Jacques Villeneuve"}, ["circuit_id"]),
        ("Who has won the most races at Villeneuve?", "answer", "race_circuit_facts",
         {"circuit_id": "Circuit Gilles Villeneuve"}, ["driver"]),
        ("How many Grands Prix has Montreal hosted?", "answer", "race_circuit_facts",
         {"circuit_id": "Circuit Gilles Villeneuve"}, []),
    ],
    # F-02: "from X into Y" is a range; F-03: a range answers season stats (not reliability) unless reliability is asked
    "season ranges": [
        ("Which drivers switched teams going from 2018 into 2019?", "answer", "season_history",
         {"season_from": "2018", "season_to": "2019"}, []),
        ("How many wins has Ferrari had since 2010?", "answer", "constructor_performance",
         {"constructor": "Ferrari", "season_from": "2010", "season_to": "2024"}, []),
    ],
    # F-05: the full name users type for Fangio (the data has "Juan Fangio")
    "full name not in the data's spelling: Juan Manuel Fangio": [
        ("How old was Juan Manuel Fangio when he started his first Grand Prix?", "answer", "driver_profile",
         {"driver": "Juan Fangio"}, ["driver2"]),
    ],
    # F-07: "yes" to a choice between namesakes names no one: the same choice is asked again, nothing is lost
    "yes to a choice between namesakes: asked again": [
        ("How many wins did Hamilton have at Silverstone before 2020?", "clarify", None, {"season_to": "2019"}, ["driver"]),
        ("yes", "clarify", None, {}, ["driver"], "Please pick one"),
        ("Lewis Hamilton", "answer", "driver_performance", {"driver": "Lewis Hamilton", "season_to": "2019"}, []),
    ],
    # audit M1: "s" of "What's" (and other 1-2 letter fragments) counted as an F1 word
    "contractions and short words are not F1 words": [
        ("What's the capital of France?", "refuse", None, {}, []),
        ("What's the tallest mountain in Europe?", "refuse", None, {}, []),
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
