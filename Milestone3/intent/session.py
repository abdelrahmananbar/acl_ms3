"""Session state: intent + slots kept between turns (the entity cache), follow-ups and clarifying questions.

One call per user message:  result = session.handle("How many podiums did Leclerc get in 2022?")

Turn logic
  0. If the last turn asked a clarifying question, try to read this message as the answer
     ("Michael", "the second one", "yes", "2019") and resume the pending question.
  1. Scope guard: out of scope -> refusal. The cache is NOT touched.
  2. Follow-up? A message with no question words of its own, only entities / years / connectors
     ("And in 2020?", "What about Norris?", "2021?") keeps the cached intent and the last query's slots,
     and replaces only the slots it names (a year replaces the season, a driver the driver).
  3. Otherwise classify. Pronouns are resolved first ("he" -> the cached driver, "they" -> the cached team,
     "there" -> the cached circuit / race, "that season" -> the cached season), so
     "How many points did he score in 2019?" is a new question about the cached driver.
     A new question that names no entity at all reuses the last query's slots (it continues the topic).
     A name that is not in the data ("Messi", "the Cairo GP", a country with no circuit) -> "not in my data"
     + the closest real names to pick from (action no_data / clarify). Not out of scope; the cache is NOT touched.
  4. Entities -> slots (graph IDs). Ambiguous name -> ask (options narrowed by the season / race).
     A name that is both a driver and a team ("Williams") is decided by context / intent / season, else asked
     ("Do you mean the team Williams or the driver Jonathan Williams?"); the answer is remembered for the session.
  5. The filled slots pick the question type inside the intent (driver+season -> season stats,
     driver+circuit -> record at the circuit, ...). A missing required slot -> ask for it.
  6. Answerable -> the cache is updated; the result carries intent, question type and Cypher parameters.
"""
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import rule_classifier
import scope_guard
from entity_extractor import DID_YOU_MEAN, extract, label, mentions, not_in_data, resolve, suggestions, to_params
from kgdata import kg
from lexicon import fold
from text_norm import corrections, english_rank, normalize

INTENTS = {i["name"]: i for i in json.loads((Path(__file__).resolve().parent.parent / "data" / "intents.json")
                                            .read_text(encoding="utf-8"))["intents"]}
QTYPES = {q["id"]: q for i in INTENTS.values() for q in i["question_types"]}
REFUSAL = "Sorry, I don't have the knowledge to answer that: it is outside what my Formula 1 knowledge graph covers."
REPHRASE = "I'm not sure what you're asking. Could you rephrase it?"

# words that carry no question of their own: a message made only of these + entities is a follow-up
FILLER = set("""and what about how in for at the then ok okay so same but with of on to was is it that this season seasons
year years instead also too please pls again now there his her he she they them their him if vs versus or a an compared
did do does was were be been as well what's whats hmm right sure cool thanks thank you yes no""".split())
CORRECTION = {"i", "mean", "meant", "not"}       # "no, I mean Hamilton", "not Leclerc, Hamilton": a follow-up correction
QUESTION = r"\b(who|what|which|when|where|why|how)\b(?!\s+about\b)"     # "what / how about X" is the follow-up form
YES = {"yes", "yeah", "yep", "y", "correct", "right", "sure", "exactly"}
# what a reply to a clarifying question is made of ("the team", "yes", "the second one")
REPLY_WORDS = YES | {"no", "nope", "none", "neither", "team", "constructor", "driver", "one", "the"}
KIND = {"driver": "driver", "driver2": "driver", "constructor": "constructor", "constructor2": "constructor",
        "circuit_id": "place", "race_name": "place", "race_id": "place", "country": "place", "nationality": "nationality",
        "country_demonym": "nationality"}
NOTED = {"nationality", "circuit", "race", "country"}     # typo fixes into these are used and said; names are asked

# keyword hints that choose the question type inside an intent (the filled slots do the rest)
QTYPE_HINTS = {k: re.compile(v) for k, v in {
    "dp_career_totals": r"\b(career|all[- ]time|ever|in total|overall|starts)\b",
    "dp_season_stats": r"\b(podium count|top (three|3)|(in|for|during) [a-z]+ ((19|20)\d\d )?season)\b",  # no "the": _finish matches types by hint words
    "dp_at_circuit": r"\b(average finish\w*|record at|at (the )?circuit|(won|wins?|winning|podiums?|finish\w*) (in|at) (?!(19|20)\d\d|the top))",
    "dp_with_constructor": r"\b(with|for|while (at|driving for)|as a)\b",
    "dp_race_result": r"\b(finish(ed)? (in|at)|place|position|result)\b",
    "cp_reliability": r"\b(reliab\w*|retire\w*|dnfs?|finish(ing)? rate|break\w* down|broke|failures?|finish\w* (most|all|every|half)|manage\w* to finish)\b",
    "cp_driver_lineup": r"\b(who (drove|raced|were)|drivers|line-?up|sat in the car)\b",
    "cp_all_time": r"\b(all[- ]time|ever|in history|ranking|standings)\b",
    "cp_at_circuit": r"\b(won|wins?|winning|podiums?) (in|at) (?!(19|20)\d\d)",
    "hh_finish_ahead": r"\b(ahead|beat|in front|both finished|higher)\b",
    "hh_season_points": r"\b(points?|scored?)\b",
    "hh_career": r"\b(career|overall|ever|all[- ]time)\b",
    "hh_qualifying": r"\b(qualif\w*|quali|out-?qualif\w*|started ahead|grid)\b",
    "rc_winner_podium": r"\b(won|win|winner|podium|top three|finishers?|second|third|chequered|checkered)\b",
    "rc_races_at_circuit": r"\b(hosted|held|how many (races|grands prix)|taken place|which (grands prix|races)|years)\b",
    "rc_circuit_location": r"\b(where|located|location|which country|what city|city)\b",
    "rc_circuit_top_winners": r"\b(most (wins|victories|successful)|top (three |3 )?winners|won the most( races)?|most race wins)\b",
    "rc_fastest_lap": r"\b(fastest lap|lap time|top speed|quickest lap)\b",
    "qg_race_pole": r"\b(pole|polesitter|started (first|p1|at the front))\b",
    "qg_driver_poles": r"\b(poles?|pole positions?)\b",
    "qg_grid_gains": r"\b(gain\w*|lost|places|positions|climb\w*|grid to finish)\b",
    "qg_q3_appearances": r"\b(q3s?|top-ten shootout|final qualifying)\b",
    "qg_pole_conversion": r"\b(conver\w*|turn\w* into|front[- ]row|became wins|actually win|ended in victory)\b",
    "ps_fastest_in_race": r"\b(fastest|quickest|shortest)\b",
    "ps_avg_stops_driver": r"\b(average|per race|on average|usually)\b",
    "ps_team_stop_times": r"\b(team|crew|(average|avg|mean) (pit )?(stop )?(time|duration)|rank\w*)\b",
    "ps_stops_in_race": r"\b(how many (times|stops)|each driver|most (pit )?stops|one-stop|two-stop)\b",
    "sh_points_leader": r"\b(most points|leader|topped|champion\w*|top of)\b",
    "sh_constructor_leader": r"\b(which|what|top|best) (team|constructor)|\b(team|constructor)s? (with|that|scored|led|had|finished)\b",
    "sh_driver_count": r"\b(how many (different )?drivers?|number of drivers|field)\b",
    "sh_team_changes": r"\b(chang\w*|switch\w*|moved|moving|jump\w*|left)\b",
    "sh_driver_teams": r"\b(teams?)\b",
    "pf_bio": r"\b(born|birth\w*|dob|nationality|from|how old is|birthday)\b",
    "pf_number_code": r"\b(number|code|#|abbreviation)\b",
    "pf_debut_age": r"\b(debut\w*|first (race|grand prix|gp)|age at)\b",
    "pf_youngest_in_season": r"\b(youngest|oldest|eldest|youngun)\b",
    "pf_by_nationality": r"\bdrivers\b",
    "ha_home_vs_away": r"\b(away|versus|vs|compared|rest of|elsewhere)\b",
    "ha_nationality_at_venue": r"\b(which nationalit\w*|nationalit\w*|country of origin|from which country)\b",
    "ha_most_home_wins": r"\b(most home|rank\w*|holds? the record|own crowd|who has)\b",
    "ha_last_home_win": r"\b(last|most recent|when)\b",
    "ha_nationality_home_record": r"\b(home (podiums?|wins?|record)|at home|(podium|win)s? record)\b",
    "cf_bio": r"\b(where|from|based|nationality|country|since when|how long|active|seasons|history|founded)\b",
    "cf_debut": r"^(?!.*\b(win|wins|won|winning|victor\w*)\b).*\b(debut\w*|first( ever)? (race|grand prix|gp|entry|season|appearance)|enter\w*|join\w*)\b",
    "cf_first_win": r"\b(first|maiden|latest|last|most recent) (race |grand prix )?(win|victory)|\bwin\w* (its|their|a) first|\blast won|\blast win\b|\bever (won|win)\b",
    "cf_winning_drivers": r"\b(drivers?|who) (have |has |that |who )?(won|win\w*)(?! (its|their) first)|\bwinning drivers|winners\b",
    "cf_by_nationality": r"\b(teams|constructors|outfits|manufacturers)\b",
    "pp_hypothetical": r"\b(rookie|debutant|new driver|first-time)\b",
}.items()}

# words that are never an unknown name: filler + every keyword of the question-type hints and the intent rules
NAME_SKIP = FILLER | {w for rx in [*QTYPE_HINTS.values(), *rule_classifier.RX.values()]
                      for w in re.findall(r"[a-z]{3,}", rx.pattern)}
NOT_FOUND = {"driver": "I couldn't find a driver called {}.", "constructor": "I couldn't find a team called {}.",
             "circuit": "I couldn't find a circuit called {}.", "race": "There is no {} Grand Prix in my data."}

# required / optional names in intents.json -> slot keys present in the session
RANGE_OK = {"dp_season_stats", "cp_season_stats"}     # templates that filter season_from..season_to


def _has(slots, need):
    return {"circuit": "circuit_id" in slots,
            "race": "race_name" in slots or "race_id" in slots,
            "season": "season" in slots,
            "season_from": "season_from" in slots or "season" in slots,
            "season_to": "season_to" in slots or "season" in slots,
            "nationality": "nationality" in slots or "country_demonym" in slots,
            "venue": "circuit_id" in slots or "race_name" in slots or "race_id" in slots,
            }.get(need, need in slots)


@lru_cache(maxsize=None)
def needs(qid):
    """The slots a question type needs: its required ones; a type that requires nothing needs what its own example
    question names ("Which nationality has won the most Abu Dhabi Grands Prix?" -> a venue: a race or circuit), so it
    is not chosen without it (it is asked for instead)."""
    q = QTYPES[qid]
    if q["required"]:
        return tuple(q["required"])
    slots, _ = resolve(extract(q["example"]))
    named = {g for g in q["optional"] if g in PRESENT_GROUPS and any(k in slots for k in PRESENT_GROUPS[g])}
    return tuple(sorted({"venue" if g in ("race", "circuit") else g for g in named}))


PRESENT_GROUPS = {"driver": ["driver"], "driver2": ["driver2"], "constructor": ["constructor"],
                  "constructor2": ["constructor2"], "circuit": ["circuit_id"], "race": ["race_name", "race_id"],
                  "season": ["season", "season_from"], "nationality": ["nationality", "country_demonym"],
                  "grid": ["grid"], "pit_lane": ["pit_lane"]}


def _missing(qid, have):
    """Required slots of a question type that `have` does not fill (a season range fills 'season' in RANGE_OK)."""
    return [r for r in needs(qid) if not _has(have, r)
            and not (r == "season" and qid in RANGE_OK and "season_from" in have)]


def pick_qtype(intent, slots, t, prefer=None, cached=None):
    """Choose the question type: keyword hint (+5), all required slots present (+2), each missing required (-2),
    each present slot the type cannot use (-5: never silently drop something the user named). Ties keep the
    catalogue order. `cached` = slots the session can still supply (cache, names being asked): they count as present
    for the required ones, never against a type."""
    best, best_score = None, -1e9
    # grid / pit lane are prediction inputs ("pole position" also sets grid 1): they never count against another intent
    present = [g for g, keys in PRESENT_GROUPS.items() if any(k in slots for k in keys)
               and (intent == "podium_prediction" or g not in ("grid", "pit_lane"))]
    have = {**(cached or {}), **slots}
    for q in INTENTS[intent]["question_types"]:
        usable = set(q["required"]) | set(q["optional"])
        usable |= {"season"} if usable & {"season_from", "season_to"} else set()
        usable |= {"circuit", "season"} if "race" in usable else set()        # circuit + season = a race
        missing = _missing(q["id"], have)
        # a required slot only the cache supplies (not the message, not a name being asked = True) costs 1: on a tie
        # a new question goes to the type its own words fill ("pole turn into a win at Barcelona" after a 2010
        # question = pole conversion, not the 2010 pole)
        own = {**slots, **{k: v for k, v in (cached or {}).items() if v is True}}
        from_cache = [r for r in needs(q["id"]) if _has(have, r) and not _has(own, r)]
        score = (5 if QTYPE_HINTS.get(q["id"]) and QTYPE_HINTS[q["id"]].search(t) else 0) \
            + (2 if not missing else -2 * len(missing)) - 5 * sum(1 for g in present if g not in usable) \
            - len(from_cache) + (6 if q["id"] == prefer else 0)   # a follow-up keeps its cached type if it still fits
        if score > best_score:
            best, best_score = q, score
    return best


CLARIFY = {"driver": "Which driver do you mean?", "driver2": "Which driver should I compare with?",
           "constructor": "Which team do you mean?", "constructor2": "Which team should I compare with?",
           "season": "Which season?", "race": "Which Grand Prix (and which year)?", "circuit": "Which circuit?",
           "nationality": "Which nationality?", "season_from": "Which seasons (for example 2014 to 2021)?",
           "season_to": "Which seasons (for example 2014 to 2021)?", "grid": "Which grid position does the driver start from?",
           "pit_lane": "Does the driver start from the pit lane?", "venue": "Which Grand Prix or circuit?"}

PRONOUNS = {"driver": r"\b(he|him|his|she|her)\b", "constructor": r"\b(they|them|their|the team|that team)\b",
            "place": r"\b(there|that circuit|that track|that race)\b", "season": r"\b(that (year|season)|same (year|season))\b"}

ORDINAL_PICK = {"first": 0, "1": 0, "second": 1, "2": 1, "third": 2, "3": 2, "fourth": 3, "4": 3, "fifth": 4, "5": 4,
                "last": -1}


class Session:
    def __init__(self, classify):
        """classify(text) -> (intent or None, detail). Use deployed_classifier() for the app."""
        self.classify = classify
        self.intent = None           # cached intent
        self.qtype = None
        self.query_slots = {}        # slots of the last answered question (what follow-ups modify)
        self.entities = {}           # last identified value of every slot type (the visible entity cache)
        self.pending = None          # an open clarifying question
        self._after_clarify = False  # this message did not answer the open clarifying question
        self.shared_choices = {}     # driver-or-team name -> ("team" | "driver", driver ref, topic) the user picked
        self.turns = 0
        if not english_rank() and not Session.warned:
            Session.warned = True
            print("WARNING: English word list (data/english_words.txt) not found: name corrections will be asked, not assumed", file=sys.stderr)

    warned = False

    # ------------------------------------------------------------------ public
    def handle(self, message):
        self.turns += 1
        self._after_clarify = False
        return self._handle(message)

    def _handle(self, message):
        t = normalize(message)
        if self.pending:
            out = self._answer_pending(message, t)
            if out is not None:
                return out
            out = self._followup_during_clarify(message, t)   # "And in 2020?" instead of yes / a name
            if out is not None:
                return out
            self.pending = None                         # not an answer: treat it as a new message
            self._after_clarify = True                  # ... but a vague one ("no I mean ...") is asked to rephrase
        elif set(re.findall(r"[a-z0-9]+", t)) <= REPLY_WORDS | set(ORDINAL_PICK) | FILLER and \
                set(re.findall(r"[a-z0-9]+", t)) & (REPLY_WORDS | set(ORDINAL_PICK)) - {"the"}:
            return self._result("rephrase", message="Could you rephrase the whole question?",
                                trace=["a reply to a clarifying question, but nothing was asked", "cache kept"])
        two = re.search(rf"^(.+?)\s*,?\s+(?:and|but|also)\s+({QUESTION}.*)$", message, flags=re.I)
        if two and _mentions_anything(extract(two.group(2))):   # a second question about a name of its own:
            # "... in 2019 and who was on pole at Monza that year?" -> the first is answered, the second asked for
            out = self._handle(two.group(1))
            note = {"type": "assumed", "slot": "text", "note": f"Please ask the second part separately: '{two.group(2).strip()}'"}
            out["notes"].append(note["note"])
            out["question"] = two.group(1).strip()      # what was answered: the models get this part, not both
            if self.pending:                            # still said with the answer after a clarifying question
                self.pending.setdefault("issues", []).append(note)
            return out
        kind, why = scope_guard.scope(message)
        raw = extract(message)
        for k in ("drivers", "constructors", "circuits"):  # "not Leclerc, Hamilton": the name after "not" is replaced
            raw[k] = [m for m in raw[k] if not re.search(rf"\bnot (the )?{re.escape(m['term'])}\b", raw["text"])]
        refs = [k for k, rx in PRONOUNS.items() if re.search(rx, t)]
        followup = bool(self.intent) and self._is_followup(raw, t, refs)
        # a gap word is always refused; "no F1 signal" only when there is no conversation to continue
        refers_back = any(self._from_cache(r) for r in refs)          # "and his poles?" with a cached driver
        gaps = not_in_data(message, raw, skip=NAME_SKIP) if kind != "gap" else []
        # level 1: words the typo fixer corrected into a nationality / circuit / GP are used as fixed, and said
        fixed = [{"type": "assumed", "slot": "text", "note": f'Assuming "{a}" means "{b}".'}
                 for a, b in corrections(message) if _kinds_of(b) & NOTED]
        notes = [f["note"] for f in fixed]
        if kind == "gap" or (kind == "no_signal" and not followup and not refers_back):
            # outside F1, only a capitalised word very close to a real name is asked about ("how did Monako go")
            close = [g for g in gaps if g["type"] == "did_you_mean" and g["score"] > DID_YOU_MEAN and
                     re.search(rf"\b{re.escape(g['term'].title())}\b", message)] if kind == "no_signal" else []
            if not close:
                return self._result("refuse", message=REFUSAL, notes=notes, trace=[f"guard: {why}", "cache kept"])
            # no F1 word, but a word is very close to a real name ("how did Monako go"): ask before refusing
            return self._not_in_data(message, close[0], [f"guard: {why}", "a word is close to a real name"], notes)
        risky = _risky_fix(message)
        if risky:                                        # "Please ..." fixed into the driver "Pease": ask first
            return self._not_in_data(message, risky, [f"guard: {why}", "typo fix to a name: asked, not assumed"])
        if gaps:                                         # names something the data does not hold: say so
            return self._not_in_data(message, gaps[0], [f"guard: {why}"] + notes, notes)
        trace = list(notes)
        if followup:
            intent, why = self.intent, "follow-up: keeps cached intent"
        else:
            intent, why = self.classify(self._substitute_pronouns(message, refs))
            if intent is None:
                return self._result("rephrase", message=REPHRASE, notes=notes,
                                    trace=trace + [f"classifier: {why}", "cache kept"])
            if intent == "out_of_scope":
                return self._result("refuse", message=REFUSAL, notes=notes,
                                    trace=trace + [f"classifier: {why}", "cache kept"])
        trace.append(f"intent {intent} ({why})")

        carried = dict(self.query_slots) if followup else {}
        for r in refs if not followup else ():           # pronouns bring the referenced cached values
            carried.update(self._from_cache(r))
        new, issues = resolve(raw, carried=carried, intent=intent, chosen=self._choices(intent, {**carried, **raw}))
        intent = _fit_shared(intent, merge(carried, new, intent), issues, trace)
        if not followup:      # a new question takes from the cache only what its question type needs and lacks
            have = merge(carried, new, intent)
            qt = pick_qtype(intent, have, t, cached={**self.query_slots, **_asked(issues)})
            lack = _missing(qt["id"], {**have, **_asked(issues)})
            need = {k: v for k, v in self.query_slots.items() if k not in have and any(_fills(r, k) for r in lack)}
            if need:
                carried.update(need)
                new, issues = resolve(raw, carried=carried, intent=intent,
                                      chosen=self._choices(intent, {**carried, **raw}))
                intent = _fit_shared(intent, merge(carried, new, intent), issues, trace)
        slots = merge(carried, new, intent)
        used = sorted(k for k in carried if k in slots and k not in new)
        if used:
            trace.append("carried from cache: " + ", ".join(used))
        return self._finish(intent, slots, fixed + issues, t, followup, trace)

    def snapshot(self):
        """The entity cache as shown in the interface."""
        return {"intent": self.intent, "question_type": self.qtype,
                "entities": {k: label(k, v) for k, v in self.entities.items()},
                "pending": self.pending["question"] if self.pending else None}

    # ------------------------------------------------------------------ steps
    def _finish(self, intent, slots, issues, t, followup, trace, keep=None):
        """`keep` = the question type chosen before a clarifying question: kept if the intent still has it, else
        (a driver-or-team name that turned out to be the other side) the type whose keyword hint shares most words"""
        hint = lambda q: set(re.findall(r"[a-z]{3,}", QTYPE_HINTS[q].pattern)) if q in QTYPE_HINTS else set()
        alike = max(INTENTS[intent]["question_types"], key=lambda q: len(hint(q["id"]) & hint(keep)))["id"]
        qt = next((q for q in INTENTS[intent]["question_types"] if q["id"] == keep), None) or \
            pick_qtype(intent, slots, t, cached=_asked(issues),
                       prefer=self.qtype if followup and intent == self.intent else alike if hint(alike) & hint(keep) else None)
        # a vague message (a non-answer to a clarifying question, or 4 words or fewer) that names no entity and no words
        # of the chosen question type ("no I mean the whole grid") gives nothing to choose a question type from: ask to
        # rephrase instead of answering a type that needs no entity (pole conversion, all-time ranking ...)
        vague = self._after_clarify or len(re.findall(r"[a-z0-9]+", t)) <= 4
        if vague and not followup and keep is None and not slots and not issues and not QTYPES[qt["id"]]["required"] \
                and not (QTYPE_HINTS.get(qt["id"]) and QTYPE_HINTS[qt["id"]].search(t)):
            return self._result("rephrase", message=REPHRASE,
                                trace=trace + [f"{qt['id']} chosen only because it needs no entity, and the message "
                                               f"names none and has none of its words: ask to rephrase", "cache kept"])
        blocking = [i for i in issues if i["type"] in ("team_or_driver", "ambiguous", "confirm")]
        notes = [i["note"] for i in issues if i["type"] == "assumed"]
        kept = [i for i in issues if i["type"] == "assumed"]           # still said after the clarification
        if blocking and blocking[0]["type"] == "team_or_driver":
            # "Williams" with no season: the team or a driver of that name? (team + up to 5 drivers, most recent first)
            issue = blocking[0]
            names = [o[1] for o in issue["options"][1:]]
            listed = ", ".join(names[:-1]) + f" or {names[-1]}" if len(names) > 1 else names[0]
            q = f"I understood: {describe(qt, slots)}. Do you mean the team {issue['options'][0][1]} or the driver " \
                f"{listed}? (If that's not what you meant, please rephrase the whole question.)"
            self.pending = {"kind": "team_or_driver", "slot": "shared", "term": issue["term"], "name": issue["name"],
                            "team": issue["team"], "options": issue["options"], "intent": intent, "slots": slots,
                            "issues": blocking[1:] + kept, "text": t, "followup": followup, "qtype": qt["id"], "question": q}
            return self._result("clarify", message=q, intent=intent, qtype=qt["id"], slots=slots, notes=notes,
                                trace=trace + [f"shared name '{issue['name']}': asked team or driver "
                                               f"({issue['note']})"], followup=followup)
        if blocking and all(i["type"] == "confirm" for i in blocking):
            # several names each narrowed to one driver: ONE yes/no question for all of them
            for i in blocking:
                slots.pop(i["slot"], None)
            names = [i["options"][0][1] for i in blocking]
            q = f"Do you mean {' and '.join(names)}?"
            self.pending = {"kind": "confirm_all", "picks": {i["slot"]: i["options"][0][0] for i in blocking},
                            "intent": intent, "slots": slots, "issues": kept, "text": t, "followup": followup,
                            "qtype": qt["id"], "question": q, "slot": blocking[0]["slot"]}
            return self._result("clarify", message=q, intent=intent, qtype=qt["id"], slots=slots, notes=notes,
                                trace=trace + ["names narrowed to one driver each: confirm"], followup=followup)
        if blocking:
            issue = blocking[0]
            slots.pop(issue["slot"], None)
            q = _ask_options(issue)
            self.pending = {"kind": "choice", "slot": issue["slot"], "options": issue["options"], "confirm":
                            issue["type"] == "confirm", "intent": intent, "slots": slots,
                            "issues": blocking[1:] + kept, "text": t, "followup": followup, "qtype": qt["id"], "question": q}
            return self._result("clarify", message=q, intent=intent, qtype=qt["id"], slots=slots, notes=notes,
                                trace=trace + [f"ambiguous {issue['slot']}: '{issue['term']}'"], followup=followup)
        missing = _missing(qt["id"], slots)
        if missing and intent != "podium_prediction":     # prediction: the form fills defaults instead
            need = "race" if "race" in missing and "season" in missing else missing[0]
            if need == "season" and "race_name" in slots:
                ask = f"Which year's {slots['race_name']}?"
            else:
                ask = CLARIFY.get(need, f"Which {need}?")
            q = f"I understood: {describe(qt, slots)}. {ask} (If that's not what you meant, please rephrase the whole question.)"
            self.pending = {"kind": "missing", "slot": need, "intent": intent, "slots": slots, "issues": kept,
                            "text": t, "followup": followup, "qtype": qt["id"], "question": q}
            return self._result("clarify", message=q, intent=intent, qtype=qt["id"], slots=slots, notes=notes,
                                trace=trace + [f"missing required {missing} for {qt['id']}"], followup=followup)

        # answerable: update the cache
        self.pending = None
        self.intent, self.qtype, self.query_slots = intent, qt["id"], slots
        self.entities.update({k: v for k, v in slots.items() if k in LABELLED})
        action = "predict" if intent == "podium_prediction" else "answer"
        res = self._result(action, intent=intent, qtype=qt["id"], slots=slots, notes=notes,
                           trace=trace + [f"question type {qt['id']}"], followup=followup)
        if qt["id"] == "cp_all_time":                # an all-time ranking is sorted by the statistic the question names
            res["params"]["rank_by"] = rank_by(t)
        return res

    def _followup_during_clarify(self, message, t):
        """A bare follow-up ("And in 2020?") sent instead of answering the open clarifying question. Without this it
        was handled as a new message with no F1 word and refused as out of scope. A yes/no confirmation ("Do you mean
        Lewis Hamilton?") counts as yes: the confirmed question is settled, then the follow-up runs on it. Any other
        open question (several namesakes, a missing slot) is asked again and stays open.
        None = not a bare follow-up: the caller treats the message as a new one, as before."""
        p = self.pending
        if p["kind"] not in ("choice", "confirm_all", "missing"):
            return None
        raw = extract(message)
        if raw["drivers"] or raw["constructors"]:          # names someone: a new question
            return None
        saved = self.query_slots
        self.query_slots = dict(p.get("slots") or {})      # judge the reply against the question that is waiting
        try:
            bare = self._is_followup(raw, t, [])
        finally:
            self.query_slots = saved
        if not bare:
            return None
        if p["kind"] == "confirm_all" or (p["kind"] == "choice" and p.get("confirm")):
            settled = self._answer_pending("yes", "yes")
            note = f"Taking that as a yes to \"{p['question']}\""
            if settled is None or settled["action"] != "answer":   # still something to ask: show that question
                if settled is not None:
                    settled["notes"].insert(0, note)
                    return settled
                return None
            out = self._handle(message)                    # now a follow-up of the confirmed question
            out["notes"].insert(0, note)
            out["trace"].insert(0, "follow-up sent during a confirmation: taken as yes")
            return out
        return self._result("clarify", message="Please answer this first: " + p["question"], intent=p.get("intent"),
                            slots=p.get("slots") or {}, trace=["follow-up sent during a clarifying question: asked again",
                                                               "cache kept"])

    def _answer_pending(self, message, t):
        p = self.pending
        if p["kind"] in ("did_you_mean", "not_found"):
            return self._answer_suggestion(p, t)
        slots = dict(p["slots"])
        if p["kind"] == "team_or_driver":
            return self._answer_team_or_driver(p, t, slots)
        if p["kind"] == "confirm_all":
            words = set(re.findall(r"[a-z]+", t))
            if words & YES:
                self.pending = None
                return self._finish(p["intent"], {**slots, **p["picks"]}, p["issues"], p["text"], p["followup"],
                                    ["confirmed " + ", ".join(p["picks"].values())], p.get("qtype"))
            if words & {"no", "nope", "not"}:
                self.pending = None
                return self._result("rephrase", message="Okay. Please ask again with the drivers' full names.",
                                    trace=["confirmation declined"])
            return None
        if p["kind"] == "choice":
            pick = _pick_option(t, p["options"], p["confirm"])
            if pick == "no":
                self.pending = {**p, "kind": "missing", "question": CLARIFY.get(p["slot"], "Which one?")}
                return self._result("clarify", message="Okay. " + self.pending["question"], intent=p["intent"],
                                    slots=slots, trace=["confirmation declined"])
            if pick is None and not p["confirm"] and set(re.findall(r"[a-z]+", t)) and \
                    set(re.findall(r"[a-z]+", t)) <= YES | {"no", "nope", "ok", "okay", "please"}:
                # "yes" / "no" to "Duncan or Lewis Hamilton?" names no option: ask the same choice again
                return self._result("clarify", message="Please pick one: " + p["question"], intent=p["intent"],
                                    slots=slots, trace=["yes/no reply to a choice: asked again", "cache kept"])
            if pick is None:
                return None
            slots[p["slot"]] = pick
            self.pending = None
            return self._finish(p["intent"], slots, p["issues"], p["text"], p["followup"],
                                [f"clarified {p['slot']} = {label(p['slot'], pick)}"], p.get("qtype"))
        # missing slot: read just that slot from the reply
        raw = extract(message)
        # "Which team do you mean?" -> "Williams" is the team (and "Which driver?" -> "Hill" a driver)
        side = "team" if p["slot"].startswith("constructor") else "driver" if p["slot"].startswith("driver") else None
        hint = {d["term"]: (side, None) for d in raw["drivers"] if "team_refs" in d} if side else {}
        new, issues = resolve(raw, carried=slots, intent=p["intent"], chosen={**self._choices(p["intent"], slots), **hint})
        filled = {k: v for k, v in new.items() if _fills(p["slot"], k)}
        if not filled and not [i for i in issues if _fills(p["slot"], i["slot"])]:
            return None
        self.pending = None
        slots = merge(slots, new, p["intent"])
        kept = [i for i in p["issues"] if i["type"] == "assumed"]       # notes (typo fixes) of the question
        return self._finish(p["intent"], slots, kept + [i for i in issues if _fills(p["slot"], i["slot"])],
                            p["text"], p["followup"], [f"filled missing {p['slot']}"], p.get("qtype"))

    def _answer_team_or_driver(self, p, t, slots):
        """Reply to "Do you mean the team Williams or the driver Jonathan Williams?": "the team", "team",
        "the driver", a driver's full name or first name, or an option number. Anything else -> None (new message)."""
        words = set(re.findall(r"[a-z]+", t))
        short = len(t.split()) <= 4
        drivers = p["options"][1:]
        name = p["name"]
        if short and words & {"team", "constructor"}:
            pick = "team"
        elif short and "driver" in words and len(drivers) > 1:
            # several drivers of that name: the usual "Which Hill?" question
            slot = "driver" if "driver" not in slots else "driver2"
            intent = _fit_intent(p["intent"], "driver", slots)
            q = _ask_options({"type": "ambiguous", "term": p["term"], "options": drivers})
            self.shared_choices[p["term"]] = ("driver", None, _topic(intent, slots))
            self.pending = {**p, "kind": "choice", "slot": slot, "options": drivers, "confirm": False, "intent": intent,
                            "question": q}
            return self._result("clarify", message=q, intent=intent, slots=slots, followup=p["followup"],
                                trace=[f"shared name '{name}': user chose a driver"])
        elif short and "driver" in words:
            pick = drivers[0][0]
        else:                                           # a name ("Jonathan", "Graham Hill") or an option number
            pick = _pick_option(re.sub(rf"\b{re.escape(p['term'])}\b", " ", t), p["options"], False)
        if pick is None:
            return None
        side = "team" if pick == "team" else "driver"
        if side == "team":
            slot = "constructor" if "constructor" not in slots else "constructor2"
            slots[slot] = p["team"]
        else:
            slot = "driver" if "driver" not in slots else "driver2"
            slots[slot] = pick
        intent = _fit_intent(p["intent"], side, slots)
        self.shared_choices[p["term"]] = (side, None if side == "team" else pick, _topic(intent, slots))
        self.pending = None
        return self._finish(intent, slots, p["issues"], p["text"], p["followup"],
                            [f"shared name '{name}': user chose the {side} {label(slot, slots[slot])}"], p.get("qtype"))

    def _not_in_data(self, message, issue, trace, notes=()):
        """'There are no Formula 1 circuits in Egypt in my data.' / 'Did you mean Charles Leclerc?' /
        'I couldn't find a driver called Messi.' + the closest real names to pick from. Not out of scope, and the
        cache is not touched."""
        term = issue["term"].title()
        if issue["type"] == "no_data":
            self.pending = None
            return self._result("no_data", message=issue.get("message") or f"There are no Formula 1 circuits in {term} "
                                f"in my data. Countries with a circuit: {', '.join(issue['options'])}.", notes=notes,
                                trace=trace + [f"no data: no {issue['slot']} {term}", "cache kept"])
        names = [o[1] for o in issue["options"]]
        listed = ", ".join(names[:-1]) + f" or {names[-1]}" if len(names) > 1 else names[0] if names else ""
        if issue["type"] == "did_you_mean":
            q = f"Did you mean {listed}?"
        else:
            q = NOT_FOUND[issue["slot"]].format(term)
            if not names:
                self.pending = None
                return self._result("no_data", message=q, notes=notes,
                                    trace=trace + [f"not found: {issue['slot']} '{term}'", "cache kept"])
            q += f" The closest names in my data: {listed}. Did you mean one of them?"
        self.pending = {"kind": issue["type"], "slot": issue["slot"], "term": issue["term"],
                        "options": issue["options"], "fallback": issue.get("fallback", []), "message": message,
                        "question": q, "drop": issue.get("drop")}
        return self._result("clarify", message=q, notes=notes, trace=trace + [f"{issue['type'].replace('_', ' ')}: "
                                                                              f"{issue['slot']} '{term}'", "cache kept"])

    def _answer_suggestion(self, p, t):
        """Reply to "Did you mean Monaco?" / "... Did you mean one of them?": yes / a name / a number -> the original
        question is read again with that name; no -> the other closest names (after a "Did you mean"), else stop;
        anything else -> None (new message)."""
        words = set(re.findall(r"[a-z]+", t))
        pick = _pick_option(t, p["options"], p["kind"] == "did_you_mean")
        if pick == "no" or (pick is None and len(t.split()) <= 3 and words & {"no", "none", "neither", "nope"}):
            if p.get("drop"):                       # not a name after all ("Please"): read the question without it
                self.pending = None
                out = self._handle(_replace_name(p["message"], p["term"], "").strip())
                out["trace"] = [f"'{p['term']}' is not a name: read without it"] + out["trace"]
                return out
            if p["kind"] == "did_you_mean" and p["fallback"]:
                out = self._not_in_data(p["message"], {"type": "not_found", "slot": p["slot"], "term": p["term"],
                                                       "options": p["fallback"]}, ["suggestion declined"])
                out["message"] = "Okay. " + out["message"]
                return out
            self.pending = None
            return self._result("no_data", message=f"Okay. '{p['term'].title()}' is not in my data, so I can't "
                                                   f"answer that.", trace=["suggestion declined", "cache kept"])
        if pick is None:
            return None
        self.pending = None
        new = _replace_name(p["message"], p["term"], pick)
        out = self._handle(new)
        out["trace"] = [f"{p['kind'].replace('_', ' ')}: '{p['term']}' -> {pick}; read as: {new}"] + out["trace"]
        return out

    def _is_followup(self, raw, t, refs):
        """Only entities / years / connectors / pronouns (and a correction: "no, I mean Hamilton") left -> follow-up.
        A name of a kind the last question did not have, with a question word or a correction, is a new question."""
        ms, tt = mentions(t)
        for _, term, _ in sorted(ms, key=lambda m: -len(m[1])):
            tt = tt.replace(term, " ")
        tt = re.sub(r"\b(19[5-9]\d|20[0-4]\d|'\d\d|p\d{1,2}|\d{1,2}(st|nd|rd|th))\b", " ", tt)
        words = set(re.findall(r"[a-z]+", tt))
        if words - FILLER - CORRECTION or not (_mentions_anything(raw) or refs):
            return False
        cached = {KIND[k] for k in self.query_slots if k in KIND}
        named = [{"driver", "constructor"} if "team_refs" in d else {"driver"} for d in raw["drivers"]] + \
            [{"constructor"}] * len(raw["constructors"]) + [{"place"}] * len(raw["circuits"] + raw["races"] +
                                                            raw["countries"]) + [{"nationality"}] * len(raw["nationalities"])
        other = any(not (k & cached) for k in named)
        return not (other and (re.search(QUESTION, t) or words & CORRECTION))

    def _choices(self, intent, slots):
        """the driver-or-team names the user decided, while the topic (intent + season) is the one they were made in"""
        return {term: (side, ref) for term, (side, ref, topic) in self.shared_choices.items()
                if topic == _topic(_fit_intent(intent, side, {}), slots)}

    def _substitute_pronouns(self, message, refs):
        """'How many points did he score' -> 'How many points did Lando Norris score' (for the classifier only)."""
        out = message
        if "driver" in refs and "driver" in self.entities:
            name = label("driver", self.entities["driver"])
            out = re.sub(r"\b(his|her)\b", name + "'s", out, flags=re.I)
            out = re.sub(r"\b(he|him|she)\b", name, out, flags=re.I)
        if "constructor" in refs and "constructor" in self.entities:
            out = re.sub(r"\b(they|them|their|the team|that team)\b", label("constructor", self.entities["constructor"]),
                         out, flags=re.I)
        return out

    def _from_cache(self, ref):
        keys = {"driver": ["driver"], "constructor": ["constructor"], "place": ["circuit_id", "race_name", "race_id", "season"],
                "season": ["season", "season_from", "season_to"]}[ref]
        return {k: self.entities[k] for k in keys if k in self.entities}

    def _result(self, action, message=None, intent=None, qtype=None, slots=None, notes=(), trace=(), followup=False):
        slots = slots or {}
        return {"action": action, "message": message, "intent": intent, "qtype": qtype,
                "params": to_params(slots) if slots else {},
                "slots": {k: label(k, v) for k, v in slots.items() if k in LABELLED},
                "notes": list(notes), "followup": followup, "trace": list(trace), "cache": self.snapshot()}


LABELLED = ["driver", "driver2", "constructor", "constructor2", "circuit_id", "race_id", "race_name", "season",
            "season_from", "season_to", "nationality", "country", "country_demonym", "grid", "pit_lane"]


def rank_by(text):
    """the statistic an all-time team ranking is sorted by: podiums, points or race entries when the question names
    them, otherwise wins ("the most successful team", "most wins ever"). "won the most races" ranks by wins: a winning
    word decides before "races" does."""
    if re.search(r"\bpodiums?\b", text, re.I):
        return "podiums"
    if re.search(r"\bpoints?\b", text, re.I):
        return "points"
    if re.search(r"\b(won|wins?|winning|victor(y|ies)|successful)\b", text, re.I):
        return "wins"
    if re.search(r"\b(races|entries|starts|appearances|grands? prix (entered|contested)|entered|raced)\b", text, re.I):
        return "races"
    return "wins"


def _mentions_anything(raw):
    return any(raw[k] for k in ("drivers", "constructors", "circuits", "races", "nationalities", "countries")) or \
        any(k in raw for k in ("season", "season_from", "grid", "pit_lane"))


def merge(base, new, intent):
    """Replace only the slot types the new message names."""
    out = dict(base)
    if "season" in new:
        for k in ("season_from", "season_to"):
            out.pop(k, None)
    if "season_from" in new:
        out.pop("season", None)
    if "circuit_id" in new and "race_name" not in new:
        out.pop("race_name", None)
        out.pop("race_id", None)
    if "race_name" in new and "circuit_id" not in new:
        out.pop("circuit_id", None)
    if "driver" in new and "driver2" not in new and intent == "head_to_head" and "driver2" in base:
        new = dict(new)
        new["driver2"] = new.pop("driver")                       # "what about Bottas?" swaps the second driver
    out.update(new)
    # a new season with a cached Grand Prix / circuit means that race in the new season
    if out.get("season") and ("race_name" in out or "circuit_id" in out) and \
            ("season" in new or "race_name" in new or "circuit_id" in new):
        circuits = {c for c, v in kg().circuits.items() if v["id"] == out.get("circuit_id")}
        found = kg().find_races(out["season"], name=out.get("race_name"), circuits=circuits)
        out.pop("race_id", None)
        if found:
            out["race_id"] = found[0]["id"]
    return out


def _fit_shared(intent, slots, issues, trace):
    for i in issues:
        if i["type"] == "shared":                    # a driver-or-team name decided without asking
            trace += [i["note"]] if i["note"] not in trace else []
            intent = _fit_intent(intent, i["side"], slots, issues)
    return intent


def _fit_intent(intent, side, slots, issues=()):
    """A driver-or-team name that turned out to be the other side takes the one-entity performance intent with it
    ("How did Williams do?" -> the team -> constructor_performance)."""
    open_driver = any(i.get("slot") in ("driver", "driver2") for i in issues)
    if side == "team" and intent == "driver_performance" and "driver" not in slots and not open_driver:
        return "constructor_performance"
    if side == "driver" and intent == "constructor_performance" and "constructor" not in slots:
        return "driver_performance"
    return intent


def _risky_fix(message):
    """a typo fix into a driver / team name is asked, never assumed ("Please" -> Pease, "lewes" -> Lees): "Did you
    mean ...?" with the closest names to the typed word (full names, forenames, surnames) and the fix itself; on "no"
    the word is dropped from the question"""
    for typed, fixed in corrections(message):
        names = [(t, label(t, [v] if t == "constructor" else v)) for _, _, senses in mentions(fixed.lower())[0]
                 for t, v in senses if t in ("driver", "constructor")]
        if names:
            close = [(t, d) for t, d, _, _ in suggestions(fold(typed)) if t in ("driver", "constructor")]
            return {"type": "did_you_mean", "slot": (close or names)[0][0], "term": typed.lower(),
                    "options": [(n, n) for n in dict.fromkeys(d for _, d in close + names)][:3], "fallback": [],
                    "drop": True}
    return None


def _kinds_of(word):
    return {t for _, _, senses in mentions(fold(word))[0] for t, _ in senses}


def _asked(issues):
    """slots a clarifying question will fill (a driver-or-team name fills one of the two)"""
    return {s: True for i in issues if i["type"] in ("ambiguous", "confirm", "team_or_driver")
            for s in (("driver", "constructor") if i["slot"] == "shared" else (i["slot"],))}


def _topic(intent, slots):
    return intent, slots.get("season"), slots.get("season_from"), slots.get("season_to")


def _replace_name(message, term, name):
    """'How many wins does Messi have?' + 'Felipe Massa' -> 'How many wins does Felipe Massa have?'"""
    rx = r"\b" + r"\s+".join(map(re.escape, term.split())) + r"\b"
    out = re.sub(rx, name, message, count=1, flags=re.I)
    return out if out != message else re.sub(rx, name, fold(message), count=1)


def _fills(pending_slot, slot):
    if pending_slot == "race":
        return slot in ("race_name", "race_id", "circuit_id", "season")
    if pending_slot in ("season_from", "season_to", "season"):
        return slot in ("season", "season_from", "season_to")
    if pending_slot == "nationality":
        return slot in ("nationality", "country_demonym")
    if pending_slot == "circuit":
        return slot == "circuit_id"
    if pending_slot == "venue":
        return slot in ("circuit_id", "race_name", "race_id")
    return slot == pending_slot


def describe(qt, slots):
    """What the assistant understood, e.g. 'which drivers raced for a team in a season (Haas F1 Team)'."""
    known = ", ".join(label(k, v) for k, v in slots.items() if k in ("driver", "driver2", "constructor",
                      "constructor2", "circuit_id", "race_id", "season", "nationality"))
    return qt["desc"] + (f" ({known})" if known else "")


def _ask_options(issue):
    names = [o[1] for o in issue["options"]]
    if issue["type"] == "confirm":
        return f"Do you mean {names[0]}?"
    note = f" (note: {issue['note']})" if issue.get("note") else ""
    listed = ", ".join(names[:-1]) + f" or {names[-1]}" if len(names) > 1 else names[0]
    if issue.get("team_name"):                                     # "the Merc driver" in 2018
        return f"Which {issue['team_name']} driver: {listed}?"
    kind = {"circuit": "circuits", "constructor": "teams", "constructor2": "teams"}.get(issue.get("slot"), "drivers")
    return f"'{issue['term'].title()}' matches several {kind}{note}: {listed}. Which one do you mean?"


def _pick_option(t, options, confirm):
    words = set(re.findall(r"[a-z0-9]+", t))
    if confirm:
        if words & YES:
            return options[0][0]
        if words & {"no", "nope", "not", "n"}:
            return "no"
    for w, i in ORDINAL_PICK.items():
        if re.search(rf"\b(the )?{w}( one)?\b", t) and len(t.split()) <= 4:
            return options[i][0]
    hits = [ref for ref, name in options if set(re.findall(r"[a-z]+", normalize(name))) & words]
    hits = [ref for ref, name in options if set(re.findall(r"[a-z]+", normalize(name))) <= words] or hits
    return hits[0] if len(hits) == 1 else None


def deployed_classifier(llm=True):
    """guard -> LLM (qwen3.8-27b on Groq) -> rules when the API fails. LLM unsure / not a label -> rephrase."""
    import rule_classifier
    if not llm:
        return rule_classifier.classify
    try:
        from llm_classifier import LLMClassifier
        import pandas as pd
        ex = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "classifier_examples.csv")
        from groq_client import APP_BUDGET
        clf = LLMClassifier("groq", model="qwen/qwen3.8-27b", examples=ex, budget=APP_BUDGET)
    except (SystemExit, Exception):
        return rule_classifier.classify

    def classify(text):
        intent, detail = clf.classify(text)
        if intent is None and detail.startswith("API connection error"):
            i2, d2 = rule_classifier.classify(text)
            return i2, f"LLM unavailable, rules fallback: {d2}"
        if intent == "out_of_scope" and not str(detail).startswith("guard"):
            # the scope guard let the message through (it is about F1), but the model refused it: this is what qwen
            # does with vague F1 messages ("Formula 1 stats please"), which need a rephrase, not a refusal. The rules
            # give a second opinion; anything but out of scope from them (an intent or a rephrase) is used.
            i2, d2 = rule_classifier.classify(text)
            if i2 != "out_of_scope":
                return i2, f"LLM said out of scope past the guard; rules: {d2}"
        return intent, detail
    return classify
