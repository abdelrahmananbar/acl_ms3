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
  4. Entities -> slots (graph IDs). Ambiguous name -> ask (options narrowed by the season / race).
  5. The filled slots pick the question type inside the intent (driver+season -> season stats,
     driver+circuit -> record at the circuit, ...). A missing required slot -> ask for it.
  6. Answerable -> the cache is updated; the result carries intent, question type and Cypher parameters.
"""
import json
import re
from pathlib import Path

import scope_guard
from entity_extractor import extract, label, mentions, resolve, to_params
from kgdata import kg
from text_norm import normalize

INTENTS = {i["name"]: i for i in json.loads((Path(__file__).resolve().parent.parent / "data" / "intents.json")
                                            .read_text(encoding="utf-8"))["intents"]}
REFUSAL = "Sorry, I don't have the knowledge to answer that: it is outside what my Formula 1 knowledge graph covers."
REPHRASE = "I'm not sure what you're asking. Could you rephrase it?"

# words that carry no question of their own: a message made only of these + entities is a follow-up
FILLER = set("""and what about how in for at the then ok okay so same but with of on to was is it that this season seasons
year years instead also too please pls again now there his her he she they them their him if vs versus or a an compared
did do does was were be been as well what's whats hmm right sure cool thanks thank you yes no""".split())

# keyword hints that choose the question type inside an intent (the filled slots do the rest)
QTYPE_HINTS = {k: re.compile(v) for k, v in {
    "dp_career_totals": r"\b(career|all[- ]time|ever|in total|overall|starts)\b",
    "dp_at_circuit": r"\b(average finish\w*|record at|at (the )?circuit|(won|wins?|winning|podiums?|finish\w*) (in|at) (?!(19|20)\d\d))",
    "dp_with_constructor": r"\b(with|for|while (at|driving for)|as a)\b",
    "dp_race_result": r"\b(finish(ed)? (in|at)|place|position|result)\b",
    "cp_reliability": r"\b(reliab\w*|retire\w*|dnfs?|finish(ing)? rate|break\w* down|broke|failures?)\b",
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
    "rc_circuit_top_winners": r"\b(most (wins|victories|successful)|top (three |3 )?winners)\b",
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
    "pp_hypothetical": r"\b(rookie|debutant|new driver|first-time)\b",
}.items()}

# required / optional names in intents.json -> slot keys present in the session
def _has(slots, need):
    return {"circuit": "circuit_id" in slots,
            "race": "race_name" in slots or "race_id" in slots,
            "season": "season" in slots,
            "season_from": "season_from" in slots or "season" in slots,
            "season_to": "season_to" in slots or "season" in slots,
            "nationality": "nationality" in slots or "country_demonym" in slots,
            }.get(need, need in slots)


PRESENT_GROUPS = {"driver": ["driver"], "driver2": ["driver2"], "constructor": ["constructor"],
                  "constructor2": ["constructor2"], "circuit": ["circuit_id"], "race": ["race_name", "race_id"],
                  "season": ["season", "season_from"], "nationality": ["nationality", "country_demonym"],
                  "grid": ["grid"], "pit_lane": ["pit_lane"]}


def pick_qtype(intent, slots, t, prefer=None):
    """Choose the question type: keyword hint (+5), all required slots present (+2), each missing required (-2),
    each present slot the type cannot use (-5: never silently drop something the user named). Ties keep the
    catalogue order."""
    best, best_score = None, -1e9
    present = [g for g, keys in PRESENT_GROUPS.items() if any(k in slots for k in keys)]
    for q in INTENTS[intent]["question_types"]:
        usable = set(q["required"]) | set(q["optional"])
        usable |= {"season"} if usable & {"season_from", "season_to"} else set()
        usable |= {"circuit", "season"} if "race" in usable else set()        # circuit + season = a race
        missing = [r for r in q["required"] if not _has(slots, r)]
        score = (5 if QTYPE_HINTS.get(q["id"]) and QTYPE_HINTS[q["id"]].search(t) else 0) \
            + (2 if not missing else -2 * len(missing)) - 5 * sum(1 for g in present if g not in usable) \
            + (6 if q["id"] == prefer else 0)          # a follow-up keeps the cached question type if it still fits
        if score > best_score:
            best, best_score = q, score
    return best


CLARIFY = {"driver": "Which driver do you mean?", "driver2": "Which driver should I compare with?",
           "constructor": "Which team do you mean?", "constructor2": "Which team should I compare with?",
           "season": "Which season?", "race": "Which Grand Prix (and which year)?", "circuit": "Which circuit?",
           "nationality": "Which nationality?", "season_from": "Which seasons (for example 2014 to 2021)?",
           "season_to": "Which seasons (for example 2014 to 2021)?", "grid": "Which grid position does the driver start from?",
           "pit_lane": "Does the driver start from the pit lane?"}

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
        self.turns = 0

    # ------------------------------------------------------------------ public
    def handle(self, message):
        self.turns += 1
        t = normalize(message)
        if self.pending:
            out = self._answer_pending(message, t)
            if out is not None:
                return out
            self.pending = None                         # not an answer: treat it as a new message
        kind, why = scope_guard.scope(message)
        raw = extract(message)
        refs = [k for k, rx in PRONOUNS.items() if re.search(rx, t)]
        followup = bool(self.intent) and self._is_followup(raw, t, refs)
        # a gap word is always refused; "no F1 signal" only when there is no conversation to continue
        refers_back = any(self._from_cache(r) for r in refs)          # "and his poles?" with a cached driver
        if kind == "gap" or (kind == "no_signal" and not followup and not refers_back):
            return self._result("refuse", message=REFUSAL, trace=[f"guard: {why}", "cache kept"])
        trace = []
        if followup:
            intent, why = self.intent, "follow-up: keeps cached intent"
        else:
            intent, why = self.classify(self._substitute_pronouns(message, refs))
            if intent is None:
                return self._result("rephrase", message=REPHRASE, trace=[f"classifier: {why}", "cache kept"])
            if intent == "out_of_scope":
                return self._result("refuse", message=REFUSAL, trace=[f"classifier: {why}", "cache kept"])
        trace.append(f"intent {intent} ({why})")

        carried = {}
        if followup:
            carried = dict(self.query_slots)
        else:
            for r in refs:                               # pronouns bring the referenced cached values
                carried.update(self._from_cache(r))
            if not _mentions_anything(raw) and self.query_slots:
                carried = {**self.query_slots, **carried}
                trace.append("no entity named: continues the last topic")
        if carried:
            trace.append("carried from cache: " + ", ".join(sorted(carried)))
        new, issues = resolve(raw, carried=carried)
        slots = merge(carried, new, intent)
        return self._finish(intent, slots, issues, t, followup, trace)

    def snapshot(self):
        """The entity cache as shown in the interface."""
        return {"intent": self.intent, "question_type": self.qtype,
                "entities": {k: label(k, v) for k, v in self.entities.items()},
                "pending": self.pending["question"] if self.pending else None}

    # ------------------------------------------------------------------ steps
    def _finish(self, intent, slots, issues, t, followup, trace):
        qt = pick_qtype(intent, slots, t, prefer=self.qtype if followup and intent == self.intent else None)
        blocking = [i for i in issues if i["type"] in ("ambiguous", "confirm")]
        notes = [i["note"] for i in issues if i["type"] == "assumed"]
        if blocking and all(i["type"] == "confirm" for i in blocking):
            # several names each narrowed to one driver: ONE yes/no question for all of them
            for i in blocking:
                slots.pop(i["slot"], None)
            names = [i["options"][0][1] for i in blocking]
            q = f"Do you mean {' and '.join(names)}?"
            self.pending = {"kind": "confirm_all", "picks": {i["slot"]: i["options"][0][0] for i in blocking},
                            "intent": intent, "slots": slots, "issues": [], "text": t, "followup": followup,
                            "question": q, "slot": blocking[0]["slot"]}
            return self._result("clarify", message=q, intent=intent, qtype=qt["id"], slots=slots,
                                trace=trace + ["names narrowed to one driver each: confirm"], followup=followup)
        if blocking:
            issue = blocking[0]
            slots.pop(issue["slot"], None)
            q = _ask_options(issue)
            self.pending = {"kind": "choice", "slot": issue["slot"], "options": issue["options"], "confirm":
                            issue["type"] == "confirm", "intent": intent, "slots": slots, "issues": blocking[1:],
                            "text": t, "followup": followup, "question": q}
            return self._result("clarify", message=q, intent=intent, qtype=qt["id"], slots=slots,
                                trace=trace + [f"ambiguous {issue['slot']}: '{issue['term']}'"], followup=followup)
        missing = [r for r in qt["required"] if not _has(slots, r)]
        if missing and intent != "podium_prediction":     # prediction: the form fills defaults instead
            need = "race" if "race" in missing and "season" in missing else missing[0]
            if need == "season" and "race_name" in slots:
                ask = f"Which year's {slots['race_name']}?"
            else:
                ask = CLARIFY.get(need, f"Which {need}?")
            q = f"I understood: {describe(qt, slots)}. {ask} (If that's not what you meant, please rephrase the whole question.)"
            self.pending = {"kind": "missing", "slot": need, "intent": intent, "slots": slots, "issues": [],
                            "text": t, "followup": followup, "question": q}
            return self._result("clarify", message=q, intent=intent, qtype=qt["id"], slots=slots,
                                trace=trace + [f"missing required {missing} for {qt['id']}"], followup=followup)

        # answerable: update the cache
        self.pending = None
        self.intent, self.qtype, self.query_slots = intent, qt["id"], slots
        self.entities.update({k: v for k, v in slots.items() if k in LABELLED})
        action = "predict" if intent == "podium_prediction" else "answer"
        return self._result(action, intent=intent, qtype=qt["id"], slots=slots, notes=notes,
                            trace=trace + [f"question type {qt['id']}"], followup=followup)

    def _answer_pending(self, message, t):
        p = self.pending
        slots = dict(p["slots"])
        if p["kind"] == "confirm_all":
            words = set(re.findall(r"[a-z]+", t))
            if words & {"yes", "yeah", "yep", "y", "correct", "right", "sure", "exactly"}:
                self.pending = None
                return self._finish(p["intent"], {**slots, **p["picks"]}, [], p["text"], p["followup"],
                                    ["confirmed " + ", ".join(p["picks"].values())])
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
            if pick is None:
                return None
            slots[p["slot"]] = pick
            self.pending = None
            return self._finish(p["intent"], slots, p["issues"], p["text"], p["followup"],
                                [f"clarified {p['slot']} = {label(p['slot'], pick)}"])
        # missing slot: read just that slot from the reply
        raw = extract(message)
        new, issues = resolve(raw, carried=slots)
        filled = {k: v for k, v in new.items() if _fills(p["slot"], k)}
        if not filled and not [i for i in issues if _fills(p["slot"], i["slot"])]:
            return None
        self.pending = None
        slots = merge(slots, new, p["intent"])
        return self._finish(p["intent"], slots, [i for i in issues if _fills(p["slot"], i["slot"])], p["text"],
                            p["followup"], [f"filled missing {p['slot']}"])

    def _is_followup(self, raw, t, refs):
        """Only entities / years / connectors / pronouns left -> follow-up."""
        ms, tt = mentions(t)
        for _, term, _ in sorted(ms, key=lambda m: -len(m[1])):
            tt = tt.replace(term, " ")
        tt = re.sub(r"\b(19[5-9]\d|20[0-4]\d|'\d\d|p\d{1,2}|\d{1,2}(st|nd|rd|th))\b", " ", tt)
        words = [w for w in re.findall(r"[a-z]+", tt) if w not in FILLER]
        return not words and (_mentions_anything(raw) or bool(refs))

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


def _fills(pending_slot, slot):
    if pending_slot == "race":
        return slot in ("race_name", "race_id", "circuit_id", "season")
    if pending_slot in ("season_from", "season_to", "season"):
        return slot in ("season", "season_from", "season_to")
    if pending_slot == "nationality":
        return slot in ("nationality", "country_demonym")
    if pending_slot == "circuit":
        return slot == "circuit_id"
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
    return f"'{issue['term'].title()}' matches several drivers{note}: {listed}. Which one do you mean?"


def _pick_option(t, options, confirm):
    words = set(re.findall(r"[a-z0-9]+", t))
    if confirm:
        if words & {"yes", "yeah", "yep", "y", "correct", "right", "sure", "exactly"}:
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
        clf = LLMClassifier("groq", model="qwen/qwen3.8-27b", examples=ex)
    except (SystemExit, Exception):
        return rule_classifier.classify

    def classify(text):
        intent, detail = clf.classify(text)
        if intent is None and detail.startswith("API connection error"):
            i2, d2 = rule_classifier.classify(text)
            return i2, f"LLM unavailable, rules fallback: {d2}"
        return intent, detail
    return classify
