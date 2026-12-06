"""Rule-based intent classifier: keyword / pattern matching (with paraphrase patterns) in a fixed priority order.

Order matters and encodes the routing decisions of the intent design:
  scope guard -> prediction (future / hypothetical) -> pit stops
  -> home advantage -> constructor profile -> driver profile
  -> season history (team changes) -> head-to-head (two drivers / two teams / comparison words) -> qualifying & grid
  -> whole season -> one driver -> one team -> race & circuit facts -> otherwise ask to rephrase

Version 2 (after the blind set #2 error analysis): typo fixing (text_norm), first-name aliases, polite requests
("can you show") no longer read as predictions, more paraphrase patterns. Set #2 scores before/after are both reported.
"""
import re

import scope_guard
from lexicon import mention_types
from text_norm import add_vocab, normalize, words_in_patterns

# "can you / could you / would you ..." is a request, not a prediction
MODAL = r"\b(will|would|can|could)(?!\s+(you|u|i|we|someone|anyone)\b)"
RESULT_VERB = r"(finish|make|get|reach|win|score|be on|still|hit|take|grab|land|end up|bag)"

RX = {k: re.compile(v) for k, v in {
    "prediction": r"\b(predict\w*|chances?|odds|probabilit\w*|likel(y|ihood)|forecast|model say|do you think|any (podium )?hope|"
                  r"expect\w*|estimate)\b"
                  rf"|{MODAL}(\s+[\w'-]+){{0,6}}\s+{RESULT_VERB}\b"
                  r"|\bif (he|she|they|\w+)( \w+)? (starts?|lines? up|qualif\w*|were to)\b",
    "pit": r"\b(pit|pits|pitted|pitting|pit ?stops?|pitstops?|stops?|pit crew|crew|(one|two|three|\d)-?stop\w*|stops? per)\b"
           r"|turned their car around",
    "home": r"\b(home|own crowd|home crowd|country of origin|from which country|compared to the rest|native|local tracks?|"
            r"winning nationalit\w*)\b"
            r"|\bnationalit\w*\b.{0,50}\b(won|wins?|winning|victor\w*|successful|podiums?)\b"
            r"|\b(won|wins?|winning|victor\w*|successful|podiums?)\b.{0,30}\bnationalit\w*",
    "profile": r"\b(born|birth\w*|dob|age|aged|how old|how young|youngest|oldest|nationality|nat|come from|comes from|"
               r"car number|race number|car #|permanent (race |car )?number|what number|which number|number does|driver code|"
               r"code|three-letter|abbreviation|debut\w*|drivers from (?!which)|(\w+ )?drivers have raced)\b",
    # who a team IS: origin, debut, first / latest win, its race winners (the team is the subject)
    "team_profile": r"\b(founded|debut\w*|first( ever)? (race|grand prix|gp|entry|season|appearance|win|victory)|how many seasons|since when|how long (has|have|had|did)|ever (won|win|wins|been victorious)(?! (in|at) )|(most recent|latest|last|maiden) (race |grand prix )?(win|victory)|win\w* (its|their) first|(enter|join)\w* (f1|formula)|"
                    r"latest (win|victory)|last (win|victory)|maiden (win|victory)|history|nationality|country of origin|"
                    r"(where|which country) (is|are|was) [\w ]{1,30} (from|based)|based|come from|comes from|"
                    r"(drivers?|who) (have |has |that |who )?(won|win\w*) (a |any )?(races? |grands? prix |gps? )?(for|with)|winning drivers|"
                    r"winners for|race winners)\b",
    "season_changes": r"\b(chang\w* teams?|switch\w*|moved (to|from)|moving teams|jump\w* from|new team|left \w+( \w+)? after|"
                      r"driver moves|roster|line-?up changes|teams? (has|have|did|that) [\w' ]{1,30} (driven|drove|raced|driving)|"
                      r"every team|all teams|career path|teams over the years|which teams)\b",
    "h2h_words": r"\b(head[- ]to[- ]head|side[- ]by[- ]side|versus|vs\.?|beat \w+ more|out-?qualif\w* (who|whom))\b",
    "season_whole": r"\b(most points|topped|top of the|points (leader|ladder|table)|led the points|(constructor|team) that led|"
                    r"led the \d{4} season|leader|champion\w*|world title|"
                    r"(how many|number of|count the) (different )?drivers?|drivers (that|who) (participated|competed|took part)|"
                    r"how big was the field|field|top team|best constructor|"
                    r"(team|constructor) (scored|with|accumulated) the (most|highest)|which (team|constructor) (led|scored|won|had the most))\b",
    "qualifying": r"\b(pole\w*|q[123]s?|qualif\w*|out-?qualif\w*|grid|front[- ]row|start\w* (first|at the front|from p\d+|p1)|"
                  r"started (in |from )?p\d+|"
                  r"places? (gained|lost)|gain\w* [\w ]*(places|positions)|lost [\w ]*(places|positions)|made up [\w ]*(places|positions)|"
                  r"climb\w*|final qualifying|top-ten shootout|shootout)\b",
    "team_all_time": r"\b(which|what) (constructor|team)s? (has|have) (won|the most)|\bconstructors? (with|by) (the )?most\b"
                     r"|\b(rank\w*|list) (of )?(the )?(constructors|teams)\b.*\b(ever|all[- ]time|in history|total)\b",
    "race_facts": r"\b(who won|winner\w*|won the|podium of|top three|finished (second|third)|chequered|checkered|hosted|held|"
                  r"taken place|take place|been run|where is|which country|what city|city and country|located|location|"
                  r"most (wins|victories|races)|most successful|top (three|3) winners|fastest lap|quickest lap|lap time|"
                  r"top speed|in which years)\b",
}.items()}
add_vocab(words_in_patterns(*RX.values()))


def entities(t):
    """Distinct driver and constructor terms, decided exactly as the entity extractor does (a name that is both a
    driver and a team, first names, team families), so the classifier and the extractor never disagree."""
    from entity_extractor import extract, routing_side  # late import: entity_extractor -> text_norm -> rule_classifier
    raw = extract(t)
    side = {d["term"]: routing_side(d, raw) for d in raw["drivers"]}     # driver / team / ask (counts as both)
    drv = {term for term, s in side.items() if s != "team"}
    con = {c["term"] for c in raw["constructors"]} | {term for term, s in side.items() if s != "driver"}
    return drv, con, mention_types(t)


def team_ranking(t):
    """a ranking of teams over more than one season: "which team has the most points in F1 history", "most podiums
    since 2010", "all-time constructor ranking by points". A single season ("most points in 2005") is not one: that is
    the season leader (season_history)."""
    return bool(re.search(r"\b(teams?|constructors?|outfits?|manufacturers?)\b", t)
                and re.search(r"\b(most|rank\w*|top|standings|leaders?)\b", t)
                and re.search(r"\b(wins?|won|victor\w*|podiums?|points|races|entries|starts)\b", t)
                and re.search(r"\b(ever|all[- ]time|of all time|in (f1 |formula (1|one) )?history|since \d{4}|"
                              r"between \d{4} and \d{4}|from \d{4} (to|until|till) \d{4})\b", t))


def classify(text):
    """Returns (intent or None, rule). None means: ask the user to rephrase."""
    oos, why = scope_guard.check(text)
    if oos:
        return "out_of_scope", "guard: " + why
    t = normalize(text)
    drv, con, m = entities(t)
    has = lambda k: bool(RX[k].search(t))

    if has("prediction"):
        return "podium_prediction", "prediction words"
    if has("pit"):
        return "pit_stops", "pit-stop words"
    team_only = con and not (drv - con)                   # a team named; any driver reading is the same name
    if m.get("nationality") and re.search(r"\b(teams?|constructors?|outfits?|manufacturers?)\b", t) \
            and not re.search(r"\bdrivers?\b", t) and not (m.get("race") or m.get("circuit")):
        return "constructor_profile", "nationality + teams, no venue"
    # a team named, or a follow-up about the cached team ("and its first win?")
    team_ref = team_only or (not drv and re.search(r"\b(it|its|the team|that team)\b", t))
    if team_ref and has("team_profile") and not (m.get("race") or m.get("circuit")):
        return "constructor_profile", "a team + team-profile words"
    if has("home"):
        return "home_advantage", "home words"
    if m.get("nationality") and (m.get("race") or m.get("circuit")) and re.search(r"\b(won|win\w*|winner|podium\w*)\b", t):
        return "home_advantage", "nationality + venue + result"
    if m.get("nationality") and re.search(r"\bdrivers?\b", t) and not (m.get("race") or m.get("circuit")):
        return "driver_profile", "nationality + drivers, no venue"
    if has("profile"):
        return "driver_profile", "profile words"
    if not drv and not con and team_ranking(t):          # before team changes: "which teams have the most podiums since"
        return "constructor_performance", "team ranking over time (ever / all-time / since / between)"
    if has("season_changes"):
        return "season_history", "team-change words"
    if len(drv) >= 2 or len(con) >= 2:
        return "head_to_head", f"two entities: {sorted(drv) or sorted(con)}"
    if has("h2h_words"):
        return "head_to_head", "comparison words (second entity missing: ask)"
    if has("qualifying"):
        return "qualifying_grid", "qualifying words"
    if has("season_whole") and not drv and not con:
        return "season_history", "whole-season words"
    if drv:
        return "driver_performance", f"one driver: {sorted(drv)}"
    if con:
        return "constructor_performance", f"one team: {sorted(con)}"
    if has("team_all_time"):
        return "constructor_performance", "team all-time words"
    if has("race_facts") or m.get("race") or m.get("circuit"):
        return "race_circuit_facts", "race / circuit words"
    return None, "F1 question but no rule matched: ask to rephrase"
