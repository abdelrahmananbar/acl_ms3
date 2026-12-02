"""Out-of-scope decision that never relies on similarity (brief 1.a).

Out of scope is NOT listed exhaustively. It is decided in two steps:
  1. no F1 signal at all (no F1 name and no F1 word)       -> out of scope  (covers every non-F1 question)
  2. an F1 question about data the graph does not hold     -> out of scope  (finite list: the KG's known gaps)
Everything else goes to the classifier; if the classifier is unsure the user is asked to rephrase.
"""
import re

from lexicon import mention_types
from text_norm import add_vocab, normalize, words_in_patterns

# F1 vocabulary: a hit means the message is about Formula 1
F1_WORDS = re.compile(r"\b(f1|formula ?(1|one)|grand prix|grands prix|gp|podiums?|poles?|polesitter|pole[- ]?sitter|qualif\w*|q[123]|"
                       r"grid|pit|pits|pitted|pitting|pit ?stops?|laps?|constructors?|championships?|title|races?|racing|racer|"
                       r"drivers?|teams?|teammates?|wins?|won|victor\w*|triumph\w*|champions?|points?|retire\w*|dnf|finish\w*|seasons?|circuits?|track|"
                       r"rookie|debut\w*|chequered|checkered|crew|stops?|starts?|started|career|line-?up|fastest|front row)\b")

# The knowledge graph's known gaps (MS2 schema): F1 questions it cannot answer.
NOT_IN_GRAPH = {
    "tyres": r"\b(tyres?|tires?|compounds?|softs?|mediums?|hards?|intermediates?|wets)\b",
    "weather": r"\b(weather|rain\w*|wet race|temperature|forecast)\b",
    "sprints": r"\bsprints?\b",
    "lap-by-lap": r"\b(laps? led|led \w+ laps|lead\w* (the most )?laps|laps? (did|has|had|does) [\w ]{1,30} lead|lap chart|gap to|lap \d+ positions?)\b",
    "overtakes / race control": r"\b(overtak\w*|passes|safety car|vsc|red flags?|penalt\w*)\b",
    "off-track": r"\b(salary|salaries|earnings|how much (does|did|do|is) [\w ]{1,30} (earn|make|paid|worth)|get paid|paid|contract\w*|"
                 r"team principal|boss|ceo|sponsor\w*|budget( cap)?|net worth|wife|girlfriend|instagram|social media|"
                 r"website|app|tickets?|merch\w*|tv|broadcast\w*|stream\w*|languages?|netflix|drive to survive)\b",
    "car technology": r"\b(horsepower|hp|engine spec\w*|design\w*|aerodynamic\w*|downforce|chassis|livery|gearbox|set-?ups?|"
                      r"top speed of the car|weight of the car|fuel)\b",
    "other series / sports": r"\b(motogp|moto ?gp|indycar|indy ?500|nascar|formula ?e|formula ?2|f2|f3|wec|le mans|rally|wrc|"
                             r"nba|nfl|nhl|mlb|basketball|baseball|world series|hockey|rugby|boxing|ufc|cycling|tour de france|marathon|"
                             r"football|soccer|champions league|premier league|world cup|tennis|cricket|golf|olympics?)\b",
    "live / future news": r"\b(today|tonight|tomorrow|right now|latest news|rumou?rs?)\b",
}
_NOT_IN_GRAPH = {k: re.compile(v) for k, v in NOT_IN_GRAPH.items()}
add_vocab(words_in_patterns(F1_WORDS, *NOT_IN_GRAPH.values()))
STRONG_TYPES = {"driver", "constructor", "circuit", "race"}   # nationality / country / year alone are not enough


def f1_signal(text):
    types = mention_types(text)
    names = sorted({t for k in STRONG_TYPES for t in types.get(k, ())})
    words = sorted(set(m.group(0) for m in F1_WORDS.finditer(text)))
    return names, words


def scope(text):
    """('gap', reason) | ('no_signal', reason) | ('ok', reason). The session lets a bare follow-up ("2019?",
    "And in 2020?") through 'no_signal' when there is a conversation to continue; a 'gap' is always refused."""
    t = normalize(text)
    for gap, rx in _NOT_IN_GRAPH.items():
        if rx.search(t):
            return "gap", f"asks for {gap}, which the knowledge graph does not contain"
    names, words = f1_signal(t)
    if not names and not words:
        return "no_signal", "no Formula 1 driver, team, circuit, race or term found"
    return "ok", f"F1 signal: names={names} words={words}"


def check(text):
    """Returns (out_of_scope: bool, reason: str) for a message on its own (no conversation context)."""
    kind, why = scope(text)
    return kind != "ok", why
