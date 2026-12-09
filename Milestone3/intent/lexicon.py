"""F1 name lexicon built from the Kaggle CSVs: finds driver / constructor / circuit / race / nationality
mentions in a message. Used by the scope guard and the classifiers to count entities. The full entity
extractor (with disambiguation and the session cache) builds on the same lexicon later.
"""
import csv
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pycountry

DATA = Path(__file__).resolve().parents[2] / "Data"

# surnames that are also ordinary English words: only matched as a full name ("damon hill", not "hill")
COMMON_WORD_SURNAMES = set("""ball banks barber bell brown cannon craft cross crook driver drake duke force fry gaze
gene green grim hall hart hunt ide james jean love lovely mass may miles marsh palm pace pic rose ruby said sharp
simon south speed stuck walker ward webb wilds will martin aston lewis george oliver owen lucas""".split())

COMMON_WORD_FORENAMES = set("will mark rich bill earl dick guy grand prince king chico jean".split())

DRIVER_ALIASES = {"checo": "perez", "max": "max_verstappen", "verstappen": "max_verstappen", "kimi": "raikkonen",
                  "seb": "vettel", "lewis": "hamilton", "nando": "alonso", "schumi": "michael_schumacher",
                  "lando": "norris", "charles": "leclerc", "danny ric": "ricciardo", "hulk": "hulkenberg",
                  # first names that point to one well-known driver
                  "jenson": "button", "rubens": "barrichello", "ayrton": "senna", "fernando": "alonso",
                  "sebastian": "vettel", "valtteri": "bottas", "mika": "hakkinen", "juan manuel": "fangio",
                  "juan manuel fangio": "fangio"}
CONSTRUCTOR_ALIASES = {"redbull": "red_bull", "red bull racing": "red_bull", "rbr": "red_bull", "mercedes amg": "mercedes",
                       "merc": "mercedes", "amg": "mercedes", "scuderia": "ferrari", "alpines": "alpine",
                       "aston": "aston_martin", "toro rosso": "toro_rosso", "alpha tauri": "alphatauri",
                       "racing bulls": "rb", "sauber": "sauber", "kick sauber": "sauber", "the bulls": "red_bull", "bulls": "red_bull",
                       "prancing horse": "ferrari", "tifosi": "ferrari", "silver arrows": "mercedes"}
# generic words stripped from circuit names so "Marina Bay" matches "Marina Bay Street Circuit"
CIRCUIT_GENERIC = r"\b(circuit|circuito|autodromo|autódromo|international|internacional|street|grand prix|park|de|del|di|the|raceway|motor speedway|speedway|ring)\b"
EXTRA_CIRCUIT = {"spa": "spa", "interlagos": "interlagos", "imola": "imola", "zandvoort": "zandvoort", "monza": "monza",
                 "silverstone": "silverstone", "suzuka": "suzuka", "red bull ring": "red_bull_ring", "jeddah": "jeddah",
                 "baku": "baku", "cota": "americas", "yas marina": "yas_marina", "montreal": "villeneuve",
                 "hungaroring": "hungaroring", "sepang": "sepang", "sochi": "sochi",
                 # the data puts Barcelona-Catalunya in the town Montmelo: "Barcelona" = it + Montjuic + Pedralbes,
                 # narrowed by the season (only Catalunya since 1991) or asked
                 "barcelona": "catalunya", "catalunya": "catalunya"}
COUNTRY_DEMONYM = {"uk": "British", "britain": "British", "england": "British", "usa": "American", "united states": "American",
                   "america": "American", "germany": "German", "italy": "Italian", "france": "French", "spain": "Spanish",
                   "brazil": "Brazilian", "finland": "Finnish", "netherlands": "Dutch", "holland": "Dutch", "australia": "Australian",
                   "japan": "Japanese", "mexico": "Mexican", "canada": "Canadian", "monaco": "Monegasque", "thailand": "Thai",
                   "austria": "Austrian", "belgium": "Belgian", "argentina": "Argentine", "new zealand": "New Zealander",
                   "switzerland": "Swiss", "sweden": "Swedish", "denmark": "Danish", "china": "Chinese", "russia": "Russian",
                   "poland": "Polish", "south africa": "South African"}


def fold(s):
    """lower case, accents removed: 'Pérez' -> 'perez'"""
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()


def _read(name):
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def driver_alias_namesakes():
    """alias -> other drivers (driverRefs) whose first name, surname or full name is that alias, checked against the
    data rather than listed by hand, so a new alias can never hide a real namesake."""
    out = {}
    drivers = _read("drivers.csv")
    for a, ref in DRIVER_ALIASES.items():
        out[a] = sorted(r["driverRef"] for r in drivers if r["driverRef"] != ref and a in
                        (fold(r["forename"]), fold(r["surname"]), fold(r["forename"] + " " + r["surname"])))
    return out


@lru_cache(maxsize=1)
def lexicon():
    """term -> set of (type, key). Types: driver, constructor, circuit, race, nationality, country."""
    T = defaultdict(set)
    for r in _read("drivers.csv"):
        ref, sur = r["driverRef"], fold(r["surname"])
        T[fold(r["forename"] + " " + r["surname"])].add(("driver", ref))
        if ref not in COMMON_WORD_SURNAMES:
            T[ref.replace("_", " ")].add(("driver", ref))
        if sur not in COMMON_WORD_SURNAMES:
            T[sur].add(("driver", ref))
        T[fold(r["nationality"])].add(("nationality", r["nationality"]))
        if fold(r["nationality"])[-1] in "ne":                # plural: "italians", "germans", "argentines"
            T[fold(r["nationality"]) + "s"].add(("nationality", r["nationality"]))
        fn = fold(r["forename"])
        if len(fn) >= 4 and fn not in COMMON_WORD_FORENAMES:
            T[fn].add(("forename", ref))       # weak: "Michael" alone -> any Michael (entity extractor asks)
    # A driver alias resolves directly only when no other driver in the data carries that name ("checo", "schumi").
    # A name shared with real drivers ("max", "verstappen", "mika", "charles", "lewis") keeps every namesake, so the
    # entity extractor narrows them by season / race / team and asks (instructors: always ask when drivers differ).
    # Team aliases (CONSTRUCTOR_ALIASES, below) are unchanged.
    namesakes = driver_alias_namesakes()
    for a, ref in DRIVER_ALIASES.items():
        T[a] = {("driver", r) for r in [ref, *namesakes[a]]}
    for r in _read("constructors.csv"):
        ref = r["constructorRef"]
        T[fold(r["name"])].add(("constructor", ref))
        T[ref.replace("_", " ")].add(("constructor", ref))
        # team family: "Lotus-Climax", "Team Lotus", "Lotus F1" all answer to "lotus" (the season narrows it later)
        base = re.split(r"[-\s]", re.sub(r"^team ", "", fold(r["name"])))[0]
        if len(base) >= 4 and base not in {"racing", "force", "toro", "alfa", "aston", "scuderia", "march"}:
            T[base].add(("constructor", ref))
    for a, ref in CONSTRUCTOR_ALIASES.items():
        T[a] = {("constructor", ref)}
    for r in _read("circuits.csv"):
        ref = r["circuitRef"]
        T[fold(r["name"])].add(("circuit", ref))
        short = re.sub(r"\s+", " ", re.sub(CIRCUIT_GENERIC, " ", fold(r["name"]))).strip()
        # short form ("marina bay"), unless it is already a team name ("red bull" from "Red Bull Ring")
        if len(short) > 3 and not any(typ == "constructor" for typ, _ in T.get(short, ())):
            T[short].add(("circuit", ref))
        T[fold(r["location"])].add(("circuit", ref))
        T[ref.replace("_", " ")].add(("circuit", ref))
        T[fold(r["country"])].add(("country", r["country"]))
    for term, ref in EXTRA_CIRCUIT.items():
        T[term].add(("circuit", ref))
    for r in _read("races.csv"):
        T[fold(r["name"])].add(("race", r["name"]))
        T[fold(r["name"]).replace("grand prix", "gp")].add(("race", r["name"]))
        T[fold(r["name"]).replace("grand prix", "grands prix")].add(("race", r["name"]))   # "the most British Grands Prix"
    for c, d in COUNTRY_DEMONYM.items():
        T[c].add(("country", d))
    # world countries (pycountry), so a country with no circuit in the data is seen and answered "no data" instead of
    # being invisible; not a name that is also a driver / team in the data ("Jordan"). (Not filtered by the English word
    # list: that uncased list ranks country names as frequent words, "egypt" 2778, which would hide real countries.)
    for c in pycountry.countries:
        for name in {fold(getattr(c, "common_name", c.name)), fold(c.name)}:
            if not T.get(name):
                T[name].add(("country", getattr(c, "common_name", c.name)))
    for w, d in {"frenchman": "French", "frenchmen": "French", "englishman": "British", "scotsman": "British",
                 "dutchman": "Dutch", "irishman": "Irish", "brit": "British", "brits": "British",
                 "argentinian": "Argentine", "argentinians": "Argentine", "kiwi": "New Zealander", "kiwis": "New Zealander",
                 "aussie": "Australian", "aussies": "Australian", "finn": "Finnish", "finns": "Finnish",
                 "swede": "Swedish", "swedes": "Swedish", "dane": "Danish", "danes": "Danish"}.items():
        T[w].add(("nationality", d))
    T.pop("", None)
    return dict(T)


@lru_cache(maxsize=1)
def _pattern():
    terms = sorted(lexicon(), key=len, reverse=True)   # longest first: "red bull ring" before "red bull"
    return re.compile(r"(?<![a-z0-9])(" + "|".join(map(re.escape, terms)) + r")(?![a-z0-9])")


YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")


def find_mentions(text):
    """[(term, {(type, key), ...}), ...] for every lexicon term in the text, plus years."""
    t = fold(text).replace("'s", "").replace("’s", "")
    out = [(m.group(1), lexicon()[m.group(1)]) for m in _pattern().finditer(t)]
    out += [(y, {("season", y)}) for y in YEAR.findall(t)]
    return out


MASK_ORDER = [("race", "RACE"), ("circuit", "CIRCUIT"), ("constructor", "TEAM"), ("driver", "DRIVER"),
              ("forename", "DRIVER"), ("nationality", "NATIONALITY"), ("country", "COUNTRY")]


def mask_entities(text):
    """'How many podiums did Leclerc get in 2022?' -> 'how many podiums did DRIVER get in YEAR?'
    Used by the embedding classifier so similarity reflects the question form, not the names in it."""
    t = fold(text).replace("'s", "").replace("’s", "")

    def sub(m):
        types = {typ for typ, _ in lexicon()[m.group(1)]}
        return next(tag for typ, tag in MASK_ORDER if typ in types)
    t = _pattern().sub(sub, t)
    return YEAR.sub("YEAR", t)


def mention_types(text):
    """type -> set of distinct matched terms, e.g. {'driver': {'norris', 'ricciardo'}, 'constructor': {'mclaren'}}"""
    by = defaultdict(set)
    for term, senses in find_mentions(text):
        for typ, _ in senses:
            by[typ].add(term)
    # a term that names a race ("monaco grand prix") or circuit should not also count as a driver/constructor
    return dict(by)
