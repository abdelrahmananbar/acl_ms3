"""Reference data for entity resolution, read once from the Kaggle CSVs (the same data the knowledge graph holds).

Gives names <-> IDs and who took part when, so the entity extractor can turn "Schumacher" into driverIds and
narrow an ambiguous name by the season or race in the question. It never answers questions: answers come
from the graph through the Cypher templates.
"""
import csv
from collections import defaultdict
from functools import lru_cache

from lexicon import DATA, fold


def _read(name):
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return [{k: (v if v != r"\N" else "") for k, v in r.items()} for r in csv.DictReader(f)]


class KG:
    def __init__(self):
        self.drivers = {r["driverRef"]: {"id": int(r["driverId"]), "ref": r["driverRef"],
                                         "name": f"{r['forename']} {r['surname']}", "forename": fold(r["forename"]),
                                         "surname": fold(r["surname"]), "nationality": r["nationality"]}
                        for r in _read("drivers.csv")}
        self.constructors = {r["constructorRef"]: {"id": int(r["constructorId"]), "ref": r["constructorRef"], "name": r["name"]}
                             for r in _read("constructors.csv")}
        self.circuits = {r["circuitRef"]: {"id": int(r["circuitId"]), "ref": r["circuitRef"], "name": r["name"],
                                           "location": r["location"], "country": r["country"]}
                         for r in _read("circuits.csv")}
        circuit_ref_by_id = {c["id"]: ref for ref, c in self.circuits.items()}
        self.races = [{"id": int(r["raceId"]), "year": int(r["year"]), "round": int(r["round"]), "name": r["name"],
                       "date": r["date"], "circuit": circuit_ref_by_id[int(r["circuitId"])]} for r in _read("races.csv")]
        self.race_by_id = {r["id"]: r for r in self.races}
        self.max_year = max(r["year"] for r in self.races)
        self.min_year = min(r["year"] for r in self.races)
        driver_ref_by_id = {d["id"]: ref for ref, d in self.drivers.items()}
        con_ref_by_id = {c["id"]: ref for ref, c in self.constructors.items()}
        self.drivers_by_year, self.drivers_by_race = defaultdict(set), defaultdict(set)
        self.constructors_by_year = defaultdict(set)
        self.team_entries = defaultdict(int)          # race entries per constructor
        self.team_drivers = defaultdict(set)          # (year, constructor) -> its drivers that season
        self.starts = defaultdict(int)                 # race entries per driver: how well known a namesake is
        for r in _read("results.csv"):
            race = self.race_by_id[int(r["raceId"])]
            d, c = driver_ref_by_id[int(r["driverId"])], con_ref_by_id[int(r["constructorId"])]
            self.drivers_by_year[race["year"]].add(d)
            self.drivers_by_race[race["id"]].add(d)
            self.constructors_by_year[race["year"]].add(c)
            self.starts[d] += 1
            self.team_entries[c] += 1
            self.team_drivers[race["year"], c].add(d)
        # circuits a Grand Prix name has used: "Brazilian Grand Prix" -> {interlagos, jacarepagua}
        self.circuits_of_race_name = defaultdict(set)
        for r in self.races:
            self.circuits_of_race_name[r["name"]].add(r["circuit"])

    def find_races(self, year, name=None, circuits=None, country=None):
        """Races of one season matching a Grand Prix name, a set of circuits or a country (first that matches)."""
        season = [r for r in self.races if r["year"] == year]
        if name:
            hit = [r for r in season if r["name"] == name]
            if hit:
                return hit
            # renamed races: the 2022 race at Interlagos is the "Sao Paulo Grand Prix"
            circuits = (circuits or set()) | self.circuits_of_race_name.get(name, set())
        if circuits:
            hit = [r for r in season if r["circuit"] in circuits]
            if hit:
                return hit
        if country:
            return [r for r in season if fold(self.circuits[r["circuit"]]["country"]) == fold(country)]
        return []

    def race_label(self, race_id):
        r = self.race_by_id[race_id]
        return f"{r['year']} {r['name']}"


@lru_cache(maxsize=1)
def kg():
    return KG()
