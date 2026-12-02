"""Create_kg.py - builds the Formula 1 Knowledge Graph in Neo4j (Milestone 2).

Reads the nine CSV files next to this script and the Neo4j credentials from config.txt
(KEY=VALUE lines: URI, USERNAME, PASSWORD and an optional DATABASE). Safe to re-run:
every node and relationship is MERGEd on its unique identifier.
"""
import csv
import sys
import time
from datetime import date
from pathlib import Path

from neo4j import GraphDatabase

HERE = Path(__file__).resolve().parent          # CSVs and config.txt live next to this script
CONFIG_PATH = HERE / "config.txt"
BATCH_SIZE = 1000                                # rows per transaction 
MISSING = {"\\N", ""}                            # how the CSVs write "no value" (\N everywhere, '' in q2/q3)


# ---------------------------------------------------------------- configuration

def read_config(path):
    """Read KEY=VALUE lines by key; order, blank lines and extra keys don't matter."""
    config = {}
    with open(path, encoding="utf-8-sig") as f:              # utf-8-sig: tolerate a BOM
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)                   # first '=' only: passwords may contain '='
            config[key.strip().upper()] = value.strip()
    missing = [k for k in ("URI", "USERNAME", "PASSWORD") if not config.get(k)]
    if missing:
        sys.exit(f"config.txt is missing: {', '.join(missing)}")
    return config


# ---------------------------------------------------------------- type helpers (None = omit the property)

def as_str(value):
    return None if value in MISSING else value


def as_int(value):
    return None if value in MISSING else int(value)


def as_float(value):
    return None if value in MISSING else float(value)


def as_date(value):
    return None if value in MISSING else date.fromisoformat(value)   # a Python date becomes a Neo4j Date


def read_csv(name):
    """All rows of <name>.csv as dicts of raw text (no type guessing)."""
    with open(HERE / f"{name}.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- sources: file, identifier, links

def pit_stop_id(row):
    return f"{row['raceId']}:{row['driverId']}:{row['stop']}"


SOURCES = {   # label: (csv file, id property, function building the id from a row, {link column: parent label})
    "Driver":      ("drivers",      "driverId",      lambda r: as_int(r["driverId"]),      {}),
    "Constructor": ("constructors", "constructorId", lambda r: as_int(r["constructorId"]), {}),
    "Circuit":     ("circuits",     "circuitId",     lambda r: as_int(r["circuitId"]),     {}),
    "Season":      ("seasons",      "year",          lambda r: as_int(r["year"]),          {}),
    "Status":      ("status",       "statusId",      lambda r: as_int(r["statusId"]),      {}),
    "Race":        ("races",        "raceId",        lambda r: as_int(r["raceId"]),
                    {"circuitId": "Circuit", "year": "Season"}),
    "Result":      ("results",      "resultId",      lambda r: as_int(r["resultId"]),
                    {"raceId": "Race", "driverId": "Driver", "constructorId": "Constructor", "statusId": "Status"}),
    "Qualifying":  ("qualifying",   "qualifyId",     lambda r: as_int(r["qualifyId"]),
                    {"raceId": "Race", "driverId": "Driver", "constructorId": "Constructor"}),
    "PitStop":     ("pit_stops",    "eventId",       pit_stop_id,
                    {"raceId": "Race", "driverId": "Driver"}),
}


# ---------------------------------------------------------------- properties: graph name <- (CSV column, type)

PROPERTIES = {
    "Driver": {
        "driverId":    ("driverId",    as_int),
        "driverRef":   ("driverRef",   as_str),
        "number":      ("number",      as_int),
        "code":        ("code",        as_str),
        "forename":    ("forename",    as_str),
        "surname":     ("surname",     as_str),
        "dob":         ("dob",         as_date),
        "nationality": ("nationality", as_str),
    },
    "Constructor": {
        "constructorId":           ("constructorId",  as_int),
        "constructorRef":          ("constructorRef", as_str),
        "constructor_name":        ("name",           as_str),
        "constructor_nationality": ("nationality",    as_str),
    },
    "Circuit": {
        "circuitId":       ("circuitId",  as_int),
        "circuitRef":      ("circuitRef", as_str),
        "circuit_name":    ("name",       as_str),
        "circuit_loc":     ("location",   as_str),
        "circuit_country": ("country",    as_str),
        "lat":             ("lat",        as_float),
        "lng":             ("lng",        as_float),
        "alt":             ("alt",        as_int),
    },
    "Season": {
        "year": ("year", as_int),
    },
    "Status": {
        "statusId": ("statusId", as_int),
        "status":   ("status",   as_str),
    },
    "Race": {
        "raceId": ("raceId", as_int),
        "year":   ("year",   as_int),
        "round":  ("round",  as_int),
        "name":   ("name",   as_str),
        "date":   ("date",   as_date),
        "time":   ("time",   as_str),
    },
    "Result": {
        "resultId":        ("resultId",        as_int),
        "number":          ("number",          as_int),
        "grid":            ("grid",            as_int),
        "position":        ("position",        as_int),
        "positionText":    ("positionText",    as_str),
        "positionOrder":   ("positionOrder",   as_int),
        "points":          ("points",          as_float),
        "laps":            ("laps",            as_int),
        "time":            ("time",            as_str),
        "milliseconds":    ("milliseconds",    as_int),
        "fastestLap":      ("fastestLap",      as_int),
        "rank":            ("rank",            as_int),
        "fastestLapTime":  ("fastestLapTime",  as_str),
        "fastestLapSpeed": ("fastestLapSpeed", as_float),
    },
    "Qualifying": {
        "qualifyId": ("qualifyId", as_int),
        "number":    ("number",    as_int),
        "position":  ("position",  as_int),
        "q1":        ("q1",        as_str),
        "q2":        ("q2",        as_str),
        "q3":        ("q3",        as_str),
    },
    "PitStop": {                               # eventId is built from the row (see SOURCES), not read
        "stop":         ("stop",         as_int),
        "lap":          ("lap",          as_int),
        "time":         ("time",         as_str),
        "duration":     ("duration",     as_str),
        "milliseconds": ("milliseconds", as_int),
    },
}


def node_rows(label, table):
    """One row per CSV line: {id, props, <link columns>}.
    props keeps only the values that are present (missing = omitted); the link ids (e.g. circuitId)
    travel next to props, so they are used to find the parent node but never stored as properties."""
    _, key, make_id, links = SOURCES[label]
    rows = []
    for row in table:
        props = {name: convert(row[column]) for name, (column, convert) in PROPERTIES[label].items()}
        props[key] = make_id(row)                       # the id is always a property (adds the built eventId)
        entry = {"id": props[key], "props": {k: v for k, v in props.items() if v is not None}}
        for column in links:
            entry[column] = as_int(row[column])
        rows.append(entry)
    return rows


def validate_sources(tables):
    """Stop before touching the database if an id is missing or repeated (D11),
    or a link points to a parent that does not exist (D4)."""
    ids = {}
    for label, (file, key, make_id, _) in SOURCES.items():
        values = [make_id(row) for row in tables[file]]
        if any(v is None for v in values):
            sys.exit(f"CHECK FAILED: {file}.csv has rows without {key}")
        if len(set(values)) != len(values):
            sys.exit(f"CHECK FAILED: {file}.csv has repeated {key} values")
        ids[label] = set(values)
    for label, (file, _, _, links) in SOURCES.items():
        for column, parent in links.items():
            unknown = {as_int(row[column]) for row in tables[file]} - ids[parent]
            if unknown:
                sys.exit(f"CHECK FAILED: {file}.{column} has {len(unknown)} values with no {parent} node")
    total = sum(len(tables[file]) for file, *_ in SOURCES.values())
    print(f"checks   : 9 identifiers present and unique, all links resolve ({total:,} source rows)")


# ---------------------------------------------------------------- database helpers

def create_constraints(driver, database):
    """One uniqueness constraint per label: blocks duplicates and indexes the id for fast lookups."""
    for label, (_, key, _, _) in SOURCES.items():
        driver.execute_query(
            f"CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE",
            database_=database)


def run_batches(driver, database, query, rows, stage):
    """Send rows BATCH_SIZE at a time (one transaction each); every batch must process all its rows."""
    start = time.perf_counter()
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i:i + BATCH_SIZE]
        records = driver.execute_query(query, rows=batch, database_=database).records
        loaded = records[0]["loaded"] if records else 0
        if loaded != len(batch):
            sys.exit(f"LOAD FAILED: {stage} batch at row {i}: sent {len(batch)}, processed {loaded}")
    batches = (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"{stage:<12}: {len(rows):>6,} rows {batches:>3} batches {time.perf_counter() - start:6.1f}s")


def load_entity(driver, database, label, table):
    """Standalone entity label (no outgoing relationships): MERGE on the id, then set exactly its properties."""
    key = SOURCES[label][1]
    query = f"""
        UNWIND $rows AS row
        MERGE (n:{label} {{{key}: row.id}})
        SET n = row.props
        RETURN count(*) AS loaded
    """
    run_batches(driver, database, query, node_rows(label, table), label)


RACE_QUERY = """
    UNWIND $rows AS row
    MATCH (c:Circuit {circuitId: row.circuitId})
    MATCH (s:Season {year: row.year})
    MERGE (r:Race {raceId: row.id})
    SET r = row.props
    MERGE (r)-[:AT_CIRCUIT]->(c)
    MERGE (r)-[:IN_SEASON]->(s)
    RETURN count(*) AS loaded
"""


def load_races(driver, database, table):
    """Race nodes with their two outgoing relationships; Circuit and Season must already exist."""
    run_batches(driver, database, RACE_QUERY, node_rows("Race", table), "Race")


RESULT_QUERY = """
    UNWIND $rows AS row
    MATCH (ra:Race {raceId: row.raceId})
    MATCH (d:Driver {driverId: row.driverId})
    MATCH (c:Constructor {constructorId: row.constructorId})
    MATCH (st:Status {statusId: row.statusId})
    MERGE (r:Result {resultId: row.id})
    SET r = row.props
    MERGE (r)-[:FOR_RACE]->(ra)
    MERGE (r)-[:BY_DRIVER]->(d)
    MERGE (r)-[:FOR_CONSTRUCTOR]->(c)
    MERGE (r)-[:HAS_STATUS]->(st)
    RETURN count(*) AS loaded
"""


def load_results(driver, database, table):
    """Result fact nodes with their four outgoing relationships; all four parents must already exist."""
    run_batches(driver, database, RESULT_QUERY, node_rows("Result", table), "Result")


QUALIFYING_QUERY = """
    UNWIND $rows AS row
    MATCH (ra:Race {raceId: row.raceId})
    MATCH (d:Driver {driverId: row.driverId})
    MATCH (c:Constructor {constructorId: row.constructorId})
    MERGE (q:Qualifying {qualifyId: row.id})
    SET q = row.props
    MERGE (q)-[:FOR_RACE]->(ra)
    MERGE (q)-[:BY_DRIVER]->(d)
    MERGE (q)-[:FOR_CONSTRUCTOR]->(c)
    RETURN count(*) AS loaded
"""


def load_qualifying(driver, database, table):
    """Qualifying fact nodes with their three outgoing relationships."""
    run_batches(driver, database, QUALIFYING_QUERY, node_rows("Qualifying", table), "Qualifying")


PITSTOP_QUERY = """
    UNWIND $rows AS row
    MATCH (ra:Race {raceId: row.raceId})
    MATCH (d:Driver {driverId: row.driverId})
    MERGE (p:PitStop {eventId: row.id})
    SET p = row.props
    MERGE (p)-[:FOR_RACE]->(ra)
    MERGE (p)-[:BY_DRIVER]->(d)
    RETURN count(*) AS loaded
"""


def load_pit_stops(driver, database, table):
    """PitStop fact nodes (eventId = raceId:driverId:stop) with their two outgoing relationships."""
    run_batches(driver, database, PITSTOP_QUERY, node_rows("PitStop", table), "PitStop")


def report_counts(driver, database):
    """Nodes per label and relationships per type, plus the totals."""
    nodes = driver.execute_query(
        "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS n ORDER BY label",
        database_=database).records
    rels = driver.execute_query(
        "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n ORDER BY type",
        database_=database).records
    for r in nodes:
        print(f"  node  {r['label']:<16}{r['n']:>7,}")
    for r in rels:
        print(f"  rel   {r['type']:<16}{r['n']:>7,}")
    print(f"TOTAL    : {sum(r['n'] for r in nodes):,} nodes | {sum(r['n'] for r in rels):,} relationships")


# ---------------------------------------------------------------- main

def main():
    started = time.perf_counter()
    config = read_config(CONFIG_PATH)
    database = config.get("DATABASE") or None                  # None = the server's default database

    tables = {file: read_csv(file) for file, *_ in SOURCES.values()}
    validate_sources(tables)                                    

    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    try:
        driver.verify_connectivity()
        step = time.perf_counter()
        create_constraints(driver, database)
        print(f"{'constraints':<12}: {len(SOURCES):>6} labels  {time.perf_counter() - step:6.1f}s")

        # entities first (the parents), then facts
        for label in ("Driver", "Constructor", "Circuit", "Season", "Status"):
            load_entity(driver, database, label, tables[SOURCES[label][0]])
        load_races(driver, database, tables["races"])
        load_results(driver, database, tables["results"])
        load_qualifying(driver, database, tables["qualifying"])
        load_pit_stops(driver, database, tables["pit_stops"])

        report_counts(driver, database)
    finally:
        driver.close()
    print(f"DONE     : {time.perf_counter() - started:.1f}s total")


if __name__ == "__main__":
    main()
