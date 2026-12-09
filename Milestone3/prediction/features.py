"""Pre-race features of the MS1 podium model, computed from the Neo4j graph.

The MS1 definitions are reused, not copied: graph rows go through build_model_artifacts.build_driver_race and
build_table. Only races dated before the scored race are read, plus the scored race's entry list (who starts, for
which team) with its finishing order masked, so no result of that race can reach a feature.
  python features.py   -> checks the graph features against artifacts/feature_table.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "graph")]
from build_model_artifacts import build_driver_race, build_table  # noqa: E402
from db import run  # noqa: E402
from podium_model import ARTIFACTS, FEATURES, load_artifacts  # noqa: E402

RANGES = json.loads((ARTIFACTS / "feature_ranges.json").read_text(encoding="utf-8"))
LAST_YEAR = 2024
# label, unit, help: section 5 builds the form from this
META = {
    "grid_eff": ("starting grid position", "grid slot", "1 = pole; a pit-lane start counts as the field size + 1"),
    "pit_lane": ("pit-lane start", "0 / 1", "1 if the car starts from the pit lane"),
    "drv_pod_20": ("driver's podium rate in his last 20 races", "share 0-1", "podiums / races, previous 20 races"),
    "team_pod_3": ("team's podium rate in its last 3 races", "share 0-1", "team podiums / cars, previous 3 race days"),
    "log_prior_starts": ("driver's experience", "log(1 + previous starts)", "0 = first start"),
}
RESULTS = """
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit), (r)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_CONSTRUCTOR]->(k:Constructor), (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.date < date($before) OR ra.raceId = $race
RETURN r.resultId AS resultId, ra.raceId AS raceId, d.driverId AS driverId, k.constructorId AS constructorId,
       r.grid AS grid, r.positionOrder AS positionOrder, st.statusId AS statusId, st.status AS status,
       r.positionText AS positionText, r.laps AS laps, r.number AS number, ra.year AS year, ra.round AS round,
       toString(ra.date) AS date, ra.name AS name, c.circuitId AS circuitId"""
RACE = "MATCH (ra:Race {raceId: $race}) RETURN ra.year AS year, ra.name AS name, toString(ra.date) AS date"


def table(rows):
    """graph rows -> the MS1 modelling table (one row per car on the grid, pre-race features)"""
    df = pd.DataFrame(rows)
    races = df[["raceId", "year", "round", "date", "name", "circuitId"]].drop_duplicates("raceId")
    status = df[["statusId", "status"]].drop_duplicates("statusId")
    return build_table(build_driver_race(df.drop(columns=["status", "year", "round", "date", "name", "circuitId"]),
                                         status, races), races)


def features_for(driver, race, grid=None, pit_lane=None, team=None, season=None):
    """-> {"features": {f: value or None}, "source": {f: "user" | "graph" | "default"}, "field", "race", "team"}
    or {"message"} when the race is not in the data. driver / team may be None (a hypothetical driver / team)."""
    info = (run(RACE, {"race": race})[0] or [None])[0] if race is not None else None
    if not info:
        when = f" ({season})" if season else ""
        return {"message": f"I can only predict races in my data, from 1950 up to the end of {LAST_YEAR}; that race"
                           f"{when} is not in it." if not season or season <= LAST_YEAR else
                           f"I can only predict races up to the end of {LAST_YEAR}; {season} is not in my data."}
    rows = run(RESULTS, {"before": info["date"], "race": race})[0]
    for r in rows:
        if r["raceId"] == race:                     # the scored race: entry list only, finishing order masked
            r["positionOrder"] += 1000
    mine = [r for r in rows if r["raceId"] == race and r["driverId"] == driver]
    t = table(rows)
    row = t[(t.raceId == race) & (t.driverId == driver)]
    if row.empty:                                   # not on this grid (or hypothetical): add the car to the entry list
        team = team if team is not None else (mine[0]["constructorId"] if mine else -1)
        rows = [r for r in rows if r not in mine] + [{**next(r for r in rows if r["raceId"] == race),
            "resultId": 10 ** 9, "driverId": driver if driver is not None else -1, "constructorId": team, "grid": 1,
            "positionOrder": 2000, "statusId": 1, "status": "Finished", "positionText": "1", "laps": 1, "number": None}]
        t = table(rows)
        row = t[(t.raceId == race) & (t.driverId == (driver if driver is not None else -1))]
    row = row.iloc[0]
    field = int(t[t.raceId == race].shape[0])
    f = {k: (None if pd.isna(row[k]) else float(row[k])) for k in ("drv_pod_20", "team_pod_3", "log_prior_starts")}
    src = {k: "graph" if f[k] is not None else "default" for k in f}
    if pit_lane:
        f |= {"pit_lane": 1.0, "grid_eff": float(field + 1)}
        src |= {"pit_lane": "user", "grid_eff": "user"}
    else:
        f["pit_lane"], src["pit_lane"] = 0.0, "user" if pit_lane is not None else "default"
        f["grid_eff"], src["grid_eff"] = (float(grid), "user") if grid else (default_grid(f, field), "default")
    return {"features": {k: f[k] for k in FEATURES}, "source": {k: src[k] for k in FEATURES}, "field": field,
            "race": info | {"race_id": race}, "team": int(row["constructorId"]), "driver": driver,
            "shown": {**f, "grid_eff": whole(f["grid_eff"])} if src["grid_eff"] == "default" else f}  # form: grey defaults


def whole(grid):
    """an estimated grid slot as a whole position for display; the model keeps the exact value"""
    return int(grid + 0.5)


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def default_grid(f, field):
    """no grid given: the saved MICE imputer's estimate from the form features, kept inside the race's grid"""
    x = pd.DataFrame([{k: (np.nan if k == "grid_eff" else f.get(k, np.nan)) for k in FEATURES}], dtype=float)
    return round(float(np.clip(load_artifacts()["imputer"].transform(x)[0, 0], 1, field)), 1)


FILLABLE = ("drv_pod_20", "team_pod_3")         # empty = unknown (a first race / a new team): filled by the saved MICE


def validate(row, field=None, unknown=None):
    """-> (ok, messages). Ranges from artifacts/feature_ranges.json.
    unknown: the form rates the user marked "unknown" (no previous race / new team); only those may be empty, and the
    saved MICE imputer fills them (brief 4a: any other missing value is refused). None = rows built from the graph,
    where an empty rate already means "no previous race" (the explanation cases, the chat's pre-filled row)."""
    msgs = []
    for k in FEATURES:
        v, lo, hi = row.get(k), RANGES[k]["min"], RANGES[k]["max"]
        if v is None or v != v:
            if k not in FILLABLE:
                msgs.append(f"{META[k][0]} is missing.")
            elif unknown is not None and k not in unknown:
                who = "the driver has no previous race" if k == "drv_pod_20" else "the team is new"
                msgs.append(f"{META[k][0]} is missing: enter it, or tick 'unknown' if {who}.")
        elif not lo <= v <= hi:
            if k == "log_prior_starts":                 # the form asks for previous starts, not log(1 + starts)
                n, top = round(float(np.expm1(v)), 1), int(RANGES["prev_races"]["max"])
                msgs.append(f"{META[k][0]} must be between 0 and {top} previous starts; got {n:g}.")
            else:
                msgs.append(f"{META[k][0]} must be between {lo:g} and {hi:g} ({META[k][1]}); got {v:g}.")
    g, pit = row.get("grid_eff"), row.get("pit_lane")
    if pit not in (None, 0, 1, 0.0, 1.0):
        msgs.append("pit-lane start must be 0 or 1.")
    if field and g is not None and g == g:
        if g > field + 1 or (pit == 1 and g != field + 1) or (pit == 0 and g > field):
            msgs.append(f"starting grid position {g:g} does not fit this race: {field} cars on the grid "
                        f"(1-{field}; a pit-lane start is {field + 1}).")
    return not msgs, msgs


def check_definitions():
    """graph features of every car on the grid vs artifacts/feature_table.csv (all races at once)"""
    ref = pd.read_csv(ARTIFACTS / "feature_table.csv")
    got = table(run(RESULTS, {"before": "2100-01-01", "race": -1})[0])
    m = ref.merge(got, on=["raceId", "driverId"], how="outer", suffixes=("", "_g"), indicator=True)
    cols = ["grid_eff", "pit_lane", "drv_pod_20", "team_pod_3", "log_prior_starts", "constructorId"]
    same = np.logical_and.reduce([np.isclose(m[c], m[c + "_g"], atol=1e-9, equal_nan=True) for c in cols])
    m["ok"] = same & m["_merge"].eq("both")
    m["decade"] = (m["year"].fillna(m["year_g"]) // 10 * 10).astype(int)
    print(f"rows: table {len(ref)}, graph {len(got)}; matching {m.ok.sum()}/{len(m)} ({m.ok.mean():.2%})")
    print(m.groupby("decade").ok.agg(["mean", "size"]).round(4).T.to_string())
    print(m.loc[~m.ok, ["raceId", "driverId", "_merge"] + [x for c in cols for x in (c, c + "_g")]].head(20).to_string())


if __name__ == "__main__":
    check_definitions()
