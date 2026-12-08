"""Parameterised Cypher templates: one per question type (intents.json), MS2 schema and directions unchanged.

  (Result)-[:FOR_RACE]->(Race)-[:IN_SEASON]->(Season)      (Race)-[:AT_CIRCUIT]->(Circuit)
  (Result)-[:BY_DRIVER]->(Driver)   (Result)-[:FOR_CONSTRUCTOR]->(Constructor)   (Result)-[:HAS_STATUS]->(Status)
  (Qualifying)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR]->...       (PitStop)-[:FOR_RACE|BY_DRIVER]->...

Rules: parameters only (user text is never concatenated into Cypher); named columns; every template ends with
LIMIT or an aggregation; aggregate-only templates are guarded (WHERE n > 0) so an empty match returns NO row,
which the caller reports as "the knowledge graph has no data for that".
Conventions taken from MS2: finished = status 'Finished' or '+N Laps'; non-starters (DNQ / DNPQ / 107% / Withdrew)
excluded from starts; points are Grand Prix points as stored (no sprints, no dropped scores).
"""
import re


SEASON = "($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)"
NAME = "d.forename + ' ' + d.surname"
WINS = "count(CASE WHEN r.position = 1 THEN 1 END)"
PODIUMS = "count(CASE WHEN r.position <= 3 THEN 1 END)"
HOME = "c.circuit_country IN coalesce($home_countries[trim(d.nationality)], [])"
NO_INDY = "ra.name <> 'Indianapolis 500'"

NON_STARTS = ["Did not qualify", "Did not prequalify", "107% Rule", "Withdrew"]
MAX_STOP_MS = 60000          # pit stops over 60 s are red-flag stoppages / repairs, not service stops

# driver nationality -> circuit countries that count as "home" (passed as a parameter, not hard-coded in Cypher)
HOME_COUNTRIES = {
    "British": ["UK"], "American": ["USA", "United States"], "American-Italian": ["USA", "United States", "Italy"],
    "German": ["Germany"], "East German": ["Germany"], "Italian": ["Italy"], "French": ["France"], "Spanish": ["Spain"],
    "Brazilian": ["Brazil"], "Austrian": ["Austria"], "Belgian": ["Belgium"], "Dutch": ["Netherlands"],
    "Canadian": ["Canada"], "Mexican": ["Mexico"], "Japanese": ["Japan"], "Australian": ["Australia"],
    "Monegasque": ["Monaco"], "Swiss": ["Switzerland"], "Swedish": ["Sweden"], "Argentine": ["Argentina"],
    "Argentinian": ["Argentina"], "Argentine-Italian": ["Argentina", "Italy"], "South African": ["South Africa"],
    "Portuguese": ["Portugal"], "Hungarian": ["Hungary"], "Russian": ["Russia"], "Chinese": ["China"],
    "Malaysian": ["Malaysia"], "Indian": ["India"],
}
# a nationality as the user names it -> the spellings stored on Driver nodes
NATIONALITY_VARIANTS = {"Argentine": ["Argentine", "Argentinian", "Argentine-Italian"],
                        "American": ["American", "American-Italian"], "German": ["German", "East German"]}

T = {}

# Templates whose answer is nodes, though their Cypher also counts: the answer is a node picked by a stored property
# (birth date, race date, nationality, team) or listed as a set, so the trace draws it (brief 5.3). Any other template
# that aggregates (count / sum / avg / max / min) answers with a computed number, a value, even when a name comes with it.
LISTS_ENTITIES = {"cp_driver_lineup", "cf_winning_drivers", "pf_by_nationality", "cf_by_nationality", "sh_team_changes",
                  "pf_youngest_in_season", "cf_first_win", "ha_last_home_win", "cf_bio"}

# ------------------------------------------------------------------------------------------- driver performance
T["dp_season_stats"] = T["dp_career_totals"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {SEASON}
RETURN {NAME} AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       sum(r.points) AS points, {WINS} AS wins, {PODIUMS} AS podiums,
       count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts, min(r.position) AS best_finish"""

T["dp_at_circuit"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit_id}}),
      (ra)-[:IN_SEASON]->(s:Season), (r)-[:HAS_STATUS]->(st:Status)
WHERE {SEASON} AND NOT st.status IN $non_starts
WITH d, c, r, s ORDER BY s.year
RETURN {NAME} AS driver, c.circuit_name AS circuit, count(r) AS starts,
       round(avg(r.positionOrder), 2) AS avg_finish_position, count(r.position) AS classified_finishes,
       {WINS} AS wins, {PODIUMS} AS podiums, min(r.position) AS best_finish, collect(DISTINCT s.year)[..25] AS seasons"""

T["dp_with_constructor"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor),
      (r)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND {SEASON}
RETURN {NAME} AS driver, collect(DISTINCT c.constructor_name) AS team, min(s.year) AS first_season,
       max(s.year) AS last_season, count(r) AS race_entries, sum(r.points) AS points, {WINS} AS wins, {PODIUMS} AS podiums"""

T["dp_race_result"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {{raceId: $race_id}}),
      (r)-[:HAS_STATUS]->(st:Status), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN {NAME} AS driver, ra.year AS season, ra.name AS race, c.constructor_name AS team, r.grid AS grid,
       r.positionText AS finish, r.points AS points, st.status AS status
LIMIT 1"""

# --------------------------------------------------------------------------------------- constructor performance
T["cp_season_stats"] = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND {SEASON}
WITH collect(DISTINCT c.constructor_name) AS team, min(s.year) AS first_season, max(s.year) AS last_season,
     count(DISTINCT ra) AS races, count(r) AS car_entries, sum(r.points) AS points, {WINS} AS wins, {PODIUMS} AS podiums
WHERE car_entries > 0
RETURN team, first_season, last_season, races, car_entries, points, wins, podiums
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

T["cp_reliability"] = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE c.constructorId IN $constructor_ids AND {SEASON} AND NOT st.status IN $non_starts
WITH st.status AS status, count(r) AS n, min(s.year) AS y0, max(s.year) AS y1, collect(DISTINCT c.constructor_name) AS names
WITH status, n, y0, y1, names, (status = 'Finished' OR status STARTS WITH '+') AS finished
ORDER BY n DESC, status
WITH sum(n) AS starts, sum(CASE WHEN finished THEN n ELSE 0 END) AS classified_finishes,
     collect(CASE WHEN NOT finished THEN status + ' (' + toString(n) + ')' END)[..6] AS top_retirement_reasons,
     min(y0) AS first_season, max(y1) AS last_season, head(collect(names)) AS team
WHERE starts > 0
RETURN team, first_season, last_season, starts, classified_finishes, starts - classified_finishes AS retirements,
       round(100.0 * classified_finishes / starts, 1) AS finish_rate_pct, top_retirement_reasons
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

T["cp_driver_lineup"] = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND {SEASON}
RETURN {NAME} AS driver, collect(DISTINCT c.constructor_name) AS team, count(r) AS race_entries,
       sum(r.points) AS points, min(s.year) AS first_season, max(s.year) AS last_season
ORDER BY race_entries DESC, driver
LIMIT 20"""

T["cp_at_circuit"] = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {{circuitId: $circuit_id}}),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND {SEASON}
WITH ci, c, r, ra, s ORDER BY s.year
RETURN ci.circuit_name AS circuit, collect(DISTINCT c.constructor_name) AS team, count(DISTINCT ra) AS races,
       {WINS} AS wins, {PODIUMS} AS podiums, collect(DISTINCT CASE WHEN r.position = 1 THEN s.year END) AS winning_seasons"""

T["cp_all_time"] = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($constructor_ids IS NULL OR c.constructorId IN $constructor_ids) AND {SEASON}
WITH CASE WHEN $constructor_ids IS NULL THEN c.constructor_name ELSE 'selected' END AS grp, c, r, ra, s
WITH grp, collect(DISTINCT c.constructor_name)[..6] AS team, count(DISTINCT ra) AS races, {WINS} AS wins,
     {PODIUMS} AS podiums, sum(r.points) AS points, min(s.year) AS first_season, max(s.year) AS last_season
RETURN team, races, wins, podiums, points, first_season, last_season
ORDER BY CASE $rank_by WHEN 'podiums' THEN podiums WHEN 'races' THEN races WHEN 'points' THEN points ELSE wins END DESC,
         wins DESC, podiums DESC, head(team)
LIMIT 10"""

# ------------------------------------------------------------------------------------------------- head to head
T["hh_finish_ahead"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver2_id}}),
      (ra)-[:IN_SEASON]->(s:Season), (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor), (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WHERE {SEASON} AND ($constructor_ids IS NULL OR (c1.constructorId IN $constructor_ids AND c2.constructorId IN $constructor_ids))
WITH d, d2, count(DISTINCT ra) AS shared_races, count(CASE WHEN c1 = c2 THEN 1 END) AS as_teammates,
     count(CASE WHEN r1.position IS NOT NULL AND r2.position IS NOT NULL THEN 1 END) AS both_classified,
     count(CASE WHEN r1.position < r2.position THEN 1 END) AS a_ahead,
     count(CASE WHEN r2.position < r1.position THEN 1 END) AS b_ahead,
     count(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 END) AS a_order,
     count(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 END) AS b_order,
     min(s.year) AS first_season, max(s.year) AS last_season
RETURN {NAME} AS driver_a, d2.forename + ' ' + d2.surname AS driver_b, first_season, last_season, shared_races,
       as_teammates, both_classified, a_ahead AS driver_a_finished_ahead, b_ahead AS driver_b_finished_ahead,
       a_order AS driver_a_ahead_in_finishing_order, b_order AS driver_b_ahead_in_finishing_order
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

T["hh_season_points"] = T["hh_career"] = f"""
UNWIND [$driver_id, $driver2_id] AS id
MATCH (d:Driver {{driverId: id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {SEASON}
RETURN {NAME} AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       sum(r.points) AS points, {WINS} AS wins, {PODIUMS} AS podiums, count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts
ORDER BY points DESC, driver
LIMIT 2"""

T["hh_qualifying"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(q1:Qualifying)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(q2:Qualifying)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver2_id}}),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE {SEASON}
WITH d, d2, count(DISTINCT ra) AS shared_sessions, count(CASE WHEN q1.position < q2.position THEN 1 END) AS a_ahead,
     count(CASE WHEN q2.position < q1.position THEN 1 END) AS b_ahead, min(s.year) AS first_season, max(s.year) AS last_season
RETURN {NAME} AS driver_a, d2.forename + ' ' + d2.surname AS driver_b, first_season, last_season, shared_sessions,
       a_ahead AS driver_a_qualified_ahead, b_ahead AS driver_b_qualified_ahead
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

T["hh_constructors"] = f"""
UNWIND [{{side: 'A', ids: $constructor_ids}}, {{side: 'B', ids: $constructor2_ids}}] AS t
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN t.ids AND {SEASON}
RETURN t.side AS side, collect(DISTINCT c.constructor_name) AS team, count(DISTINCT ra) AS races,
       sum(r.points) AS points, {WINS} AS wins, {PODIUMS} AS podiums
ORDER BY side
LIMIT 2"""

# ------------------------------------------------------------------------------------------ race & circuit facts
T["rc_winner_podium"] = f"""
MATCH (ra:Race {{raceId: $race_id}})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_CONSTRUCTOR]->(c:Constructor), (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE r.position <= 3
RETURN ra.year AS season, ra.name AS race, ci.circuit_name AS circuit, r.position AS position, {NAME} AS driver,
       c.constructor_name AS team, r.time AS race_time, r.points AS points
ORDER BY position
LIMIT 3"""

T["rc_races_at_circuit"] = """
MATCH (ci:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(ra:Race)-[:IN_SEASON]->(s:Season)
WITH ci, s.year AS year, ra.name AS name
ORDER BY year
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS city, ci.circuit_country AS country, count(*) AS races_held,
       min(year) AS first_season, max(year) AS last_season, collect(DISTINCT name) AS grand_prix_names,
       collect(year) AS seasons"""

T["rc_circuit_location"] = """
MATCH (ci:Circuit {circuitId: $circuit_id})
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS city, ci.circuit_country AS country, ci.lat AS latitude,
       ci.lng AS longitude
LIMIT 1"""

T["rc_circuit_top_winners"] = f"""
MATCH (ci:Circuit {{circuitId: $circuit_id}})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(r:Result {{position: 1}})-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE {SEASON}
WITH ci, d, s ORDER BY s.year
RETURN ci.circuit_name AS circuit, {NAME} AS driver, count(*) AS wins, collect(s.year) AS seasons
ORDER BY wins DESC, driver
LIMIT 5"""

T["rc_fastest_lap"] = f"""
MATCH (ra:Race {{raceId: $race_id}})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.rank = 1
RETURN ra.year AS season, ra.name AS race, {NAME} AS driver, c.constructor_name AS team,
       r.fastestLapTime AS lap_time, r.fastestLap AS on_lap, r.fastestLapSpeed AS average_speed_kph
LIMIT 1"""

# ---------------------------------------------------------------------------------------------- qualifying & grid
T["qg_race_pole"] = f"""
MATCH (ra:Race {{raceId: $race_id}})<-[:FOR_RACE]-(r:Result {{grid: 1}})-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
OPTIONAL MATCH (ra)<-[:FOR_RACE]-(q:Qualifying {{position: 1}})-[:BY_DRIVER]->(qd:Driver)
RETURN ra.year AS season, ra.name AS race, {NAME} AS started_from_pole, c.constructor_name AS team,
       r.positionText AS race_finish, qd.forename + ' ' + qd.surname AS fastest_in_qualifying
LIMIT 1"""

T["qg_driver_poles"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {SEASON}
RETURN {NAME} AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts,
       count(CASE WHEN r.grid = 1 AND r.position = 1 THEN 1 END) AS wins_from_pole"""

T["qg_grid_gains"] = f"""
MATCH (ra:Race {{raceId: $race_id}})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid > 0 AND r.position IS NOT NULL
WITH ra, d, r, r.grid - r.position AS gained
ORDER BY gained DESC, r.position
WITH ra, collect({{driver: {NAME}, grid: r.grid, finish: r.position, gained: gained}}) AS rows
RETURN ra.year AS season, ra.name AS race, [x IN rows WHERE x.gained > 0][..5] AS most_places_gained,
       [x IN reverse(rows) WHERE x.gained < 0][..3] AS most_places_lost"""

T["qg_q3_appearances"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {SEASON} AND s.year >= 2006
RETURN {NAME} AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(q) AS qualifying_sessions,
       count(CASE WHEN q.q3 IS NOT NULL AND q.q3 <> '' THEN 1 END) AS q3_appearances"""

T["qg_pole_conversion"] = f"""
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit), (ra)-[:IN_SEASON]->(s:Season), (r)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid = 1 AND ($driver_id IS NULL OR d.driverId = $driver_id) AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
  AND {SEASON}
WITH count(r) AS pole_starts, count(CASE WHEN r.position = 1 THEN 1 END) AS wins_from_pole,
     min(s.year) AS first_season, max(s.year) AS last_season,
     CASE WHEN $driver_id IS NULL THEN 'all drivers' ELSE head(collect(DISTINCT {NAME})) END AS who,
     CASE WHEN $circuit_id IS NULL THEN 'all circuits' ELSE head(collect(DISTINCT ci.circuit_name)) END AS where
WHERE pole_starts > 0
RETURN who, where, first_season, last_season, pole_starts, wins_from_pole,
       round(100.0 * wins_from_pole / pole_starts, 1) AS conversion_pct
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

# --------------------------------------------------------------------------------------------------- pit stops
T["ps_fastest_in_race"] = f"""
MATCH (ra:Race {{raceId: $race_id}})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds IS NOT NULL
RETURN ra.year AS season, ra.name AS race, {NAME} AS driver, p.lap AS lap, p.stop AS stop_number,
       p.duration AS duration, p.milliseconds AS milliseconds
ORDER BY milliseconds ASC, driver, lap
LIMIT 5"""

T["ps_avg_stops_driver"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {SEASON}
WITH d, ra, s, count(p) AS stops
RETURN {NAME} AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(ra) AS races_with_stops,
       sum(stops) AS total_stops, round(avg(stops), 2) AS avg_stops_per_race, max(stops) AS most_in_one_race"""

T["ps_team_stop_times"] = f"""
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season),
      (p)-[:BY_DRIVER]->(d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {SEASON} AND ($race_id IS NULL OR ra.raceId = $race_id) AND p.milliseconds < $max_stop_ms
  AND ($constructor_ids IS NULL OR c.constructorId IN $constructor_ids
       OR ($constructor2_ids IS NOT NULL AND c.constructorId IN $constructor2_ids))
WITH c.constructor_name AS team, count(p) AS stops, percentileCont(p.milliseconds, 0.5) AS median_ms,
     min(p.milliseconds) AS fastest_ms, avg(p.milliseconds) AS mean_ms
RETURN team, stops, round(median_ms / 1000.0, 3) AS median_s, round(fastest_ms / 1000.0, 3) AS fastest_s,
       round(mean_ms / 1000.0, 3) AS mean_s
ORDER BY median_s, team
LIMIT 12"""

T["ps_stops_in_race"] = f"""
MATCH (ra:Race {{raceId: $race_id}})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE $driver_id IS NULL OR d.driverId = $driver_id OR d.driverId = $driver2_id
WITH ra, d, p ORDER BY p.stop
RETURN ra.year AS season, ra.name AS race, {NAME} AS driver, count(p) AS stops, collect(p.lap) AS on_laps
ORDER BY stops DESC, driver
LIMIT 25"""

# --------------------------------------------------------------------------------------------- season & history
T["sh_points_leader"] = f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {SEASON}
RETURN {NAME} AS driver, sum(r.points) AS points, {WINS} AS wins, {PODIUMS} AS podiums
ORDER BY points DESC, wins DESC, driver
LIMIT 5"""

T["sh_constructor_leader"] = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {SEASON}
RETURN c.constructor_name AS team, sum(r.points) AS points, {WINS} AS wins, {PODIUMS} AS podiums
ORDER BY points DESC, wins DESC, team
LIMIT 5"""

T["sh_driver_count"] = f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season), (r)-[:HAS_STATUS]->(st:Status)
WHERE {SEASON}
WITH count(DISTINCT d) AS drivers_entered, count(DISTINCT CASE WHEN NOT st.status IN $non_starts THEN d END) AS drivers_started,
     count(DISTINCT ra) AS races, min(s.year) AS first_season, max(s.year) AS last_season
WHERE drivers_entered > 0
RETURN first_season, last_season, races, drivers_entered, drivers_started
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

T["sh_team_changes"] = f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE s.year IN [$season_from, $season_to]
WITH d, s.year AS year, c, count(r) AS entries
ORDER BY entries DESC, c.constructorId          // a tie goes to the lower constructorId, as in MS2 query 5
WITH d, year, head(collect(c)) AS main_team
WITH d, collect({{year: year, team: main_team}}) AS seasons
WHERE size(seasons) = 2
WITH d, [x IN seasons WHERE x.year = $season_from][0].team AS before, [x IN seasons WHERE x.year = $season_to][0].team AS after
WHERE before <> after AND ($constructor_ids IS NULL OR before.constructorId IN $constructor_ids
                           OR after.constructorId IN $constructor_ids)
RETURN {NAME} AS driver, $season_from AS from_season, before.constructor_name AS team_before,
       $season_to AS to_season, after.constructor_name AS team_after
ORDER BY driver
LIMIT 40"""

T["sh_driver_teams"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season),
      (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, s, c ORDER BY c.constructor_name
WITH d, s.year AS season, collect(DISTINCT c.constructor_name) AS teams
ORDER BY season
RETURN {NAME} AS driver, season, teams
LIMIT 30"""

# ---------------------------------------------------------------------------------------------- driver profile
T["pf_bio"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})
RETURN {NAME} AS driver, d.dob AS date_of_birth, d.nationality AS nationality,
       duration.between(d.dob, date()).years AS age_today, d.number AS car_number, d.code AS code
LIMIT 1"""

T["pf_number_code"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})
RETURN {NAME} AS driver, d.number AS permanent_number, d.code AS code
LIMIT 1"""

T["pf_debut_age"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)
WITH d, ra ORDER BY ra.date ASC LIMIT 1
RETURN {NAME} AS driver, d.dob AS date_of_birth, ra.year AS debut_season, ra.name AS debut_race, ra.date AS debut_date,
       duration.between(d.dob, ra.date).years AS age_years, duration.inDays(d.dob, ra.date).days AS age_days
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

T["pf_youngest_in_season"] = f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {SEASON} AND d.dob IS NOT NULL
WITH d, min(ra.date) AS first_race
WITH d, first_race, duration.between(d.dob, first_race) AS age
ORDER BY d.dob DESC, d.driverId
WITH collect({{driver: {NAME}, date_of_birth: d.dob, age_at_first_race: age.years}}) AS rows
WHERE size(rows) > 0
RETURN rows[..3] AS youngest, reverse(rows)[..3] AS oldest"""

T["pf_by_nationality"] = f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE trim(d.nationality) IN $nationalities AND {SEASON}
WITH d, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries
ORDER BY first_season, d.surname, d.forename, d.driverId
WITH count(d) AS drivers, collect({{driver: {NAME}, first_season: first_season, last_season: last_season,
     race_entries: race_entries}})[..40] AS listed
WHERE drivers > 0
RETURN drivers, listed
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

# ---------------------------------------------------------------------------------------------- home advantage
T["ha_home_vs_away"] = f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE {NO_INDY} AND NOT st.status IN $non_starts
WITH d, r, {HOME} AS home
WITH d, home, count(r) AS starts, {WINS} AS wins, {PODIUMS} AS podiums
RETURN {NAME} AS driver, d.nationality AS nationality, CASE WHEN home THEN 'home' ELSE 'away' END AS venue,
       starts, wins, podiums, round(100.0 * podiums / starts, 1) AS podium_rate_pct,
       round(100.0 * wins / starts, 1) AS win_rate_pct
ORDER BY venue DESC
LIMIT 2"""

T["ha_nationality_at_venue"] = f"""
MATCH (r:Result {{position: 1}})-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit), (r)-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE {NO_INDY} AND ($circuit_id IS NULL OR c.circuitId = $circuit_id) AND ($race_name IS NULL OR ra.name = $race_name)
  AND {SEASON}
WITH d, ra ORDER BY ra.date DESC
RETURN trim(d.nationality) AS nationality, count(*) AS wins, collect(DISTINCT {NAME})[..5] AS winners
ORDER BY wins DESC, nationality
LIMIT 8"""

T["ha_most_home_wins"] = f"""
MATCH (r:Result {{position: 1}})-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit), (r)-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE {NO_INDY} AND {SEASON} AND ($nationalities IS NULL OR trim(d.nationality) IN $nationalities) AND {HOME}
WITH d, ra ORDER BY ra.date DESC
RETURN {NAME} AS driver, trim(d.nationality) AS nationality, count(*) AS home_wins,
       collect(toString(ra.year) + ' ' + ra.name)[..6] AS races
ORDER BY home_wins DESC, driver
LIMIT 10"""

T["ha_last_home_win"] = f"""
MATCH (r:Result {{position: 1}})-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit), (r)-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE {NO_INDY} AND trim(d.nationality) IN $nationalities AND {HOME} AND {SEASON}
  AND ($race_name IS NULL OR ra.name = $race_name) AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
WITH d, ra ORDER BY ra.date DESC
WITH count(ra) AS home_wins, collect({{driver: {NAME}, race: toString(ra.year) + ' ' + ra.name, date: ra.date}})[..3] AS most_recent
RETURN $nationalities AS nationality, home_wins, most_recent
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""          # zero is an answer here, so no guard

T["ha_nationality_home_record"] = f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (ra)-[:IN_SEASON]->(s:Season), (r)-[:HAS_STATUS]->(st:Status)
WHERE trim(d.nationality) IN $nationalities AND {NO_INDY} AND {SEASON} AND NOT st.status IN $non_starts AND {HOME}
  AND ($circuit_id IS NULL OR c.circuitId = $circuit_id) AND ($race_name IS NULL OR ra.name = $race_name)
WITH d, r, s, ra ORDER BY ra.date DESC
WITH count(r) AS home_starts, {WINS} AS home_wins, {PODIUMS} AS home_podiums,
     collect(DISTINCT CASE WHEN r.position = 1 THEN {NAME} END)[..10] AS home_winners,
     collect(DISTINCT CASE WHEN r.position <= 3 THEN {NAME} END)[..10] AS drivers_with_home_podiums,
     min(s.year) AS first_season, max(s.year) AS last_season
WHERE home_starts > 0
RETURN first_season, last_season, home_starts, home_wins, home_podiums,
       round(100.0 * home_podiums / home_starts, 1) AS home_podium_rate_pct, home_winners, drivers_with_home_podiums
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

# how multi-row results are sorted: given to the language model so it reads a ranking the way the query built it
# ------------------------------------------------------------------------------------------------ constructor profile
T["cf_bio"] = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids
WITH collect(DISTINCT c.constructor_name) AS team, collect(DISTINCT c.constructor_nationality) AS nationality,
     min(s.year) AS first_season, max(s.year) AS last_season, count(DISTINCT s) AS seasons, count(DISTINCT ra) AS races_entered
WHERE races_entered > 0
RETURN team, nationality, first_season, last_season, seasons, races_entered
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

T["cf_debut"] = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race), (r)-[:BY_DRIVER]->(d:Driver)
WHERE c.constructorId IN $constructor_ids
WITH ra, collect(DISTINCT c.constructor_name) AS team,
     collect({{driver: {NAME}, grid: r.grid, finish: r.positionText}}) AS drivers
ORDER BY ra.date ASC
LIMIT 1
RETURN team, ra.year AS season, ra.name AS race, ra.date AS date, drivers
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

T["cf_first_win"] = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result {{position: 1}})-[:FOR_RACE]->(ra:Race), (r)-[:BY_DRIVER]->(d:Driver)
WHERE c.constructorId IN $constructor_ids
WITH c, ra, d
ORDER BY ra.date ASC
WITH count(*) AS wins, collect({{race: toString(ra.year) + ' ' + ra.name, date: ra.date, driver: {NAME},
     team: c.constructor_name}}) AS w
RETURN wins, w[0] AS first_win, w[-1] AS latest_win
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""

T["cf_winning_drivers"] = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result {{position: 1}})-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND {SEASON}
RETURN {NAME} AS driver, collect(DISTINCT c.constructor_name) AS team, count(*) AS wins_for_team,
       min(s.year) AS first_win_season, max(s.year) AS last_win_season
ORDER BY wins_for_team DESC, driver
LIMIT 15"""

T["cf_by_nationality"] = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE trim(c.constructor_nationality) IN $nationalities AND {SEASON}
WITH c, min(s.year) AS first_season, max(s.year) AS last_season, count(DISTINCT ra) AS races
ORDER BY races DESC, c.constructor_name
WITH count(c) AS teams, collect({{team: c.constructor_name, first_season: first_season, last_season: last_season,
     races: races}})[..40] AS listed
WHERE teams > 0
RETURN teams, listed
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks"""


ROW_ORDER = {
    "cf_winning_drivers": "rows sorted by wins for the team, most first",
    "cf_by_nationality": "listed is sorted by races entered, most first",
    "cp_driver_lineup": "rows sorted by race_entries, most first",
    "cp_all_time": "rows sorted by wins, most first",
    "hh_season_points": "rows sorted by points, most first", "hh_career": "rows sorted by points, most first",
    "rc_winner_podium": "rows sorted by finishing position",
    "rc_circuit_top_winners": "rows sorted by wins at this circuit, most first",
    "qg_grid_gains": "most_places_gained lists only drivers who gained places (most first); most_places_lost only "
                     "drivers who lost places (most first); an empty list means nobody did",
    "ps_fastest_in_race": "rows sorted by stop duration, fastest first",
    "ps_team_stop_times": "rows sorted by median_s (the team's typical stop), quickest first; fastest_s is the "
                          "team's single quickest stop",
    "ps_stops_in_race": "rows sorted by number of stops, most first",
    "sh_points_leader": "rows sorted by points, most first", "sh_constructor_leader": "rows sorted by points, most first",
    "sh_driver_teams": "rows sorted by season",
    "pf_youngest_in_season": "youngest lists the youngest first; oldest lists the oldest first",
    "ha_nationality_at_venue": "rows sorted by wins, most first",
    "ha_most_home_wins": "rows sorted by home_wins, most first",
    "ha_last_home_win": "most_recent lists the latest home win first",
}

FIXED = ("non_starts", "home_countries", "max_stop_ms")
ALL_PARAMS = ["driver_id", "driver2_id", "constructor_ids", "constructor2_ids", "circuit_id", "race_id", "race_name",
              "season_from", "season_to", "nationalities", "home_countries", "non_starts", "max_stop_ms", "rank_by"]


def prepare(qtype, params):
    """Session parameters -> the full parameter map of the template (every $name defined, None if unused)."""
    p = {k: None for k in ALL_PARAMS}
    p.update({k: v for k, v in params.items() if k in ALL_PARAMS})
    nat = params.get("nationality") or params.get("country_demonym")
    if nat:
        p["nationalities"] = NATIONALITY_VARIANTS.get(nat, [nat])
    if qtype == "sh_team_changes" and p["season_from"] is not None:
        if p["season_from"] == p["season_to"]:
            p["season_from"] -= 1                   # "who moved for 2017" = between 2016 and 2017
        elif p["season_to"] - p["season_from"] > 1:
            p["season_from"], p["season_to"] = p["season_from"] - 1, p["season_from"]   # "after 2018" = 2018 -> 2019
    if qtype not in ("ha_nationality_at_venue", "ha_last_home_win", "ha_nationality_home_record"):
        p["race_name"] = None                       # the Grand Prix name only filters the home-advantage templates
    p["home_countries"] = HOME_COUNTRIES
    p["non_starts"] = NON_STARTS
    p["max_stop_ms"] = MAX_STOP_MS
    return p


def retrieve(qtype, params):
    """Run the template of a question type. -> {template, cypher, params, rows, seconds, no_data}."""
    from db import run
    if qtype not in T:
        return {"template": qtype, "cypher": None, "params": params, "rows": [], "seconds": 0, "no_data": True}
    p = prepare(qtype, params)
    rows, secs = run(T[qtype], p)
    used = set(re.findall(r"\$(\w+)", T[qtype]))           # every $name the Cypher reads, null ones included
    shown = {k: p[k] for k in ALL_PARAMS if k in used and k not in FIXED}
    fixed = {k: p[k] for k in FIXED if k in used}           # constants of the conventions (non-starters, home, 60 s)
    return {"template": qtype, "cypher": T[qtype].strip(), "params": shown, "fixed_params": fixed, "rows": rows,
            "seconds": secs, "no_data": not rows, "order": order_note(qtype, p)}


def order_note(qtype, p):
    """the row order told to the language model; an all-time ranking follows the statistic it was sorted by"""
    if qtype == "cp_all_time":
        return f"rows sorted by {p.get('rank_by') or 'wins'}, most first"
    return ROW_ORDER.get(qtype)
