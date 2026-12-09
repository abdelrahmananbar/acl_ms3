# Milestone 3: intents, question types and their Cypher queries

Generated from `data/intents.json` and `graph/templates.py`. Every query is parameterised: `$name` values are the entities extracted from the user's message (Part 1b); user text is never put into the Cypher text. Fixed lists passed as parameters: `$non_starts` = did not qualify / did not prequalify / 107% rule / withdrew; `$max_stop_ms` = 60000 (pit stops over 60 s excluded); `$home_countries` = nationality → home countries.

## Contents

- **driver_performance**: dp_season_stats, dp_career_totals, dp_at_circuit, dp_with_constructor, dp_race_result
- **constructor_performance**: cp_season_stats, cp_reliability, cp_driver_lineup, cp_at_circuit, cp_all_time
- **head_to_head**: hh_finish_ahead, hh_season_points, hh_career, hh_qualifying, hh_constructors
- **race_circuit_facts**: rc_winner_podium, rc_races_at_circuit, rc_circuit_location, rc_circuit_top_winners, rc_fastest_lap
- **qualifying_grid**: qg_race_pole, qg_driver_poles, qg_grid_gains, qg_q3_appearances, qg_pole_conversion
- **pit_stops**: ps_fastest_in_race, ps_avg_stops_driver, ps_team_stop_times, ps_stops_in_race
- **season_history**: sh_points_leader, sh_constructor_leader, sh_driver_count, sh_team_changes, sh_driver_teams
- **driver_profile**: pf_bio, pf_number_code, pf_debut_age, pf_youngest_in_season, pf_by_nationality
- **home_advantage**: ha_home_vs_away, ha_nationality_at_venue, ha_most_home_wins, ha_last_home_win, ha_nationality_home_record
- **podium_prediction**: pp_driver_race, pp_with_grid, pp_pit_lane, pp_hypothetical
- **out_of_scope**: oos_f1_not_in_graph, oos_f1_offtrack, oos_other_sport, oos_general

## driver_performance

Race results of ONE driver: points, wins, podiums, finishing positions in a season, a career, at a circuit, with a team or in one race.

### dp_season_stats: points / wins / podiums of a driver in a season

- **Example:** "How many podiums did Leclerc get in 2022?"
- **Required entities:** driver, season · **Optional:** none · **Hops:** 2

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums,
       count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts, min(r.position) AS best_finish
```

### dp_career_totals: career wins / podiums / starts of a driver

- **Example:** "How many career wins does Fernando Alonso have?"
- **Required entities:** driver · **Optional:** none · **Hops:** 1

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums,
       count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts, min(r.position) AS best_finish
```

### dp_at_circuit: wins, podiums or average finish of a driver at a circuit

- **Example:** "What is Hamilton's average finish at Silverstone?"
- **Required entities:** driver, circuit · **Optional:** season_from, season_to · **Hops:** 3

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuit_id}),
      (ra)-[:IN_SEASON]->(s:Season), (r)-[:HAS_STATUS]->(st:Status)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to) AND NOT st.status IN $non_starts
RETURN d.forename + ' ' + d.surname AS driver, c.circuit_name AS circuit, count(r) AS starts,
       round(avg(r.positionOrder), 2) AS avg_finish_position, count(r.position) AS classified_finishes,
       count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, min(r.position) AS best_finish, collect(DISTINCT s.year)[..25] AS seasons
```

### dp_with_constructor: results of a driver while driving for a given team

- **Example:** "How many wins did Alonso get with Ferrari?"
- **Required entities:** driver, constructor · **Optional:** season_from, season_to · **Hops:** 2

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor),
      (r)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, collect(DISTINCT c.constructor_name) AS team, min(s.year) AS first_season,
       max(s.year) AS last_season, count(r) AS race_entries, sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums
```

### dp_race_result: where a driver finished in one race

- **Example:** "Where did Russell finish at the 2022 Brazilian Grand Prix?"
- **Required entities:** driver, race, season · **Optional:** none · **Hops:** 2

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {raceId: $race_id}),
      (r)-[:HAS_STATUS]->(st:Status), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN d.forename + ' ' + d.surname AS driver, ra.year AS season, ra.name AS race, c.constructor_name AS team, r.grid AS grid,
       r.positionText AS finish, r.points AS points, st.status AS status
LIMIT 1
```

## constructor_performance

Results of ONE team: season points and wins, reliability over a period, its driver line-up, its record at a circuit, all-time team totals.

### cp_season_stats: points / wins / podiums of a team in a season

- **Example:** "How many points did McLaren score in 2023?"
- **Required entities:** constructor, season · **Optional:** none · **Hops:** 2

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH collect(DISTINCT c.constructor_name) AS team, min(s.year) AS first_season, max(s.year) AS last_season,
     count(DISTINCT ra) AS races, count(r) AS car_entries, sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums
WHERE car_entries > 0
RETURN team, first_season, last_season, races, car_entries, points, wins, podiums
```

### cp_reliability: finish rate / retirements of a team over a period

- **Example:** "How reliable was Williams between 2014 and 2021?"
- **Required entities:** constructor · **Optional:** season_from, season_to · **Hops:** 3

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE c.constructorId IN $constructor_ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to) AND NOT st.status IN $non_starts
WITH st.status AS status, count(r) AS n, min(s.year) AS y0, max(s.year) AS y1, collect(DISTINCT c.constructor_name) AS names
WITH status, n, y0, y1, names, (status = 'Finished' OR status STARTS WITH '+') AS finished
ORDER BY n DESC
WITH sum(n) AS starts, sum(CASE WHEN finished THEN n ELSE 0 END) AS classified_finishes,
     collect(CASE WHEN NOT finished THEN status + ' (' + toString(n) + ')' END)[..6] AS top_retirement_reasons,
     min(y0) AS first_season, max(y1) AS last_season, head(collect(names)) AS team
WHERE starts > 0
RETURN team, first_season, last_season, starts, classified_finishes, starts - classified_finishes AS retirements,
       round(100.0 * classified_finishes / starts, 1) AS finish_rate_pct, top_retirement_reasons
```

### cp_driver_lineup: which drivers raced for a team in a season

- **Example:** "Who drove for Williams in 2019?"
- **Required entities:** constructor, season · **Optional:** none · **Hops:** 3

- **Row order (told to the LLM):** rows sorted by race_entries, most first

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, collect(DISTINCT c.constructor_name) AS team, count(r) AS race_entries,
       sum(r.points) AS points, min(s.year) AS first_season, max(s.year) AS last_season
ORDER BY race_entries DESC, driver
LIMIT 20
```

### cp_at_circuit: wins / podiums of a team at a circuit

- **Example:** "How many times has Ferrari won at Monza?"
- **Required entities:** constructor, circuit · **Optional:** season_from, season_to · **Hops:** 3

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuit_id}),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN ci.circuit_name AS circuit, collect(DISTINCT c.constructor_name) AS team, count(DISTINCT ra) AS races,
       count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, collect(DISTINCT CASE WHEN r.position = 1 THEN s.year END) AS winning_seasons
```

### cp_all_time: all-time wins / podiums of a team, or the all-time team ranking

- **Example:** "Which constructor has won the most races ever?"
- **Required entities:** none · **Optional:** constructor, season_from, season_to · **Hops:** 1

- **Row order (told to the LLM):** rows sorted by wins, most first

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($constructor_ids IS NULL OR c.constructorId IN $constructor_ids) AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH CASE WHEN $constructor_ids IS NULL THEN c.constructor_name ELSE 'selected' END AS grp, c, r, ra, s
WITH grp, collect(DISTINCT c.constructor_name)[..6] AS team, count(DISTINCT ra) AS races, count(CASE WHEN r.position = 1 THEN 1 END) AS wins,
     count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, min(s.year) AS first_season, max(s.year) AS last_season
RETURN team, races, wins, podiums, first_season, last_season
ORDER BY wins DESC, podiums DESC
LIMIT 10
```

## head_to_head

Comparison of TWO drivers or TWO teams: who finished or qualified ahead in shared races, points or career totals side by side.

### hh_finish_ahead: who finished ahead more often in races both drivers finished

- **Example:** "Who finished ahead more often, Norris or Ricciardo at McLaren?"
- **Required entities:** driver, driver2 · **Optional:** constructor, season · **Hops:** 2

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver2_id}),
      (ra)-[:IN_SEASON]->(s:Season), (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor), (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to) AND ($constructor_ids IS NULL OR (c1.constructorId IN $constructor_ids AND c2.constructorId IN $constructor_ids))
WITH d, d2, count(DISTINCT ra) AS shared_races, count(CASE WHEN c1 = c2 THEN 1 END) AS as_teammates,
     count(CASE WHEN r1.position IS NOT NULL AND r2.position IS NOT NULL THEN 1 END) AS both_classified,
     count(CASE WHEN r1.position < r2.position THEN 1 END) AS a_ahead,
     count(CASE WHEN r2.position < r1.position THEN 1 END) AS b_ahead,
     min(s.year) AS first_season, max(s.year) AS last_season
RETURN d.forename + ' ' + d.surname AS driver_a, d2.forename + ' ' + d2.surname AS driver_b, first_season, last_season, shared_races,
       as_teammates, both_classified, a_ahead AS driver_a_finished_ahead, b_ahead AS driver_b_finished_ahead
```

### hh_season_points: points / wins of two drivers in the same season

- **Example:** "Compare Hamilton and Rosberg's points in 2016."
- **Required entities:** driver, driver2, season · **Optional:** none · **Hops:** 2

- **Row order (told to the LLM):** rows sorted by points, most first

```cypher
UNWIND [$driver_id, $driver2_id] AS id
MATCH (d:Driver {driverId: id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts
ORDER BY points DESC
LIMIT 2
```

### hh_career: career wins / podiums of two drivers side by side

- **Example:** "Who has more career podiums, Vettel or Alonso?"
- **Required entities:** driver, driver2 · **Optional:** none · **Hops:** 1

- **Row order (told to the LLM):** rows sorted by points, most first

```cypher
UNWIND [$driver_id, $driver2_id] AS id
MATCH (d:Driver {driverId: id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts
ORDER BY points DESC
LIMIT 2
```

### hh_qualifying: who out-qualified whom in shared races

- **Example:** "Who out-qualified whom more in 2021, Verstappen or Perez?"
- **Required entities:** driver, driver2 · **Optional:** season · **Hops:** 2

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(q1:Qualifying)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(q2:Qualifying)-[:BY_DRIVER]->(d2:Driver {driverId: $driver2_id}),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH d, d2, count(DISTINCT ra) AS shared_sessions, count(CASE WHEN q1.position < q2.position THEN 1 END) AS a_ahead,
     count(CASE WHEN q2.position < q1.position THEN 1 END) AS b_ahead, min(s.year) AS first_season, max(s.year) AS last_season
RETURN d.forename + ' ' + d.surname AS driver_a, d2.forename + ' ' + d2.surname AS driver_b, first_season, last_season, shared_sessions,
       a_ahead AS driver_a_qualified_ahead, b_ahead AS driver_b_qualified_ahead
```

### hh_constructors: two teams compared in a season

- **Example:** "Did Ferrari or Mercedes score more points in 2022?"
- **Required entities:** constructor, constructor2, season · **Optional:** none · **Hops:** 2

```cypher
UNWIND [{side: 'A', ids: $constructor_ids}, {side: 'B', ids: $constructor2_ids}] AS t
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN t.ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN t.side AS side, collect(DISTINCT c.constructor_name) AS team, count(DISTINCT ra) AS races,
       sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums
ORDER BY side
LIMIT 2
```

## race_circuit_facts

Facts about ONE race or ONE circuit: winner and podium, fastest lap of a race, races held at a circuit, where a circuit is, its most successful drivers.

### rc_winner_podium: winner / podium of a race

- **Example:** "Who won the 2019 German Grand Prix?"
- **Required entities:** race, season · **Optional:** none · **Hops:** 2

- **Row order (told to the LLM):** rows sorted by finishing position

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_CONSTRUCTOR]->(c:Constructor), (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE r.position <= 3
RETURN ra.year AS season, ra.name AS race, ci.circuit_name AS circuit, r.position AS position, d.forename + ' ' + d.surname AS driver,
       c.constructor_name AS team, r.time AS race_time, r.points AS points
ORDER BY position
LIMIT 3
```

### rc_races_at_circuit: how many / which Grands Prix were held at a circuit

- **Example:** "How many races has Suzuka hosted?"
- **Required entities:** circuit · **Optional:** none · **Hops:** 1

```cypher
MATCH (ci:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(ra:Race)-[:IN_SEASON]->(s:Season)
WITH ci, s.year AS year, ra.name AS name
ORDER BY year
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS city, ci.circuit_country AS country, count(*) AS races_held,
       min(year) AS first_season, max(year) AS last_season, collect(DISTINCT name) AS grand_prix_names,
       collect(year) AS seasons
```

### rc_circuit_location: city and country of a circuit

- **Example:** "Where is the Interlagos circuit?"
- **Required entities:** circuit · **Optional:** none · **Hops:** 0

```cypher
MATCH (ci:Circuit {circuitId: $circuit_id})
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS city, ci.circuit_country AS country, ci.lat AS latitude,
       ci.lng AS longitude
LIMIT 1
```

### rc_circuit_top_winners: drivers with the most wins at a circuit

- **Example:** "Who has won the most races at Monaco?"
- **Required entities:** circuit · **Optional:** season_from, season_to · **Hops:** 3

- **Row order (told to the LLM):** rows sorted by wins at this circuit, most first

```cypher
MATCH (ci:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(r:Result {position: 1})-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN ci.circuit_name AS circuit, d.forename + ' ' + d.surname AS driver, count(*) AS wins, collect(s.year) AS seasons
ORDER BY wins DESC, driver
LIMIT 5
```

### rc_fastest_lap: fastest lap (driver, time, speed) of a race (2004+)

- **Example:** "Who set the fastest lap at the 2021 Abu Dhabi Grand Prix?"
- **Required entities:** race, season · **Optional:** none · **Hops:** 2

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.rank = 1
RETURN ra.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS driver, c.constructor_name AS team,
       r.fastestLapTime AS lap_time, r.fastestLap AS on_lap, r.fastestLapSpeed AS average_speed_kph
LIMIT 1
```

## qualifying_grid

Qualifying and starting grid: pole positions, Q3 appearances, places gained from grid to finish, pole-to-win conversion.

### qg_race_pole: who started from pole in a race

- **Example:** "Who was on pole for the 2023 Monaco Grand Prix?"
- **Required entities:** race, season · **Optional:** none · **Hops:** 2

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result {grid: 1})-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
OPTIONAL MATCH (ra)<-[:FOR_RACE]-(q:Qualifying {position: 1})-[:BY_DRIVER]->(qd:Driver)
RETURN ra.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS started_from_pole, c.constructor_name AS team,
       r.positionText AS race_finish, qd.forename + ' ' + qd.surname AS fastest_in_qualifying
LIMIT 1
```

### qg_driver_poles: number of poles of a driver (career or season)

- **Example:** "How many pole positions did Leclerc take in 2022?"
- **Required entities:** driver · **Optional:** season · **Hops:** 2

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts,
       count(CASE WHEN r.grid = 1 AND r.position = 1 THEN 1 END) AS wins_from_pole
```

### qg_grid_gains: most places gained / lost from grid to finish in a race

- **Example:** "Which driver gained the most places from the grid at Monza in 2021?"
- **Required entities:** race, season · **Optional:** none · **Hops:** 2

- **Row order (told to the LLM):** most_places_gained is sorted by places gained (most first); most_places_lost by places lost

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid > 0 AND r.position IS NOT NULL
WITH ra, d, r, r.grid - r.position AS gained
ORDER BY gained DESC
WITH ra, collect({driver: d.forename + ' ' + d.surname, grid: r.grid, finish: r.position, gained: gained}) AS rows
RETURN ra.year AS season, ra.name AS race, rows[..5] AS most_places_gained, reverse(rows)[..3] AS most_places_lost
```

### qg_q3_appearances: Q3 appearances of a driver in a season (2006+)

- **Example:** "How many times did Albon reach Q3 in 2023?"
- **Required entities:** driver, season · **Optional:** none · **Hops:** 2

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to) AND s.year >= 2006
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(q) AS qualifying_sessions,
       count(CASE WHEN q.q3 IS NOT NULL AND q.q3 <> '' THEN 1 END) AS q3_appearances
```

### qg_pole_conversion: how often pole / front row turned into a win

- **Example:** "How often does pole position turn into a win at Barcelona?"
- **Required entities:** none · **Optional:** driver, circuit, season_from, season_to · **Hops:** 2

```cypher
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit), (ra)-[:IN_SEASON]->(s:Season), (r)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid = 1 AND ($driver_id IS NULL OR d.driverId = $driver_id) AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
  AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH count(r) AS pole_starts, count(CASE WHEN r.position = 1 THEN 1 END) AS wins_from_pole,
     min(s.year) AS first_season, max(s.year) AS last_season,
     CASE WHEN $driver_id IS NULL THEN 'all drivers' ELSE head(collect(DISTINCT d.forename + ' ' + d.surname)) END AS who,
     CASE WHEN $circuit_id IS NULL THEN 'all circuits' ELSE head(collect(DISTINCT ci.circuit_name)) END AS where
WHERE pole_starts > 0
RETURN who, where, first_season, last_season, pole_starts, wins_from_pole,
       round(100.0 * wins_from_pole / pole_starts, 1) AS conversion_pct
```

## pit_stops

Pit stops (2011-2024): fastest stops in a race, number of stops per driver, team pit-stop times.

### ps_fastest_in_race: fastest pit stops of a race

- **Example:** "What was the fastest pit stop at the 2023 Qatar Grand Prix?"
- **Required entities:** race, season · **Optional:** none · **Hops:** 2

- **Row order (told to the LLM):** rows sorted by stop duration, fastest first

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds IS NOT NULL
RETURN ra.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS driver, p.lap AS lap, p.stop AS stop_number,
       p.duration AS duration, p.milliseconds AS milliseconds
ORDER BY milliseconds ASC
LIMIT 5
```

### ps_avg_stops_driver: average number of stops per race for a driver in a season

- **Example:** "How many stops per race did Sainz average in 2022?"
- **Required entities:** driver, season · **Optional:** none · **Hops:** 2

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH d, ra, s, count(p) AS stops
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(ra) AS races_with_stops,
       sum(stops) AS total_stops, round(avg(stops), 2) AS avg_stops_per_race, max(stops) AS most_in_one_race
```

### ps_team_stop_times: average / fastest stop time of a team, or team ranking, in a season

- **Example:** "Which team had the quickest pit stops in 2019?"
- **Required entities:** season · **Optional:** constructor, race, constructor2 · **Hops:** 3

- **Row order (told to the LLM):** rows sorted by median_s (the team's typical stop), quickest first; fastest_s is the team's single quickest stop

```cypher
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season),
      (p)-[:BY_DRIVER]->(d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to) AND ($race_id IS NULL OR ra.raceId = $race_id) AND p.milliseconds < $max_stop_ms
  AND ($constructor_ids IS NULL OR c.constructorId IN $constructor_ids
       OR ($constructor2_ids IS NOT NULL AND c.constructorId IN $constructor2_ids))
WITH c.constructor_name AS team, count(p) AS stops, percentileCont(p.milliseconds, 0.5) AS median_ms,
     min(p.milliseconds) AS fastest_ms, avg(p.milliseconds) AS mean_ms
RETURN team, stops, round(median_ms / 1000.0, 3) AS median_s, round(fastest_ms / 1000.0, 3) AS fastest_s,
       round(mean_ms / 1000.0, 3) AS mean_s
ORDER BY median_s
LIMIT 12
```

### ps_stops_in_race: how many stops each driver made in one race

- **Example:** "How many times did each driver pit at the 2020 Hungarian Grand Prix?"
- **Required entities:** race, season · **Optional:** driver, driver2 · **Hops:** 2

- **Row order (told to the LLM):** rows sorted by number of stops, most first

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE $driver_id IS NULL OR d.driverId = $driver_id OR d.driverId = $driver2_id
WITH ra, d, p ORDER BY p.stop
RETURN ra.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS driver, count(p) AS stops, collect(p.lap) AS on_laps
ORDER BY stops DESC, driver
LIMIT 25
```

## season_history

A whole season or change across seasons: points leader, top team, number of drivers, drivers who changed teams, the teams a driver drove for.

### sh_points_leader: driver with the most Grand Prix points in a season

- **Example:** "Who scored the most points in 2008?"
- **Required entities:** season · **Optional:** none · **Hops:** 2

- **Row order (told to the LLM):** rows sorted by points, most first

```cypher
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums
ORDER BY points DESC, wins DESC
LIMIT 5
```

### sh_constructor_leader: team with the most points in a season

- **Example:** "Which team scored the most points in 2010?"
- **Required entities:** season · **Optional:** none · **Hops:** 2

- **Row order (told to the LLM):** rows sorted by points, most first

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN c.constructor_name AS team, sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums
ORDER BY points DESC, wins DESC
LIMIT 5
```

### sh_driver_count: how many drivers started a race in a season

- **Example:** "How many drivers raced in 1990?"
- **Required entities:** season · **Optional:** none · **Hops:** 2

```cypher
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season), (r)-[:HAS_STATUS]->(st:Status)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH count(DISTINCT d) AS drivers_entered, count(DISTINCT CASE WHEN NOT st.status IN $non_starts THEN d END) AS drivers_started,
     count(DISTINCT ra) AS races, min(s.year) AS first_season, max(s.year) AS last_season
WHERE drivers_entered > 0
RETURN first_season, last_season, races, drivers_entered, drivers_started
```

### sh_team_changes: drivers who changed team between two seasons

- **Example:** "Which drivers changed teams between 2020 and 2021?"
- **Required entities:** season_from, season_to · **Optional:** none · **Hops:** 3

```cypher
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE s.year IN [$season_from, $season_to]
WITH d, s.year AS year, c, count(r) AS entries
ORDER BY entries DESC
WITH d, year, head(collect(c)) AS main_team
WITH d, collect({year: year, team: main_team}) AS seasons
WHERE size(seasons) = 2
WITH d, [x IN seasons WHERE x.year = $season_from][0].team AS before, [x IN seasons WHERE x.year = $season_to][0].team AS after
WHERE before <> after AND ($constructor_ids IS NULL OR before.constructorId IN $constructor_ids
                           OR after.constructorId IN $constructor_ids)
RETURN d.forename + ' ' + d.surname AS driver, $season_from AS from_season, before.constructor_name AS team_before,
       $season_to AS to_season, after.constructor_name AS team_after
ORDER BY driver
LIMIT 40
```

### sh_driver_teams: all teams a driver raced for, by season

- **Example:** "Which teams has Alonso driven for?"
- **Required entities:** driver · **Optional:** none · **Hops:** 3

- **Row order (told to the LLM):** rows sorted by season

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season),
      (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, s.year AS season, collect(DISTINCT c.constructor_name) AS teams
ORDER BY season
RETURN d.forename + ' ' + d.surname AS driver, season, teams
LIMIT 30
```

## driver_profile

Who a driver IS, not how they raced: date of birth, nationality, car number, code, age at debut, youngest/oldest on a grid, drivers of a nationality.

### pf_bio: date of birth and nationality

- **Example:** "When was Fernando Alonso born and where is he from?"
- **Required entities:** driver · **Optional:** none · **Hops:** 0

```cypher
MATCH (d:Driver {driverId: $driver_id})
RETURN d.forename + ' ' + d.surname AS driver, d.dob AS date_of_birth, d.nationality AS nationality,
       duration.between(d.dob, date()).years AS age_today, d.number AS car_number, d.code AS code
LIMIT 1
```

### pf_number_code: permanent car number and three-letter code

- **Example:** "What are Max Verstappen's car number and driver code?"
- **Required entities:** driver · **Optional:** none · **Hops:** 0

```cypher
MATCH (d:Driver {driverId: $driver_id})
RETURN d.forename + ' ' + d.surname AS driver, d.number AS permanent_number, d.code AS code
LIMIT 1
```

### pf_debut_age: age at first Grand Prix

- **Example:** "How old was Kimi Raikkonen at his first Grand Prix?"
- **Required entities:** driver · **Optional:** none · **Hops:** 2

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)
WITH d, ra ORDER BY ra.date ASC LIMIT 1
RETURN d.forename + ' ' + d.surname AS driver, d.dob AS date_of_birth, ra.year AS debut_season, ra.name AS debut_race, ra.date AS debut_date,
       duration.between(d.dob, ra.date).years AS age_years, duration.inDays(d.dob, ra.date).days AS age_days
```

### pf_youngest_in_season: youngest / oldest driver on the grid in a season

- **Example:** "Who was the youngest driver on the 2024 grid?"
- **Required entities:** season · **Optional:** none · **Hops:** 3

- **Row order (told to the LLM):** youngest lists the youngest first; oldest lists the oldest first

```cypher
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to) AND d.dob IS NOT NULL
WITH d, min(ra.date) AS first_race
WITH d, first_race, duration.between(d.dob, first_race) AS age
ORDER BY d.dob DESC
WITH collect({driver: d.forename + ' ' + d.surname, date_of_birth: d.dob, age_at_first_race: age.years}) AS rows
WHERE size(rows) > 0
RETURN rows[..3] AS youngest, reverse(rows)[..3] AS oldest
```

### pf_by_nationality: drivers of a nationality

- **Example:** "Which Finnish drivers have raced in Formula 1?"
- **Required entities:** nationality · **Optional:** season · **Hops:** 0

```cypher
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE trim(d.nationality) IN $nationalities AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH d, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries
ORDER BY first_season, d.surname
WITH count(d) AS drivers, collect({driver: d.forename + ' ' + d.surname, first_season: first_season, last_season: last_season,
     race_entries: race_entries})[..40] AS listed
WHERE drivers > 0
RETURN drivers, listed
```

## home_advantage

Driver nationality vs. the country of the race: home vs. away results, home wins, which nationality wins at a venue.

### ha_home_vs_away: podium / win rate of a driver at home vs. away

- **Example:** "Does Lewis Hamilton get more podiums at home than away?"
- **Required entities:** driver · **Optional:** none · **Hops:** 3

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.name <> 'Indianapolis 500' AND NOT st.status IN $non_starts
WITH d, r, c.circuit_country IN coalesce($home_countries[trim(d.nationality)], []) AS home
WITH d, home, count(r) AS starts, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums
RETURN d.forename + ' ' + d.surname AS driver, d.nationality AS nationality, CASE WHEN home THEN 'home' ELSE 'away' END AS venue,
       starts, wins, podiums, round(100.0 * podiums / starts, 1) AS podium_rate_pct,
       round(100.0 * wins / starts, 1) AS win_rate_pct
ORDER BY venue DESC
LIMIT 2
```

### ha_nationality_at_venue: which nationality has won most at a race / circuit

- **Example:** "Which nationality has won the most Abu Dhabi Grands Prix?"
- **Required entities:** none · **Optional:** race, circuit, season_from, season_to · **Hops:** 3

- **Row order (told to the LLM):** rows sorted by wins, most first

```cypher
MATCH (r:Result {position: 1})-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit), (r)-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE ra.name <> 'Indianapolis 500' AND ($circuit_id IS NULL OR c.circuitId = $circuit_id) AND ($race_name IS NULL OR ra.name = $race_name)
  AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN trim(d.nationality) AS nationality, count(*) AS wins, collect(DISTINCT d.forename + ' ' + d.surname)[..5] AS winners
ORDER BY wins DESC
LIMIT 8
```

### ha_most_home_wins: drivers ranked by wins at their home race

- **Example:** "Which driver has the most home wins?"
- **Required entities:** none · **Optional:** nationality, season_from, season_to · **Hops:** 3

- **Row order (told to the LLM):** rows sorted by home_wins, most first

```cypher
MATCH (r:Result {position: 1})-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit), (r)-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE ra.name <> 'Indianapolis 500' AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to) AND ($nationalities IS NULL OR trim(d.nationality) IN $nationalities) AND c.circuit_country IN coalesce($home_countries[trim(d.nationality)], [])
RETURN d.forename + ' ' + d.surname AS driver, trim(d.nationality) AS nationality, count(*) AS home_wins,
       collect(toString(ra.year) + ' ' + ra.name)[..6] AS races
ORDER BY home_wins DESC, driver
LIMIT 10
```

### ha_last_home_win: last time a driver of a nationality won their home race

- **Example:** "When did a British driver last win the British Grand Prix?"
- **Required entities:** nationality · **Optional:** race, circuit, season_from, season_to · **Hops:** 3

- **Row order (told to the LLM):** most_recent lists the latest home win first

```cypher
MATCH (r:Result {position: 1})-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit), (r)-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE ra.name <> 'Indianapolis 500' AND trim(d.nationality) IN $nationalities AND c.circuit_country IN coalesce($home_countries[trim(d.nationality)], []) AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
  AND ($race_name IS NULL OR ra.name = $race_name) AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
WITH d, ra ORDER BY ra.date DESC
WITH count(ra) AS home_wins, collect({driver: d.forename + ' ' + d.surname, race: toString(ra.year) + ' ' + ra.name, date: ra.date})[..3] AS most_recent
RETURN $nationalities AS nationality, home_wins, most_recent
```

### ha_nationality_home_record: home podiums / wins of all drivers of one nationality

- **Example:** "How often have Italian drivers finished on the podium at home?"
- **Required entities:** nationality · **Optional:** season_from, season_to, circuit, race · **Hops:** 3

```cypher
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (ra)-[:IN_SEASON]->(s:Season), (r)-[:HAS_STATUS]->(st:Status)
WHERE trim(d.nationality) IN $nationalities AND ra.name <> 'Indianapolis 500' AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to) AND NOT st.status IN $non_starts AND c.circuit_country IN coalesce($home_countries[trim(d.nationality)], [])
  AND ($circuit_id IS NULL OR c.circuitId = $circuit_id) AND ($race_name IS NULL OR ra.name = $race_name)
WITH count(r) AS home_starts, count(CASE WHEN r.position = 1 THEN 1 END) AS home_wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS home_podiums,
     collect(DISTINCT CASE WHEN r.position = 1 THEN d.forename + ' ' + d.surname END)[..10] AS home_winners,
     collect(DISTINCT CASE WHEN r.position <= 3 THEN d.forename + ' ' + d.surname END)[..10] AS drivers_with_home_podiums,
     min(s.year) AS first_season, max(s.year) AS last_season
WHERE home_starts > 0
RETURN first_season, last_season, home_starts, home_wins, home_podiums,
       round(100.0 * home_podiums / home_starts, 1) AS home_podium_rate_pct, home_winners, drivers_with_home_podiums
```

## podium_prediction

Asks the MS1 model for a podium chance of a driver at a race, usually with pre-race info such as grid slot or a pit-lane start. Future / hypothetical wording: predict, chances, will, would, if he starts.

### pp_driver_race: predict a named driver at a named race

- **Example:** "Predict Norris at the 2024 Miami Grand Prix."
- **Required entities:** driver, race, season · **Optional:** none · **Hops:** 0

*No Cypher template:* routed to the prediction view. Features are computed by `prediction/features.py` (`features_for`), then the saved MS1 model scores them.

### pp_with_grid: podium chance given a grid slot

- **Example:** "If Verstappen starts 5th at Monaco 2024, will he make the podium?"
- **Required entities:** grid · **Optional:** driver, race, season · **Hops:** 0

*No Cypher template:* routed to the prediction view. Features are computed by `prediction/features.py` (`features_for`), then the saved MS1 model scores them.

### pp_pit_lane: podium chance after a pit-lane start

- **Example:** "Can Hamilton still get a podium in Brazil 2024 from the pit lane?"
- **Required entities:** pit_lane · **Optional:** driver, race, season · **Hops:** 0

*No Cypher template:* routed to the prediction view. Features are computed by `prediction/features.py` (`features_for`), then the saved MS1 model scores them.

### pp_hypothetical: podium chance for a hypothetical or debut driver (no form data)

- **Example:** "What are a rookie's podium chances starting P9?"
- **Required entities:** grid · **Optional:** none · **Hops:** 0

*No Cypher template:* routed to the prediction view. Features are computed by `prediction/features.py` (`features_for`), then the saved MS1 model scores them.

## out_of_scope

Anything the graph cannot answer: F1 data that is not in the graph (lap times, tyres, weather, sprints, overtakes), off-track F1 (salaries, contracts, car design, team bosses), other sports, general questions.

### oos_f1_not_in_graph: F1 race data the graph does not hold

- **Example:** "What tyres did Verstappen use at the 2023 Dutch Grand Prix?"
- **Required entities:** none · **Optional:** none

*No Cypher template:* refused with "Sorry, I don't have the knowledge to answer that: it is outside what my Formula 1 knowledge graph covers." No retrieval is run.

### oos_f1_offtrack: F1 news, money, people and cars off the track

- **Example:** "How much does Hamilton earn per year?"
- **Required entities:** none · **Optional:** none

*No Cypher template:* refused with "Sorry, I don't have the knowledge to answer that: it is outside what my Formula 1 knowledge graph covers." No retrieval is run.

### oos_other_sport: other motorsport or other sports

- **Example:** "Who won the 2023 MotoGP title?"
- **Required entities:** none · **Optional:** none

*No Cypher template:* refused with "Sorry, I don't have the knowledge to answer that: it is outside what my Formula 1 knowledge graph covers." No retrieval is run.

### oos_general: not about sport at all

- **Example:** "Can you give me a recipe for pasta?"
- **Required entities:** none · **Optional:** none

*No Cypher template:* refused with "Sorry, I don't have the knowledge to answer that: it is outside what my Formula 1 knowledge graph covers." No retrieval is run.
