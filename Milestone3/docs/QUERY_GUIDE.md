# Milestone 3: intents, their Cypher joins and how many questions each one matches

For every intent this guide shows the **generic join pattern** (the joins most of its question types share), then for each question type the diagram of its template with **what it adds in red**, a plain explanation and the template itself. The diagrams are drawn from the Cypher in `graph/templates.py` by `docs/build_query_guide.py`, so they always match the code.

**How a question reaches a template.** The classifier picks the intent; inside the intent the entities the user named choose the question type (driver + season → season stats, driver + circuit → record at the circuit, two drivers → head-to-head…), plus a few keywords ("pole", "Q3", "reliable"). Each question type has exactly one template, and the entities go in as `$parameters`.

**Legend.** Grey = the intent's generic joins. Red = joins and nodes this question type adds. Dashed = `OPTIONAL MATCH`. Text under a node = the filter applied to it (`$name` = an extracted entity).

## How many questions each intent matches

449 test questions: set #1 (90) and the constructor-profile set (24) written by us; set #2 (109, gpt-oss-120b), set #3 (107, qwen3.8-27b) and set #4 (119, Gemini) written blind by other models. *Intent matched* = the classifier gave the right intent. *Question type matched* = with the right intent, the session picked the right question type (for out of scope: the message was refused). *Asked first* = the session asked a clarifying question (a namesake, a typo, a missing entity) before a question type could be chosen; that is the required behaviour, not an error.

| Intent | Question types | Test questions | Intent matched: rules | Intent matched: LLM (deployed) | Question type matched | Asked first | Wrong type |
|---|---|---|---|---|---|---|---|
| driver_performance | 5 | 40 | 38 (95%) | 39 (98%) | 30 (75%) | 6 | 4 |
| constructor_performance | 5 | 42 | 39 (93%) | 42 (100%) | 37 (88%) | 2 | 3 |
| head_to_head | 5 | 37 | 36 (97%) | 37 (100%) | 32 (86%) | 2 | 3 |
| race_circuit_facts | 5 | 37 | 34 (92%) | 35 (95%) | 33 (89%) | 0 | 4 |
| qualifying_grid | 5 | 36 | 36 (100%) | 36 (100%) | 31 (86%) | 2 | 3 |
| pit_stops | 4 | 35 | 35 (100%) | 34 (97%) | 32 (91%) | 0 | 3 |
| season_history | 5 | 37 | 29 (78%) | 36 (97%) | 29 (78%) | 0 | 8 |
| driver_profile | 5 | 40 | 37 (92%) | 40 (100%) | 38 (95%) | 1 | 1 |
| home_advantage | 5 | 39 | 30 (77%) | 33 (85%) | 31 (79%) | 1 | 7 |
| constructor_profile | 5 | 30 | 24 (80%) | 30 (100%) | 26 (87%) | 0 | 4 |
| podium_prediction | 4 | 37 | 34 (92%) | 34 (92%) | 27 (73%) | 2 | 8 |
| out_of_scope | 4 | 39 | 38 (97%) | 39 (100%) | 39 (100%) | 0 | 0 |
| **all** | **57** | **449** | **410 (91%)** | **435 (97%)** | **385 (86%)** | **16** | **48** |

Set #1, set #2 and the constructor-profile set were used to write and fix the rules, so the rules column is optimistic; sets #3 and #4 give the honest score (rules 81% / 84%, LLM 92% / 98%). The per-question results are in `results/intent/match_by_intent_detail.csv`.

## driver_performance

Race results of ONE driver: points, wins, podiums, finishing positions in a season, a career, at a circuit, with a team or in one race.

**Matched:** 40 test questions; intent right 39 times with the deployed LLM (38 with rules); question type right 30 times.

### Generic join pattern

Starts at one Driver (fixed by `$driver_id`) and walks to every Result row of that driver, then to the Race and its Season. One Result row is one car entry, so wins = rows with position 1, podiums = position 1–3 and points = the sum of `points`.

![driver_performance generic](diagrams/driver_performance__generic.svg)

### dp_season_stats: points / wins / podiums of a driver in a season

- **Example:** "How many podiums did Leclerc get in 2022?"
- **Entities:** required driver, season; optional none. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 10, question type matched 7

Generic path only, with the season filter set to one year (`$season_from = $season_to`). Returns entries, points, wins, podiums, pole starts and best finish. **Same template as career totals.**

![dp_season_stats](diagrams/dp_season_stats.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums,
       count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts, min(r.position) AS best_finish
```

</details>

### dp_career_totals: career wins / podiums / starts of a driver

- **Example:** "How many career wins does Fernando Alonso have?"
- **Entities:** required driver; optional none. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 6, question type matched 6

The same template with no season, so the filter keeps every year: whole-career totals.

![dp_career_totals](diagrams/dp_career_totals.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums,
       count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts, min(r.position) AS best_finish
```

</details>

### dp_at_circuit: wins, podiums or average finish of a driver at a circuit

- **Example:** "What is Hamilton's average finish at Silverstone?"
- **Entities:** required driver, circuit; optional season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** Circuit, Status
- **Test questions of this type:** 8, question type matched 5

**Adds** Race → Circuit (fixed by `$circuit_id`) and Result → Status, to drop non-starters (did not qualify, withdrew…). Returns starts, average finish (`positionOrder`), wins, podiums, best finish and the seasons raced there. An optional season range answers "before 2020".

![dp_at_circuit](diagrams/dp_at_circuit.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuit_id}),
      (ra)-[:IN_SEASON]->(s:Season), (r)-[:HAS_STATUS]->(st:Status)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to) AND NOT st.status IN $non_starts
RETURN d.forename + ' ' + d.surname AS driver, c.circuit_name AS circuit, count(r) AS starts,
       round(avg(r.positionOrder), 2) AS avg_finish_position, count(r.position) AS classified_finishes,
       count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, min(r.position) AS best_finish, collect(DISTINCT s.year)[..25] AS seasons
```

</details>

### dp_with_constructor: results of a driver while driving for a given team

- **Example:** "How many wins did Alonso get with Ferrari?"
- **Entities:** required driver, constructor; optional season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** Constructor
- **Test questions of this type:** 7, question type matched 6

**Adds** Result → Constructor, filtered by `$constructor_ids`. Only the races the driver drove for that team are counted.

![dp_with_constructor](diagrams/dp_with_constructor.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor),
      (r)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, collect(DISTINCT c.constructor_name) AS team, min(s.year) AS first_season,
       max(s.year) AS last_season, count(r) AS race_entries, sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums
```

</details>

### dp_race_result: where a driver finished in one race

- **Example:** "Where did Russell finish at the 2022 Brazilian Grand Prix?"
- **Entities:** required driver, race, season; optional none. **Hops:** 2
- **Adds to the generic pattern:** Constructor, Status
- **Test questions of this type:** 9, question type matched 6

The Race is fixed by `$race_id`, so no Season hop is needed. **Adds** Status and Constructor. Returns grid, finish, points and status for that one race (LIMIT 1).

![dp_race_result](diagrams/dp_race_result.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {raceId: $race_id}),
      (r)-[:HAS_STATUS]->(st:Status), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN d.forename + ' ' + d.surname AS driver, ra.year AS season, ra.name AS race, c.constructor_name AS team, r.grid AS grid,
       r.positionText AS finish, r.points AS points, st.status AS status
LIMIT 1
```

</details>

## constructor_performance

Results of ONE team: season points and wins, reliability over a period, its driver line-up, its record at a circuit, all-time team totals.

**Matched:** 42 test questions; intent right 42 times with the deployed LLM (39 with rules); question type right 37 times.

### Generic join pattern

Starts at the team: every Constructor whose id is in `$constructor_ids` (a list, so a team family such as Lotus-Climax + Lotus-Ford counts together) and walks to its Results, Races and Seasons.

![constructor_performance generic](diagrams/constructor_performance__generic.svg)

### cp_season_stats: points / wins / podiums of a team in a season

- **Example:** "How many points did McLaren score in 2023?"
- **Entities:** required constructor, season; optional none. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 9, question type matched 9

Generic path, one season. Aggregates in a `WITH` and keeps the row only if the team raced (`car_entries > 0`); otherwise no row, which becomes "no data".

![cp_season_stats](diagrams/cp_season_stats.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH collect(DISTINCT c.constructor_name) AS team, min(s.year) AS first_season, max(s.year) AS last_season,
     count(DISTINCT ra) AS races, count(r) AS car_entries, sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums
WHERE car_entries > 0
RETURN team, first_season, last_season, races, car_entries, points, wins, podiums
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

### cp_reliability: finish rate / retirements of a team over a period

- **Example:** "How reliable was Williams between 2014 and 2021?"
- **Entities:** required constructor; optional season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** Status
- **Test questions of this type:** 9, question type matched 9

**Adds** Result → Status. Finished = `Finished` or `+N Laps`; non-starters are dropped. Returns starts, classified finishes, retirements, finish rate % and the 6 most common retirement reasons.

![cp_reliability](diagrams/cp_reliability.svg)

<details><summary>Cypher</summary>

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
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

### cp_driver_lineup: which drivers raced for a team in a season

- **Example:** "Who drove for Williams in 2019?"
- **Entities:** required constructor, season; optional none. **Hops:** 3
- **Adds to the generic pattern:** Driver
- **Test questions of this type:** 9, question type matched 6

**Adds** Result → Driver and groups by driver: who drove for the team in that season, sorted by race entries (LIMIT 20).

![cp_driver_lineup](diagrams/cp_driver_lineup.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, collect(DISTINCT c.constructor_name) AS team, count(r) AS race_entries,
       sum(r.points) AS points, min(s.year) AS first_season, max(s.year) AS last_season
ORDER BY race_entries DESC, driver
LIMIT 20
```

</details>

### cp_at_circuit: wins / podiums of a team at a circuit

- **Example:** "How many times has Ferrari won at Monza?"
- **Entities:** required constructor, circuit; optional season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** Circuit
- **Test questions of this type:** 7, question type matched 6

**Adds** Race → Circuit (`$circuit_id`). Returns races there, wins, podiums and the winning seasons.

![cp_at_circuit](diagrams/cp_at_circuit.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuit_id}),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN ci.circuit_name AS circuit, collect(DISTINCT c.constructor_name) AS team, count(DISTINCT ra) AS races,
       count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, collect(DISTINCT CASE WHEN r.position = 1 THEN s.year END) AS winning_seasons
```

</details>

### cp_all_time: all-time wins / podiums of a team, or the all-time team ranking

- **Example:** "Which constructor has won the most races ever?"
- **Entities:** required none; optional constructor, season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 8, question type matched 7

Generic path with every filter optional. With a team: one row of all-time totals. Without one: groups by constructor and ranks the top 10 by the statistic asked (`$rank_by`: wins, podiums, races or points, set by the session from the question; wins when none is named). The row-order note given to the language model names the same statistic.

![cp_all_time](diagrams/cp_all_time.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($constructor_ids IS NULL OR c.constructorId IN $constructor_ids) AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH CASE WHEN $constructor_ids IS NULL THEN c.constructor_name ELSE 'selected' END AS grp, c, r, ra, s
WITH grp, collect(DISTINCT c.constructor_name)[..6] AS team, count(DISTINCT ra) AS races, count(CASE WHEN r.position = 1 THEN 1 END) AS wins,
     count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, sum(r.points) AS points, min(s.year) AS first_season, max(s.year) AS last_season
RETURN team, races, wins, podiums, points, first_season, last_season
ORDER BY CASE $rank_by WHEN 'podiums' THEN podiums WHEN 'races' THEN races WHEN 'points' THEN points ELSE wins END DESC,
         wins DESC, podiums DESC
LIMIT 10
```

</details>

## head_to_head

Comparison of TWO drivers or TWO teams: who finished or qualified ahead in shared races, points or career totals side by side.

**Matched:** 37 test questions; intent right 37 times with the deployed LLM (36 with rules); question type right 32 times.

### Generic join pattern

Two drivers (or two teams) are compared. Either both Results meet at the **same Race** (shared races only), or the same single-entity path is run once per side with `UNWIND` and returns one row each.

![head_to_head generic](diagrams/head_to_head__generic.svg)

### hh_finish_ahead: who finished ahead more often in races both drivers finished

- **Example:** "Who finished ahead more often, Norris or Ricciardo at McLaren?"
- **Entities:** required driver, driver2; optional constructor, season. **Hops:** 4
- **Adds to the generic pattern:** Constructor, Driver, Result
- **Test questions of this type:** 9, question type matched 9

Driver ← Result → **Race ← Result** → Driver2: only races both drivers entered. **Adds** both Constructors (for "at McLaren" and to count races as teammates) and Season. Counts who was classified ahead.

![hh_finish_ahead](diagrams/hh_finish_ahead.svg)

<details><summary>Cypher</summary>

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
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

### hh_season_points: points / wins of two drivers in the same season

- **Example:** "Compare Hamilton and Rosberg's points in 2016."
- **Entities:** required driver, driver2, season; optional none. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 7, question type matched 5

`UNWIND [$driver_id, $driver2_id]` runs the driver-season path once per driver: two rows sorted by points. **Same template as career head-to-head.**

![hh_season_points](diagrams/hh_season_points.svg)

<details><summary>Cypher</summary>

```cypher
UNWIND [$driver_id, $driver2_id] AS id
MATCH (d:Driver {driverId: id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts
ORDER BY points DESC
LIMIT 2
```

</details>

### hh_career: career wins / podiums of two drivers side by side

- **Example:** "Who has more career podiums, Vettel or Alonso?"
- **Entities:** required driver, driver2; optional none. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 7, question type matched 6

The same `UNWIND` template with no season: career wins / podiums / points side by side.

![hh_career](diagrams/hh_career.svg)

<details><summary>Cypher</summary>

```cypher
UNWIND [$driver_id, $driver2_id] AS id
MATCH (d:Driver {driverId: id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums, count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts
ORDER BY points DESC
LIMIT 2
```

</details>

### hh_qualifying: who out-qualified whom in shared races

- **Example:** "Who out-qualified whom more in 2021, Verstappen or Perez?"
- **Entities:** required driver, driver2; optional season. **Hops:** 4
- **Adds to the generic pattern:** Driver, Qualifying
- **Test questions of this type:** 7, question type matched 5

Like finish-ahead, but through **Qualifying** nodes instead of Results: qualifying position compared in every session both drivers took part in.

![hh_qualifying](diagrams/hh_qualifying.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(q1:Qualifying)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(q2:Qualifying)-[:BY_DRIVER]->(d2:Driver {driverId: $driver2_id}),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH d, d2, count(DISTINCT ra) AS shared_sessions, count(CASE WHEN q1.position < q2.position THEN 1 END) AS a_ahead,
     count(CASE WHEN q2.position < q1.position THEN 1 END) AS b_ahead, min(s.year) AS first_season, max(s.year) AS last_season
RETURN d.forename + ' ' + d.surname AS driver_a, d2.forename + ' ' + d2.surname AS driver_b, first_season, last_season, shared_sessions,
       a_ahead AS driver_a_qualified_ahead, b_ahead AS driver_b_qualified_ahead
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

### hh_constructors: two teams compared in a season

- **Example:** "Did Ferrari or Mercedes score more points in 2022?"
- **Entities:** required constructor, constructor2, season; optional none. **Hops:** 3
- **Adds to the generic pattern:** Constructor
- **Test questions of this type:** 7, question type matched 7

`UNWIND` over the two team id lists (side A / side B) runs the team-season path twice: two rows with points, wins and podiums.

![hh_constructors](diagrams/hh_constructors.svg)

<details><summary>Cypher</summary>

```cypher
UNWIND [{side: 'A', ids: $constructor_ids}, {side: 'B', ids: $constructor2_ids}] AS t
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN t.ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN t.side AS side, collect(DISTINCT c.constructor_name) AS team, count(DISTINCT ra) AS races,
       sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums
ORDER BY side
LIMIT 2
```

</details>

## race_circuit_facts

Facts about ONE race or ONE circuit: winner and podium, fastest lap of a race, races held at a circuit, where a circuit is, its most successful drivers.

**Matched:** 37 test questions; intent right 35 times with the deployed LLM (34 with rules); question type right 33 times.

### Generic join pattern

Starts at one Race (`$race_id`, the Grand Prix of that year) or one Circuit (`$circuit_id`) and reads the Results attached to it.

![race_circuit_facts generic](diagrams/race_circuit_facts__generic.svg)

### rc_winner_podium: winner / podium of a race

- **Example:** "Who won the 2019 German Grand Prix?"
- **Entities:** required race, season; optional none. **Hops:** 3
- **Adds to the generic pattern:** Constructor
- **Test questions of this type:** 8, question type matched 8

Race (`$race_id`) ← Result → Driver, **adds** Constructor and Circuit, keeps `position <= 3`: the three podium rows in order.

![rc_winner_podium](diagrams/rc_winner_podium.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_CONSTRUCTOR]->(c:Constructor), (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE r.position <= 3
RETURN ra.year AS season, ra.name AS race, ci.circuit_name AS circuit, r.position AS position, d.forename + ' ' + d.surname AS driver,
       c.constructor_name AS team, r.time AS race_time, r.points AS points
ORDER BY position
LIMIT 3
```

</details>

### rc_races_at_circuit: how many / which Grands Prix were held at a circuit

- **Example:** "How many races has Suzuka hosted?"
- **Entities:** required circuit; optional none. **Hops:** 2
- **Adds to the generic pattern:** Season
- **Test questions of this type:** 7, question type matched 7

Circuit (`$circuit_id`) ← Race → Season: how many Grands Prix were held there, their names, and the first and last season.

![rc_races_at_circuit](diagrams/rc_races_at_circuit.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (ci:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(ra:Race)-[:IN_SEASON]->(s:Season)
WITH ci, s.year AS year, ra.name AS name
ORDER BY year
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS city, ci.circuit_country AS country, count(*) AS races_held,
       min(year) AS first_season, max(year) AS last_season, collect(DISTINCT name) AS grand_prix_names,
       collect(year) AS seasons
```

</details>

### rc_circuit_location: city and country of a circuit

- **Example:** "Where is the Interlagos circuit?"
- **Entities:** required circuit; optional none. **Hops:** 0
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 7, question type matched 6

0 hops: only the Circuit node's own properties (city, country, latitude, longitude).

![rc_circuit_location](diagrams/rc_circuit_location.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (ci:Circuit {circuitId: $circuit_id})
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS city, ci.circuit_country AS country, ci.lat AS latitude,
       ci.lng AS longitude
LIMIT 1
```

</details>

### rc_circuit_top_winners: drivers with the most wins at a circuit

- **Example:** "Who has won the most races at Monaco?"
- **Entities:** required circuit; optional season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** Season
- **Test questions of this type:** 7, question type matched 4

Circuit ← Race ← **Result {position: 1}** → Driver: winners at the circuit, top 5 by wins; optional season range.

![rc_circuit_top_winners](diagrams/rc_circuit_top_winners.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (ci:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(r:Result {position: 1})-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN ci.circuit_name AS circuit, d.forename + ' ' + d.surname AS driver, count(*) AS wins, collect(s.year) AS seasons
ORDER BY wins DESC, driver
LIMIT 5
```

</details>

### rc_fastest_lap: fastest lap (driver, time, speed) of a race (2004+)

- **Example:** "Who set the fastest lap at the 2021 Abu Dhabi Grand Prix?"
- **Entities:** required race, season; optional none. **Hops:** 2
- **Adds to the generic pattern:** Constructor
- **Test questions of this type:** 8, question type matched 8

Race ← Result with `rank = 1` (fastest lap of the race) → Driver and Constructor: lap time, lap number and average speed (2004+).

![rc_fastest_lap](diagrams/rc_fastest_lap.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.rank = 1
RETURN ra.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS driver, c.constructor_name AS team,
       r.fastestLapTime AS lap_time, r.fastestLap AS on_lap, r.fastestLapSpeed AS average_speed_kph
LIMIT 1
```

</details>

## qualifying_grid

Qualifying and starting grid: pole positions, Q3 appearances, places gained from grid to finish, pole-to-win conversion.

**Matched:** 36 test questions; intent right 36 times with the deployed LLM (36 with rules); question type right 31 times.

### Generic join pattern

Uses the starting grid stored on Result (`grid = 1` = started from pole) or the Qualifying nodes (`position`, `q3` time), linked to the Race like a Result.

![qualifying_grid generic](diagrams/qualifying_grid__generic.svg)

### qg_race_pole: who started from pole in a race

- **Example:** "Who was on pole for the 2023 Monaco Grand Prix?"
- **Entities:** required race, season; optional none. **Hops:** 4
- **Adds to the generic pattern:** Constructor, Driver, Qualifying
- **Test questions of this type:** 7, question type matched 6

Race ← **Result {grid: 1}** → Driver and Constructor: who started from pole. An `OPTIONAL MATCH` on Qualifying {position: 1} adds who was fastest in qualifying (it can differ after penalties).

![qg_race_pole](diagrams/qg_race_pole.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result {grid: 1})-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
OPTIONAL MATCH (ra)<-[:FOR_RACE]-(q:Qualifying {position: 1})-[:BY_DRIVER]->(qd:Driver)
RETURN ra.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS started_from_pole, c.constructor_name AS team,
       r.positionText AS race_finish, qd.forename + ' ' + qd.surname AS fastest_in_qualifying
LIMIT 1
```

</details>

### qg_driver_poles: number of poles of a driver (career or season)

- **Example:** "How many pole positions did Leclerc take in 2022?"
- **Entities:** required driver; optional season. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 7, question type matched 7

The driver-season path, counting `grid = 1` (pole starts) and pole starts converted into wins.

![qg_driver_poles](diagrams/qg_driver_poles.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries,
       count(CASE WHEN r.grid = 1 THEN 1 END) AS pole_starts,
       count(CASE WHEN r.grid = 1 AND r.position = 1 THEN 1 END) AS wins_from_pole
```

</details>

### qg_grid_gains: most places gained / lost from grid to finish in a race

- **Example:** "Which driver gained the most places from the grid at Monza in 2021?"
- **Entities:** required race, season; optional none. **Hops:** 2
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 7, question type matched 5

Race ← Result → Driver; places gained = `grid − position` for classified finishers. Returns the top 5 gainers and top 3 losers.

![qg_grid_gains](diagrams/qg_grid_gains.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid > 0 AND r.position IS NOT NULL
WITH ra, d, r, r.grid - r.position AS gained
ORDER BY gained DESC
WITH ra, collect({driver: d.forename + ' ' + d.surname, grid: r.grid, finish: r.position, gained: gained}) AS rows
RETURN ra.year AS season, ra.name AS race, rows[..5] AS most_places_gained, reverse(rows)[..3] AS most_places_lost
```

</details>

### qg_q3_appearances: Q3 appearances of a driver in a season (2006+)

- **Example:** "How many times did Albon reach Q3 in 2023?"
- **Entities:** required driver, season; optional none. **Hops:** 3
- **Adds to the generic pattern:** Qualifying
- **Test questions of this type:** 8, question type matched 8

Driver ← **Qualifying** → Race → Season, from 2006 (the Q1/Q2/Q3 format). Counts sessions with a Q3 time.

![qg_q3_appearances](diagrams/qg_q3_appearances.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to) AND s.year >= 2006
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(q) AS qualifying_sessions,
       count(CASE WHEN q.q3 IS NOT NULL AND q.q3 <> '' THEN 1 END) AS q3_appearances
```

</details>

### qg_pole_conversion: how often pole / front row turned into a win

- **Example:** "How often does pole position turn into a win at Barcelona?"
- **Entities:** required none; optional driver, circuit, season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** Circuit
- **Test questions of this type:** 7, question type matched 5

Result {grid 1} → Race → Circuit / Season, and → Driver. Driver, circuit and seasons are all optional filters, so one template answers "overall", "at Barcelona" or "for Hamilton".

![qg_pole_conversion](diagrams/qg_pole_conversion.svg)

<details><summary>Cypher</summary>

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
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

## pit_stops

Pit stops (2011-2024): fastest stops in a race, number of stops per driver, team pit-stop times.

**Matched:** 35 test questions; intent right 34 times with the deployed LLM (35 with rules); question type right 32 times.

### Generic join pattern

Starts at PitStop nodes (2011+), linked to their Race and Driver. PitStop has no team link, so team questions reach the Constructor through the driver's Result in the same race.

![pit_stops generic](diagrams/pit_stops__generic.svg)

### ps_fastest_in_race: fastest pit stops of a race

- **Example:** "What was the fastest pit stop at the 2023 Qatar Grand Prix?"
- **Entities:** required race, season; optional none. **Hops:** 2
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 9, question type matched 9

Race (`$race_id`) ← PitStop → Driver: the 5 shortest stops by milliseconds.

![ps_fastest_in_race](diagrams/ps_fastest_in_race.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds IS NOT NULL
RETURN ra.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS driver, p.lap AS lap, p.stop AS stop_number,
       p.duration AS duration, p.milliseconds AS milliseconds
ORDER BY milliseconds ASC
LIMIT 5
```

</details>

### ps_avg_stops_driver: average number of stops per race for a driver in a season

- **Example:** "How many stops per race did Sainz average in 2022?"
- **Entities:** required driver, season; optional none. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 7, question type matched 7

Driver ← PitStop → Race → Season: stops counted per race, then averaged.

![ps_avg_stops_driver](diagrams/ps_avg_stops_driver.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH d, ra, s, count(p) AS stops
RETURN d.forename + ' ' + d.surname AS driver, min(s.year) AS first_season, max(s.year) AS last_season, count(ra) AS races_with_stops,
       sum(stops) AS total_stops, round(avg(stops), 2) AS avg_stops_per_race, max(stops) AS most_in_one_race
```

</details>

### ps_team_stop_times: average / fastest stop time of a team, or team ranking, in a season

- **Example:** "Which team had the quickest pit stops in 2019?"
- **Entities:** required season; optional constructor, race, constructor2. **Hops:** 5
- **Adds to the generic pattern:** Constructor, Result
- **Test questions of this type:** 11, question type matched 10

PitStop → Driver ← **Result** → the **same** Race, and Result → Constructor: the stop is credited to the team the driver raced for that day. Stops over 60 s (red flags) are excluded. Returns the median, fastest and mean stop per team.

![ps_team_stop_times](diagrams/ps_team_stop_times.svg)

<details><summary>Cypher</summary>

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

</details>

### ps_stops_in_race: how many stops each driver made in one race

- **Example:** "How many times did each driver pit at the 2020 Hungarian Grand Prix?"
- **Entities:** required race, season; optional driver, driver2. **Hops:** 2
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 8, question type matched 6

Race ← PitStop → Driver: number of stops and the laps for each driver (one or two drivers optional).

![ps_stops_in_race](diagrams/ps_stops_in_race.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE $driver_id IS NULL OR d.driverId = $driver_id OR d.driverId = $driver2_id
WITH ra, d, p ORDER BY p.stop
RETURN ra.year AS season, ra.name AS race, d.forename + ' ' + d.surname AS driver, count(p) AS stops, collect(p.lap) AS on_laps
ORDER BY stops DESC, driver
LIMIT 25
```

</details>

## season_history

A whole season or change across seasons: points leader, top team, number of drivers, drivers who changed teams, the teams a driver drove for.

**Matched:** 37 test questions; intent right 36 times with the deployed LLM (29 with rules); question type right 29 times.

### Generic join pattern

Starts at a Season and aggregates over every Driver or Constructor that has a Result in its Races.

![season_history generic](diagrams/season_history__generic.svg)

### sh_points_leader: driver with the most Grand Prix points in a season

- **Example:** "Who scored the most points in 2008?"
- **Entities:** required season; optional none. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 8, question type matched 8

Driver ← Result → Race → Season: points summed per driver, top 5.

![sh_points_leader](diagrams/sh_points_leader.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums
ORDER BY points DESC, wins DESC
LIMIT 5
```

</details>

### sh_constructor_leader: team with the most points in a season

- **Example:** "Which team scored the most points in 2010?"
- **Entities:** required season; optional none. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 7, question type matched 2

Constructor ← Result → Race → Season: points summed per team, top 5.

![sh_constructor_leader](diagrams/sh_constructor_leader.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN c.constructor_name AS team, sum(r.points) AS points, count(CASE WHEN r.position = 1 THEN 1 END) AS wins, count(CASE WHEN r.position <= 3 THEN 1 END) AS podiums
ORDER BY points DESC, wins DESC
LIMIT 5
```

</details>

### sh_driver_count: how many drivers started a race in a season

- **Example:** "How many drivers raced in 1990?"
- **Entities:** required season; optional none. **Hops:** 3
- **Adds to the generic pattern:** Status
- **Test questions of this type:** 6, question type matched 4

**Adds** Status: drivers entered vs drivers who actually started (non-starters excluded), and the number of races.

![sh_driver_count](diagrams/sh_driver_count.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season), (r)-[:HAS_STATUS]->(st:Status)
WHERE ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH count(DISTINCT d) AS drivers_entered, count(DISTINCT CASE WHEN NOT st.status IN $non_starts THEN d END) AS drivers_started,
     count(DISTINCT ra) AS races, min(s.year) AS first_season, max(s.year) AS last_season
WHERE drivers_entered > 0
RETURN first_season, last_season, races, drivers_entered, drivers_started
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

### sh_team_changes: drivers who changed team between two seasons

- **Example:** "Which drivers changed teams between 2020 and 2021?"
- **Entities:** required season_from, season_to; optional none. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 8, question type matched 7

For the two seasons: Driver ← Result → Race → Season and Result → Constructor. Each driver's main team per season = most entries; returns drivers whose main team differs.

![sh_team_changes](diagrams/sh_team_changes.svg)

<details><summary>Cypher</summary>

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

</details>

### sh_driver_teams: all teams a driver raced for, by season

- **Example:** "Which teams has Alonso driven for?"
- **Entities:** required driver; optional none. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 8, question type matched 8

One Driver (`$driver_id`) with Result → Constructor and the Season: the teams for each season.

![sh_driver_teams](diagrams/sh_driver_teams.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season),
      (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, s.year AS season, collect(DISTINCT c.constructor_name) AS teams
ORDER BY season
RETURN d.forename + ' ' + d.surname AS driver, season, teams
LIMIT 30
```

</details>

## driver_profile

Who a driver IS, not how they raced: date of birth, nationality, car number, code, age at debut, youngest/oldest on a grid, drivers of a nationality.

**Matched:** 40 test questions; intent right 40 times with the deployed LLM (37 with rules); question type right 38 times.

### Generic join pattern

Reads properties stored on the Driver node itself (birth date, nationality, number, code); age questions add the Driver's Races to get the race date.

![driver_profile generic](diagrams/driver_profile__generic.svg)

### pf_bio: date of birth and nationality

- **Example:** "When was Fernando Alonso born and where is he from?"
- **Entities:** required driver; optional none. **Hops:** 0
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 10, question type matched 9

0 hops: Driver properties only (date of birth, nationality, age today, number, code).

![pf_bio](diagrams/pf_bio.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})
RETURN d.forename + ' ' + d.surname AS driver, d.dob AS date_of_birth, d.nationality AS nationality,
       duration.between(d.dob, date()).years AS age_today, d.number AS car_number, d.code AS code
LIMIT 1
```

</details>

### pf_number_code: permanent car number and three-letter code

- **Example:** "What are Max Verstappen's car number and driver code?"
- **Entities:** required driver; optional none. **Hops:** 0
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 8, question type matched 8

0 hops: permanent number and three-letter code from the Driver node.

![pf_number_code](diagrams/pf_number_code.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})
RETURN d.forename + ' ' + d.surname AS driver, d.number AS permanent_number, d.code AS code
LIMIT 1
```

</details>

### pf_debut_age: age at first Grand Prix

- **Example:** "How old was Kimi Raikkonen at his first Grand Prix?"
- **Entities:** required driver; optional none. **Hops:** 2
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 8, question type matched 7

**Adds** Driver ← Result → Race: the earliest race date; age = birth date → that date.

![pf_debut_age](diagrams/pf_debut_age.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)
WITH d, ra ORDER BY ra.date ASC LIMIT 1
RETURN d.forename + ' ' + d.surname AS driver, d.dob AS date_of_birth, ra.year AS debut_season, ra.name AS debut_race, ra.date AS debut_date,
       duration.between(d.dob, ra.date).years AS age_years, duration.inDays(d.dob, ra.date).days AS age_days
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

### pf_youngest_in_season: youngest / oldest driver on the grid in a season

- **Example:** "Who was the youngest driver on the 2024 grid?"
- **Entities:** required season; optional none. **Hops:** 3
- **Adds to the generic pattern:** Season
- **Test questions of this type:** 6, question type matched 6

All drivers of the season(s): age at their first race that season; youngest 3 and oldest 3.

![pf_youngest_in_season](diagrams/pf_youngest_in_season.svg)

<details><summary>Cypher</summary>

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

</details>

### pf_by_nationality: drivers of a nationality

- **Example:** "Which Finnish drivers have raced in Formula 1?"
- **Entities:** required nationality; optional season. **Hops:** 3
- **Adds to the generic pattern:** Season
- **Test questions of this type:** 8, question type matched 8

Drivers whose nationality is in `$nationalities` and who have Results: first and last season, entries (up to 40 listed).

![pf_by_nationality](diagrams/pf_by_nationality.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE trim(d.nationality) IN $nationalities AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH d, min(s.year) AS first_season, max(s.year) AS last_season, count(r) AS race_entries
ORDER BY first_season, d.surname
WITH count(d) AS drivers, collect({driver: d.forename + ' ' + d.surname, first_season: first_season, last_season: last_season,
     race_entries: race_entries})[..40] AS listed
WHERE drivers > 0
RETURN drivers, listed
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

## home_advantage

Driver nationality vs. the country of the race: home vs. away results, home wins, which nationality wins at a venue.

**Matched:** 39 test questions; intent right 33 times with the deployed LLM (30 with rules); question type right 31 times.

### Generic join pattern

Compares `Driver.nationality` with `Circuit.circuit_country` along Result → Race → Circuit. Which countries count as home for a nationality is passed in `$home_countries`; the Indianapolis 500 is excluded.

![home_advantage generic](diagrams/home_advantage__generic.svg)

### ha_home_vs_away: podium / win rate of a driver at home vs. away

- **Example:** "Does Lewis Hamilton get more podiums at home than away?"
- **Entities:** required driver; optional none. **Hops:** 3
- **Adds to the generic pattern:** Status
- **Test questions of this type:** 9, question type matched 6

One driver; **adds** Status (non-starters out). Every start is split into home / away by the circuit's country; returns starts, wins, podiums and rates for each.

![ha_home_vs_away](diagrams/ha_home_vs_away.svg)

<details><summary>Cypher</summary>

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

</details>

### ha_nationality_at_venue: which nationality has won most at a race / circuit

- **Example:** "Which nationality has won the most Abu Dhabi Grands Prix?"
- **Entities:** required none; optional race, circuit, season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 8, question type matched 7

Winners (`Result {position: 1}`) at a circuit or Grand Prix name, grouped by the winner's nationality.

![ha_nationality_at_venue](diagrams/ha_nationality_at_venue.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (r:Result {position: 1})-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit), (r)-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE ra.name <> 'Indianapolis 500' AND ($circuit_id IS NULL OR c.circuitId = $circuit_id) AND ($race_name IS NULL OR ra.name = $race_name)
  AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN trim(d.nationality) AS nationality, count(*) AS wins, collect(DISTINCT d.forename + ' ' + d.surname)[..5] AS winners
ORDER BY wins DESC
LIMIT 8
```

</details>

### ha_most_home_wins: drivers ranked by wins at their home race

- **Example:** "Which driver has the most home wins?"
- **Entities:** required none; optional nationality, season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 7, question type matched 7

Winners whose circuit country is a home country of their nationality, ranked by home wins.

![ha_most_home_wins](diagrams/ha_most_home_wins.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (r:Result {position: 1})-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit), (r)-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE ra.name <> 'Indianapolis 500' AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to) AND ($nationalities IS NULL OR trim(d.nationality) IN $nationalities) AND c.circuit_country IN coalesce($home_countries[trim(d.nationality)], [])
RETURN d.forename + ' ' + d.surname AS driver, trim(d.nationality) AS nationality, count(*) AS home_wins,
       collect(toString(ra.year) + ' ' + ra.name)[..6] AS races
ORDER BY home_wins DESC, driver
LIMIT 10
```

</details>

### ha_last_home_win: last time a driver of a nationality won their home race

- **Example:** "When did a British driver last win the British Grand Prix?"
- **Entities:** required nationality; optional race, circuit, season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 8, question type matched 8

The same home-win filter for one nationality, newest first: the most recent 3 home wins.

![ha_last_home_win](diagrams/ha_last_home_win.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (r:Result {position: 1})-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit), (r)-[:BY_DRIVER]->(d:Driver),
      (ra)-[:IN_SEASON]->(s:Season)
WHERE ra.name <> 'Indianapolis 500' AND trim(d.nationality) IN $nationalities AND c.circuit_country IN coalesce($home_countries[trim(d.nationality)], []) AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
  AND ($race_name IS NULL OR ra.name = $race_name) AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
WITH d, ra ORDER BY ra.date DESC
WITH count(ra) AS home_wins, collect({driver: d.forename + ' ' + d.surname, race: toString(ra.year) + ' ' + ra.name, date: ra.date})[..3] AS most_recent
RETURN $nationalities AS nationality, home_wins, most_recent
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

### ha_nationality_home_record: home podiums / wins of all drivers of one nationality

- **Example:** "How often have Italian drivers finished on the podium at home?"
- **Entities:** required nationality; optional season_from, season_to, circuit, race. **Hops:** 3
- **Adds to the generic pattern:** Status
- **Test questions of this type:** 7, question type matched 3

**Adds** Status: every home start of drivers of one nationality, with home wins, podiums and podium rate.

![ha_nationality_home_record](diagrams/ha_nationality_home_record.svg)

<details><summary>Cypher</summary>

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
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

## constructor_profile

Who a team IS, not how it raced: its nationality and active seasons, its debut, its first and latest win, the drivers who raced for it most, teams of a nationality.

**Matched:** 30 test questions; intent right 30 times with the deployed LLM (24 with rules); question type right 26 times.

### Generic join pattern

Who a team *is* rather than how it raced: every question starts from `Constructor` (`constructorId IN $constructor_ids`, a team family when the name is shared) and walks back to its Results and their Races. A name that is both a driver and a team (Williams, Brabham) is always the team here.

![constructor_profile generic](diagrams/constructor_profile__generic.svg)

### cf_bio: nationality and active seasons of a team

- **Example:** "Where is McLaren from and since when has it raced in Formula 1?"
- **Entities:** required constructor; optional none. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 6, question type matched 6

Generic path + Season: the team's nationality, first and last season, seasons and races entered.

![cf_bio](diagrams/cf_bio.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids
WITH collect(DISTINCT c.constructor_name) AS team, collect(DISTINCT c.constructor_nationality) AS nationality,
     min(s.year) AS first_season, max(s.year) AS last_season, count(DISTINCT s) AS seasons, count(DISTINCT ra) AS races_entered
WHERE races_entered > 0
RETURN team, nationality, first_season, last_season, seasons, races_entered
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

### cf_debut: first Grand Prix of a team and its drivers that day

- **Example:** "When did Red Bull make its Formula 1 debut?"
- **Entities:** required constructor; optional none. **Hops:** 2
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 7, question type matched 6

**Adds** Driver: the team's earliest race by date (`LIMIT 1`) with each of its drivers' grid and finish that day.

![cf_debut](diagrams/cf_debut.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race), (r)-[:BY_DRIVER]->(d:Driver)
WHERE c.constructorId IN $constructor_ids
WITH ra, collect(DISTINCT c.constructor_name) AS team,
     collect({driver: d.forename + ' ' + d.surname, grid: r.grid, finish: r.positionText}) AS drivers
ORDER BY ra.date ASC
LIMIT 1
RETURN team, ra.year AS season, ra.name AS race, ra.date AS date, drivers
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

### cf_first_win: first and latest Grand Prix win of a team

- **Example:** "When did Mercedes win its first Grand Prix?"
- **Entities:** required constructor; optional none. **Hops:** 2
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 7, question type matched 6

**Adds** Driver and a `{position: 1}` Result: all wins ordered by date; returns the count, the first and the latest (0 wins is a real answer).

![cf_first_win](diagrams/cf_first_win.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result {position: 1})-[:FOR_RACE]->(ra:Race), (r)-[:BY_DRIVER]->(d:Driver)
WHERE c.constructorId IN $constructor_ids
WITH c, ra, d
ORDER BY ra.date ASC
WITH count(*) AS wins, collect({race: toString(ra.year) + ' ' + ra.name, date: ra.date, driver: d.forename + ' ' + d.surname,
     team: c.constructor_name}) AS w
RETURN wins, w[0] AS first_win, w[-1] AS latest_win
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

### cf_winning_drivers: drivers who won races for a team

- **Example:** "Which drivers have won races for Williams?"
- **Entities:** required constructor; optional season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 5, question type matched 3

**Adds** Driver and Season: the team's race winners grouped by driver, with wins and first and last winning season (optional season range).

![cf_winning_drivers](diagrams/cf_winning_drivers.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result {position: 1})-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE c.constructorId IN $constructor_ids AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
RETURN d.forename + ' ' + d.surname AS driver, collect(DISTINCT c.constructor_name) AS team, count(*) AS wins_for_team,
       min(s.year) AS first_win_season, max(s.year) AS last_win_season
ORDER BY wins_for_team DESC, driver
LIMIT 15
```

</details>

### cf_by_nationality: teams of a nationality

- **Example:** "Which Italian teams have raced in Formula 1?"
- **Entities:** required nationality; optional season_from, season_to. **Hops:** 3
- **Adds to the generic pattern:** nothing (generic joins only)
- **Test questions of this type:** 5, question type matched 5

Generic path + Season, but filtered on `trim(constructor_nationality) IN $nationalities` instead of one team: how many teams of that nationality raced and a list by races entered.

![cf_by_nationality](diagrams/cf_by_nationality.svg)

<details><summary>Cypher</summary>

```cypher
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE trim(c.constructor_nationality) IN $nationalities AND ($season_from IS NULL OR s.year >= $season_from) AND ($season_to IS NULL OR s.year <= $season_to)
WITH c, min(s.year) AS first_season, max(s.year) AS last_season, count(DISTINCT ra) AS races
ORDER BY races DESC, c.constructor_name
WITH count(c) AS teams, collect({team: c.constructor_name, first_season: first_season, last_season: last_season,
     races: races})[..40] AS listed
WHERE teams > 0
RETURN teams, listed
LIMIT 1  // one aggregated row: ends with LIMIT as the brief asks
```

</details>

## podium_prediction

Asks the MS1 model for a podium chance of a driver at a race, usually with pre-race info such as grid slot or a pit-lane start. Future / hypothetical wording: predict, chances, will, would, if he starts.

**Matched:** 37 test questions; intent right 34 times with the deployed LLM (34 with rules); question type right 27 times.

No Cypher template. The message opens the prediction view: the pre-race features are computed from the graph by `prediction/features.py`, and the saved Milestone 1 model scores them.

- **pp_driver_race**: predict a named driver at a named race. Example: "Predict Norris at the 2024 Miami Grand Prix."
- **pp_with_grid**: podium chance given a grid slot. Example: "If Verstappen starts 5th at Monaco 2024, will he make the podium?"
- **pp_pit_lane**: podium chance after a pit-lane start. Example: "Can Hamilton still get a podium in Brazil 2024 from the pit lane?"
- **pp_hypothetical**: podium chance for a hypothetical or debut driver (no form data). Example: "What are a rookie's podium chances starting P9?"

## out_of_scope

Anything the graph cannot answer: F1 data that is not in the graph (lap times, tyres, weather, sprints, overtakes), off-track F1 (salaries, contracts, car design, team bosses), other sports, general questions.

**Matched:** 39 test questions; intent right 39 times with the deployed LLM (38 with rules); question type right 39 times.

No Cypher template. The scope guard refuses the message ("Sorry, I don't have the knowledge to answer that…") and no query is run.

- **oos_f1_not_in_graph**: F1 race data the graph does not hold. Example: "What tyres did Verstappen use at the 2023 Dutch Grand Prix?"
- **oos_f1_offtrack**: F1 news, money, people and cars off the track. Example: "How much does Hamilton earn per year?"
- **oos_other_sport**: other motorsport or other sports. Example: "Who won the 2023 MotoGP title?"
- **oos_general**: not about sport at all. Example: "Can you give me a recipe for pasta?"
