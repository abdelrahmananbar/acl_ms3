# Podium prediction: input features

The podium model is the saved Milestone 1 model (`artifacts/podium_model.joblib`: logistic regression with z-score
scaling and MICE filling, trained on 1950–2021, cars on the grid only, Indianapolis 500 excluded). It is loaded from
file and never refit. It takes five inputs. `prediction/features.py` computes them for any driver and race from the
Neo4j knowledge graph, using the exact MS1 definitions: the graph rows go through the same functions that built the
training table (`build_driver_race`, `build_table`). Only races dated strictly before the scored race are read, plus
the scored race's entry list (who starts, for which team) with its finishing order hidden, so no result of the race
itself can reach an input. On all 24,705 cars of the MS1 table, the graph features match the saved table in 100% of
rows in every decade (1950s–2020s). A row-by-row check of 155 sampled cars (debutants, pit-lane starts, shared drives,
every decade) also matched 155/155.

| Input | Meaning | Valid range |
|---|---|---|
| `grid_eff` | starting grid position (1 = pole); a pit-lane start counts as field size + 1 | 1 to field size (+1 for a pit-lane start); at most 34 |
| `pit_lane` | 1 if the car starts from the pit lane | 0 or 1 |
| `drv_pod_20` | the driver's podium rate over his previous 20 races | 0–1, or empty for a first race |
| `team_pod_3` | the team's podium rate over its previous 3 race days (team podiums / cars; a gap of more than one season restarts the team) | 0–1, or empty for a new team |
| `log_prior_starts` | experience: log(1 + previous starts) | 0 to 6.00 (403 starts, Alonso in 2024) |

The ranges come from `artifacts/feature_ranges.json`: the smallest and largest value of each input over every car in
the data (1950–2024), so any real driver and race can be entered. The manual form (`validate`) refuses any value outside them, a
missing grid position or experience, an empty form rate not marked "unknown", and a grid position that does not fit the
race's field. A refused input gets no
probability.

**Missing values.** An empty driver or team form (first race, new team, hypothetical driver) is filled by the saved
MICE imputer, as in MS1; its "(filled)" flag is set, and the value is shown as filled by the model. When the user gives
no grid position, the default is the MICE imputer's estimate of `grid_eff` from the other inputs, kept inside the
race's grid. The model uses the exact estimate; the explanation and the grey form default show it as a whole
position ("about 8th"). On the MS1 table this estimate stays within 1–25.5 (134 of 24,705 rows above the field size, then clipped).
It follows form closely: correlation with the driver's podium rate −0.91, against −0.65 for the driver's mean past
grid. Its typical error, 4.25 grid places, is close to the 4.07 of the mean past grid, and unlike that mean it also
exists for debutants and hypothetical drivers. The pit-lane flag defaults to 0. Defaults are marked "default" and
shown as such. Races after 2024 are not in the data: the app replies with a message instead of a probability.
