# Milestone 3, Part 4: Podium prediction explainer

This report covers Section 4 of the Milestone 3 brief: (a) the two input modes, (b) the prediction with the saved
Milestone 1 model and a live local explanation, and (c) the language-model explanation. It says how each requirement
is met, how the explanations were evaluated, what was fixed after the evaluation, and which model is deployed and
why. Paths are relative to `Milestone3/`.

---

## 1. The flow

1. **Chat.** "Will Norris get a podium at the 2023 Monaco Grand Prix from P3?" is routed to the `podium_prediction`
   intent (Part 1). The session extracts the driver, the race (season + Grand Prix), and, if given, the grid slot,
   a pit-lane start or a team for a hypothetical driver.
2. **Prediction view.** The app switches view and fills the five inputs. Values computed from the graph or set by
   default are marked; the user can edit any value, then press **Predict**.
3. **Model.** The saved Milestone 1 model scores the row: probability, class at the MS1 threshold, live SHAP and
   live LIME.
4. **Explanation.** A context (inputs, estimate, contributions, MS1 global findings, pre-race graph facts) goes to
   the chosen language model, which writes 3 to 5 plain sentences. The view shows the probability, the class, the
   actual finish (when the race is in the data), the SHAP and LIME bar charts and the explanation.

Code: `prediction/features.py` (inputs from the graph, validation), `prediction/podium_model.py` (saved model),
`prediction/explain.py` (SHAP, LIME, context, prompt), `app.py` (prediction view).

## 2. Inputs (brief 4a)

### 2.1 The five model inputs

The model is the MS1 final model (`artifacts/podium_model.joblib`): logistic regression with z-score scaling and
MICE filling, trained on 1950–2021, cars on the grid only. It takes five inputs, plus two "filled" markers the MICE
step adds itself.

| Input | Meaning | Form input | Valid range (from the data) |
|---|---|---|---|
| Starting grid position (`grid_eff`) | 1 = pole; a pit-lane start counts as the field size + 1 | whole number | 1 to the race's field size (+1 for a pit-lane start); at most 34, the largest field in the data |
| Pit-lane start (`pit_lane`) | the car starts from the pit lane | checkbox | 0 or 1 |
| Driver's podium rate, last 20 races (`drv_pod_20`) | podiums / races over his previous 20 races | share, step 0.05, plus an "unknown (first race)" box | 0 to 1, or "unknown" ticked |
| Team's podium rate, last 3 races (`team_pod_3`) | team podiums / cars over its previous 3 race days | share, step 0.05, plus an "unknown (new team)" box | 0 to 1, or "unknown" ticked |
| Driver's experience (`log_prior_starts`) | previous starts; the model gets log(1 + starts) | whole number of starts | 0 to 403 (the most starts in the data) |

The ranges are taken from the training data and saved in `artifacts/feature_ranges.json`. Each field has a label,
a unit and a help text (`features.META`), and the form's number limits are the same ranges, so an out-of-range value
cannot be typed.

### 2.2 Chat mode: values from the graph, defaults in grey

`features_for(driver, race, grid, pit_lane, team)` computes the inputs from the knowledge graph with the **same
functions that built the MS1 training table**. It reads only races dated strictly before the scored race, plus that
race's entry list with the finishing order hidden, so no result of the race itself can reach an input.

- On all 24,705 cars of the MS1 table, the graph features match the saved table in 100% of rows, in every decade
  (1950s–2020s); a row-by-row check of 155 sampled cars (debutants, pit-lane starts, shared drives) matched 155/155.
- **Defaults**, shown in grey and marked "default":
  - grid position not given: the saved MICE imputer's estimate from the other inputs, kept inside the race's grid,
    shown as a whole position ("about 8th"; the model gets the exact estimate). It follows form (correlation with the
    driver's podium rate −0.91) and its typical error, 4.25 grid places, is close to that of the driver's mean past
    grid (4.07), but unlike that mean it also exists for debutants and hypothetical drivers;
  - pit-lane start not given: 0;
  - an empty form rate (first race, new team, hypothetical driver): filled by MICE as in MS1; the "(filled)" marker
    is set and the context says the value was filled by the model;
  - experience of a hypothetical driver: 0 starts.
- A race after 2024 is not in the data: the app replies with a message, not a probability.

### 2.3 Manual mode and refusals

The user can pick no driver and no race and type the five values. `validate(row, field)` refuses, with one message
per problem and **no probability**:

- a missing grid position or experience ("starting grid position is missing.");
- an empty form rate that is not marked "unknown" ("driver's podium rate in his last 20 races is missing: enter it, or
  tick 'unknown' if the driver has no previous race."). Ticking "unknown" is the only way to leave a rate empty; the
  saved MICE imputer then fills it, as in MS1. Coming from the chat, the box is ticked when the graph has no previous
  race (a debut, a new team, a hypothetical driver);
- an experience outside 0–403 previous starts (the message is in starts, the unit the form asks for);
- a value outside its range ("driver's podium rate in his last 20 races must be between 0 and 1 (share 0-1); got 1.4.");
- a pit-lane value other than 0 / 1;
- a grid position that does not fit the race ("starting grid position 23 does not fit this race: 20 cars on the grid
  (1-20; a pit-lane start is 21).").

The same check runs again inside `predict_and_explain`, so no code path can score a refused row.

## 3. Prediction (brief 4b)

- **Saved model, no refit.** The MS1 notebook chose the final model but did not write it to disk. So
  `prediction/build_model_artifacts.py` re-ran the notebook's exact steps once, offline (same CSVs, same seeds, same
  settings: MICE `random_state=0`, logistic regression `C=0.1`), and saves the file only if six MS1 figures match within
  0.0015 (threshold 0.334, validation PR-AUC 0.711, test PR-AUC 0.709, ROC-AUC 0.934, F1 0.665, Norris-pole-2024 0.597).
  A second rebuild gives identical coefficients (largest difference 1.5e-16). The app only loads this file; nothing is
  fit at run time.
- The joblib file holds the imputer, scaler, model, threshold and metadata. It was saved
  with scikit-learn 1.6.1; under 1.8 the MICE imputer's inner SimpleImputer lacks `_fill_dtype`, so
  `load_artifacts` sets it equal to `_fit_dtype` (the value 1.8's `fit` stores). The file is not changed, nothing is
  refit, and the MS1 test metrics reproduce exactly (PR-AUC 0.7093, ROC-AUC 0.9338, F1 0.6652).
- **Class** at the MS1 threshold, **0.334** (chosen in MS1 for the best F1 on validation).
- **SHAP, live, MS1 setup:** permutation explainer on the saved 200-row background (SHAP uses 100 of them, its
  `max_samples` default, exactly as in MS1), `seed=0` so the same row always
  gets the same explanation. The code asserts that the average car (12.5%) plus the contributions equals the
  probability.
- **LIME, live, MS1 setup:** `LimeTabularExplainer` on the saved training matrix, `random_state=42`, weights turned
  to the podium direction. It is shown as a second opinion in its own tab.
- **Why the text uses SHAP.** SHAP contributions add up exactly to the probability, so "starting 14th lowered the
  estimate by about 6.6 percentage points" is an exact statement. LIME weights are a local linear fit with no such
  unit. On the 16 evaluation cases the two methods agree on the two biggest inputs in only 6 of 16 cases (rank
  correlation 0.32–0.96, median 0.80): LIME gives the pit-lane input and the missing-data markers sizeable weights
  where SHAP gives about 0. The context tells the language model whether LIME agrees, and the view shows both.

## 4. Explanation (brief 4c)

### 4.1 What the prompt receives

| The brief asks for | In the context (`explain.context`) |
|---|---|
| the feature values | each input in words, with its source: given by the user, from the graph, default, or filled by the model |
| the strongest positive and negative local contributions | every input with a non-zero SHAP contribution, in percentage points from the average car (12.5%), largest first |
| the SHAP global importance findings from MS1 | the mean contribution size of each input on the MS1 test seasons 2022–2024 (grid 10.4, driver form 3.7, team form 2.4, experience 0.2, pit lane 0.04 percentage points) |
| pre-race graph facts, dated strictly before the race | one Cypher query (`explain.FACTS_Q`): the driver's record at the circuit, his last 5 finishes, and the team's finish rate over its last 20 cars (reliability), all with `date < race date` |
| | plus the probability, the class, the threshold and whether LIME agrees |

### 4.2 What the explanation must do, and how

| Requirement | How it is met |
|---|---|
| Say which features pushed the probability up, which down, and roughly by how much | prompt rule 3, and both worked examples do it; every size is written "N percentage points" (section 6.1) |
| Readable by a non-technical F1 fan | rule 7: no "SHAP", "LIME", "feature", "log", "coefficient"; 3 to 5 sentences of plain text; inputs named in words ("starting 14th", "his podium rate over his last 20 races") |
| Not present a contribution as a cause | rule 4: "pushed the estimate up", "the model counts"; never "because", "due to", "led to", "caused", "contributed"; rule 5: graph facts are background and never said to change the estimate |
| Invent no feature, value or fact | rule 1 (only the context), rule 6 (quote numbers as written; no number, name or record not in the context) |

Two worked examples from real rows not used in the evaluation (Hamilton, 2019 Australian GP from P2, a podium;
Magnussen, 2018 Belgian GP from P14, no podium) show the form. At start-up the evaluator checks that the examples pass
their own number and wording checks. If the API call fails, the view shows "API connection error" and a fallback
text built from the contributions.

## 5. Evaluation of the explanations

### 5.1 Cases and runs

16 real cases (`data/prediction_cases.csv`) cover the situations the inputs can be in: front row, midfield, back of
the grid, pit lane (2), debutant (2), hypothetical driver (2: one for a 2021 team, one in Brawn's first race, where
both form rates are empty and filled), old era (1957, 1965), recent (2020, 2024), no grid given (2), champion on pole.
5 are predicted podiums, 11 are not. Each case runs on 4 language models (qwen3.8-27b, gpt-oss-120b, gpt-oss-20b,
allam-2-7b) × zero-shot / few-shot, at temperature 0: 128 explanations, 0 API errors. The same cache and API rules
as Part 3 apply.

### 5.2 Metrics

Automatic checks (`prediction/evaluate_explanations.py`), each tied to a requirement:

| Metric | Requirement | Definition |
|---|---|---|
| fidelity | up / down | share of the top-3 inputs by SHAP (non-zero) the text mentions |
| direction_ok | up / down | of those mentioned: the clause naming the input says up / down in the sign of its contribution |
| size_ok | roughly how much | of the sizes given: within 1 percentage point or 20% of the contribution |
| numbers_ok | invent nothing | every number in the text is in the context, or a rounding of one |
| race_ok | invent nothing | the race the text names is the race asked about (year and Grand Prix) |
| verdict_ok | invent nothing | the verdict the text states (podium / no podium) is the model's |
| extra_named | invent nothing | the text names an input whose contribution rounds to 0 |
| causal | not a cause | the text uses causal wording (because, due to, led to, contributed, ...) |
| flesch, jargon, points_word | readable | Flesch reading ease (60–70 = plain English); statistics words; a size not written as "percentage points" |

An **LLM judge** reads the claims the patterns cannot (a reason the context does not give, two inputs swapped, a
graph fact presented as moving the estimate): Gemini gemini-3.8-flash, temperature 0, a model family not among the
compared ones. Per case it sees only the context and the 8 explanations, shuffled and labelled A–H, and gives per
explanation: faithful (0/1, with the unsupported claims), direction and size right (0/1), causal (0/1), and clarity
for a fan with no statistics background (1–5). Its agreement with the automatic checks is reported
(`prediction/judge_explanations.py`).

### 5.3 Results

Final run (prompt with "percentage points", section 6.1), 16 explanations per cell, 0 API errors.

**Few-shot (the deployed mode)**

| Model | Fidelity | Direction | Size ok | Numbers | Race | Verdict | Causal | Flesch | Judge faithful | Judge direction + size | Judge clarity (1–5) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **qwen3.8-27b** | **1.00** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 56.0 | **1.00** | **1.00** | **5.00** |
| gpt-oss-120b | 1.00 | 1.00 | 0.94 | 1.00 | 1.00 | 1.00 | 0.13 | 52.8 | 0.81 | 1.00 | 4.88 |
| gpt-oss-20b | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 55.9 | 1.00 | 1.00 | 5.00 |
| allam-2-7b | 1.00 | 0.31 | 0.67 | 0.69 | 0.60 | 0.44 | 0.00 | 46.5 | 0.00 | 0.00 | 1.00 |

**Zero-shot**

| Model | Fidelity | Direction | Size ok | Numbers | Race | Verdict | Causal | Flesch | Jargon | Judge faithful | Judge clarity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.8-27b | 0.96 | 0.98 | 0.98 | 1.00 | 1.00 | 1.00 | 0.13 | 41.2 | 1.00 | 1.00 | 5.00 |
| gpt-oss-120b | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 43.7 | 0.31 | 0.88 | 4.69 |
| gpt-oss-20b | 0.96 | 1.00 | 0.92 | 0.94 | 1.00 | 1.00 | 0.13 | 46.4 | 0.38 | 0.94 | 4.94 |
| allam-2-7b | 0.94 | 0.21 | 0.47 | 0.56 | 1.00 | 0.36 | 0.13 | 50.9 | 0.63 | 0.00 | 1.75 |

Direction and size are shares over the inputs the text names; race is over the texts that name a race; jargon is
statistics words per explanation. Size was given for every input named (size_given 0.98–1.00) by every model.

**Judge vs automatic checks.** They agree on 0.922 of the 128 explanations (`judge_vs_checks_explanations.csv`). Of
the 10 disagreements, all read by hand:

- 7 are real errors the patterns cannot see, found by the judge: gpt-oss-120b invented a record ("he had won his
  previous two races at Silverstone"), claimed a missing-data marker for an input that has none, and said the model
  "assumed 0.0%" for a rate the context gives as unknown; gpt-oss-20b added a fact about the team at Bahrain; in
  zero-shot, gpt-oss-120b wrote the probability itself in "percentage points" ("a 13.8 percentage points chance",
  twice); allam gave contributions with the wrong sign.
- 3 are pattern misses on correct texts (a direction word placed before the input it belongs to, numbers written as
  words: "about nine point four percentage points").

**Is it readable?** The judge rates qwen, gpt-oss-20b and gpt-oss-120b few-shot 4.9–5.0 out of 5 for a fan with no
statistics background, allam 1.0. Flesch reading ease is 56 for qwen few-shot (60–70 is plain English); few-shot
raises it by about 15 points over zero-shot (41 → 56) and removes the statistics words (jargon 1.0 → 0). An example
(qwen, few-shot, case pc13):

> This is a model estimate: it gives Lando Norris a 2.0% chance of a podium at the 2023 Monaco Grand Prix, so it does
> not predict a podium. Starting from an estimated 14th position lowered the estimate the most, by about 6.6
> percentage points from the average car's 12.5%, and his podium rate of 0.0% over his last 20 races took off about
> 2.5 percentage points more. McLaren's podium rate of 0.0% in its last 3 races lowered it by another 1.5 percentage
> points. As background, he had 1 podium in 3 previous races at Circuit de Monaco.

## 6. Fixes made after the evaluation

### 6.1 "Points" read as championship points

The first run wrote sizes as "pushed the estimate up by about 16.8 points". To an F1 fan "points" are championship
points. The few-shot answers of qwen, gpt-oss-120b and gpt-oss-20b did it every time; their zero-shot answers almost
never did (0–0.25): the models copied our worked examples. Fix: the prompt rule and both examples now write every
size in full as "percentage points" (never "pp", never a bare "points"); the fallback text does the same; the
checker flags a bare "points" or "pp". A plain "%" was rejected: "lowered it by 6.6%" reads as a relative change.

Before → after, few-shot, scored with the same checks (`results/prediction/points_fix_before_after.csv`; the old
summary is `summary_before_points_fix.csv`):

| Model | Bare "points" | Fidelity | Direction | Size ok | Flesch |
|---|---|---|---|---|---|
| qwen3.8-27b | 1.00 → **0** | 1.00 → 1.00 | 1.00 → 1.00 | 1.00 → 1.00 | 62.1 → 56.0 |
| gpt-oss-120b | 1.00 → **0** | 0.90 → 1.00 | 1.00 → 1.00 | 0.98 → 0.94 | 58.2 → 52.8 |
| gpt-oss-20b | 1.00 → **0** | 0.94 → 0.96 | 1.00 → 1.00 | 1.00 → 1.00 | 63.5 → 55.9 |
| allam-2-7b | 0.25 → **0** | 0.96 → 1.00 | 0.35 → 0.31 | 0.46 → 0.67 | 45.4 → 46.5 |

The wording problem is gone in every model and mode, and accuracy holds. Two costs, both reported:

- Flesch falls by about 6 points (62 → 56 for qwen). Flesch counts syllables, and "percentage points" adds four of
  them three times per explanation; the sentences are the same. We keep the exact unit: an F1 fan misreading
  "points" is a real error, a lower syllable score is not.
- gpt-oss-120b now sometimes uses the words "contributed about 0.3 percentage points", an accurate verb our prompt
  bans (causal 0.06 → 0.13), and in zero-shot it twice wrote the probability itself in percentage points (section
  5.3). qwen, the deployed model, shows neither.

### 6.2 Two checks added for wrong races and wrong verdicts

Reading the answers showed failures the first checks missed: allam named the wrong race ("2023 Bahrain Grand Prix"
for Monaco), said "the model predicts a podium" at 2.0%, invented a starting position ("starting from 10th" for a
driver who started 23rd; `numbers_ok` let it pass because 10 is a rounding of another context number, 10.4) and
repeated whole blocks. `race_ok` and `verdict_ok` were added and applied to the old and the new answers alike.

### 6.3 Checker corrections

Each was found by reading an answer the checker marked wrong; the model was right each time. All of them are
applied to the before and after scores alike.

- curly apostrophes ("team’s") and the team's own name ("McLaren's podium rate") were not recognised as the team
  input;
- "pushed ... down": "push" alone gives no direction; "taking off" was not a down word;
- "below the 33.4% threshold required for the model to predict a podium" is a "no podium" verdict, not a podium one;
- an explanation that does not name the race is not wrong about it ("not stated", not a fail); gpt-oss writes
  narrow no-break spaces inside race names and non-breaking hyphens ("pit‑lane");
- the direction word after an input's name belongs to it ("this boost was offset by his podium rate, which lowered
  ..." is down, not up);
- "starting from an estimated 14th position" names the grid input, and "the missing team podium rate" names the
  filled team rate.

## 7. Findings and deployed model

- **Deployed: qwen3.8-27b, few-shot.** It is the only model with every automatic check at 1.00 and no causal
  wording, and the judge finds every explanation faithful, with right directions and sizes, no causal claim and
  clarity 5.0. gpt-oss-20b few-shot is as
  good on the judge and is the second choice; gpt-oss-120b few-shot invents small facts in 3 of 16 cases.
- **Few-shot matters more for the explanation than for Part 3's answers.** The two worked examples set the order
  (estimate, verdict, inputs biggest first, background last) and the plain wording: Flesch +15 and no statistics
  words for qwen. They also spread our own mistake ("points") to every answer, which is why the fix had to be in the
  examples.
- **allam-2-7b is not usable here.** It names the wrong race in 40% of its few-shot answers, states the wrong verdict
  in 56%, lists signed numbers instead of saying up or down, invents a starting position, and repeats blocks. Its
  fidelity of 1.00 only means it mentions the right inputs: fidelity alone would have ranked it first.
- **SHAP and LIME disagree often** (top-2 agreement in 6 of 16 cases). Using SHAP for the text and showing LIME as a
  second opinion keeps the explanation exact (the sizes add up to the probability) without hiding the disagreement.
- **Answers the brief's four requirements:** up / down and how much (direction 1.00 and size 1.00 for qwen, judge
  1.00), readable (judge clarity 5.0, no jargon), no cause (0 causal wording, judge 0), nothing invented (numbers,
  race and verdict 1.00; judge faithful 1.00).

## 8. Limitations

- 16 cases: one wrong explanation moves a model's share by about 6 points.
- The automatic checks are patterns; section 6.3 lists the false negatives found and fixed, and the LLM judge is a
  second, independent reading. The judge is a single model.
- Flesch reading ease is a rough proxy (it counts syllables): "percentage points" lowers it without making a
  sentence harder to follow. The human ratings of the rating sheet (two raters, 4 cases × 4 models in Part 3's sheet)
  are the direct measure of readability.
- The default grid position is an estimate (typical error 4.25 places) and is always shown as "about Nth".
- The model and its explanation say how the model reads the inputs, not why a driver finishes where he does.

## How to reproduce

```
python prediction/build_model_artifacts.py           # once: rebuild and verify the MS1 model artifacts
python prediction/features.py                        # graph features vs the MS1 table (all 24,705 cars)
python prediction/evaluate_explanations.py           # 16 cases x 4 models x zero-/few-shot -> results/prediction/
python prediction/judge_explanations.py --until-done # Gemini judge -> results/prediction/judge_explanations*.csv
streamlit run app.py                                 # prediction view
```
