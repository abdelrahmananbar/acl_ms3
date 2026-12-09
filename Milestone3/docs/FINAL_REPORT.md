# Milestone 3 – Final report: F1 Graph-RAG assistant and podium-prediction explainer

**Team 119** · branch `Milestone3` · paths are relative to `Milestone3/`.

> **Draft status (9 December 2026).** Every number in this draft comes from a committed file, named next to it.
> Boxes marked **⚠ PENDING S3** depend on the Section 3 decisions (OI-01…OI-06) and the evaluation rerun
> (`python llm/compare_models.py --save final`). Replace those numbers after the rerun, then delete the boxes.
> Boxes marked **TODO (team)** need information only the team has.

| Part (brief) | Owner | Detailed part report |
|---|---|---|
| 1. Intent classification and entity extraction | **TODO (team)** | `docs/PART1_REPORT.md` |
| 2. Graph retrieval, prediction, QA test set, error analysis | **TODO (team)** | `docs/PART2_REPORT.md`, `docs/PART4_REPORT.md` |
| 3. LLM layer | **TODO (team)** | `docs/PART3_REPORT.md` |
| 4. Session state, integration and the Streamlit app | **TODO (team)** | `README.md`, this report §7 |

---

## 1. System architecture

![System architecture](architecture/architecture_current.png)

*Figure 1. `docs/architecture/architecture_current.png` (source: `architecture_current.mmd`).*

- **Two workflows, one knowledge graph.** Questions and predictions both read the unchanged Milestone 2 Neo4j graph
    through one connection (`graph/db.py`). The graph is read-only; no label or relationship was renamed, removed or
    added.
- **Question answering:**
    1. **Interface:** the user writes in the chat (`app.py`, `ui.py`).
    2. **Input preprocessing** (`intent/session.py`):
        - scope guard (rules);
        - intent classifier: qwen3.8-27b, or the rule classifier if the API fails;
        - entity extraction and the session cache;
        - routing: answer, clarify, refuse, rephrase or predict.
    3. **Retrieval:** one of 49 parameterised Cypher templates (`graph/templates.py`).
    4. **Language model:** a grounded prompt with persona, context and task (`llm/answer.py`), sent to two models side
        by side.
    5. **Interface:** the two answers, the retrieval trace and the subgraph.
- **Prediction (separate path):**
    1. pre-race features from the graph, `date < race date` (`prediction/features.py`);
    2. validation;
    3. the saved Milestone 1 model (`artifacts/podium_model.joblib`, never refit);
    4. live SHAP and LIME;
    5. a context with pre-race graph facts;
    6. a language-model explanation (`prediction/explain.py`).
- **Failure paths:**
    - A failed model call shows "API connection error" plus an answer worded directly from the rows.
    - Empty rows get a fixed "no data" answer without a model call.
    - A Neo4j outage shows a "not reachable" message.
- **Logging:** every turn is logged to `logs/turns.jsonl`.

## 2. Question types and examples

**12 intents:**

- the 7 rows of the brief's table;
- 3 extra intents: `driver_profile`, `home_advantage`, `constructor_profile`;
- `podium_prediction` and `out_of_scope`.

The 10 answerable intents have **49 question types**, each with its own template (`data/intents.json`,
`graph/templates.py`). Every example below was run end to end on the live graph by `docs/build_intent_examples.py`
(`docs/INTENT_EXAMPLES.md`). The result column is the first row returned.

| Intent | Entities its question types need (required; *optional*) | Example | Template | Result of the template |
|---|---|---|---|---|
| driver_performance | driver, season, circuit, team, Grand Prix; *season range* | How many podiums did Leclerc get in 2022? | `dp_season_stats` | driver: Charles Leclerc; race_entries: 22; points: 291.0; wins: 3; podiums: 11 |
| constructor_performance | team, season, circuit; *season range* | How many points did McLaren score in 2023? | `cp_season_stats` | team: McLaren; races: 22; car_entries: 44; points: 266.0; wins: 0 |
| head_to_head | driver, 2nd driver, season, team, 2nd team | Who finished ahead more often, Norris or Ricciardo at McLaren? | `hh_finish_ahead` | driver_a: Lando Norris; driver_b: Daniel Ricciardo; shared_races: 44; as_teammates: 44; both_classified: 38 |
| race_circuit_facts | Grand Prix, season, circuit; *season range* | Who won the 2019 German Grand Prix? | `rc_winner_podium` | position: 1; driver: Max Verstappen; team: Red Bull; race_time: 1:44:31.275; points: 26.0 (+2 rows) |
| qualifying_grid | Grand Prix, season, driver; *circuit, season range* | Who was on pole for the 2023 Monaco Grand Prix? | `qg_race_pole` | started_from_pole: Max Verstappen; team: Red Bull; race_finish: 1; fastest_in_qualifying: Max Verstappen |
| pit_stops | Grand Prix, season, driver; *team, 2nd team, 2nd driver* | What was the fastest pit stop at the 2023 Qatar Grand Prix? | `ps_fastest_in_race` | driver: Oscar Piastri; lap: 43; stop_number: 3; duration: 27.489 (+4 rows) |
| season_history | season, season range, driver | Who scored the most points in 2008? | `sh_points_leader` | driver: Lewis Hamilton; points: 98.0; wins: 5; podiums: 10 (+4 rows) |
| driver_profile | driver, season, nationality | When was Fernando Alonso born and where is he from? | `pf_bio` | driver: Fernando Alonso; date_of_birth: 1981-07-29; nationality: Spanish; car_number: 14 |
| home_advantage | driver, nationality; *Grand Prix, circuit, season range* | Does Lewis Hamilton get more podiums at home than away? | `ha_home_vs_away` | driver: Lewis Hamilton; nationality: British; venue: home; starts: 19; wins: 9 (+1 row) |
| constructor_profile | team, nationality; *season range* | Where is McLaren from and since when has it raced in F1? | `cf_bio` | team: McLaren (+ family); nationality: British; seasons: 59; races_entered: 973 |
| podium_prediction | driver, Grand Prix, season, grid slot, pit-lane start | Predict Norris at the 2024 Miami Grand Prix. | none (MS1 model) | opens the prediction view, fields pre-filled |
| out_of_scope | none | What tyres did Verstappen use at the 2023 Dutch Grand Prix? | none | refused: "Sorry, I don't have the knowledge to answer that", no retrieval |

**Coverage of the brief:**

- ≥10 question types: **12 intents / 49 types**.
- ≥3 crossing two or more hops: **46 of 49**, 37 of them three or more. Hops = the longest relationship chain in the
    template, recomputed from the Cypher (`intents.json`).
- ≥2 taking more than one entity: **21**.
- ≥6 new compared with the five MS2 queries: **44**.
- Each intent has 5 genuinely different question types.

Five of the results above were rechecked against the Kaggle CSVs: equal. Points are Grand Prix points as stored
(no sprints); the scope note in the prompt says so.

**Template design** (`docs/PART2_REPORT.md` §3):

- **Parameters only:** user text never enters the Cypher.
- One template serves every value of its entities; optional entities are `null`.
- Named columns.
- A row-order note for every multi-row result.
- A deterministic last sort key.
- Team families are passed as an ID list.
- An empty match returns **no row**: aggregate templates have a `WHERE n > 0` guard, so they return no row instead of
    a row of zeros. The app then answers "The knowledge graph has no data for that." without calling a model.

## 3. Input preprocessing and intent comparison

### 3.1 Approaches

- **Rule-based** (`intent/rule_classifier.py`): keyword and paraphrase patterns in a fixed priority order, over a
    4,000-term lexicon built from the CSVs.
- **Neural, two kinds, both evaluated:**
    - **Embedding similarity** (`embedding_classifier.py`):
        - 5 sentence-embedding models;
        - nearest example (max) or intent centroid;
        - entity masking;
        - minimum score and margin tuned by leave-one-out on the build examples only.
    - **LLM classification** (`llm_classifier.py`):
        - 4 Groq models;
        - one label or "rephrase".
- **Out of scope** is never decided by similarity: the scope guard (`scope_guard.py`) does it by rules.

### 3.2 Test sets

| Set | Size | Written by | Use |
|---|---|---|---|
| #1 `labelled_eval.csv` | 90 | us | development (not blind) |
| Constructor profile | 24 | us | the new intent (not blind) |
| #2 `labelled_eval2.csv` | 109 | gpt-oss-120b | blind |
| #3 `labelled_eval3.csv` | 107 | qwen3.8-27b | blind |
| #4 `labelled_eval4.csv` | 119 | Gemini | **final blind test, measured once** |
| Vague | 16 | us | should be "please rephrase" |

### 3.3 Accuracy

Script: `intent/evaluate.py` → `results/intent/**/summary.csv`. All 95 values were recomputed from the prediction
files. A "rephrase" counts as wrong.

| Classifier | Set #1 | Constr. profile | Set #2 | Set #3 | Set #4 | Vague: asked to rephrase | Time / question |
|---|---|---|---|---|---|---|---|
| **LLM qwen3.8-27b** | **98.9%** | **100%** | **98.2%** | **91.6%** | **98.3%** | 0/16 | ~4–7 s |
| Deployed: guard → qwen → rules' second opinion† | 98.9% | 100% | 100% | 93.5% | 98.3% | 15/16† | ~4–7 s |
| LLM gpt-oss-120b | 91.1% | 87.5% | 89.9% | 85.0% | 84.0% | 4/16 | ~1–3 s |
| LLM gpt-oss-20b | 88.9% | 87.5% | 88.1% | 83.2% | 84.9% | 2/16 | ~1–3 s |
| LLM allam-2-7b | 53.3% | – | – | – | – | – | ~6 s |
| Rules | 100%\* | 100%\* | 100%\* (75.2% before fixes) | 81.3% | 84.0% | 15/16 | ~5 ms |
| Best embedding (all-mpnet-base-v2, max, masked) | 76.7% | 83.3% | 86.2% | 73.8% | 84.0% | 10/16 | ~12–20 ms |

\* Rules were written on set #1 and fixed with set #2 and the constructor-profile set. Sets #3 and #4 give their
honest score.

† Replay of saved predictions through the deployed logic, so not blind. A live rerun of the deployed chain gave
16/16 on the vague set.

### 3.4 Confusion matrices

The matrices exist for every approach and set (`results/intent/**/confusion_*.{csv,png}`). Since the Section 1 fix,
each one sums to n, with off-label and "rephrase" predictions kept as columns. Shown here: the rule-based and the
deployed neural classifier on the development set and on the final blind set.

| | Set #1 (development) | Set #4 (final blind) |
|---|---|---|
| Rules | ![rules set 1](../results/intent/confusion_rules.png) | ![rules set 4](../results/intent/labelled_eval4/confusion_rules.png) |
| LLM qwen3.8-27b | ![qwen set 1](../results/intent/confusion_llm_groq_qwen3.8-27b.png) | ![qwen set 4](../results/intent/labelled_eval4/confusion_llm_groq_qwen3.8-27b.png) |

The best embedding's matrices are in the same folders (`confusion_emb_all-mpnet-base-v2_max_masked.png`).

### 3.5 Deployed classifier and why

**Scope guard → qwen3.8-27b → rule classifier** (`session.deployed_classifier()`):

- qwen is the most accurate on every set, including both blind sets (91.6%, 98.3%).
- The scope guard decides out of scope by rules, at no API cost.
- When qwen refuses a message the guard let through, the rules give a second opinion. If they find nothing, the user
    is asked to rephrase. This fixes the LLM's one weakness: 0/16 on vague F1 messages.
- The rules keep the assistant working when the API fails or is rate-limited (81–84% on unseen wording, ~5 ms).
- Embeddings were not deployed: they ask to rephrase 10–30 times per set and are less accurate on every set.

### 3.6 Entity extraction and the session cache

- **Entities** (`entity_extractor.py`): drivers (full name, surname, nickname), teams and team families, circuits,
    races (renamed Grands Prix handled), seasons and ranges ("the 80s", "since 2010", "from 2018 into 2019"),
    nationalities, grid slot, pit-lane start.
- **Ambiguity is asked, never guessed:**
    - "Schumacher" → "Michael, Ralf or Mick Schumacher?";
    - names that are both a driver and a team are settled by context or asked;
    - a typo corrected into a name is always confirmed.
- **Cache** (`Session.handle`): follow-ups replace only the slots they name ("And in 2020?", "What about Norris?").
    Refusals never clear the cache. The sidebar shows the cache, and each answer lists what came from it.

| Entity evaluation (`intent/eval_entities.py`, gold intent given) | Result |
|---|---|
| Per entity, set #1 / #2 / #3 / #4 | 92.4% / 92.1% / 77.2% / **95.7%** (set #4 measured once; 96.2% after the Section 1 fixes, not blind) |
| Whole question right, sets #1 / #2 / #3 / #4 | 88.8% / 87.9% / 62.6% / **92.7%** |
| Multi-turn session tests (`intent/test_session.py`) | all pass |

## 4. Graph retrieval

**Evaluation** (`graph/run_templates.py`):

- 65 answerable set #1 questions run end to end: 0 Cypher errors, 0 unexpected empty results;
- `no_data` questions return no row.

**Cross-check against the CSVs** (Section 2 audit):

- exact match, including the order of ties;
- grid-gain signs correct in 479 races.

**Retrieval trace in the app:**

- intent and entities;
- the subgraph behind the rows: a drawing, a node table, an edge table, and relationship statements such as
    `(Result)-[:BY_DRIVER]->(Driver)`;
- just the value for a single aggregate;
- the Cypher with **all** its parameters, the fixed ones included;
- the raw rows.

## 5. LLM layer and model comparison

### 5.1 Prompt

**Persona** (system message):
> "You are Pit Wall, a Formula 1 statistics assistant. You answer fans' questions about World Championship Formula 1
> (1950-2024) using only the facts retrieved for you from a Formula 1 knowledge graph."

**Context** (user message):

- the question;
- the detected intent and question type;
- the entities (JSON);
- the result rows (JSON, with the row count);
- the question type's **scope note**;
- session notes: an assumption made, team names grouped together, row order.

**Task** (system message, 7 rules):

1. Use only the context.
2. Quote numbers exactly; compute no new totals.
3. Add no name, count, date or record that is not in the results.
4. Empty or insufficient results: reply exactly "The knowledge graph has no data for that." plus what was searched.
5. End with the scope of the figures.
6. Follow the row-order notes.
7. 2–4 conversational sentences.

**Few-shot** adds 4 worked turns built from real graph rows: a single figure, a comparison, a pit-stop list and an
empty result. **Zero-shot** is the same prompt without them.

> **⚠ PENDING S3 (OI-01).** If the team adds the rule "never count rows or list items yourself; never add a fact the
> results do not state", add it to the task list above. Evidence: §10, qwen Q43 and gpt-oss-120b "World Championship
> title".

**API key and failures:**

- Keys come from `.env` / environment variables and are never committed or printed. `llm/groq_client.py` rotates
    keys and rests a rate-limited key for at most 60 s.
- A failed call shows **only** "API connection error" in that model's column, plus an answer worded directly from
    the rows (`fallback_answer`). The other column is unaffected.
- A "Try the models again" button re-asks only the failed model(s) on the same rows.

**Logging:** `logs/turns.jsonl` records every turn:

- message, intent, question type, entities;
- template, Cypher, parameters, rows;
- the full prompt, the model, the answer, the raw answer, the error;
- latency and input / output tokens.

### 5.2 Models

| Model (Groq) | Family | Size | Reasoning setting | In the app |
|---|---|---|---|---|
| `qwen/qwen3.8-27b` | Qwen | 27B | none | default Model A |
| `openai/gpt-oss-120b` | OpenAI open-weight (MoE) | 120B | low, hidden | default Model B |
| `openai/gpt-oss-20b` | OpenAI open-weight (MoE) | 20B | low, hidden | selectable |
| `allam-2-7b` | ALLaM (SDAIA) | 7B | – | selectable |

- **Same prompts and context:** every model gets the same messages for a turn. In the evaluation, 0 of 150
    (turn × mode) contexts differ across models; in the app log, 101/101 turn pairs are identical.
- **Settings:** temperature 0 for the evaluation (0.2 in the app) and `max_tokens` 500 for all.

### 5.3 Metrics

The script is `llm/compare_models.py`; the metric code is `checks()` and `summarise()`.

| Brief metric | How it is computed |
|---|---|
| **Answer correctness** | Share of the gold key values found in the answer: the names in the first 3 rows and the values of the columns the question asks about. Gold = the rows the correct template returns **at evaluation time** (§8) |
| **Faithfulness** (no extra counts or names) | `numbers_ok`: every number, number words included, is in the context or the question. `names_ok`: every driver or team name is in the rows. `grounded` = both, plus "no data" exactly when the rows are empty |
| **Out-of-scope refusal** | Reported as three columns: out-of-scope questions refused by the pipeline (no model call); insufficient context → "no data"; empty rows → "no data" |
| **Explanation fidelity** | Share of the top-3 inputs by \|SHAP\| that the explanation names (`prediction/evaluate_explanations.py`, 16 cases, §6) |
| **Mean latency** | Wall time per answer, including rate-limit waits, and `request_s`, the successful request alone |
| **Mean input / output tokens** | Groq `usage`. Output tokens of the reasoning models include hidden reasoning |

**Extras:**

- precision and F1 next to correctness;
- the scope sentence (`scope_ok`);
- tokens per correct answer;
- stability at temperature 0.2;
- an LLM judge from another family (Gemini): faithfulness, relevance, and agreement with the automatic checks.

> **⚠ PENDING S3 (OI-03, OI-04, OI-05).** The three refusal columns, the checker fixes (month names such as "May"
> read as drivers, "Formula **1**" read as a number) and `request_s` should be produced by the script in the rerun.
> The values below were split by hand from `answers_qa.csv`.

### 5.4 Results

> **⚠ PENDING S3 (OI-02 rerun).** The table below is the **latest committed run**:
>
> - `results/llm/summary_qa.csv`: 73 conversations / 83 turns, 75 model answers per model and mode;
> - it was run **before** the Section 2 scope-note changes and the Section 3 prompt rule.
>
> After `--save final`, rebuild this table from the new `summary_final.csv` and keep the same columns.

| Model | Mode | Correct. | Numbers ok | Names ok | Grounded | Scope ok | OOS refused (pipeline) | Insufficient → no data | Empty → no data | Expl. fidelity | Latency wall / request | Tokens in / out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **qwen3.8-27b** | few-shot | **0.936** | 0.960 | 0.987 | 0.947 | **0.920** | 4/4 | 6/6 | 4/4 | 1.000 | 2.51 / 1.23 s | 1,944 / 83 |
| | zero-shot | 0.850 | 0.973 | 0.973 | 0.893 | 0.787 | 4/4 | 6/6 | 4/4 | 0.958 | 2.41 / 1.33 s | 583 / 72 |
| gpt-oss-120b | few-shot | 0.801 | 0.987 | 0.987 | 0.947 | 0.827 | 4/4 | 4/6 | 4/4 | 1.000 | 1.75 / 1.19 s | 1,791 / 91 |
| | zero-shot | 0.769 | 1.000 | 0.987 | **0.987** | 0.907 | 4/4 | 6/6 | 4/4 | 1.000 | 3.44 / 1.22 s | 597 / 105 |
| gpt-oss-20b | few-shot | 0.772 | 0.973 | 0.973 | 0.920 | 0.667 | 4/4 | 5/6 | 4/4 | 0.958 | 1.24 / 1.09 s | 1,791 / 84 |
| | zero-shot | 0.803 | 1.000 | 1.000 | 1.000 | 0.693 | 4/4 | 6/6 | 4/4 | 0.958 | 0.98 / 1.02 s | 597 / 84 |
| allam-2-7b | few-shot | 0.731 | 0.880 | 0.880 | 0.680 | 0.587 | 4/4 | 0/6 | 0/4 | 1.000 | 4.84 / 0.98 s | 2,109 / 90 |
| | zero-shot | 0.824 | 0.773 | 0.893 | 0.627 | 0.867 | 4/4 | 0/6 | 4/4 | 0.938 | 1.18 / 1.03 s | 630 / 134 |

**Sources:**

- `summary_qa.csv`; the three refusal columns come from `answers_qa.csv` by category;
- fidelity from `results/prediction/summary.csv`;
- out-of-scope questions are refused by the pipeline, so they are 4/4 for every model by design;
- in the app, empty rows no longer reach a model (fixed answer), so "Empty → no data" is 4/4 for every model after
    the rerun.

**LLM judge** (`llm/judge.py`, Gemini; `results/llm/judge_summary.csv`), few-shot:

| Model | Judge faithfulness | Relevance (1–5) | Agreement with the grounded check |
|---|---|---|---|
| qwen | 0.973 | 4.89 | 0.947 |
| gpt-oss-120b | 0.973 | 4.67 | 0.920 |
| gpt-oss-20b | 0.920 | 4.61 | 0.920 |
| allam | 0.520 | 3.45 | 0.627 |

**Stability at the app's temperature 0.2** (`results/llm/stability.csv`, few-shot, 75 pairs), same facts as the
temperature-0 run: qwen 0.96, gpt-oss-20b 0.96, gpt-oss-120b 0.88, allam 0.80.

**Findings** (to re-check after the rerun):

- **qwen3.8-27b few-shot is the best overall:** highest correctness (0.936) and scope (0.920); all 6 insufficient
    items answered "no data"; judge faithfulness 0.973. It is the default Model A.
- **gpt-oss-120b is the most faithful** zero-shot (grounded 0.987) but less complete: its answers leave out values
    from rows 2–3. It is the default Model B.
- **allam-2-7b is not reliable:**
    - it adds numbers and names that are not in the rows;
    - it answers every insufficient item from memory (0/6);
    - few-shot makes it worse.
- **Cost:** few-shot needs about 3× the input tokens; latency is about the same once rate-limit waits are taken out
    (`request_s` ≈ 1.0–1.3 s for every model).

### 5.5 Zero-shot vs few-shot

Same models, same rows, same system message, temperature and token limit (300/300 contexts identical); few-shot adds
only the 4 worked turns. Questions that copy a worked example are excluded (Jaccard > 0.6).

| Model | Correctness zero → few | Grounded zero → few | Scope zero → few |
|---|---|---|---|
| qwen3.8-27b | 0.850 → **0.936** | 0.893 → **0.947** | 0.787 → **0.920** |
| gpt-oss-120b | 0.769 → 0.801 | 0.987 → 0.947 | 0.907 → 0.827 |
| gpt-oss-20b | 0.803 → 0.772 | 1.000 → 0.920 | 0.693 → 0.667 |
| allam-2-7b | 0.824 → 0.731 | 0.627 → 0.680 | 0.867 → 0.587 |

- **Few-shot helps the model we deploy most.** Zero-shot qwen often said "no data" when the rows existed but did not
    look like what it expected ("the results are sorted by wins rather than podiums"). The worked empty-result example
    taught it that "no data" is only for empty rows.
- **For the others, few-shot trades faithfulness for completeness** or copies the examples' endings. allam even
    copies names from the examples: "Lando Norris' teammate, Carlos Sainz Jr., had 23 wins".
- **Deployed: few-shot**, because it is the best mode for the best model.

> **⚠ PENDING S3 (OI-02).** Rebuild this table from the rerun.

## 6. Podium prediction and explanation

The full chapter is `docs/PART4_REPORT.md`.

**Inputs** (brief 4a): the five MS1 inputs, plus the two "filled" markers MICE adds:

- starting grid (pit lane = field + 1);
- pit-lane start;
- driver's podium rate over the last 20 races;
- team's podium rate over the last 3 races;
- driver experience: log(1 + previous starts).

**Chat mode.** The inputs are computed from the graph with the **same functions that built the MS1 table**. Only
races dated strictly before the scored race are read. All **24,705 of 24,705** cars match the MS1 table.

**Defaults** are shown in grey:

- grid not given → the saved imputer's estimate, "about 8th";
- no previous race → the rate is marked "unknown" and filled by MICE, as in MS1.

**Manual mode.** `validate()` refuses, with a message under the field and **no probability**:

- missing values;
- values outside the training ranges (`artifacts/feature_ranges.json`: shares 0–1, grid 1–34, 0–403 previous
    starts);
- a grid that does not fit the race;
- an empty rate not marked "unknown".

**Prediction** (brief 4b):

- **Model:** the saved MS1 logistic regression (MICE → scaler → LR, C = 0.1), loaded from
    `artifacts/podium_model.joblib` and never refit.
- **How the file was made:** MS1 never wrote the model to disk. `prediction/build_model_artifacts.py` re-ran the
    notebook's exact steps once, offline. It saves the file only if six MS1 figures match: threshold 0.334, test PR-AUC
    0.709, ROC-AUC 0.934, F1 0.665, and the others listed in PART4 §3. A second rebuild gives identical coefficients.
- **Class** at the MS1 threshold **0.3337**.
- **Live SHAP** (permutation, MS1 setup, seed 0; the contributions add up exactly to the probability) and **live
    LIME** (`random_state` 42), shown side by side.

**Explanation** (brief 4c). The context holds:

- the feature values and their sources;
- every non-zero SHAP contribution in percentage points;
- MS1 global importance;
- pre-race graph facts (circuit record, last 5 finishes, team reliability, all dated before the race).

The prompt asks for up / down and roughly how much, plain words, no causal language and nothing invented.

**Evaluation** (16 cases × 4 models × 2 modes = 128 explanations; `results/prediction/summary.csv`, judge in
`judge_explanations_summary.csv`):

| Model, few-shot | Fidelity | Direction | Size ok | Numbers | Race | Verdict | Causal | Judge faithful | Judge clarity (1–5) |
|---|---|---|---|---|---|---|---|---|---|
| **qwen3.8-27b** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 5.00 |
| gpt-oss-120b | 1.00 | 1.00 | 0.94 | 1.00 | 1.00 | 1.00 | 0.13 | 0.81 | 4.88 |
| gpt-oss-20b | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 5.00 |
| allam-2-7b | 1.00 | 0.31 | 0.67 | 0.69 | 0.60 | 0.44 | 0.00 | 0.00 | 1.00 |

Deployed: qwen3.8-27b few-shot. allam's fidelity of 1.00 shows why fidelity alone is not enough: it names the right
inputs with the wrong signs, the wrong race (40%) and the wrong verdict (56%).

## 7. User interface

The app is Streamlit (`app.py`, `ui.py`; `README.md` says how to run it).

**Chat view:**

- the conversation, with clarifying questions and reply buttons in the same thread;
- Model A and Model B chosen in the sidebar, answering side by side, each labelled with its model id, latency and
    tokens;
- a retrieval trace under each turn: intent and entities, the subgraph (drawing, node table, edge table, statements)
    or just the value, Cypher and parameters, raw rows with a CSV download;
- the entity cache in the sidebar, with "from cache" labels;
- out-of-domain refusals with no trace;
- "API connection error" plus the rows' wording when a model fails;
- a "Try the models again" button.

**Prediction view:**

- reached from the chat pre-filled, or entered by hand;
- probability against the 33.4% line, predicted class, and the actual finish when the race is in the data;
- SHAP and LIME charts beside the language-model explanation;
- "Back to chat" keeps the conversation.

There is no upload, voice or generated-chart path.

**Tests:** `test_app.py` drives the real app with Streamlit's AppTest. Its 10 default tests pass, plus `api_failure`,
`unknown`, `manual_after_chat`, `retry` and `prediction_down`.

## 8. Test sets

**Question answering** (`data/qa_test_set.csv`, built by `compare_models.py --build-set`): **73 conversations, 83
turns** (≥30 required).

| Category | Conversations / turns | What is checked |
|---|---|---|
| Single questions | 49 / 49 | from the blind sets #2 and #3; all 10 answerable intents (5–14 turns each) |
| Ambiguous names | 4 / 8 | the assistant asks (Schumacher-type namesakes; "Brabham": driver or team?), then answers |
| Follow-ups | 6 / 12 | the second turn uses the cache ("And in 2019?") |
| Insufficient context | 6 / 6 | the rows do not answer the question → "no data", nothing from memory |
| Out of scope | 4 / 4 | refused, no model call |
| Empty results | 4 / 4 | "no data", nothing invented |

- **Gold facts are not hand-written.** The set stores only the question, the expected action and the expected
    intent. Correctness is computed against the rows the correct template returns at evaluation time. A blind question
    enters the set only if the session finds its gold intent, question type and entities, so the template that runs is
    the correct one. All 83 turns take the expected action (answer, ask or refuse).
- **Consequence:** intent and entity errors cannot appear in the LLM comparison. They are measured in §3 and
    analysed in §10.

**Prediction explanations** (`data/prediction_cases.csv`): **16 driver-and-race cases**, **5 predicted podium, 11
not**:

- front row, midfield, back of the grid;
- pit lane (2), debutant (2), hypothetical driver (2);
- old era (1957, 1965), recent (2020, 2024);
- no grid given (2), champion on pole.

All 16 probabilities were recomputed independently from the saved feature table (equal to 4 decimals).

## 9. Qualitative evaluation sheet

- **Script:** `python llm/compare_models.py --qualitative` builds one workbook per prompt mode and prints every
    item: `results/llm/qualitative_sheet_few-shot.xlsx` and `qualitative_sheet_zero-shot.xlsx`.
- **Contents:** 44 questions (4 per intent for the 10 answerable intents, plus 4 podium predictions) × 4 models = 176
    rows per mode, 352 in all.
- **Per row:** each of two raters gives fluency 1–5 and a causal-language flag (0/1). A `causal_words` column
    highlights "because", "led to", "due to"…
- **Rubric:** **TODO (team):** paste the rubric from the workbook's Instructions sheet. State whether an off-topic
    or self-contradictory sentence lowers fluency (asked to the TA on 9 December).
- **Raters:** **TODO (team):** names of rater 1 and rater 2.

**Results** (`python llm/compare_models.py --rate`; mean of both raters, 44 answers per cell):

| Model | Fluency few-shot | Fluency zero-shot | Podium explanations only (8 answers) |
|---|---|---|---|
| qwen3.8-27b | **4.83** | **4.83** | **4.94** |
| gpt-oss-20b | 4.64 | 4.59 | 4.69 |
| gpt-oss-120b | 4.56 | 4.50 | 4.56 |
| allam-2-7b | 3.50 | 3.49 | 2.25 |

**Rater agreement (352 rows):**

- **Fluency:**
    - exact agreement 59.7%;
    - within one point 96.0%;
    - Cohen's κ 0.31 unweighted;
    - **quadratic-weighted κ 0.70**, the appropriate measure for an ordinal 1–5 scale: substantial agreement.
- **Causal flag:** set on 2 of 352 rows, both by rater 1 (agreement 99.4%). At this prevalence κ is undefined, so we
    report the counts.
- **Reading:** the human ranking matches the automatic one: qwen first, allam last. Two raters found almost no causal
    wording, which matches the automatic causal check for the deployed model (0.00).

> **⚠ PENDING S3 (OI-02).** The sheet rates the answers of the committed run. After the rerun, `--qualitative` keeps
> the scores of every unchanged answer (key: item, model, mode, answer text) and leaves the changed ones blank. Most
> of the 160 few-shot question rows will change, because the few-shot prompt changed; the 16 podium rows will not.
> Re-rate the blank rows, rerun `--rate` and update the table. Keep this table as "before" if the TA wants both.

## 10. Error analysis by stage

Failures are grouped by the stage where they happen. Sources: the intent sets (§3), `results/llm/answers_qa.csv`,
the first-run answers in `results/llm/cache.jsonl`, and the live Section 3 checks.

| Stage | How often | Real example | Why it happens |
|---|---|---|---|
| **Intent** | qwen: 9 of 107 on blind set #3, 2 of 119 on set #4 | Set #3: 5 `home_advantage` and 2 `podium_prediction` questions refused as out of scope. Set #4: "osterreichring" (an old circuit name) and "racers / outfits" refused by the scope guard | The scope guard is a vocabulary list; unknown wording looks non-F1. The LLM does not separate home-vs-away questions from general results well |
| **Entity** | per entity 95.7% on set #4; 6 of its 8 misses are shared names | "Schumacher" is asked, not guessed (correct by the brief). Before the Section 1 fix, "How many wins did Villeneuve get?" became Circuit Gilles Villeneuve, and "from 2018 into 2019" became 2018–2024 | Names shared by drivers, circuits and teams; range words the parser did not know ("into") |
| **Query** | 1 question, first run; 1 template bug, latest run | Q13 "home advantage of Verstappen at Silverstone vs Norris at Monza": Monza is not Norris's home race, so no row exists. Q21 "Who lost the most grid positions in the 1999 Brazilian GP?": the old `qg_grid_gains` "lost" list held Häkkinen (0), Irvine (+1) and Wurz (+2), drivers who held or gained places, so qwen rightly said the rows list no losers. Fixed in Section 2 (lists filtered by sign) | A question that no template answers as asked; a list built from the wrong end of the ranking |
| **Model misread the rows** | 4 (first run); gpt-oss-120b 2 of 6 insufficient items (latest) | gpt-oss-120b, Q55 "Norris vs Sainz": "he was ahead 30 times while Oscar Piastri was ahead 12 times". It read the teammate rows it was given as if they answered the question. Q50 "Verstappen wins in 2021": "2 wins … which is 2020". First run: "no data" for James Hunt at Brands Hatch although the row exists | It answers from rows that are about a different driver or season instead of saying "no data"; or it over-applies "no data" |
| **Hallucination** | allam: numbers ok 0.77–0.88, insufficient 0/6; rare for the others | allam Q51 "What is Lewis Hamilton's date of birth?" with rows that do not give it: "born on January 7, 1985" (from memory). allam Q01: "Lando Norris' teammate, Carlos Sainz Jr., had 23 wins" (names copied from a worked example). qwen Q43 (pit stops, Hungary 2014): "Ten drivers took two stops" followed by 9 names (a count it made itself). gpt-oss-120b (live check): "that victory also secured his World Championship title", a fact not in the rows | Small models fall back on memory. Larger models count or summarise rows themselves, which rule 2 forbids only implicitly |
| *(extra)* Copied a worked example | 3 (first run) | gpt-oss-20b, "And in 2019?" after a Monza question: "I searched for Oscar Piastri's results in the 2019 season" | Example wording leaks into answers |
| *(extra)* Incomplete answer | most of the correctness gap | gpt-oss-120b Q26 gives Barrichello's points but not Button's 85.0 | Long result lists are summarised to the first row or two |

> **⚠ PENDING S3 (OI-01, OI-02).** After the prompt rule and the rerun, recount each row from the new
> `answers_*.csv` and check whether the qwen Q43 count error and the gpt-oss-120b title claim are gone.

## 11. Before and after

### 11.1 The weakest metric of the first run: the scope sentence

**First run:** 43 items / 51 turns; `results/llm/summary_before.csv`. The few-shot means of the seven metrics:

| Metric | Few-shot mean |
|---|---|
| Correctness | 0.866 |
| Numbers ok | 0.971 |
| Names ok | 0.988 |
| **Scope ok** | **0.732** (the weakest) |
| No-data ok | 0.954 |
| Refusal ok | 0.875 |
| Grounded | 0.924 |

The answers ended with the general "data covers 1950–2024" sentence instead of the question's own note (points
without sprints, pit stops from 2011, …).

**Two prompt changes, few-shot only**, each rerun on the same items, models and rows (zero-shot unchanged):

- **v1:** every worked example ends with a sentence taken from its own scope note.
- **v2:** a pit-stop example ending with the pit-stop scope note replaces the podium example.

| Model (few-shot) | Scope ok: before → v1 → v2 | Correctness | Grounded |
|---|---|---|---|
| qwen3.8-27b | 0.837 → 0.977 → **0.977** | 0.933 → 0.941 → 0.946 | 0.977 → 0.977 → 0.977 |
| gpt-oss-120b | 0.860 → 0.814 → 0.837 | 0.860 → 0.848 → 0.807 | 0.953 → 0.977 → 0.953 |
| gpt-oss-20b | 0.698 → 0.488 → 0.744 | 0.841 → 0.781 → 0.813 | 0.953 → 0.930 → 0.930 |
| allam-2-7b | 0.535 → 0.674 → 0.581 | 0.831 → 0.845 → 0.852 | 0.814 → 0.837 → 0.767 |
| **mean** | **0.732 → 0.738 → 0.785** | 0.866 → 0.854 → 0.855 | 0.924 → 0.930 → 0.907 |

Files: `summary_before.csv`, `summary_after_v1.csv`, `summary_after_v2.csv`, `before_after.csv`.

**Results:**

- The mean scope score rises from 0.732 to 0.785, and qwen's from 0.837 to 0.977.
- The cost is stated: gpt-oss-120b's correctness falls (shorter answers), and allam's grounded score falls.
- v2 is the deployed prompt. On the later 83-turn run the few-shot scope mean is 0.750 (§5.4), still the weakest
    metric. The gpt-oss models keep copying the general ending.

### 11.2 Two more measured fixes

- **`cp_all_time` ranked by the wrong statistic** (`results/intent/cp_all_time_edge.csv`,
    `results/llm/cp_all_time_qa_before_after.csv`):
    - **Issue:** the all-time constructor template always sorted by wins. Asked for a podium ranking, qwen zero-shot
        answered "no data … the results are sorted by wins rather than podiums".
    - **Fix:** a `rank_by` parameter (races, wins, podiums, points) taken from the question.
    - **Result:** on the 10-question edge set, the template answers the asked statistic in 2/10 before and 10/10
        after; correctness on the two QA items 0.56 → 0.63.
- **"Points" read as championship points in explanations** (`results/prediction/points_fix_before_after.csv`):
    - **Issue:** the worked examples wrote sizes as "points", and every few-shot answer copied it.
    - **Fix:** write "percentage points" in the rule, the examples, the fallback and the checker.
    - **Result:** bare "points" 1.00 → 0 for qwen, gpt-oss-120b and gpt-oss-20b, with fidelity and direction kept.

> **⚠ PENDING S3 (OI-02).** If the rerun changes the weakest metric of the reported run, say so in one sentence.
> Keep 11.1 as the historical first-run record: its prompts v0 / v1 are no longer in the code.

## 12. Improvements: issues we hit and what we did

| Issue found | Step taken | Evidence |
|---|---|---|
| The LLM classifier refused vague F1 messages (0/16) | Rules give a second opinion when qwen refuses a message the scope guard passed; otherwise the user is asked to rephrase | Vague set 0/16 → 15/16 (replay), 16/16 live |
| Zero-shot qwen said "no data" when rows existed | Few-shot with a worked empty-result example | Correctness 0.850 → 0.936 (§5.5) |
| The scope sentence was the weakest metric | Two prompt versions (§11.1) | 0.732 → 0.785 |
| Wrong statistic in the all-time constructor ranking | `rank_by` parameter (§11.2) | Edge set 2/10 → 10/10 |
| "Points" misread in explanations | "percentage points" everywhere (§11.2) | 1.00 → 0 |
| Rate-limited runs stalled for hours (a key rested for the full retry-after) | Rest a key at most 60 s; cache answers by (model, mode, prompt) | Runs resume where they stopped |
| Empty rows still went to the model, so "no data" depended on the model obeying | Fixed "no data" answer in code, no model call | `test_no_rows` |
| "Villeneuve" read as a circuit; "from 2018 into 2019" read as 2018–2024; paraphrases picked the wrong question type | Entity and question-type fixes (Section 1) | 465-question regression: 3 changed, all wrong → right, 0 regressions |
| Grid-gain "lost" list could show gainers; ties not deterministic | Lists filtered by sign; a unique last sort key in 11 templates | Exact CSV match incl. tie order |
| A Neo4j outage crashed the app; after both models failed, the app never retried them; a manual prediction after a chat prediction kept the old race | Error messages; a "Try the models again" button; the loaded race dropped when the selectors change | `test_graph_down`, `test_prediction_graph_down`, `test_retry_models`, `test_manual_after_chat` |
| MS1 never saved its model | Rebuilt once offline with the notebook's exact steps; saved only if six MS1 figures match | Identical coefficients on a second rebuild |

## 13. Remaining limitations and further work

- **Models still sometimes count or add facts** (§10). A prompt rule helps but cannot guarantee it. A
    code-side check that flags numbers not in the rows is already in the UI (underlined), and could block them.
- **The automatic checks are lexical.** A wrong claim with correct numbers ("finished ahead" for "behind") passes;
    the LLM judge and the raters cover that partly.
- **The gpt-oss models ignore the specific scope note** about half the time. Appending the scope sentence in code
    would fix it.
- **Retrieval gaps:**
    - a two-driver home comparison at a circuit that is neither driver's home race;
    - `age_today` is shown for drivers who have died, because the data has no date of death (team decision);
    - the subgraph drawing (40-node cap) can leave out the Race / Circuit edges of wide results.
- **Intent:** the scope guard's vocabulary refuses unknown F1 wording ("osterreichring", "outfits"). These were kept
    as future work so set #4 stays a blind test.
- **Prediction:** only five inputs; the default grid is an estimate (typical error 4.25 places); SHAP and LIME agree
    on the top two inputs in only 6 of 16 cases. The explanation says how the model reads the inputs, not why a
    driver finishes where he does.
- **Evaluation size:** 16 prediction cases and 4–6 items per special category. One answer moves a share by 6–25
    points.
- **Free-tier quota** limits how often the full evaluation can be rerun (~600 calls).

## 14. How to reproduce

```
# Neo4j Desktop with the Milestone 2 graph; keys and connection in Milestone3/.env (never committed)
streamlit run Milestone3/app.py                                  # the app (from the repository root)
python Milestone3/test_app.py                                    # app tests (AppTest)
python Milestone3/intent/evaluate.py --eval labelled_eval4.csv --best-embeddings --llm groq --llm-model qwen/qwen3.8-27b
python Milestone3/intent/eval_entities.py                        # entity accuracy
python Milestone3/intent/test_session.py                         # multi-turn cache tests
python Milestone3/graph/run_templates.py                         # every answerable set #1 question end to end
python Milestone3/llm/compare_models.py --build-set              # QA test set (needs Neo4j)
python Milestone3/llm/compare_models.py --save final             # 4 models x zero/few-shot; answers cached
python Milestone3/llm/compare_models.py --qualitative            # rating sheets (prints every item)
python Milestone3/llm/compare_models.py --rate                   # fluency and rater agreement
python Milestone3/llm/judge.py                                   # LLM judge (Gemini key)
python Milestone3/prediction/build_model_artifacts.py            # once: rebuild + verify the MS1 model
python Milestone3/prediction/evaluate_explanations.py            # 16 cases x 4 models x 2 modes
```

Embedding models download once with `HF_HUB_OFFLINE=0`; afterwards they are read from the git-ignored `models/`
folder.
