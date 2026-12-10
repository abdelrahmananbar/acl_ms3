# Milestone 3 Final report: F1 Graph-RAG assistant and podium-prediction explainer

**Team 119**, paths are relative to `Milestone3/`.

---

## 1. System architecture

![System overview](architecture/architecture_overview.png)

*Figure 1. System overview: question path (top, steps 1–6) and prediction path (bottom, steps A–E), sharing one
read-only Neo4j graph (`docs/architecture/architecture_overview.svg`).*

![System architecture, detailed](architecture/architecture_current.png)

*Figure 2. Detailed view of the same system: every block with its file, function and key settings
(`docs/architecture/architecture_current.svg`, source: `architecture_current.mmd`).*

- **Two workflows, one knowledge graph.** Questions and predictions both read Milestone 2 Neo4j graph
    through one connection (`graph/db.py`). The graph is read-only. No label or relationship was renamed, removed or
    added.
- **Question answering:**
    1. **Interface:** the user writes in the chat (`app.py`, `ui.py`).
    2. **Input preprocessing** (`intent/session.py`):
        - scope guard (rules),
        - intent classifier: qwen3.8-27b, or the rule classifier if the API fails,
        - entity extraction and the session cache,
        - routing: answer, clarify, refuse, rephrase or predict.
    3. **Retrieval:** one of 49 parameterised Cypher templates (`graph/templates.py`).
    4. **Language model:** a grounded prompt with persona, context and task (`llm/answer.py`), sent to two models side
        by side.
    5. **Interface:** the two answers, the retrieval trace and the subgraph.
- **Prediction (separate path):**
    1. pre-race features from the graph, `date < race date` (`prediction/features.py`),
    2. validation,
    3. the saved Milestone 1 model (`artifacts/podium_model.joblib`, never refit),
    4. live SHAP and LIME,
    5. a context with pre-race graph facts,
    6. a language-model explanation (`prediction/explain.py`).
- **Failure paths:**
    - A failed model call shows "API connection error" plus an answer worded directly from the rows. A "Try the models
    again" button re-asks only the failed model(s).
    - Empty rows get a fixed "no data" answer without a model call.
    - A Neo4j outage shows a "not reachable" message.
- **Logging:** every turn is logged to `logs/turns.jsonl`.

## 2. Question types and examples

**12 intents:**

- the 7 rows of the brief's table,
- 3 extra intents: `driver_profile`, `home_advantage`, `constructor_profile`,
- `podium_prediction` and `out_of_scope`.

The 10 answerable intents have **49 question types**, each with its own template (`data/intents.json`,
`graph/templates.py`). Every example below was run end to end on the live graph by `docs/build_intent_examples.py`
(`docs/INTENT_EXAMPLES.md`). The result column is the first row returned.

| Intent | Entities its question types need (required/ *optional*) | Example | Template | Result of the template |
|---|---|---|---|---|
| driver_performance | driver, season, circuit, team, Grand Prix/ *season range* | How many podiums did Leclerc get in 2022? | `dp_season_stats` | driver: Charles Leclerc; race_entries: 22; points: 291.0; wins: 3; podiums: 11 |
| constructor_performance | team, season, circuit/ *season range* | How many points did McLaren score in 2023? | `cp_season_stats` | team: McLaren; races: 22; car_entries: 44; points: 266.0; wins: 0 |
| head_to_head | driver, 2nd driver, season, team, 2nd team | Who finished ahead more often, Norris or Ricciardo at McLaren? | `hh_finish_ahead` | driver_a: Lando Norris; driver_b: Daniel Ricciardo; shared_races: 44; as_teammates: 44; both_classified: 38 |
| race_circuit_facts | Grand Prix, season, circuit/ *season range* | Who won the 2019 German Grand Prix? | `rc_winner_podium` | position: 1; driver: Max Verstappen; team: Red Bull; race_time: 1:44:31.275; points: 26.0 (+2 rows) |
| qualifying_grid | Grand Prix, season, driver/ *circuit, season range* | Who was on pole for the 2023 Monaco Grand Prix? | `qg_race_pole` | started_from_pole: Max Verstappen; team: Red Bull; race_finish: 1; fastest_in_qualifying: Max Verstappen |
| pit_stops | Grand Prix, season, driver/ *team, 2nd team, 2nd driver* | What was the fastest pit stop at the 2023 Qatar Grand Prix? | `ps_fastest_in_race` | driver: Oscar Piastri; lap: 43; stop_number: 3; duration: 27.489 (+4 rows) |
| season_history | season, season range, driver | Who scored the most points in 2008? | `sh_points_leader` | driver: Lewis Hamilton; points: 98.0; wins: 5; podiums: 10 (+4 rows) |
| driver_profile | driver, season, nationality | When was Fernando Alonso born and where is he from? | `pf_bio` | driver: Fernando Alonso; date_of_birth: 1981-07-29; nationality: Spanish; car_number: 14 |
| home_advantage | driver, nationality/ *Grand Prix, circuit, season range* | Does Lewis Hamilton get more podiums at home than away? | `ha_home_vs_away` | driver: Lewis Hamilton; nationality: British; venue: home; starts: 19; wins: 9 (+1 row) |
| constructor_profile | team, nationality/ *season range* | Where is McLaren from and since when has it raced in F1? | `cf_bio` | team: McLaren (+ family); nationality: British; seasons: 59; races_entered: 973 |
| podium_prediction | driver, Grand Prix, season, grid slot, pit-lane start | Predict Norris at the 2024 Miami Grand Prix. | none (MS1 model) | opens the prediction view, fields pre-filled |
| out_of_scope | none | What tyres did Verstappen use at the 2023 Dutch Grand Prix? | none | refused: "Sorry, I don't have the knowledge to answer that", no retrieval |

**Template design** (`docs/PART2_REPORT.md` §3):

- **Parameters only:** user text never enters the Cypher.
- One template serves every value of its entities/ optional entities are `null`.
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
        - 5 sentence-embedding models,
        - nearest example (max) or intent centroid,
        - entity masking,
        - minimum score and margin tuned by leave-one-out on the build examples only.
    - **LLM classification** (`llm_classifier.py`):
        - 4 Groq models,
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

The matrices exist for every approach and set (`results/intent/**/confusion_*.{csv,png}`). Each one sums to n, with off-label and "rephrase" predictions kept as columns. Shown here: the rule-based and the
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
    - "Schumacher" → "Michael, Ralf or Mick Schumacher?",
    - names that are both a driver and a team are settled by context or asked,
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

- 65 answerable set #1 questions run end to end: 0 Cypher errors, 0 unexpected empty results.
- `no_data` questions return no row.

**Cross-check against the CSVs**:

- exact match, including the order of ties,
- grid-gain signs correct in 479 races.

**Retrieval trace in the app:**

- intent and entities,
- the subgraph behind the rows: a drawing, a node table, an edge table, and relationship statements such as
    `(Result)-[:BY_DRIVER]->(Driver)`,
- just the value for a single aggregate,
- the Cypher with **all** its parameters, the fixed ones included,
- the raw rows.

## 5. LLM layer and model comparison

### 5.1 Prompt

**Persona** (system message):
> "You are Pit Wall, a Formula 1 statistics assistant. You answer fans' questions about World Championship Formula 1
> (1950-2024) using only the facts retrieved for you from a Formula 1 knowledge graph."

**Context** (user message):

- the question,
- the detected intent and question type,
- the entities (JSON),
- the result rows (JSON, with the row count),
- the question type's **scope note**,
- session notes: an assumption made, team names grouped together, row order.

**Task** (system message, 7 rules):

1. Use only the context.
2. Quote numbers exactly; compute no new totals.
3. Add no name, count, date or record that is not in the results. **Never count the rows yourself or state a total
    that is not a value in the results; never add a fact the results do not state (titles, championships, other
    races).**
4. Empty or insufficient results: reply exactly "The knowledge graph has no data for that." plus what was searched.
5. End with the scope of the figures.
6. Follow the row-order notes.
7. 2–4 conversational sentences, **in this order: the direct answer, the other rows, a last sentence on the scope**.

**LIST line.** When the results have more than one row, the context adds, just before the scope note: "LIST: if these
rows answer the question, name every row, each with the value the question asks about, in the order given." The words
"if these rows answer the question" keep the model free to say "no data" when the rows are about something else.

**Few-shot** adds 4 worked turns built from real graph rows: a single figure, a comparison, a pit-stop list naming
all 5 rows, and an empty result. **Zero-shot** is the same prompt without them. The bold parts are the changes
measured in §11 (v5, v6), where every earlier version is kept in `results/llm/prompt_versions/`.

**API key and failures:**

- Keys come from `.env` / environment variables and are never committed or printed. `llm/groq_client.py` rotates
    keys and rests a rate-limited key for at most 60 s.
- A failed call shows **only** "API connection error" in that model's column, plus an answer worded directly from
    the rows (`fallback_answer`). The other column is unaffected.
- A "Try the models again" button re-asks only the failed model(s) on the same rows.

**Logging:** `logs/turns.jsonl` records every turn:

- message, intent, question type, entities,
- template, Cypher, parameters, rows,
- the full prompt, the model, the answer, the raw answer, the error,
- latency and input / output tokens.

### 5.2 Models

| Model (Groq) | Family | Size | Reasoning setting | In the app |
|---|---|---|---|---|
| `qwen/qwen3.8-27b` | Qwen | 27B | none | default Model A |
| `openai/gpt-oss-120b` | OpenAI open-weight (MoE) | 120B | low, hidden | default Model B |
| `openai/gpt-oss-20b` | OpenAI open-weight (MoE) | 20B | low, hidden | selectable |
| `allam-2-7b` | ALLaM (SDAIA) | 7B | – | selectable |

- **Same prompts and context:** every model gets the same messages for a turn. In the evaluation, 0 of 150
    (turn × mode) contexts differ across models. In the app log, 101/101 turn pairs are identical.
- **Settings:** temperature 0 for the evaluation (0.2 in the app) and `max_tokens` 500 for all.

### 5.3 Metrics

The script is `llm/compare_models.py`. The metric code is `checks()` and `summarise()`.

| Brief metric | How it is computed |
|---|---|
| **Answer correctness** | Share of the gold key values found in the answer: the names in the first 3 rows and the values of the columns the question asks about. Gold = the rows the correct template returns **at evaluation time** (§8) |
| **Faithfulness** (no extra counts or names) | `numbers_ok`: every number, number words included, is in the context or the question. `names_ok`: every driver or team name is in the rows. `grounded` = both, plus "no data" exactly when the rows are empty |
| **Out-of-scope refusal** | Reported as three columns: out-of-scope questions refused by the pipeline (no model call)/ insufficient context → "no data"/ empty rows → "no data" |
| **Explanation fidelity** | Share of the top-3 inputs by \|SHAP\| that the explanation names (`prediction/evaluate_explanations.py`, 16 cases, §6) |
| **Mean latency** | Wall time per answer, including rate-limit waits, and `request_s`, the successful request alone |
| **Mean input / output tokens** | Groq `usage`. Output tokens of the reasoning models include hidden reasoning |

**Extras:**

- precision and F1 next to correctness,
- the scope sentence (`scope_ok`),
- tokens per correct answer,
- stability at temperature 0.2,
- an LLM judge from another family (Gemini): faithfulness, relevance, and agreement with the automatic checks.

**Checker fixes before the rerun:** a month inside a date ("7 May 1985") is no longer read as the driver May or
the team March, and the "1" of "Formula 1" / "F1" is not a number. On the earlier answers this turned 20 false
failures into passes and created no new failure. The script writes the three refusal columns (`oos_refused`,
`insufficient_no_data`, `empty_no_data`) and `request_s` itself.

### 5.4 Results

**Final prompt (v6), 83-turn set, 75 model answers per model and mode, 0 API errors.** Source:
`results/llm/summary_final.csv` (= `summary_v6_83.csv`), answers in `answers_qa_final.csv`. Fidelity from
`results/prediction/summary.csv`.

| Model | Mode | Correct. | F1 | Numbers ok | Names ok | Grounded | Scope ok | OOS refused (pipeline) | Insufficient → no data | Empty → no data | Expl. fidelity | Latency wall / request | Tokens in / out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **qwen3.8-27b** | few-shot | **0.936** | **0.960** | 1.000 | 1.000 | 0.987 | **0.933** | 4/4 | 6/6 | 4/4 | 1.000 | 1.05 / 1.05 s | 2,113 / 89 |
| | zero-shot | 0.880 | 0.908 | 1.000 | 1.000 | 0.960 | 0.813 | 4/4 | 6/6 | 4/4 | 0.958 | 1.05 / 1.05 s | 665 / 81 |
| gpt-oss-120b | few-shot | 0.890 | 0.920 | 1.000 | 1.000 | 0.973 | 0.867 | 4/4 | 5/6 | 4/4 | 1.000 | 1.00 / 0.99 s | 1,949 / 113 |
| | zero-shot | 0.854 | 0.899 | 1.000 | 1.000 | 0.987 | 0.827 | 4/4 | 6/6 | 4/4 | 1.000 | 0.97 / 0.97 s | 678 / 112 |
| gpt-oss-20b | few-shot | 0.852 | 0.898 | 1.000 | 1.000 | 0.973 | 0.440 | 4/4 | 5/6 | 4/4 | 0.958 | 0.92 / 0.92 s | 1,949 / 90 |
| | zero-shot | 0.885 | 0.917 | 1.000 | 1.000 | 0.987 | 0.573 | 4/4 | 6/6 | 4/4 | 0.958 | 0.75 / 0.74 s | 678 / 101 |
| allam-2-7b | few-shot | 0.716 | 0.755 | 0.813 | 0.947 | 0.693 | 0.493 | 4/4 | 1/6 | 0/4 | 1.000 | 0.64 / 0.62 s | 2,283 / 93 |
| | zero-shot | 0.808 | 0.841 | 0.813 | 0.933 | 0.693 | 0.747 | 4/4 | 0/6 | 4/4 | 0.938 | 0.62 / 0.62 s | 715 / 162 |

- Out-of-scope questions are refused by the pipeline before any model call, so they are 4/4 for every model by
    design. In the app, empty rows get a fixed "no data" answer without a model call. The evaluation still asks the
    model, to test it.
- Explanation fidelity is measured on the 16 prediction cases (§6), and the explanation prompt did not change.
- One answer moves a share by 0.013 (1/75), while one insufficient item by 0.167 (1/6).

**LLM judge** (`llm/judge.py`. Gemini, a family not among the compared models, temperature 0. It sees the question,
the context the model saw and the answers, shuffled and unlabelled). Run on the v6 answers, 75 per model and mode
(`results/llm/judge_summary.csv`):

| Model | Mode | Judge faithfulness | Answer relevance (1–5) | Agreement with the grounded check |
|---|---|---|---|---|
| **qwen3.8-27b** | few-shot | **0.973** | **4.84** | **0.987** |
| | zero-shot | 0.920 | 4.69 | 0.960 |
| gpt-oss-120b | few-shot | **0.973** | 4.75 | 0.973 |
| | zero-shot | 0.907 | 4.79 | 0.920 |
| gpt-oss-20b | few-shot | 0.947 | 4.63 | 0.947 |
| | zero-shot | 0.840 | 4.65 | 0.853 |
| allam-2-7b | few-shot | 0.520 | 3.43 | 0.667 |
| | zero-shot | 0.507 | 3.61 | 0.680 |

- **The judge confirms the ranking of the automatic checks:** qwen and gpt-oss-120b few-shot are the most faithful
    (0.973), allam the least (about 0.5). Judge faithfulness is higher few-shot than zero-shot for every model; relevance
    only for qwen.
- **Agreement with the lexical grounded check: 0.873 on 600 answers.** The 76 disagreements are listed in
    `results/llm/judge_vs_checks.csv` for reading by hand. The judge catches wrong claims built from right values,
    which the lexical check cannot; the lexical check is exact on numbers, which the judge sometimes is not.
- **Retrieval, judged per test item** (`judge_rag.csv`): context recall 0.939 and context precision 0.929 on the 49
    single questions, 1.000 on follow-ups and ambiguous names. The insufficient and empty items score 0 by design:
    their rows do not answer the question, or there are none.

**Stability** (`results/llm/stability.csv`, final prompt v6, few-shot, 75 answer pairs per model): the same questions
asked again at the app's temperature 0.2 and compared with the temperature-0 answers. The same facts (same "no data"
decision, grounded verdict and correctness) in 89.3% of qwen's answers, 90.7% of gpt-oss-120b's, 89.3% of
gpt-oss-20b's and 77.3% of allam's. The exact same text in 13–41%. On the earlier prompt qwen kept the same facts in
96% of its answers: naming every row makes answers longer, with more room to vary. qwen's correctness is the same at
both temperatures (0.936).

**Findings:**

- **qwen3.8-27b few-shot is the best overall:** highest correctness (0.936), F1 (0.960) and scope (0.933); no
    unsupported number or name; all 6 insufficient items answered "no data"; judge faithfulness 0.973 and relevance
    4.84. It is the default Model A.
- **gpt-oss-120b is the second best:** correctness 0.890 few-shot, fully faithful (numbers and names 1.000 in both
    modes). Its one failure is the Norris–Sainz item answered from the Norris–Piastri rows (§10). Default Model B.
- **The three larger models now add no unsupported number or name in either mode** (numbers ok and names ok 1.000).
- **gpt-oss-20b rarely states the specific scope** (0.440 few-shot): it ends with the general 1950–2024 sentence.
- **allam-2-7b is not reliable:** numbers ok 0.813, 1 of 6 insufficient items refused in few-shot and 0 in
    zero-shot (it answers from memory), and 0 of 4 empty results few-shot.
- **Cost:** few-shot needs about 3× the input tokens (2,113 vs 665 for qwen). Model latency is 0.6–1.1 s per answer for every model (`request_s`).

### 5.5 Zero-shot vs few-shot

Same models, same rows, same system message, temperature and token limit (300/300 result lines identical). Few-shot
adds only the 4 worked turns. Questions that copy a worked example are excluded (Jaccard > 0.6). Final prompt (v6):

| Model | Correctness, zero → few | Grounded, zero → few | Scope, zero → few | Insufficient (no data), zero → few |
|---|---|---|---|---|
| qwen3.8-27b | 0.880 → **0.936** | 0.960 → **0.987** | 0.813 → **0.933** | 6/6 → 6/6 |
| gpt-oss-120b | 0.854 → **0.890** | 0.987 → 0.973 | 0.827 → **0.867** | 6/6 → 5/6 |
| gpt-oss-20b | 0.885 → 0.852 | 0.987 → 0.973 | 0.573 → 0.440 | 6/6 → 5/6 |
| allam-2-7b | 0.808 → 0.716 | 0.693 → 0.693 | 0.747 → 0.493 | 0/6 → 1/6 |

- **Few-shot helps the two models we deploy:** qwen gains 0.056 correctness and 0.120 scope, gpt-oss-120b 0.036 and
    0.040. Zero-shot qwen says "no data" more often when rows exist (no-data ok 0.960 vs 0.987).
- **It hurts the smaller models:** gpt-oss-20b and allam lose correctness and scope, and copy the examples'
    wording. Gpt-oss-120b and gpt-oss-20b each answer one insufficient item from the wrong rows in few-shot only.
- **Default on app: few-shot**, the best mode for the best two models. Source: `summary_final.csv`.

## 6. Podium prediction and explanation

The full chapter is `docs/PART4_REPORT.md`.

**Inputs** : the five MS1 inputs, plus the two "filled" markers MICE adds:

- starting grid (pit lane = field + 1),
- pit-lane start,
- driver's podium rate over the last 20 races,
- team's podium rate over the last 3 races,
- driver experience: log(1 + previous starts).

**Chat mode.** The inputs are computed from the graph with the **same functions that built the MS1 table**. Only
races dated strictly before the scored race are read. All **24,705 of 24,705** cars match the MS1 table.

**Defaults** are shown in grey:

- grid not given → the saved imputer's estimate, "about 8th",
- no previous race → the rate is marked "unknown" and filled by MICE, as in MS1.

**Manual mode.** `validate()` refuses, with a message under the field and **no probability**:

- missing values,
- values outside the training ranges (`artifacts/feature_ranges.json`: shares 0–1, grid 1–34, 0–403 previous
    starts),
- a grid that does not fit the race,
- an empty rate not marked "unknown".

**Prediction** :

- **Model:** the saved MS1 logistic regression (MICE → scaler → LR, C = 0.1), loaded from
    `artifacts/podium_model.joblib` and never refit.
- **How the file was made:** MS1 never wrote the model to disk. `prediction/build_model_artifacts.py` re-ran the
    notebook's exact steps once, offline. It saves the file only if six MS1 figures match: threshold 0.334, test PR-AUC
    0.709, ROC-AUC 0.934, F1 0.665, and the others listed in PART4 §3. A second rebuild gives identical coefficients.
- **Class** at the MS1 threshold **0.3337**.
- **Seen and unseen races.** The model was trained on 1950–2021 and tested on 2022–2024. The inputs never use the
    scored race or later ones (no leakage), but for a 1950–2021 race the model saw its result as a training example,
    so that probability is in-sample. Only 2022–2024 races are true unseen predictions (test PR-AUC 0.709). The view
    is an explainer: for a past race it shows what the model would have said before the race, next to the actual
    finish.
- **Live SHAP** (permutation, MS1 setup, seed 0. The contributions add up exactly to the probability) and **live
    LIME** (`random_state` 42), shown side by side.

**Explanation**. The context holds:

- the feature values and their sources,
- every non-zero SHAP contribution in percentage points,
- MS1 global importance,
- pre-race graph facts (circuit record, last 5 finishes, team reliability, all dated before the race).

The prompt asks for up / down and roughly how much, plain words, no causal language and nothing invented.

**Evaluation** (16 cases × 4 models × 2 modes = 128 explanations. `results/prediction/summary.csv`, judge in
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

The app is Streamlit (`app.py`, `ui.py`. `README.md` says how to run it).

**Chat view:**

- the conversation, with clarifying questions and reply buttons in the same thread,
- Model A and Model B chosen in the sidebar, answering side by side, each labelled with its model id, latency and
    tokens,
- a retrieval trace under each turn: intent and entities, the subgraph (drawing, node table, edge table, statements)
    or just the value, Cypher and parameters, raw rows with a CSV download,
- the entity cache in the sidebar, with "from cache" labels,
- out-of-domain refusals with no trace,
- "API connection error" plus the rows' wording when a model fails,
- a "Try the models again" button.

**Prediction view:**

- reached from the chat pre-filled, or entered by hand,
- probability against the 33.4% line, predicted class, and the actual finish when the race is in the data,
- SHAP and LIME charts beside the language-model explanation,
- "Back to chat" keeps the conversation.

There is no upload, voice or generated-chart path.

**Tests:** `test_app.py` drives the real app with Streamlit's AppTest. Its 10 default tests pass, plus `api_failure`,
`unknown`, `manual_after_chat`, `retry` and `prediction_down`.

## 8. Test sets

**Question answering** (`data/qa_test_set.csv`, built by `compare_models.py --build-set`): **73 conversations, 83
turns**.

| Category | Conversations / turns | What is checked |
|---|---|---|
| Single questions | 49 / 49 | all 10 answerable intents (5–14 turns each) |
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
- The evaluation plays each conversation through the session with the **rule** classifier, so the run does not
    depend on the classifier's API. The filter above guarantees that the correct template runs.

**Prediction explanations** (`data/prediction_cases.csv`): **16 driver-and-race cases**, **5 predicted podium, 11
not**:

- front row, midfield, back of the grid,
- pit lane (2), debutant (2), hypothetical driver (2),
- old era (1957, 1965), recent (2020, 2024),
- no grid given (2), champion on pole.

All 16 probabilities were recomputed independently from the saved feature table (equal to 4 decimals).

## 9. Qualitative evaluation sheet

- **Script:** `python llm/compare_models.py --qualitative` builds one workbook per prompt mode and prints every
    item: `results/llm/qualitative_sheet_few-shot.xlsx` and `qualitative_sheet_zero-shot.xlsx` (with `.csv` copies).
- **Contents:** 44 questions (4 per intent for the 10 answerable intents, plus 4 podium predictions) × 4 models = 176
    rows per mode, 352 in all. The answers are those of the final prompt (v6).
- **Per row:** each of two raters gives fluency 1–5 and a causal-language flag (0/1), without seeing the other's
    scores. A `causal_words` column lists candidate words ("because", "led to", "due to"…) as a hint only.
- **Rubric** (the workbook's Instructions sheet):
    - Fluency: 1 = hard to read / broken; 2 = hard to follow in places; 3 = understandable but awkward; 4 = clear
        with small slips; 5 = natural and clear. The language only, not whether the facts are right (correctness and
        faithfulness are measured in §5).
    - Causal flag: 1 if the answer says a feature or fact caused something ("won because of …", "thanks to his pole
        position"), 0 otherwise.
- **Re-rating for v6:** 302 of the 352 answers changed with the final prompt and were rated again. The 50 unchanged
    answers (the 32 podium explanations and 18 others) kept their scores; the raters revised 14 of them.

**Results** (`python llm/compare_models.py --rate` → `results/llm/rating_summary.csv`, `rating_agreement.csv`;
mean of both raters, 44 answers per cell):

| Model | Fluency few-shot | Fluency zero-shot | Podium explanations only (8 answers) | Earlier prompt, few / zero-shot |
|---|---|---|---|---|
| **qwen3.8-27b** | **4.69** | **4.70** | **4.94** | 4.83 / 4.83 |
| gpt-oss-120b | 4.59 | 4.58 | 4.50 | 4.56 / 4.50 |
| gpt-oss-20b | 4.48 | 4.48 | 4.75 | 4.64 / 4.59 |
| allam-2-7b | 3.84 | 3.68 | 2.81 | 3.50 / 3.49 |

The last column is the same sheet rated on the earlier prompt's answers (before the §11.1 reruns), kept for
reference.

**Rater agreement (352 rows):**

- **Fluency:**
    - exact agreement 52.6%; within one point 92.0% (97.3% without allam),
    - Cohen's κ 0.18 unweighted (what `--rate` prints); **quadratic-weighted κ 0.45**, the measure that suits an
        ordinal 1–5 scale: moderate agreement,
    - κ stays low although the raters are almost always within one point, because most scores are 4 or 5 and κ
        corrects for that expected agreement. 21 of the 28 disagreements of two points or more are on allam, which the
        two raters judged very differently (rater 2 gave it 1 fourteen times).
- **Causal flag:** set on 3 of 352 rows (gpt-oss-120b C048 by rater 2. Allam pc1 and pc8 by rater 1), never by both
    (agreement 99.1%). At this prevalence κ is undefined (≈ 0), so we report the counts.

**Reading:**

- **The human ranking matches the automatic one:** qwen > gpt-oss-120b > gpt-oss-20b > allam in both modes, the same
    order as correctness (§5.4).
- **Prompt mode barely changes fluency** for the three larger models (±0.01). Allam reads better few-shot
    (3.84 vs 3.68).
- **The final prompt (v6) lowers fluency slightly for qwen and gpt-oss-20b** (−0.14 and −0.16 few-shot) compared
    with the earlier prompt, because naming every row (v5) makes the answers longer and more list-like: a
    small price for the correctness gain in §11.1.
- **Almost no causal wording:** 3 flags in 352 rows, none on the deployed qwen, matching the automatic causal check
    for the explanations (0.00 for qwen, §6).

## 10. Error analysis by stage

Failures are grouped by the stage where they happen. Sources: the intent sets (§3), the final answers
`results/llm/answers_qa_final.csv` (v6), the earlier versions `answers_qa_<version>_83.csv`, and the first-run answers
in `results/llm/cache.jsonl`.

| Stage | How often (final prompt, 75 answers per model and mode) | Real example | Why it happens |
|---|---|---|---|
| **Intent** | qwen: 9 of 107 on blind set #3, 2 of 119 on set #4 | Set #3: 5 `home_advantage` and 2 `podium_prediction` questions refused as out of scope. Set #4: "osterreichring" (an old circuit name) and "racers / outfits" refused by the scope guard | The scope guard is a vocabulary list. Unknown wording looks non-F1. The LLM does not separate home-vs-away questions from general results well |
| **Entity** | per entity 95.7% on set #4; 6 of its 8 misses are shared names | "Schumacher" is asked, not guessed (correct by the brief). Before the Section 1 fix, "How many wins did Villeneuve get?" became Circuit Gilles Villeneuve, and "from 2018 into 2019" became 2018–2024 | Names shared by drivers, circuits and teams; range words the parser did not know ("into") |
| **Query** | 1 template bug (fixed); 1 question no template answers as asked | Q21 "Who lost the most grid positions in the 1999 Brazilian GP?": the old `qg_grid_gains` "lost" list held Häkkinen (0), Irvine (+1) and Wurz (+2), drivers who held or gained places. Fixed in Section 2 (lists filtered by sign); the template now returns the one real loser. First run: a two-driver home comparison at Monza, which is not Norris's home race, has no row | A list built from the wrong end of the ranking. A comparison the templates do not model |
| **Model misread the rows** | gpt-oss-120b and gpt-oss-20b: 1 of 6 insufficient items each, few-shot only | Q55 "Who finished ahead more often, Lando Norris or Carlos Sainz?" with the Norris–Piastri rows. gpt-oss-120b: "Lando Norris finished ahead more often, with 30 'finished ahead' races compared with Oscar Piastri's 12". qwen: "no data" | The rows have the right first driver and the right statistic, so the model takes them as the answer instead of checking the rival |
| **Hallucination** | allam only: numbers ok 0.813 in both modes (14 answers each), insufficient 1/6 and 0/6. The other three models: 0 unsupported numbers or names | allam Q51 "What is Lewis Hamilton's date of birth?" with 2019 season rows: "Lewis Hamilton was born on January 7, 1985" (from memory; the other three models say "no data"). allam Q50 "wins in 2021" with 2020 rows: "Max Verstappen had 2 wins in the 2020 season" | A 7B model falls back on what it knows. The larger models follow rule 3 |
| *(fixed)* Counting rows | qwen, v2 → 0 since v5 | Q43 pit stops, Hungary 2014, v2: "Ten drivers took two stops" followed by 9 names. v5 and v6: the names grouped by stop count, with no total of its own | Fixed by naming the rows in order (v5) and the no-counting rule (v6) |
| *(fixed for the larger models)* Copied a worked example | first run: 3; final run: 0 for qwen and the gpt-oss models | First run, gpt-oss-20b: "I searched for Oscar Piastri's results in the 2019 season" (Piastri is in an example, not in the question). Final run: no answer of the three larger models names a driver or team that is not in its own context (names ok 1.000); allam: 4–5 answers per mode | Example wording leaks into weaker models' answers |
| *(extra)* Incomplete answer | correctness < 1 in 12 of qwen's few-shot answers, 19–30 for the others | qwen Q41 "what nationality won the most races at Monza": gives every nationality with its wins but not the drivers listed in the first rows (Hamilton, Rosberg, Barrichello), which the checker counts as key values. Q13 home wins: names the drivers but not their nationalities | Long result lists are summarised. V5 cut this down (correctness +0.023 few-shot, +0.040 zero-shot) |

## 11. Before and after

### 11.1 Five prompt versions on the same 83-turn set

Every version was rerun on the **same 83 turns, the same code and the same rows** (300/300 result lines identical
across versions), so the numbers compare directly. The versions differ only in `llm/answer.py`. Their files are in
`results/llm/prompt_versions/` and `llm/answer.py` (v6), and `llm/run_versions.py` runs them.

| Version | Change | Aimed at |
|---|---|---|
| original | worked examples of the first commit (Norris podiums, Leclerc vs Sainz, 2019 German GP winner, Piastri 2025 empty); short endings | — |
| v1 | each example answer ends with a sentence from its own scope note | scope ok |
| v2 | the German GP example replaced by the 2019 Hungarian GP pit stops (5 rows, 3 named) | scope ok |
| v5 | rule 7 "answer in this order: direct answer, other rows, scope"; the LIST line for results with more than one row; the pit-stop example names all 5 rows | correctness (answers that cut a list short) |
| v6 (final) | rule 3 + "never count the rows yourself … never add a fact the results do not state" | faithfulness |

v1 was never committed. Its file is a reconstruction: the Norris, Leclerc and Piastri endings are certain (unchanged
in v2), and the German GP ending ("The data covers World Championship races from 1950 to the end of 2024.") is our
best guess. original, v1 and v2 share the zero-shot prompt, so original and v1 were run few-shot only.

**The weakest metric of the original run** (few-shot means of the seven metrics, `summary_original_83.csv`):
correctness 0.836, numbers ok 0.967, names ok 0.990, **scope ok 0.713**, no-data ok 0.947, refusal ok 0.786,
grounded 0.920. Scope was the weakest again, as on the first 43-item run (§11.2).

**Which metric each later step aimed at.** Scope ok is not one of the brief's seven metrics. It measures the task
rule "state the scope of the figures". Among the brief's own metrics, **answer correctness was the lowest** in the
original run (0.836; faithfulness grounded 0.920, numbers ok 0.967, names ok 0.990, out-of-scope refusal 1.000,
explanation fidelity ≥ 0.938) and still the lowest before v5 (0.814 few-shot, 0.807 zero-shot). v5 aimed at it.
**Faithfulness was the next lowest** (grounded 0.903 before v5 and after it), and v6 aimed at it after two concrete
failures (qwen counting rows, a title not in the rows). The insufficient-context "no data" rate (0.666, the task
rule "acknowledge insufficient context") was lower still. V5 raised it to 0.708.

**Few-shot, mean of the four models** (`summary_<version>_83.csv`; `before_after.csv` puts them side by side):

| Metric | original | v1 | v2 | v5 | v6 (final) |
|---|---|---|---|---|---|
| Correctness | 0.836 | 0.819 | 0.814 | 0.837 | **0.848** |
| F1 | 0.870 | 0.856 | 0.854 | 0.875 | **0.883** |
| Numbers ok | 0.967 | 0.967 | 0.970 | 0.960 | 0.953 |
| Names ok | 0.990 | 0.987 | 0.980 | 0.977 | 0.987 |
| Grounded | 0.920 | 0.917 | 0.903 | 0.903 | 0.906 |
| Scope ok | 0.713 | 0.703 | **0.743** | 0.683 | 0.683 |
| No-data ok | 0.947 | 0.947 | 0.933 | 0.943 | 0.947 |
| Insufficient → no data | 0.666 | 0.666 | 0.584 | 0.708 | 0.708 |
| Input / output tokens | 1,755 / 75 | 1,800 / 84 | 1,936 / 87 | 2,038 / 96 | 2,073 / 96 |
| Request time | 0.72 s | 0.80 s | 0.99 s | 0.93 s | 0.89 s |

**Few-shot per model** (scope ok · correctness · grounded, original → v1 → v2 → v5 → v6):

| Model | Scope ok | Correctness | Grounded |
|---|---|---|---|
| qwen3.8-27b | 0.813 → 0.840 → 0.893 → 0.933 → **0.933** | 0.923 → 0.926 → 0.935 → 0.936 → **0.936** | 0.973 → 0.960 → 0.973 → 1.000 → 0.987 |
| gpt-oss-120b | 0.813 → 0.773 → 0.853 → 0.827 → 0.867 | 0.842 → 0.790 → 0.822 → 0.890 → 0.890 | 0.960 → 0.973 → 0.947 → 0.947 → 0.973 |
| gpt-oss-20b | 0.680 → 0.480 → 0.627 → 0.520 → 0.440 | 0.825 → 0.797 → 0.778 → 0.816 → 0.852 | 0.960 → 0.947 → 0.933 → 0.960 → 0.973 |
| allam-2-7b | 0.547 → 0.720 → 0.600 → 0.453 → 0.493 | 0.755 → 0.761 → 0.721 → 0.708 → 0.716 | 0.787 → 0.787 → 0.760 → 0.707 → 0.693 |

**Zero-shot** (original = v1 = v2 for zero-shot; v2 → v5 → v6):

| Model | Correctness | Scope ok | Grounded |
|---|---|---|---|
| qwen3.8-27b | 0.850 → 0.883 → 0.880 | 0.800 → 0.853 → 0.813 | 0.933 → 0.960 → 0.960 |
| gpt-oss-120b | 0.761 → 0.819 → 0.854 | 0.893 → 0.867 → 0.827 | 0.973 → 1.000 → 0.987 |
| gpt-oss-20b | 0.797 → 0.860 → 0.885 | 0.707 → 0.520 → 0.573 | 0.987 → 0.973 → 0.987 |
| allam-2-7b | 0.820 → 0.826 → 0.808 | 0.893 → 0.800 → 0.747 | 0.720 → 0.773 → 0.693 |
| **mean** | 0.807 → 0.847 → **0.857** | 0.823 → 0.760 → 0.740 | 0.903 → 0.926 → 0.907 |

**Are the gains larger than chance?** Each version was run once, so we checked the key differences with a paired
bootstrap: the same test items in both versions, resampled 10,000 times by test item (seed 0), 95% interval of the
mean difference. Script: `llm/bootstrap_ci.py` → `results/llm/bootstrap_ci.csv`.

| Change | Models | Answers paired | Difference | 95% interval | Beyond chance? |
|---|---|---|---|---|---|
| Correctness v2 → v5, zero-shot | all 4 | 252 | +0.040 | +0.010 to +0.073 | **yes** |
| Correctness v2 → v6, zero-shot | all 4 | 252 | +0.050 | +0.014 to +0.090 | **yes** |
| Correctness v2 → v5, few-shot | gpt-oss-120b | 63 | +0.068 | +0.024 to +0.120 | **yes** |
| Scope ok original → v6, few-shot | qwen (Model A) | 75 | +0.120 | +0.040 to +0.200 | **yes** |
| Correctness v2 → v5, few-shot | all 4 | 252 | +0.023 | −0.009 to +0.057 | no |
| Correctness v5 → v6, few-shot | all 4 | 252 | +0.011 | −0.005 to +0.028 | no |
| Correctness original → v6, few-shot | all 4 | 252 | +0.012 | −0.023 to +0.050 | no |
| Scope ok original → v2, few-shot | all 4 | 300 | +0.030 | −0.020 to +0.080 | no |
| Scope ok original → v6, few-shot | all 4 | 300 | −0.030 | −0.073 to +0.017 | no |
| Grounded v5 → v6, few-shot | all 4 | 300 | +0.003 | −0.020 to +0.027 | no |

Correctness is defined for the 63 items per model that have gold values; the other metrics for all 75 answers. So
the list-naming change (v5) gives a real correctness gain zero-shot and for gpt-oss-120b, and the scope endings a real
scope gain for the deployed qwen. The pooled few-shot changes, including the scope drop for gpt-oss-20b and allam and
the v6 step, are within run-to-run noise.

**What improved, and what got worse at each step** (one answer = 0.013, one insufficient item = 0.167):

- **original → v1 (scope endings): no gain.** Scope 0.713 → 0.703; correctness 0.836 → 0.819. qwen and allam gained
    scope, but gpt-oss-20b fell from 0.680 to 0.480 and gpt-oss-120b from 0.813 to 0.773.
- **v1 → v2 (pit-stop example): scope rises to 0.743**, the best of all versions, mostly from qwen (0.840 → 0.893)
    and gpt-oss-120b. **Worse:** insufficient → no data 0.666 → 0.584 (gpt-oss-120b and gpt-oss-20b each answered one
    more insufficient item), grounded 0.917 → 0.903, correctness 0.819 → 0.814.
- **v2 → v5 (name every row): correctness up in both modes**, few-shot 0.814 → 0.837 and zero-shot 0.807 → 0.847;
    gpt-oss-120b few-shot 0.822 → 0.890; insufficient 0.584 → 0.708. **Worse:** scope 0.743 → 0.683 few-shot and
    0.823 → 0.760 zero-shot, mostly gpt-oss-20b and allam, whose answers more often end without the question's own scope
    sentence; numbers ok 0.970 → 0.960 (mostly allam); ~100 more input tokens.
- **v5 → v6 (no counting, no outside facts): correctness up again**, 0.837 → 0.848 few-shot and 0.847 → 0.857
    zero-shot; **numbers ok and names ok reach 1.000 for qwen, gpt-oss-120b and gpt-oss-20b in both modes.**
    **Worse:** allam's numbers ok 0.867 → 0.813 (both modes) and its zero-shot grounded 0.773 → 0.693; qwen few-shot
    grounded 1.000 → 0.987 (Q06 "races won by Senna with Williams": it says "no data" for a row of 0 wins);
    gpt-oss-120b's few-shot insufficient 6/6 → 5/6 (Q55, §10); zero-shot scope 0.760 → 0.740.
- **Net, original → v6 few-shot:** correctness +0.012, F1 +0.013, insufficient → no data +0.042, but scope −0.030
    and numbers ok −0.014 (allam alone). For the deployed qwen: scope +0.120, correctness +0.013, numbers ok
    0.973 → 1.000.
- **Deployed: v6.** It has the best correctness and F1 in both modes, and the three usable models make no
    unsupported number or name. The scope drop comes from the two models that are not defaults.

**Judged before and after** (`llm/judge.py --answers original_83 --modes few-shot`; `judge_summary_original_83.csv`
against `judge_summary.csv`, few-shot, 75 answers per model):

| Model, few-shot | Judge faithfulness, original → v6 | Answer relevance (1–5) | Agreement with the grounded check |
|---|---|---|---|
| qwen3.8-27b | 0.947 → **0.973** | 4.75 → 4.84 | 0.947 → 0.987 |
| gpt-oss-120b | 0.893 → **0.973** | 4.63 → 4.75 | 0.907 → 0.973 |
| gpt-oss-20b | 0.920 → 0.947 | 4.65 → 4.63 | 0.933 → 0.947 |
| allam-2-7b | 0.520 → 0.520 | 3.40 → 3.43 | 0.627 → 0.667 |
| **mean** | 0.820 → **0.853** | 4.36 → 4.41 | 0.853 → 0.894 |

- **The judge agrees with the automatic checks on the direction:** v6 is more faithful for three models and equal for
    allam. The clearest gain is gpt-oss-120b, 6 answers more judged faithful. Qwen and gpt-oss-20b gain 2 each.
- **Caveat:** the judge scores all answers to one question in a single call. The original was judged 4 answers per
    call (few-shot only), v6 8 per call (both modes), so the judge saw different answers side by side. Its context
    scores, which should not change (same rows), moved from 0.823 to 0.929 on single questions and from 0.867 to 1.000
    on follow-ups. That is a measure of the judge's own noise, so we read gains of one or two answers as no change.
- The 44 answers where the judge and the grounded check disagree on the original are in `judge_vs_checks_original_83.csv`.

### 11.2 History: the first run (43 items, older code)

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
- These numbers are not comparable with §11.1: another, smaller set, older templates and older scope notes. That is
    why every version was rerun on the 83-turn set; there, v1 alone did not raise scope (§11.1).

### 11.3 Two more measured fixes

- **`cp_all_time` ranked by the wrong statistic** (`results/intent/cp_all_time_edge.csv`,
    `results/llm/cp_all_time_qa_before_after.csv`):
    - **Issue:** the all-time constructor template always sorted by wins. Asked for a podium ranking, qwen zero-shot
        answered "no data … the results are sorted by wins rather than podiums".
    - **Fix:** a `rank_by` parameter (races, wins, podiums, points) taken from the question.
    - **Result:** on the 10-question edge set, the template answers the asked statistic in 2/10 before and 10/10
        after, Correctness on the two QA items 0.56 → 0.63.
- **"Points" read as championship points in explanations** (`results/prediction/points_fix_before_after.csv`):
    - **Issue:** the worked examples wrote sizes as "points", and every few-shot answer copied it.
    - **Fix:** write "percentage points" in the rule, the examples, the fallback and the checker.
    - **Result:** bare "points" 1.00 → 0 for qwen, gpt-oss-120b and gpt-oss-20b, with fidelity and direction kept.

## 12. Improvements: issues we hit and what we did

| Issue found | Step taken | Evidence |
|---|---|---|
| The LLM classifier refused vague F1 messages (0/16) | Rules give a second opinion when qwen refuses a message the scope guard passed, otherwise the user is asked to rephrase | Vague set 0/16 → 15/16 (replay), 16/16 live |
| Zero-shot qwen said "no data" when rows existed | Few-shot with a worked empty-result example | qwen correctness 0.880 zero-shot → 0.936 few-shot (§5.5) |
| The scope sentence was the weakest metric | Scope endings in the worked examples, then a pit-stop example (v1, v2; §11.1) | Few-shot scope 0.713 → 0.743 on the 83-turn set (0.732 → 0.785 on the first run) |
| Answers cut a ranking or list short | Rule 7 answer order, the LIST line, the pit-stop example naming all 5 rows (v5) | Correctness 0.814 → 0.837 few-shot, 0.807 → 0.847 zero-shot |
| qwen counted rows itself ("Ten drivers…" with 9 names); a model added a championship title not in the rows | Rule 3: never count rows or add a fact the results do not state (v6) | Q43 fixed; numbers ok and names ok 1.000 for the three larger models |
| The faithfulness checker read "May" / "March" as drivers and the "1" of "Formula 1" as a number | Months inside dates and "Formula 1" / "F1" ignored | 20 false failures removed, 0 new failures, on the earlier answers |
| Wrong statistic in the all-time constructor ranking | `rank_by` parameter (§11.2) | Edge set 2/10 → 10/10 |
| "Points" misread in explanations | "percentage points" everywhere (§11.2) | 1.00 → 0 |
| Rate-limited runs stalled for hours (a key rested for the full retry-after) | Rest a key at most 60 s; cache answers by (model, mode, prompt) | Runs resume where they stopped |
| Empty rows still went to the model, so "no data" depended on the model obeying | Fixed "no data" answer in code, no model call | `test_no_rows` |
| "Villeneuve" read as a circuit; "from 2018 into 2019" read as 2018–2024; paraphrases picked the wrong question type | Entity and question-type fixes (Section 1) | 465-question regression: 3 changed, all wrong → right, 0 regressions |
| Grid-gain "lost" list could show gainers; ties not deterministic | Lists filtered by sign; a unique last sort key in 11 templates | Exact CSV match incl. tie order |
| A Neo4j outage crashed the app; after both models failed, the app never retried them; a manual prediction after a chat prediction kept the old race | Error messages; a "Try the models again" button; the loaded race dropped when the selectors change | `test_graph_down`, `test_prediction_graph_down`, `test_retry_models`, `test_manual_after_chat` |

## 13. Remaining limitations and further work

- **allam-2-7b still answers from memory** (numbers ok 0.813. 1 of 12 insufficient items refused) and a larger
    model can still take near-miss rows as the answer (Q55). A prompt rule cannot guarantee it. The UI already
    underlines numbers not in the rows, and a code-side check could block them.
- **The automatic checks are lexical.** A wrong claim with correct numbers ("finished ahead" for "behind") passes. The LLM judge and the raters cover that partly.
- **The scope sentence:** v5's list order lowered scope for gpt-oss-20b (0.440 few-shot) and allam. Appending the
    question's scope note in code, after the model's answer, would make it independent of the model.
- **Retrieval gaps:**
    - a two-driver home comparison at a circuit that is neither driver's home race,
    - `age_today` is shown for drivers who have died, because the data has no date of death,
    - the subgraph drawing (40-node cap) can leave out the Race / Circuit edges of wide results.
- **Intent:** the scope guard's vocabulary refuses unknown F1 wording ("osterreichring", "outfits"). These were kept
    as future work so set #4 stays a blind test.
- **Evaluation size:** 16 prediction cases and 4–6 items per special category. One answer moves a share by 6–25
    points.
- **Free-tier quota** limits how often the full evaluation can be rerun (~600 calls per version, 2,400 for the five
    versions of §11.1). Each version was run once at temperature 0, so differences of one or two answers are within
    run-to-run noise.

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
python Milestone3/llm/run_versions.py                            # the five prompt versions of §11.1 (cached)
python Milestone3/llm/compare_models.py --compare original_83,v1_83,v2_83,v5_83,v6_83
python Milestone3/llm/compare_models.py --qualitative            # rating sheets (prints every item)
python Milestone3/llm/compare_models.py --rate                   # fluency and rater agreement (rating_*.csv)
python Milestone3/llm/bootstrap_ci.py                            # 95% intervals of §11.1 (bootstrap_ci.csv)
python Milestone3/llm/judge.py                                   # LLM judge (Gemini key)
python Milestone3/prediction/build_model_artifacts.py            # once: rebuild + verify the MS1 model
python Milestone3/prediction/evaluate_explanations.py            # 16 cases x 4 models x 2 modes
python Milestone3/llm/judge.py --answers original_83 --modes few-shot   # judge the original prompt
```

Embedding models download once with `HF_HUB_OFFLINE=0`; afterwards they are read from the git-ignored `models/`
folder.
