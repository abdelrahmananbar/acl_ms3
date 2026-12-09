# Milestone 3 – Progress log

Graph-RAG Formula 1 assistant (deadline 10 December 2026). This file records what has been built so far, piece by
piece, in the order it was done, with the results and where the code lives. Paths are relative to `Milestone3/`.

**Status at a glance**

| Brief section | State |
|---|---|
| 1a Intent classification | Done (rules, embeddings, LLM; 3 test sets). Two small fixes pending |
| 1b Entity extraction + cache | Done (extractor, session cache, multi-turn tests) |
| 2 Cypher templates | Done (44 templates, tested on the live graph) |
| 3 LLM grounded answers | Done (4 models, zero-/few-shot comparison). Small prompt fix pending |
| 4 Prediction explainer | Done (graph features, input checks, live SHAP/LIME, explanation prompt, evaluation) |
| 5 Streamlit app | Done (`app.py`: chat view + prediction view; `graph/subgraph.py`) |

---

## 1. Saved the Milestone 1 model (prediction entry point)

MS1 never saved its model, and MS3 must load it from file without retraining.

- `prediction/build_model_artifacts.py` rebuilds the final MS1 model from the Kaggle CSVs: LogisticRegression (C=0.1)
  with StandardScaler, features `grid_eff, pit_lane, drv_pod_20, team_pod_3, log_prior_starts` plus two "(filled)"
  flags, MICE imputation, trained 1950–2021, Indianapolis 500 excluded, threshold 0.3337.
- It checks itself against the notebook before saving: val PR-AUC 0.711, test PR-AUC 0.709, ROC-AUC 0.934, F1 0.665
  all match; it refuses to save on any mismatch.
- `artifacts/`: `podium_model.joblib` (imputer, model, threshold, metadata), `explainer_data.npz` (SHAP background,
  LIME training matrix), `global_importance.json` (MS1 SHAP findings), `feature_table.csv`, `feature_ranges.json`
  (valid input ranges for the manual form).
- `prediction/podium_model.py` loads the artifacts and scores one row. Example: Norris on pole, Abu Dhabi 2024 = 0.597.
- CSV is used instead of parquet: Windows App Control blocks the pyarrow DLL on this machine.

## 2. Chose the intents

- Compared candidates for the 10th intent in `docs/10th_intent_candidates.pdf` (driver_profile, home_advantage,
  retirements_status, fastest_laps, …) with reasons for and against.
- Chosen: **11 intents** = the 7 table rows + `driver_profile` + `home_advantage` + `podium_prediction` +
  `out_of_scope`.
- `data/intents.json`: each intent's description (used by the LLM classifier) and its 4–5 distinct **question types**
  (53 in total), each with required / optional entities and hop count. The optional lists match what each Cypher
  template accepts.

## 3. Built the labelled data

| File | Content |
|---|---|
| `data/classifier_examples.csv` | 156 phrasings (3 per question type) used to **build** the classifiers |
| `data/labelled_eval.csv` | Set #1: 84 test questions written by us (aliases, near-miss pairs, no-data, missing / ambiguous entities). Not blind |
| `data/labelled_eval2.csv` | Set #2: 109 questions written by gpt-oss-120b, which saw only the intent descriptions. Blind |
| `data/labelled_eval3.csv` | Set #3: 107 questions written by qwen3.8-27b, same protocol, different writer. Blind |

- `data/check_labelled_set.py` checks counts, coverage, that no test question copies an example (word overlap ≤ 0.6),
  and that every gold entity exists in the data.
- `data/generate_eval2.py` generates a blind set (`--model`, `--out`); near-copies of existing questions are dropped.
- Sets #2 and #3 have a `review_note` column. Only three labels are genuinely questionable (C022, C083, C091);
  the other notes are informational (no data, fictional name, missing entity).

## 4. Intent classification (brief 1a)

All code is in `intent/`.

**Shared pieces**
- `lexicon.py` – about 4,000 F1 terms built from the CSVs: driver full names, surnames, first names (weak),
  team names and families, circuits by name / city / country, Grand Prix names, nationalities, nicknames
  ("Checo", "the Bulls"). Longest match first ("Red Bull Ring" beats "Red Bull").
- `text_norm.py` – lower case, accents removed, small typo fixes ("driverz" → "drivers"); a 21k-word English list
  (BERT vocabulary) stops real words from being "corrected". An extra beyond the brief.
- `data/english_words.txt` – that English list, committed so results do not depend on a downloaded model: the
  `vocab.txt` of BERT base uncased (as shipped with `sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0), keeping
  whole alphabetic tokens of 3+ letters (21,361 words), in the vocabulary's frequency order (the line number is the
  word's rank, used for "common word, not a name"). `text_norm.english_rank()` reads it first and falls back to the
  model's `vocab.txt` (same result).
- `scope_guard.py` – decides out of scope **without similarity**: no F1 name or word at all, or a request for data
  the graph does not hold (tyres, weather, sprints, laps led, overtakes, money, car tech, other sports).

**The three classifiers**
- `rule_classifier.py` – patterns in a fixed priority order (prediction → pit stops → home → profile → team changes →
  head-to-head → qualifying → season → one driver → one team → race facts → rephrase).
- `embedding_classifier.py` – five models downloaded to `D:\acl ms3\models\hf` (MiniLM-L6, mpnet-base, bge-small,
  bge-base, e5-base), max or centroid scoring. Names are **masked** first ("Leclerc 2022" → "DRIVER YEAR"), which
  adds 15–25 points. Minimum score and margin are tuned per model by leave-one-out on the build examples only.
- `llm_classifier.py` – labels + descriptions + one example per question type; exactly one label or "rephrase".
  Calls Groq through `llm/groq_client.py`, which rotates over the four keys in `.env` and rests a key on a 429.

**Results** (`intent/evaluate.py`, output in `results/intent/`; "rephrase" is counted as not correct)

| Classifier | Set #1 (ours) | Set #2 (blind) | Set #3 (blind, honest score) |
|---|---|---|---|
| qwen3.8-27b (LLM) | 96% → 98% (coverage rule) | **97%** | **91%** |
| gpt-oss-120b (LLM) | 88% | 91% | 86% |
| gpt-oss-20b (LLM) | 83% | – | 79% |
| allam-2-7b (LLM) | 60% | – | – |
| Rules | 100%* | 75% → 100% after fixes* | 81% |
| Best embedding (masked) | 77% | 84% → 88% after fixes | 76% |

\* not blind: the rules were written or fixed using that set.

- Rules overfit: perfect on wording they were written for, about 80% on new writers' wording.
- Embeddings generalise a bit better but ask to rephrase often and miss fine boundaries.
- **Deployment choice:** scope guard → qwen3.8-27b → rules as fallback when the API fails
  (`session.deployed_classifier()`).
- `try_intent.py` shows rules / embedding / LLM side by side for any question.

## 5. Entity extraction and the session cache (brief 1b)

- `kgdata.py` – reference data from the CSVs (names ↔ IDs, who raced in which season / race, starts per driver),
  used only to resolve and narrow names; answers always come from the graph.
- `entity_extractor.py` – message → slots with graph IDs:
  - drivers (full name, surname, first name, nickname), teams (name, alias, family: "Lotus" 1965 = Lotus-BRM +
    Lotus-Climax + Lotus-Ford, counted together and stated), circuits (name, city, single-circuit country),
    races (name + year, renamed races: 2022 "Brazilian GP" → São Paulo GP), seasons ("2019", "'92", "the 80s",
    "2014 to 2021", "since 2010", "last 5 seasons"), grid slot / pit-lane start for predictions;
  - a name that is both driver and team (Williams, McLaren, Hill, Prost) is decided by team words, the intent or who
    raced in the season asked, else asked ("the team Williams or the driver Jonathan Williams?");
  - **strict ambiguity policy** (as the brief says): several matches → ask, options narrowed by the season / race;
    one left → yes/no confirmation. Settings `CONFIRM_WHEN_NARROWED`, `ASSUME_DOMINANT` switch this if the TA allows.
- `session.py` – one call per message, `Session.handle(text)`:
  1. answers a pending clarifying question ("Michael", "the second one", "yes", "2019");
  2. scope guard (a refusal never clears the cache);
  3. follow-up detection ("And in 2020?", "What about Norris?", "2021?") keeps the cached intent and question type
     and replaces only the slots named; pronouns ("he", "they", "there", "that season") pull cached values;
  4. the filled slots choose the question type inside the intent (driver + season → season stats,
     driver + circuit → record at the circuit, …);
  5. a missing required slot → "I understood: … Which season? (If that's not what you meant, please rephrase the
     whole question.)";
  6. returns intent, question type, Cypher parameters, the cache snapshot for the UI and a trace.
- Tests:
  - `test_session.py` – 79 multi-turn turns, including all of the brief's follow-up examples: all pass except the
    lower-case "messi" turn, which needed the English word list (now committed in `data/english_words.txt`; it
    passes, and the 2020 Turkish GP case now answers directly instead of the "Did you mean Al Pease?" it expects);
  - `eval_entities.py` – entity accuracy against the gold entities: **92.8%** (set #1, strict IDs), 91.5% (set #2),
    79.8% (set #3; approximate, generator-written gold). It passes the **gold intent** to the extractor and counts a
    driver-or-team name the session would ask about as **"asked"** (not wrong). Most remaining misses are
    strict-mode questions (Hamilton, Senna), fictional names or loose gold labels.

**Part 1 fix round** (after a manual test of the app; `Session.handle()` output unchanged)
- Cache: a new question takes from the cache only the slots its question type needs and lacks ("from cache" shows
  only those); a name of a kind the last question did not have, asked with a question word ("How did Williams
  do?"), is a new question; "no, I mean X" / "I meant X" / "not X, Y" is a follow-up that replaces X.
- Clarifications keep the intent and question type chosen before them (a driver-or-team name that turns out to be
  the other side takes the matching type: driver career → team all-time). A bare reply ("the team", "yes") with
  nothing asked → "Could you rephrase the whole question?". Driver-or-team choices are forgotten when the intent
  or season changes; the rules classifier no longer routes an asked name by race-entry count.
- Typos: a fix into a driver / team name is always asked ("how about lewes" → "Lewis Hamilton, Stuart Lewis-Evans or
  Geoff Lees?"); "Assuming …" notes only for nationality / circuit / Grand Prix / country fixes; a warning when the
  English word list is missing. Outside F1 a "Did you mean …?" needs a capitalised word above the level-2 score.
- Countries come from `pycountry` (not a name in the data, not a common word); "Egyptian drivers" / "drivers from
  Egypt" → "no … drivers in my data". "The Merc driver" in 2018 → "Which Mercedes driver: Lewis Hamilton or
  Valtteri Bottas?".
- Two questions in one (second part names something of its own): the first is answered, the second is asked for.
  A GP country + a season is an F1 signal ("Singapore 2019 results"). The LLM prompt reads the data range and each
  table's first season from the graph (pit stops from 2011, qualifying from 1994): a stored topic in a season with
  no rows keeps its label (qwen3.8-27b set #1: 96.4% → 97.6%).
- `evaluate.py`: LLM API errors are counted in `api_errors` and left out of the accuracy.
- The prediction form keeps the grid / pit lane from the chat when the race is not in the data (2025).

## 6. Cypher templates (brief 2)

- The MS2 Aura instance no longer exists (DNS: non-existent domain). The full MS2 graph is in the local
  **Neo4j Desktop** database "anbar" (`bolt://localhost:7687`; start it in Desktop first). Credentials are read from
  `.env` (`NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD`) by `graph/db.py`; the password is never printed.
- `graph/templates.py` – **one template for each of the 44 in-scope question types**:
  - parameters only (no user text in Cypher), MS2 relationship directions, named columns, LIMIT or aggregation;
  - empty match → no row → "the knowledge graph has no data for that" (where zero is the real answer, such as
    "American home wins at the US GP", the template returns 0 instead);
  - MS2 conventions reused: finished = "Finished" or "+N Laps"; non-starters excluded; Indy 500 excluded from home
    records; nationality → home countries passed as a parameter; pit stops over 60 s (red flags) excluded from team
    stop times;
  - brief requirements met: many types with 2+ hops, several with more than one entity, and well over 6 types new
    compared with the five MS2 queries;
  - `ROW_ORDER` describes how each multi-row result is sorted (passed to the LLM).
- `graph/run_templates.py` – every answerable set #1 question end to end (session → template → graph):
  **60 questions, 0 Cypher errors, 0 unexpected empty results**. Spot-checked against known results (Norris 4
  podiums in 2021, Vettel 15 pole starts in 2011, Ocon's 2021 Hungary win, Sainz +17 places at Brazil 2019).

## 7. LLM grounded answers (brief 3)

- Prompt structure taken from Lab 7 (`Description/GUC_573_…pdf`): persona, context block, task rules, few-shot as
  worked turns, Groq settings temperature 0.2 and low, hidden reasoning. FAISS / LangChain were not needed: the graph
  rows are the context.
- `llm/answer.py`:
  - persona "Pit Wall, a Formula 1 statistics assistant";
  - context = question, intent, question type, entities, result rows, scope notes, notes (assumptions, row order);
  - task = use only the context, quote numbers exactly, add no name or count, fixed "no data" sentence, one scope
    sentence, 2–4 sentences;
  - scope notes per question type (Grand Prix points only; pit-stop duration = time in the pit lane; data to 2024 …);
  - 4 few-shot examples from real rows (single figure, comparison, podium list, no data);
  - fallback when the call fails: rows worded directly + "API connection error";
  - every turn logged to `logs/turns.jsonl` (message, intent, entities, template, Cypher, results, prompt, answer,
    model, latency, tokens).
- First comparison (17 set #1 questions, simple checks; `results/llm/answers.csv`, `summary.csv`):

| Model | Zero-shot grounded | Few-shot grounded | Note |
|---|---|---|---|
| gpt-oss-120b | 100% | 100% | ~1 s per answer |
| qwen3.8-27b | 94% | 100% | zero-shot once used outside knowledge ("Ferrari crew") |
| gpt-oss-20b | 88% | 100% | zero-shot once contradicted itself |
| allam-2-7b | 88% | 81% | invents figures; long prompts make it worse |

- **QA evaluation (brief 3 metrics)** – `python llm/compare_models.py` on `data/qa_test_set.csv`:
  - test set: 43 items / 51 turns: 27 blind-set questions (sets #2/#3, kept only if the session finds the gold
    intent, question type and entities, so the template run is the correct one), 4 ambiguous-name and 4 follow-up
    conversations, 4 out-of-scope, 4 empty-result questions; checked by `data/check_labelled_set.py` (part 4);
  - gold = the rows the template returns at evaluation time (no hand-written numbers);
  - metrics per answer: correctness (share of key values found: names in the first 3 rows and the columns the
    question asks about), numbers and names faithful to the context, scope sentence, "no data" exactly when empty,
    refusal (out of scope refused; empty → "no data", nothing invented), latency, tokens;
  - checker rules: number words count as digits, list markers are not numbers, thin spaces normalised; scope = a
    sentence matching the question type's **specific** scope note (the generic "data covers 1950–2024" sentence only
    counts when there is no specific note or no row);
  - temperature 0; answers cached in `results/llm/cache.jsonl` (reruns spend no quota; API errors are excluded from
    every metric and retried);
  - outputs: `answers_qa.csv`, `summary_before.csv`, `summary_after_v1.csv`, `summary_after_v2.csv`,
    `before_after.csv`; `--qualitative` writes `qualitative_sheet.csv` (36 questions, 4 per answerable intent, rater
    columns empty; prediction has no template yet), `--rate` gives mean fluency and Cohen's kappa once it is filled.
- Prompt changes, few-shot only (zero-shot unchanged):
  - v1: every example ends with a sentence from its scope note (the podium and empty examples got the generic one);
  - v2: the podium example replaced by a pit-stop example (2019 Hungarian GP, real rows) ending with the pit-stop
    scope note.
- Few-shot results, before → v1 → v2:

| Model | Correctness | Numbers ok | Names ok | Scope ok | No-data ok | Refusal ok | Grounded |
|---|---|---|---|---|---|---|---|
| qwen3.8-27b | 0.933 → 0.941 → 0.946 | 1.000 → 1.000 → 1.000 | 1.000 → 1.000 → 1.000 | 0.837 → 0.977 → 0.977 | 0.977 → 0.977 → 0.977 | 1.000 → 1.000 → 1.000 | 0.977 → 0.977 → 0.977 |
| gpt-oss-120b | 0.860 → 0.848 → 0.807 | 0.977 → 1.000 → 1.000 | 1.000 → 1.000 → 1.000 | 0.860 → 0.814 → 0.837 | 0.977 → 0.977 → 0.953 | 1.000 → 1.000 → 1.000 | 0.953 → 0.977 → 0.953 |
| gpt-oss-20b | 0.841 → 0.781 → 0.813 | 1.000 → 1.000 → 1.000 | 1.000 → 0.977 → 0.977 | 0.698 → 0.488 → 0.744 | 0.953 → 0.930 → 0.930 | 1.000 → 1.000 → 1.000 | 0.953 → 0.930 → 0.930 |
| allam-2-7b | 0.831 → 0.845 → 0.852 | 0.907 → 0.953 → 0.907 | 0.953 → 0.930 → 0.953 | 0.535 → 0.674 → 0.581 | 0.907 → 0.907 → 0.884 | 0.500 → 0.625 → 0.500 | 0.814 → 0.837 → 0.767 |
| mean | 0.866 → 0.854 → 0.855 | 0.971 → 0.988 → 0.977 | 0.988 → 0.977 → 0.982 | 0.732 → 0.738 → 0.785 | 0.953 → 0.948 → 0.936 | 0.875 → 0.906 → 0.875 | 0.924 → 0.930 → 0.907 |

- Findings:
  - the scope sentence is the weakest few-shot metric in every version; v2 raises it most (mean 0.732 → 0.785), but
    gpt-oss-120b and gpt-oss-20b still mostly copy the generic ending: few-shot answers whose last sentence is the
    generic data-range sentence: 35% before, 69% v1, 55% v2 (gpt-oss-20b 86% in v2);
  - correctness falls for gpt-oss-120b (0.860 → 0.807) and gpt-oss-20b in v1/v2: shorter answers;
  - copied examples remain: gpt-oss-20b Q41 (v1, v2) answers a 2019 Italian GP follow-up with "no data … Oscar
    Piastri's results" (the empty-result example); gpt-oss-120b Q05 (v2) and gpt-oss-20b Q06 (v1, v2) open with the
    empty example's "no data" wording although rows exist; allam-2-7b puts Lando Norris / Carlos Sainz into unrelated
    answers (Q01 all versions, Q41 v2);
  - Q13 ("no data" from every model) is a retrieval gap, not copying: both rows are Verstappen's, Norris-at-Monza is
    missing;
  - few-shot costs ~3× the input tokens of zero-shot (v2 ~1,750–1,900 vs ~560); v2 latency is inflated by rate-limit
    waits during that run.
- **Recommendation:** qwen3.8-27b few-shot (v2 prompt) is the best model on this set (correctness 0.946, all
  faithfulness checks 1.000, scope 0.977); gpt-oss-120b few-shot as the second model in the comparison view.

## 8. Podium prediction explainer (brief 4)

- `prediction/features.py`: `features_for(driver, race, grid, pit_lane, team)` computes the five model inputs from the
  graph with the MS1 functions (`build_driver_race`, `build_table`). It reads races dated strictly before the scored
  race, plus that race's entry list with the finishing order hidden. Each value is marked `user` / `graph` /
  `default`. It also supports a hypothetical driver (driver=None, optional team). A race after 2024 gets a message,
  not a probability. `validate(row, field)` checks the manual form against `feature_ranges.json` and the race's
  field size; `META` gives the label, unit and help for each input. Details: `docs/prediction_features.md`.
- Validation: on all 24,705 cars of `artifacts/feature_table.csv` the graph features match in 100% of rows, in every
  decade; `features_for` row by row matches 155/155 sampled cars (debutants, pit-lane starts, shared drives, all
  decades).
- Grid default: the saved MICE estimate, capped at the field size. It stays within 1–25.5 and follows form (correlation
  with driver form −0.91, against −0.65 for the mean past grid). Error 4.25 against 4.07 grid places, and it exists for
  debutants and hypothetical drivers. pit_lane defaults to 0.
- Saved model loading: the artifacts were saved with scikit-learn 1.6.1; under 1.8 the MICE imputer's inner
  SimpleImputer lacks `_fill_dtype`. `podium_model.load_artifacts` sets it equal to `_fit_dtype`, the same value 1.8's
  `fit` stores. The file is not changed and nothing is refit; the test metrics reproduce exactly (PR-AUC 0.7093,
  ROC-AUC 0.9338, F1 0.6652).
- `prediction/explain.py`: `predict_and_explain(row, field)` gives the probability and class (MS1 threshold 0.334),
  live SHAP and live LIME, both in the exact MS1 setup:
  - SHAP: permutation explainer on the saved 200-row background, max_evals 15, `seed=0` so the same row gets the same
    explanation; base + contributions = probability is asserted;
  - LIME: on the saved training matrix, random_state 42, weights turned to the podium direction;
  - the result also lists the top contributions up and down, and the SHAP–LIME agreement (top-2 match, Spearman).
  `explain(case, model, few_shot)` builds the explanation prompt (one Cypher query for the graph facts):
  - context: inputs with default / filled marks; probability, class, threshold; contributions in percentage points;
    LIME agreement; the MS1 global SHAP findings; pre-race graph facts dated before the race (driver's record at the
    circuit, last 5 finishes, team finish rate over its last 20 cars);
  - rules: no causal wording, invent nothing, 3–5 sentences, say it is a model estimate;
  - 2 few-shot examples from real rows (Hamilton, 2019 Australian GP from P2; Magnussen, 2018 Belgian GP from P14);
  - fallback text plus "API connection error"; every turn is logged to `logs/turns.jsonl`.
- `prediction/evaluate_explanations.py` scores 8 real cases from `data/prediction_cases.csv`: front row, midfield,
  pit lane, debutant, hypothetical, 1957, 2024, no grid; 3 predicted podiums, 5 not. It runs 4 models × zero-/few-shot,
  with the same cache and API rules as section 7. Metrics:
  - fidelity: share of the top-3 SHAP inputs the text mentions;
  - extra_named: the text names an input whose contribution rounds to 0.0 points;
  - numbers_ok, causal wording, length.

  Outputs: `results/prediction/explanations.csv`, `summary.csv`. `llm/compare_models.py --qualitative` builds the
  whole rating sheet in one command: 36 section 3 questions + the 4 cases marked `qualitative`, few-shot, 4 models =
  160 rows. Rater scores already filled in are kept for every answer that has not changed.
- An estimated grid (no grid given) is shown as a whole position, "about 8th", in the explanation prompt and as the grey
  form default (`features_for(...)["shown"]`); the model is scored with the exact estimate (8.1).

| model | mode | fidelity | extra_named | numbers_ok | causal | words | latency s | prompt tok | completion tok |
|---|---|---|---|---|---|---|---|---|---|
| qwen3.8-27b | zero / few | 0.958 / 1.000 | 0.50 / 0.00 | 1.00 / 1.00 | 0.000 / 0.000 | 100 / 90 | 1.13 / 1.09 | 822 / 2163 | 140 / 141 |
| gpt-oss-120b | zero / few | 0.750 / 0.750 | 0.25 / 0.25 | 1.00 / 1.00 | 0.000 / 0.125 | 89 / 98 | 1.00 / 1.08 | 817 / 2016 | 154 / 162 |
| gpt-oss-20b | zero / few | 0.625 / 0.958 | 0.25 / 0.00 | 1.00 / 1.00 | 0.000 / 0.000 | 95 / 97 | 0.94 / 1.01 | 817 / 2016 | 195 / 164 |
| allam-2-7b | zero / few | 0.958 / 1.000 | 1.00 / 1.00 | 0.75 / 0.75 | 0.375 / 0.000 | 265 / 209 | 2.04 / 10.68 | 887 / 2325 | 432 / 401 |

8 cases per cell, 0 API errors.
- Findings: SHAP and LIME agree on the top two inputs in only 1 of 8 cases (rank correlation 0.32–0.96). LIME gives the
  pit-lane input and the missing-data markers sizeable weights where SHAP gives about 0. allam-2-7b lists every input
  and writes too long (9–17 sentences).
- **Recommendation:** qwen3.8-27b few-shot. It has full fidelity, names no input with no effect, all numbers are
  grounded, there is no causal wording, and it writes 4 sentences.

## Pending

The current list of what is left (reports, rating sheet, submission, UI / UX) is in `docs/TODO.md`. Older notes:

- Intent: the "penalty" guard rule (a gap word should not refuse a clear prediction question) and the LLM prompt
  rule "an unknown name is still the same intent", then rerun sets #2 and #3 as "after fixes".
- LLM layer: fill in the qualitative sheets (two raters; `qualitative_sheet_few-shot.xlsx` and `_zero-shot.xlsx`); the generic scope
  ending and the copied empty-result wording in the gpt-oss models (see Findings in section 7).
- Prediction (brief 4): fill in the 16 podium_prediction rows of the qualitative sheet; the chat → form mapping
  (names → ids) is part of the app (brief 5).
- Report write-up: classifier comparison and deployment justification, entity results, LLM comparison.

## How to run

```
# graph must be running in Neo4j Desktop ("anbar"); keys and Neo4j password in Milestone3/.env
python prediction/build_model_artifacts.py          # once: rebuild and verify the MS1 model
python intent/evaluate.py --eval labelled_eval3.csv --best-embeddings [--llm groq --llm-model qwen/qwen3.8-27b]
python intent/test_session.py                       # multi-turn cache tests
python intent/eval_entities.py                      # entity accuracy
python graph/run_templates.py ["a question"]        # end-to-end retrieval
python llm/compare_models.py                        # LLM comparison
python prediction/features.py                       # graph features vs the MS1 table
python prediction/evaluate_explanations.py          # explanation comparison
streamlit run Milestone3/app.py                     # the app (from the repository root)
python llm/compare_models.py --qualitative --modes few-shot   # rating sheet (sections 3 + 4, 160 rows)
python intent/try_intent.py "your question"         # classifiers side by side
```

## Questions for the TA

Asked separately; the most important ones change the code: out-of-scope decision rule, "no data" vs out of scope
for names that do not exist, the strict ambiguity policy (narrowed-to-one and dominant namesakes), whether LangChain
is required, and the default feature values for predictions.
