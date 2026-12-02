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
| 4 Prediction explainer | Model saved; live features + SHAP/LIME + explanation prompt not started |
| 5 Streamlit app | Not started |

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
| qwen3.8-27b (LLM) | 96% | **97%** | **91%** |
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
  - a name that is both driver and team (Williams, McLaren, Hill, Prost) goes to the side with more race entries
    unless "at / for / with" says team;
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
  - `test_session.py` – 27 multi-turn turns, including all of the brief's follow-up examples: **all pass**;
  - `eval_entities.py` – entity accuracy against the gold entities: **92.8%** (set #1, strict IDs), 92.1% (set #2),
    81.3% (set #3; approximate, generator-written gold). Most remaining misses are strict-mode questions
    (Hamilton, Senna), fictional names or loose gold labels.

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
- `llm/compare_models.py` – same 17 questions, same rows, 4 models × zero-/few-shot, with automatic checks (numbers
  and names must appear in the context, "no data" exactly when empty, scope sentence, length). Output in
  `results/llm/`.

| Model | Zero-shot grounded | Few-shot grounded | Note |
|---|---|---|---|
| gpt-oss-120b | 100% | 100% | ~1 s per answer |
| qwen3.8-27b | 94% | 100% | zero-shot once used outside knowledge ("Ferrari crew") |
| gpt-oss-20b | 88% | 100% | zero-shot once contradicted itself |
| allam-2-7b | 88% | 81% | invents figures; long prompts make it worse |

- Findings: few-shot helps the mid-size models, not the 7B one; few-shot costs about 3× the prompt tokens but no
  latency; few-shot answers drop the scope sentence more often.
- **Recommendation:** gpt-oss-120b few-shot as the default answer model, qwen3.8-27b few-shot as the second model in
  the comparison view.

## Pending

- Intent: the "penalty" guard rule (a gap word should not refuse a clear prediction question) and the LLM prompt
  rule "an unknown name is still the same intent", then rerun sets #2 and #3 as "after fixes".
- LLM layer: the checker's thin-space false alarm; stronger scope sentence in the few-shot examples; rerun.
- Prediction (brief 4): live pre-race features from the graph, chat → form defaults (shown in grey), manual form with
  ranges, SHAP/LIME per row, explanation prompt with pre-race graph facts dated strictly before the race.
- Streamlit app (brief 5): chat view (two-model comparison, retrieval trace with subgraph drawing, visible cache) and
  prediction view.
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
python intent/try_intent.py "your question"         # classifiers side by side
```

## Questions for the TA

Asked separately; the most important ones change the code: out-of-scope decision rule, "no data" vs out of scope
for names that do not exist, the strict ambiguity policy (narrowed-to-one and dominant namesakes), whether LangChain
is required, and the default feature values for predictions.
