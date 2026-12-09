# Milestone 3, Part 3: LLM layer (grounded answers and model comparison)

> **Superseded results.** The numbers in this part come from the first evaluation run (43 items, older code and
> prompt). The final results are in `docs/FINAL_REPORT.md`: the final prompt v6 on the 83-turn set (§5.4–§5.5), the
> five prompt versions on that set (§11.1), the rating sheet (§9) and the error analysis (§10). This part keeps the
> design notes and the first run as history.

The language model turns the rows the Cypher template returned into a short answer. It may use only those rows.
Code: `llm/answer.py` (prompt, call, fallback, log), `llm/groq_client.py` (Groq keys and rate limits),
`llm/compare_models.py` (evaluation), `app.py` (side-by-side chat). Results: `results/llm/`.

## 1. The prompt (brief 3a)

The prompt has the three parts the brief asks for. Persona and task are the system message; the context is the user
message. Settings follow Lab 7: low temperature, and short hidden reasoning for the reasoning models
(`reasoning_effort` low or none, reasoning not returned).

| Part | Content |
|---|---|
| **Persona** | "You are Pit Wall, a Formula 1 statistics assistant. You answer fans' questions about World Championship Formula 1 (1950-2024) using only the facts retrieved for you from a Formula 1 knowledge graph." |
| **Context** | The question, the detected intent and question type, the entities (JSON), the result rows (JSON, with the row count), the **scope notes** of that question type, and **notes** from the session (an assumption made, team names grouped together, how the rows are ordered). |
| **Task** | 1. Use only the context, even if the data looks wrong. 2. Quote every number exactly; compare numbers but compute no new totals, percentages or rankings. 3. Add no name, count, date or record that is not in the results. 4. Empty or insufficient results: reply exactly "The knowledge graph has no data for that." plus one sentence on what was searched. 5. End with one sentence on the scope of the figures. 6. Read rankings in the order the notes give; say when something was assumed or grouped. 7. Conversational but precise: 2 to 4 sentences, plain text. |

**Scope notes.** Each question type has a note on what its figures cover and exclude, for example:
- points are Grand Prix points as stored, without sprints or dropped scores, so totals can differ from the official
  tables;
- pit-stop data covers 2011–2024, and a stop's time is the time in the pit lane, not the stationary time;
- qualifying is recorded from 1994;
- "home" means the country of the driver's nationality.

The general note ("data covers 1950 to the end of 2024") is added to every prompt.

**Few-shot.** The few-shot prompt adds 4 worked turns, built from real graph rows, before the question:
- a single figure (Norris's 2021 podiums);
- a comparison (Leclerc vs Sainz);
- a list (fastest pit stops of the 2019 Hungarian Grand Prix);
- an empty result (Piastri 2025: "no data").

Zero-shot is the same prompt without them.

**Follow-ups.** The session cache of Part 1 fills the missing entities ("And in 2019?" keeps the driver and the race),
so the model always receives a complete context. The model itself sees no chat history and cannot mix up turns.

**API key and failures.**
- **Keys:** they are read from `Milestone3/.env` or environment variables, and `.env` is not in the repository.
  `groq_client.py` rotates over several keys; a rate-limited key rests for at most 60 s.
- **A failed call:**
  - the interface shows only "API connection error";
  - the answer falls back to a direct reading of the rows (`fallback_answer`: "From the knowledge graph: driver:
    …, podiums: 4 …"), so the user still sees the facts;
  - in the app, a failed model's column shows "API connection error" and its own direct reading of the rows; the
    other column is unaffected, and a "Try the models again" button re-asks the failed model(s).

## 2. What the chat compares and what is logged (brief 3b)

**Side by side.** In the sidebar the user picks Model A and Model B from the compared models, and chooses few-shot or
zero-shot. Both answers are shown side by side for the same question and the same rows (retrieval runs once per
turn).

**Log.** Every turn is appended to `logs/turns.jsonl` with these fields:
- the user message, intent, question type and entities;
- the template, Cypher, parameters and results;
- the graph time and the full prompt;
- the model and few-shot flag;
- the answer shown, the raw model answer and any error;
- the latency and the input and output token counts.

## 3. Models compared

Four models on Groq's free tier, from three families and sizes from 7B to 120B:

| Model | Family | Size |
|---|---|---|
| qwen3.8-27b | Qwen (Alibaba) | 27B |
| gpt-oss-120b | OpenAI open-weight | 120B (mixture of experts) |
| gpt-oss-20b | OpenAI open-weight | 20B (mixture of experts) |
| allam-2-7b | ALLaM (SDAIA) | 7B |

All models get the same prompts and the same retrieved rows. Evaluation calls use temperature 0 (the app uses 0.2).

## 4. Test set and metrics

**QA test set** (`data/qa_test_set.csv`, built by `compare_models.py --build-set`): 43 items, 51 turns. The brief asks
for at least 30.

| Category | Items | What is checked |
|---|---|---|
| Single questions | 27 | taken from the blind intent sets #2 and #3 |
| Ambiguous names | 4 conversations (8 turns) | the assistant asks which driver, then answers |
| Follow-ups | 4 conversations (8 turns) | the second turn uses the cache ("And in 2019?") |
| Out of scope | 4 | refused, no model call |
| Empty results | 4 | "no data", nothing invented |

A blind question enters the set only if the session finds its gold intent, question type and entities. So the
template that runs is the correct one, and **the gold facts are the rows it returns at evaluation time**; no number is
typed by hand. All 51 turns take the right action (answer, ask or refuse), so the answers below are judged on
correct retrieval.

**Automatic metrics** (per answer; API errors excluded and counted apart):

| Metric | Meaning |
|---|---|
| Correctness | share of the gold key values found in the answer: the names in the first 3 rows and the values of the columns the question asks about |
| Numbers ok | every number in the answer appears in the context (faithfulness: no extra counts) |
| Names ok | every driver or team name in the answer appears in the context (faithfulness: no extra names) |
| Scope ok | one sentence restates the question type's specific scope note (the general "1950–2024" sentence alone does not count when a specific note exists) |
| No-data ok | says "no data" exactly when the rows are empty |
| Refusal ok | out-of-scope item refused; empty-result item answered "no data" with nothing invented |
| Grounded | numbers ok, names ok and no-data ok together |
| Latency, tokens | mean seconds, input and output tokens per answer |

Answers are cached by (model, mode, prompt), so a rerun spends no quota on unchanged prompts.

## 5. Results

### 5.1 Zero-shot vs few-shot (first run, same models and same rows)

| Model | Mode | Correctness | Numbers ok | Names ok | Scope ok | No-data ok | Grounded | Latency | Input / output tokens |
|---|---|---|---|---|---|---|---|---|---|
| qwen3.8-27b | zero-shot | 0.809 | 1.000 | 1.000 | 0.791 | 0.860 | 0.860 | 1.2 s | 544 / 67 |
| | few-shot | **0.933** | 1.000 | 1.000 | 0.837 | **0.977** | **0.977** | 1.2 s | 1,707 / 61 |
| gpt-oss-120b | zero-shot | 0.800 | 1.000 | 1.000 | 0.907 | 0.953 | 0.953 | 1.1 s | 562 / 108 |
| | few-shot | 0.860 | 0.977 | 1.000 | 0.860 | 0.977 | 0.953 | 1.0 s | 1,600 / 80 |
| gpt-oss-20b | zero-shot | 0.820 | 1.000 | 1.000 | 0.767 | 0.977 | 0.977 | 1.0 s | 562 / 79 |
| | few-shot | 0.841 | 1.000 | 1.000 | 0.698 | 0.953 | 0.953 | 0.9 s | 1,600 / 78 |
| allam-2-7b | zero-shot | 0.872 | 0.791 | 0.884 | 0.814 | 0.953 | 0.721 | 1.3 s | 587 / 129 |
| | few-shot | 0.831 | 0.907 | 0.953 | 0.535 | 0.907 | 0.814 | 15.4 s\* | 1,853 / 89 |

\* allam's few-shot latency includes rate-limit waits.

- **Few-shot helps the stronger models most.**
  - **qwen:** correctness goes from 0.809 to 0.933 and grounded from 0.860 to 0.977. Zero-shot qwen often said "no data"
    when the rows did not look like what the question asked: "the results are sorted by wins rather than podiums",
    "the results show zero wins". The empty-result example taught it that "no data" is only for empty rows.
  - **gpt-oss-120b:** correctness goes from 0.800 to 0.860.
- **Few-shot makes faithfulness better for the smallest model:** allam's numbers ok goes from 0.791 to 0.907 and names
  ok from 0.884 to 0.953. But it is still the only model that adds numbers and names that are not in the rows.
- **Few-shot hurt the scope sentence** for every model except qwen. The worked examples ended with general or
  short scope sentences, and the models copied that ending. On the first run this is **the weakest metric** (few-shot
  mean 0.732), so it is the one we improved (5.2).
- **Cost:** few-shot needs about 3× the input tokens (~1,600–1,900 vs ~560); latency is about the same.

### 5.2 Before and after: fixing the weakest metric

The weakest few-shot metric on the first run was the scope sentence: a mean of 0.732. The answers ended with the
general "data covers 1950–2024" sentence instead of the question's own note. Two prompt changes, few-shot only, each
followed by a rerun on the same items:

- **v1:** every worked example ends with a sentence taken from its own scope note.
- **v2:** the podium example is replaced by a pit-stop example (real rows from the 2019 Hungarian Grand Prix) that
  ends with the pit-stop scope note. It shows a specific note being restated, not the general one.

| Model (few-shot) | Scope ok: before → v1 → v2 | Correctness: before → v1 → v2 | Grounded: before → v1 → v2 |
|---|---|---|---|
| qwen3.8-27b | 0.837 → 0.977 → **0.977** | 0.933 → 0.941 → **0.946** | 0.977 → 0.977 → 0.977 |
| gpt-oss-120b | 0.860 → 0.814 → 0.837 | 0.860 → 0.848 → 0.807 | 0.953 → 0.977 → 0.953 |
| gpt-oss-20b | 0.698 → 0.488 → 0.744 | 0.841 → 0.781 → 0.813 | 0.953 → 0.930 → 0.930 |
| allam-2-7b | 0.535 → 0.674 → 0.581 | 0.831 → 0.845 → 0.852 | 0.814 → 0.837 → 0.767 |
| **mean** | **0.732 → 0.738 → 0.785** | 0.866 → 0.854 → 0.855 | 0.924 → 0.930 → 0.907 |

- **The mean scope score rises from 0.732 to 0.785; qwen improves most (0.837 → 0.977).**
- The gpt-oss models still mostly copy the general ending. Answers ending with the general data-range sentence: 35%
  before, 69% after v1, 55% after v2, and 86% for gpt-oss-20b in v2.
- gpt-oss-120b's correctness drops (0.860 → 0.807), because its answers got shorter and leave out values from the
  second and third rows.

All numbers: `results/llm/summary_before.csv`, `summary_after_v1.csv`, `summary_after_v2.csv` and `before_after.csv`
(`python llm/compare_models.py --compare before,after_v1,after_v2`).

### 5.3 Final comparison (few-shot, v2 prompt)

| Model | Correctness | Numbers ok | Names ok | Scope ok | No-data ok | Refusal ok | Grounded | Input / output tokens |
|---|---|---|---|---|---|---|---|---|
| **qwen3.8-27b** | **0.946** | **1.000** | **1.000** | **0.977** | **0.977** | **1.000** | **0.977** | 1,905 / 80 |
| gpt-oss-120b | 0.807 | 1.000 | 1.000 | 0.837 | 0.953 | 1.000 | 0.953 | 1,756 / 85 |
| gpt-oss-20b | 0.813 | 1.000 | 0.977 | 0.744 | 0.930 | 1.000 | 0.930 | 1,756 / 83 |
| allam-2-7b | 0.852 | 0.907 | 0.953 | 0.581 | 0.884 | 0.500 | 0.767 | 2,066 / 89 |

**Deployed:** qwen3.8-27b few-shot (v2 prompt) is the default Model A. It has the best correctness, and it never
added a number or a name. gpt-oss-120b is the default Model B, the second-best faithful model.

## 6. Error analysis by stage (few-shot v2, 4 models × 43 answers)

| Stage | Failures | Example |
|---|---|---|
| **Intent** | 0 | The set keeps only questions with the right intent; all 51 turns take the right action. Intent errors on unseen wording are reported in Part 1 (set #3: 91.6% for qwen). |
| **Entity** | 0 | As above; namesakes are asked, never guessed (8 ambiguous turns, all asked). |
| **Query** | 1 question, all 4 models | Q13 "best home advantage between Verstappen at Silverstone and Norris at Monza". The template returns only Verstappen's home and away rows: Monza is not Norris's home race, so it has no "home at Monza" row. Every model correctly says "no data" for Norris, but the gold also expects Verstappen's 100% podium rate. A retrieval gap, not a model fault. |
| **Model misread the rows** | 4 | gpt-oss-20b Q01 lists Mercedes (298) and Red Bull (282) before Williams (313), so the ranking order is wrong. gpt-oss-120b Q05 answers "no data" for James Hunt at Brands Hatch although the row exists (0 wins from 3 starts). gpt-oss-20b Q06 does the same. |
| **Copied a worked example** | 3 | gpt-oss-20b Q41 ("And in 2019?" after a Monza question) answers "no data … I searched for Oscar Piastri's results in the 2019 season": the empty-result example copied. allam Q01 answers a constructors' ranking with "Lando Norris' teammate, Carlos Sainz Jr., had 23 wins"; allam Q41 brings in Norris again. |
| **Hallucination** | allam only | Numbers not in the rows (Q13 "2021", Q24 "2007, 2008, 2020, 2021"). Names not in the rows (Q01 Sainz/Norris). For empty results it adds facts (empty-result refusal 0.500). The other three models never added a number. |
| **Incomplete answer** | most of the correctness gap | The answer is correct but leaves out a value from rows 2–3: gpt-oss-120b Q26 gives Barrichello's points but not Button's 85.0; Q41 gives only the winner of the 2019 Italian Grand Prix. |

## 7. Qualitative sheet

The script generates the sheet; the scores are filled in by hand (`python llm/compare_models.py --qualitative`).
- **Contents:** 44 questions, 4 per intent: the 10 answerable intents, plus 4 podium predictions from Part 4. Each
  question has the answers of all 4 models in both prompt modes: 176 rows per mode, 352 in all.
- **Columns per rater (two raters):** fluency 1–5 and a causal-language flag. Words such as "because", "led to" and
  "due to" are highlighted in a `causal_words` column to help the raters.
- **Files:** one workbook per prompt mode, `results/llm/qualitative_sheet_few-shot.xlsx` and
  `results/llm/qualitative_sheet_zero-shot.xlsx` (and a `.csv` of each): an instructions sheet with the rubric, and a
  ratings sheet.
- **Scoring:** `python llm/compare_models.py --rate` gives the mean fluency per model and the agreement between
  the two raters (Cohen's kappa) once the sheet is filled.

**Status (first run):** the rating columns were empty then; both raters have since rated every row (FINAL_REPORT §9).

## 8. Improvements made

**Measured fixes (each with numbers before and after)**

- **The weakest metric, the scope sentence:** the v1 and v2 prompt changes in 5.2. Mean 0.732 → 0.785; qwen
  0.837 → 0.977.
- **"No data" when rows exist (qwen zero-shot):** zero-shot qwen answered "no data" whenever the rows did not look
  like what it expected: "the results are sorted by wins rather than podiums", "the results show zero wins". Few-shot
  prompting, with a worked example of a true empty result, fixes this: no-data accuracy 0.860 → 0.977, correctness
  0.809 → 0.933. This is one reason the deployed prompt is few-shot.
- **Rate limits during evaluation:** answers are cached by (model, mode, prompt), so a run stopped by the daily Groq
  quota continues where it stopped instead of re-asking.
  - **Issue found:** a rate-limited key was rested for the full retry-after time, which can be hours under a daily
    limit, so runs stalled.
  - **Fix:** the client rests a key for at most 60 s and then tries it again. The app benefits from the same fix.

**Measures built into the prompt and the checker**

- **Ranking order:** the session passes the template's ordering as a note ("rows are ordered by podiums,
  descending"), and task rule 6 says to follow it.
- **Grouped team names:** "Brabham" covers Brabham, Brabham-Repco, Brabham-Climax and other entries. The session
  adds "counted together: …" to the notes, and the task asks the model to say so, so the answer does not look like
  an error.
- **The checker measures the model, not its own parsing:**
  - number words count as digits ("four" = 4);
  - list markers ("1.", "2)") are not numbers;
  - thin and no-break spaces inside numbers are removed.
- **API failures:** the app has a time budget per call. When a model fails, the other model's answer is shown in its
  place; when both fail, the direct reading of the rows is shown with "API connection error".

## 9. Remaining limitations

- **The gpt-oss models ignore the specific scope note** about half the time and end with the general sentence. A
  stronger fix would be to append the scope sentence in code instead of asking the model.
- **Copied examples:** the smaller models sometimes reuse wording or names from a worked example (Piastri, Norris,
  Sainz). Choosing examples closest to the question would reduce this.
- **Incomplete answers:** with many rows, the models report the first one or two and drop the rest. That is fine for
  a "who won" question, weaker for a ranking.
- **One retrieval gap** (Q13): a two-driver home-advantage question at a circuit that is not either driver's home race
  has no template that answers it as asked.
- **Not yet covered:**
  - `constructor_profile` (added after the run) had no items in this first run; the 83-turn set and the rating sheet
    now cover it (FINAL_REPORT §8, §9).
  - The qualitative scores were filled in later (FINAL_REPORT §9).
- **The automatic checks are lexical.** They find extra numbers and names, but not a wrong claim made with correct
  numbers ("finished ahead" for "behind"). The rater sheet is there to catch those.

## How to reproduce

```
python llm/compare_models.py --build-set                 # QA test set (needs Neo4j)
python llm/compare_models.py --save after_v2             # all models x zero-/few-shot; answers cached
python llm/compare_models.py --compare before,after_v1,after_v2
python llm/compare_models.py --qualitative               # rating sheet (prints every item)
python llm/compare_models.py --rate                      # once the sheet is filled
streamlit run Milestone3/app.py                          # side-by-side chat (from the repository root)
```
