# Milestone 3: F1 Graph-RAG assistant

**Report:** [docs/FINAL_REPORT.pdf](docs/FINAL_REPORT.pdf) (PDF) / [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md)
. It covers the architecture, question types, intent and LLM comparison, rating sheet, error
analysis, before / after, improvements, limitations and test sets.

## How to run the app

1. **Requirements:** Python 3.12+ and `python -m pip install -r Milestone3/requirements.txt`.
2. **Start Neo4j** with the Milestone 2 knowledge graph (Neo4j Desktop, database running). The graph schema is
   unchanged from Milestone 2.
3. **Keys and connection** in `Milestone3/.env` (names only; never commit this file):
   - `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, optionally `NEO4J_DATABASE`
     (otherwise `Deliverables/config.txt` with `URI`, `USERNAME`, `PASSWORD`, `DATABASE` is used);
   - `GROQ_API_KEY_1`, `GROQ_API_KEY_2`, ... (or `GROQ_API_KEY`) for the language models. Without a key the app still
     works: answers show the wording taken from the retrieved results and "API connection error".
4. **Run:** `streamlit run Milestone3/app.py` (from the repository root), then open http://localhost:8501.
5. **Reproduce the evaluation:** the commands for every experiment are in [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md), §14.

**Chat view.** Ask a question about World Championship Formula 1 (1950–2024). The conversation, including clarifying
questions ("Which one do you mean?"), stays in one thread. Two language models (chosen in the sidebar, zero- or
few-shot) answer from the same retrieved rows; each answer is labelled with its model id. Under each answer, the
retrieval trace shows the intent and entities, the subgraph behind the rows (drawing, node table, edge table,
relationship statements such as `(Result)-[:BY_DRIVER]->(Driver)`) or just the value for a single aggregate, the
Cypher query with its parameters, and the raw results. The sidebar shows the entity cache, and each follow-up says
which entities it took from it ("from cache: driver = Charles Leclerc" for "And in 2020?").

**Prediction view.** A prediction question in the chat ("Predict Norris at the 2024 Miami Grand Prix from P3") opens
this view with the fields pre-filled from the graph; values the user did not give are marked as defaults. The fields
can also be entered by hand, or loaded for any driver and race. It shows the podium probability, the predicted class
(MS1 threshold), the actual finish when the race is in the data, a SHAP bar chart (LIME in a second tab) and the
language-model explanation. Missing or out-of-range inputs get a message and no probability.

**Refused questions.** Questions outside Formula 1 ("What's the capital of France?") and Formula 1 questions the graph
cannot answer (tyres, weather, sprint races, laps led, overtakes / safety cars / penalties, salaries and other
off-track topics, car technology, other series, live news) get a short refusal and no retrieval trace.
Names that are not in the data get a "not in my data" reply or a "Did you mean ...?" question.

**Pre-race features.** They are computed from the knowledge graph with the same functions that built the Milestone 1
training table, reading only races dated strictly before the scored race. A rate with no previous race is marked
"unknown" and filled by the saved MICE imputer, as in Milestone 1. Details, valid ranges and defaults:
[docs/prediction_features.md](docs/prediction_features.md).
