# Milestone 3: TODO

Deadline: **10 December 2026, 23:59**. Items marked **(brief)** are required by the Milestone 3 brief; the rest
improve the system but are optional. Tick an item when it is done.

## 1. Reports (brief section 6)

- [ ] **Rewrite `docs/PART3_REPORT.md` (brief).** It still describes the old 51-turn run. New content: the 83-turn
      test set (single, follow-up, ambiguous, insufficient, out-of-scope, empty), every metric (correctness,
      precision / F1, grounded, scope, no-data, refusals, latency, tokens, cost per correct answer), stability at
      temperature 0.2, the LLM judge and the RAG measures, zero- vs few-shot, the cp_all_time issue → fix →
      before/after and its edge-case set, and the honest caveats.
- [ ] **Read the 94 judge-vs-check disagreements (Part 3)** in `results/llm/judge_vs_checks.csv` and summarise them
      (61 passed by the lexical check but rejected by the judge; 33 the other way round).
- [ ] **Error analysis by stage on the 83-turn run (brief):** group the failures by intent / entity / query / the
      model misread the rows / hallucination, with examples.
- [ ] **System architecture diagram (brief):** preprocessing → retrieval → language model → interface, plus the
      separate prediction path; questions and predictions share one knowledge graph.
- [ ] **Final report (brief):** one document assembled from the part reports: architecture, question-types table
      (intent, entities, one example, the template's result), intent comparison, LLM comparison, rating sheet,
      error analysis, before / after, improvements (with at least one issue → fix example), remaining limitations.
- [ ] `docs/PART1_REPORT.md`: one line on the blind set #3 change (0.813 → 0.822 after the cp_all_time rule; fixed
      after seeing the set, so not a blind gain).
- [ ] Update `docs/PROGRESS.md`, the README (new scripts: `intent/eval_cp_all_time.py`, `llm/judge.py`,
      `prediction/judge_explanations.py`, the app tests) and rebuild the PDFs.

## 2. Team

- [ ] **Rating sheet (brief):** two raters fill in `results/llm/qualitative_sheet.xlsx` (fluency 1–5 and the
      causal-language flag; 176 rows = 44 questions × 4 models). Then `python llm/compare_models.py --rate`.
- [ ] Each member rehearses how one question flows through the whole pipeline (brief: task allocation).

## 3. Submission (brief)

- [ ] Commit the work (now uncommitted on `wahba`); `.env` and `config.txt` stay git-ignored.
- [ ] Create and push the branch **`Milestone3`**; keep the repository private; submit the form.
- [ ] At the evaluation: make the repository public in the first 5 minutes.

## 4. UI / UX enhancements (`app.py`)

Keep the brief's rules while changing the interface: a failed call shows only "API connection error" with the
wording from the retrieved rows; out-of-domain refusals show no retrieval trace; the cache stays visible.
`python test_app.py` must still pass after each change.

**Chat view**

- [ ] Empty state: a short welcome line (data covers 1950–2024) and clickable example questions, one per intent.
- [ ] Clarifying questions with clickable choices ("Michael Schumacher" / "Mick Schumacher" / "Ralf Schumacher")
      instead of typing the answer.
- [ ] Entity cache in the sidebar as a small table (slot, value) instead of raw JSON; highlight the slots the last
      turn carried from the cache.
- [ ] Under each model's answer: latency and tokens in small grey text, so the comparison is visible to the user.
- [ ] Retrieval trace split into tabs (Graph · Cypher and parameters · Rows) instead of one long expander; a
      download button for the rows (CSV).
- [ ] Clear progress while a question runs (classifying → querying the graph → asking the models).

**Prediction view**

- [ ] The probability shown against the threshold (a bar or gauge with the 33.4% line), next to the class.
- [ ] A legend for the input sources: from the graph, default (grey), entered by you, filled by the model.
- [ ] The five inputs on two rows instead of five narrow columns; units and limits under each field.
- [ ] Validation messages next to the field that failed, as well as at the top.
- [ ] A "Back to chat" button that keeps the conversation.
- [ ] A note when SHAP and LIME disagree on the two biggest inputs (the context already says it).

**Both views**

- [ ] Colour-blind-safe colours for the up / down bars (blue / orange) with + / − signs kept on the labels.
- [ ] Check the layout on a narrow window (laptop split screen) and in dark mode.
