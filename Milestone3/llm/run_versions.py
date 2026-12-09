"""Rerun every prompt version on the SAME 83-turn QA set and the SAME code, one after the other (before / after).

  python llm/run_versions.py                 -> v2, v5, v6, original, v1 (most important first), then "final"
  python llm/run_versions.py v5 v6           -> only these versions (a quota stop: run the same command again later)
  python llm/run_versions.py --status        -> answers per model and mode for every version, no API call

The versions differ ONLY in llm/answer.py:
  original  v2's rules and context + the worked examples of the first commit (bda267b)
  v1        the original examples, each answer ending with a sentence from its own SCOPE note. v1 was never committed:
            this is a reconstruction (the German Grand Prix ending is the best guess)
  v2        v1 with the German Grand Prix example replaced by the 2019 Hungarian Grand Prix pit stops
  v5        v2 + rule 7 "answer in this order ..." + a LIST line for results with more than one row + the pit-stop
            example naming all 5 rows
  v6        v5 + rule 3 "never count the rows yourself ... never add a fact the results do not state" (the final
            prompt: llm/answer.py as committed)
original, v1 and v2 share the zero-shot prompt (only their examples differ), so they are run few-shot only, except v2.
The files of original, v1, v2 and v5 are kept in results/llm/prompt_versions/; v6 is llm/answer.py itself.

For each version: its answer.py is put in place, rule 3, rule 7 and the LIST line are checked against the version,
compare_models.py --save <version>_83 runs (answers cached by model + mode + prompt, so a rerun spends nothing twice),
and llm/answer.py is restored, also after an error or Ctrl+C. A run with API errors (quota) stops the sequence.
At the end, "final" reruns v6 from the cache (no API call) so results/llm/answers_qa.csv holds the final answers
(read by --qualitative and judge.py).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ANSWER = HERE / "answer.py"
OUT = HERE.parent / "results" / "llm"
FILES = OUT / "prompt_versions"
ORDER = ["v2", "v5", "v6", "original", "v1"]
FEW_ONLY = {"original", "v1"}
EXPECTED_ANSWERS = 75            # 83 turns - 4 out-of-scope refusals - 4 clarifying questions

RULE3_NEW = "Never count the rows yourself"
RULE7_NEW = "Answer in this order: (1) the direct answer"
LIST = "LIST: if these rows answer the question"


def text_of(version, final):
    return final if version == "v6" else (FILES / f"answer_{version}.py.txt").read_bytes()


def check(version, text):
    """rule 3, rule 7 and the LIST line as the version needs them; raises if not"""
    t = text.decode("utf-8")
    want = {"rule 3 (no counting)": version == "v6", "rule 7 (answer order)": version in ("v5", "v6"),
            "LIST line": version in ("v5", "v6")}
    have = {"rule 3 (no counting)": RULE3_NEW in t, "rule 7 (answer order)": RULE7_NEW in t, "LIST line": LIST in t}
    for k in want:
        if want[k] != have[k]:
            raise SystemExit(f"{version}: {k} is {'missing' if want[k] else 'present but must not be'}; stopped")
    print(f"{version}: checked - " + ", ".join(f"{k} {'yes' if have[k] else 'no'}" for k in want), flush=True)


def status(versions):
    rows = []
    for v in versions + ["final"]:
        f = OUT / f"answers_qa_{v}_83.csv" if v != "final" else OUT / "answers_qa_final.csv"
        if not f.exists():
            rows.append({"version": v, "model": "-", "mode": "-", "answers": 0, "api_errors": "-"})
            continue
        d = pd.read_csv(f)
        d = d[d.latency_s.notna() | d.error.notna()]                 # model answers only (not refusals / clarifications)
        for (m, mode), g in d.groupby(["model", "mode"]):
            rows.append({"version": v, "model": m, "mode": mode, "answers": int(g.error.isna().sum()),
                         "api_errors": int(g.error.notna().sum())})
    t = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(t.to_string(index=False))
    done = t[(t.answers == EXPECTED_ANSWERS) & (t.api_errors == 0)]
    print(f"\ncomplete (= {EXPECTED_ANSWERS} answers, 0 API errors): {len(done)} of {len(t)} model x mode rows")


def run(version, label, final):
    text = text_of(version, final)
    check(version, text)
    cmd = [sys.executable, str(HERE / "compare_models.py"), "--save", label]
    if version in FEW_ONLY:
        cmd += ["--modes", "few-shot"]
    print(f"\n=== {label}: {' '.join(cmd[1:])}", flush=True)
    ANSWER.write_bytes(text)
    try:
        code = subprocess.call(cmd, cwd=HERE)
    finally:
        ANSWER.write_bytes(final)                                    # always back to the final prompt
    if code:
        raise SystemExit(f"{label}: compare_models.py stopped with code {code}")
    d = pd.read_csv(OUT / f"answers_qa_{label}.csv")
    errors = int(d.error.notna().sum())
    if errors:
        raise SystemExit(f"{label}: {errors} API error(s), probably the daily quota. Run the same command again "
                         f"later: answers already made come from the cache. Progress: python llm/run_versions.py --status")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("versions", nargs="*", default=ORDER, help=f"any of {', '.join(ORDER)}")
    p.add_argument("--status", action="store_true", help="answers per model and mode for every version; no API call")
    a = p.parse_args()
    if a.status:
        status(ORDER)
        return
    bad = [v for v in a.versions if v not in ORDER]
    if bad:
        raise SystemExit(f"unknown version(s): {', '.join(bad)}; use {', '.join(ORDER)}")
    final = ANSWER.read_bytes()
    try:
        check("v6", final)                # llm/answer.py must be the final prompt before anything is swapped
    except SystemExit as e:
        raise SystemExit(f"{e}\nllm/answer.py is not the final prompt (a run killed mid-way?). Restore it with: "
                         "git checkout Milestone3/llm/answer.py")
    for v in a.versions:
        run(v, f"{v}_83", final)
    if "v6" in a.versions or (OUT / "answers_qa_v6_83.csv").exists():
        print("\n=== final: the v6 answers again, from the cache (answers_qa.csv = the final prompt's answers)")
        check("v6", final)
        code = subprocess.call([sys.executable, str(HERE / "compare_models.py"), "--save", "final"], cwd=HERE)
        if code:
            raise SystemExit(f"final: compare_models.py stopped with code {code}")
    labels = ",".join(f"{v}_83" for v in ["original", "v1", "v2", "v5", "v6"] if (OUT / f"summary_{v}_83.csv").exists())
    print(f"\nside by side: python llm/compare_models.py --compare {labels}")
    status(ORDER)


if __name__ == "__main__":
    main()
