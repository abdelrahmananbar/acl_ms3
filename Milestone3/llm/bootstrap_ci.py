"""Are the before/after differences of the prompt versions larger than chance? (FINAL_REPORT §11.1)

  python llm/bootstrap_ci.py        -> results/llm/bootstrap_ci.csv (no API call; reads answers_qa_<version>_83.csv)

Paired bootstrap: the same test items in both versions; the test items are resampled with replacement 10,000 times
(seed 0) and the mean difference of the paired answers is recomputed each time. The 95% interval is the 2.5th to
97.5th percentile. A difference is "beyond chance" when the interval does not contain 0.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "llm"
B, SEED = 10_000, 0
# (mode, metric, before, after, model part or None for all four models)
CHANGES = [
    ("zero-shot", "correctness", "v2", "v5", None),
    ("zero-shot", "correctness", "v2", "v6", None),
    ("few-shot", "correctness", "v2", "v5", "gpt-oss-120b"),
    ("few-shot", "scope_ok", "original", "v6", "qwen"),
    ("few-shot", "correctness", "v2", "v5", None),
    ("few-shot", "correctness", "v5", "v6", None),
    ("few-shot", "correctness", "original", "v6", None),
    ("few-shot", "scope_ok", "original", "v2", None),
    ("few-shot", "scope_ok", "original", "v6", None),
    ("few-shot", "grounded", "v5", "v6", None),
]


def answers(version, mode, model):
    d = pd.read_csv(OUT / f"answers_qa_{version}_83.csv")
    d = d[(d["mode"] == mode) & d.latency_s.notna()]                  # model answers only
    if model:
        d = d[d.model.str.contains(model, regex=False)]
    return d.set_index(["id", "model"])


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for mode, metric, a, b, model in CHANGES:
        pair = pd.concat([answers(a, mode, model)[metric].astype(float), answers(b, mode, model)[metric].astype(float)],
                         axis=1, keys=["before", "after"]).dropna()
        diff = pair.after - pair.before
        per_item = diff.groupby(level="id").agg(["sum", "size"])        # resample test items, keep their answers
        idx = rng.integers(0, len(per_item), (B, len(per_item)))
        boot = per_item["sum"].values[idx].sum(1) / per_item["size"].values[idx].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"mode": mode, "metric": metric, "before": a, "after": b, "models": model or "all 4",
                     "answers_paired": len(diff), "difference": round(diff.mean(), 3), "ci95_low": round(lo, 3),
                     "ci95_high": round(hi, 3), "beyond_chance": bool(lo > 0 or hi < 0)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "bootstrap_ci.csv", index=False)
    with pd.option_context("display.width", 200):
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
