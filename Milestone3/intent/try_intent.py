"""Try the intent classifiers on your own questions.

  python try_intent.py "Who won Monza in 2020?" "predict leclerc at monaco 2024"
  python try_intent.py              # interactive: type questions, empty line to quit
  python try_intent.py --llm local  # also ask the local LLM (slower)
"""
import argparse
import sys

import pandas as pd

import rule_classifier
from embedding_classifier import EmbeddingClassifier
from evaluate import DATA
from lexicon import mask_entities

ap = argparse.ArgumentParser()
ap.add_argument("questions", nargs="*")
ap.add_argument("--model", default="BAAI/bge-base-en-v1.5")
ap.add_argument("--mode", default="centroid")
ap.add_argument("--llm", choices=["local", "groq"])
args = ap.parse_args()

ex = pd.read_csv(DATA / "classifier_examples.csv")
emb = EmbeddingClassifier(args.model, mode=args.mode, mask=True).fit(ex["text"], ex["intent"])
emb.calibrate()
llm = None
if args.llm:
    from llm_classifier import LLMClassifier
    llm = LLMClassifier(args.llm, examples=ex)


def show(q):
    print(f"\nQ: {q}\n   masked    : {mask_entities(q)}")
    i, why = rule_classifier.classify(q)
    print(f"   rules     : {i or 'ASK TO REPHRASE':<24} ({why})")
    i, why, _ = emb.classify(q)
    print(f"   embedding : {i or 'ASK TO REPHRASE':<24} ({why})")
    if llm:
        i, why = llm.classify(q)
        print(f"   llm       : {i or 'ASK TO REPHRASE':<24} ({why})")


if args.questions:
    for q in args.questions:
        show(q)
else:
    for line in sys.stdin if not sys.stdin.isatty() else iter(lambda: input("\nquestion> "), ""):
        if line.strip():
            show(line.strip())
