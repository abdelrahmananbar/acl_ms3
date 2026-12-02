"""Embedding-similarity intent classifier.

The example phrasings of each intent are embedded once. A message goes to the nearest intent by cosine
similarity (score of an intent = best match among its examples, or similarity to the intent centroid).
If the best score is below `min_score`, or within `margin` of the second-best intent, the user is asked
to rephrase. Out of scope is decided by the scope guard, never by similarity alone: if the nearest
intent is out_of_scope but the guard saw a valid F1 question, the user is asked to rephrase.

min_score and margin are tuned per model by leave-one-out on the classifier examples (not on the eval set).
"""
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / "models" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # models are already downloaded to D:
import scope_guard  # noqa: E402
from lexicon import mask_entities  # noqa: E402
from text_norm import normalize  # noqa: E402

# model id -> prefix added to every text (e5 needs "query: " for symmetric similarity)
MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": "",
    "sentence-transformers/all-mpnet-base-v2": "",
    "BAAI/bge-small-en-v1.5": "",
    "BAAI/bge-base-en-v1.5": "",
    "intfloat/e5-base-v2": "query: ",
}


class EmbeddingClassifier:
    def __init__(self, model_name, mode="max", mask=True, min_score=None, margin=None):
        from sentence_transformers import SentenceTransformer
        self.name, self.mode, self.mask, self.prefix = model_name, mode, mask, MODELS.get(model_name, "")
        self.model = SentenceTransformer(model_name, device="cpu")
        self.min_score, self.margin = min_score, margin

    def embed(self, texts):
        texts = [mask_entities(normalize(t)) if self.mask else t for t in texts]
        return self.model.encode([self.prefix + t for t in texts], normalize_embeddings=True, batch_size=32,
                                 show_progress_bar=False)

    def fit(self, texts, intents):
        self.texts, self.y = list(texts), np.array(intents)
        self.labels = sorted(set(intents))
        self.E = self.embed(self.texts)
        return self

    def _intent_scores(self, S, exclude=None):
        """S: (n_msgs, n_examples) cosine matrix -> (n_msgs, n_labels) per-intent scores."""
        out = np.zeros((S.shape[0], len(self.labels)))
        for j, lab in enumerate(self.labels):
            mask = self.y == lab
            if self.mode == "max":
                Sj = S[:, mask].copy()
                if exclude is not None:                      # leave-one-out: hide each example from itself
                    idx = np.where(mask)[0]
                    for r, ex in enumerate(exclude):
                        Sj[r, idx == ex] = -1
                out[:, j] = Sj.max(1)
            else:                                            # centroid
                if exclude is None:
                    c = self.E[mask].mean(0)
                    out[:, j] = self._msgE @ (c / np.linalg.norm(c))
                else:
                    for r, ex in enumerate(exclude):
                        m = mask.copy(); m[ex] = False
                        c = self.E[m].mean(0)
                        out[r, j] = self._msgE[r] @ (c / np.linalg.norm(c))
        return out

    def scores(self, msgs):
        self._msgE = self.embed(msgs)
        return self._intent_scores(self._msgE @ self.E.T)

    def calibrate(self):
        """Leave-one-out on the examples; pick (min_score, margin) maximising correct - wrong (rephrase = 0)."""
        self._msgE = self.E
        P = self._intent_scores(self.E @ self.E.T, exclude=range(len(self.texts)))
        order = np.argsort(-P, 1)
        best, second = P[np.arange(len(P)), order[:, 0]], P[np.arange(len(P)), order[:, 1]]
        correct = np.array(self.labels)[order[:, 0]] == self.y
        best_u, choice = -1e9, (0.0, 0.0)
        for ms in np.quantile(best, np.linspace(0, 0.5, 26)):
            for mg in np.linspace(0, 0.1, 21):
                answered = (best >= ms) & (best - second >= mg)
                u = (answered & correct).sum() - (answered & ~correct).sum()
                if u > best_u:
                    best_u, choice = u, (float(ms), float(mg))
        self.min_score, self.margin = choice
        self.loo_accuracy = float(correct.mean())
        return choice

    def classify_many(self, msgs):
        """[(intent or None, detail, raw top intent before thresholds and guard)] for each message."""
        P = self.scores(msgs)
        out = []
        for msg, p in zip(msgs, P):
            oos, why = scope_guard.check(msg)
            if oos:
                out.append(("out_of_scope", "guard: " + why, "out_of_scope"))
                continue
            o = np.argsort(-p)
            b, s = p[o[0]], p[o[1]]
            top = self.labels[o[0]]
            detail = f"{top}={b:.3f} vs {self.labels[o[1]]}={s:.3f}"
            if b < self.min_score or b - s < self.margin:
                out.append((None, "low confidence: " + detail, top))
            elif top == "out_of_scope":
                out.append((None, "nearest is out_of_scope but guard found an F1 question: " + detail, top))
            else:
                out.append((top, detail, top))
        return out

    def classify(self, msg):
        return self.classify_many([msg])[0]
