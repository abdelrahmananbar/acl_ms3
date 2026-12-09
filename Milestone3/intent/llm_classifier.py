"""LLM intent classifier: the model gets the intent labels, a short description of each and a few example
phrasings, and must return exactly one label. If it returns anything that is not a label, or "unsure",
the user is asked to rephrase. The scope guard runs first, as for the other classifiers.

Providers:
  local : a Hugging Face model run on CPU from the D: cache (default Qwen/Qwen2.5-1.5B-Instruct)
  groq  : Groq's API (default llama-3.1-8b-instant), round-robin over GROQ_API_KEY_1..3 in Milestone3/.env
"""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / "models" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import scope_guard  # noqa: E402

INTENTS_FILE = Path(__file__).resolve().parent.parent / "data" / "intents.json"
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("llm", "graph")]
from groq_client import GroqError, pool  # noqa: E402  (round-robin over the keys in Milestone3/.env)
from db import run  # noqa: E402
DEFAULT_MODEL = {"local": "Qwen/Qwen2.5-1.5B-Instruct", "groq": "openai/gpt-oss-20b"}
GROQ_MODELS = ["allam-2-7b", "openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
# reasoning models think before answering: keep it short and hidden, and leave room for the thinking tokens
MODEL_PARAMS = {"openai/gpt-oss-20b": {"reasoning_effort": "low", "include_reasoning": False, "max_tokens": 400},
                "openai/gpt-oss-120b": {"reasoning_effort": "low", "include_reasoning": False, "max_tokens": 400},
                "qwen/qwen3.8-27b": {"reasoning_effort": "none", "max_tokens": 20}}


# the data range and the first season of every table linked to the races, read from the graph
COVERAGE = """MATCH (ra:Race) WITH min(ra.year) AS lo, max(ra.year) AS hi
CALL () { MATCH (x)-[:FOR_RACE]->(r:Race) RETURN labels(x)[0] AS table, min(r.year) AS first }
RETURN lo, hi, collect([table, first]) AS cov"""


def build_system_prompt(examples):
    intents = json.loads(INTENTS_FILE.read_text(encoding="utf-8"))["intents"]
    c = run(COVERAGE, {})[0][0]
    cov = ", ".join(f"{re.sub(r'(?<!^)([A-Z])', r' \1', t).lower()} from {y}" for t, y in sorted(c["cov"], key=lambda x: x[1]))
    lines = ["You classify questions sent to a Formula 1 statistics assistant. The assistant answers from a knowledge "
             f"graph of World Championship races {c['lo']}-{c['hi']} (drivers, teams, circuits, races, results, qualifying, "
             "pit stops, finishing status). It has no lap-by-lap data, tyres, weather, sprints, money or news.",
             "", "Labels:"]
    for it in intents:
        lines.append(f"- {it['name']}: {it['description']}")
    lines += ["", "Examples:"]
    # one example per question type (the first phrasing), so every kind of question is shown once
    for _, r in examples.groupby("qtype", sort=False).head(1).iterrows():
        lines.append(f"Q: {r.text}\nA: {r.intent}")
    lines += ["", "Rules: two drivers or two teams compared -> head_to_head (unless it is about pit stops). "
              "Future or hypothetical wording (predict, chances, will, would, if he starts) -> podium_prediction. "
              "A past result of one driver -> driver_performance. "
              f"A topic the graph stores keeps its normal label even for seasons inside {c['lo']}-{c['hi']} where its "
              f"table has no rows ({cov}); the topics it has no data for at all stay out_of_scope.",
              "Answer with exactly one label from the list and nothing else. If you are not sure, answer: unsure"]
    return "\n".join(lines)


class LLMClassifier:
    def __init__(self, provider="local", model=None, examples=None, budget=None):
        self.provider, self.model, self.budget = provider, model or DEFAULT_MODEL[provider], budget
        self.labels = [i["name"] for i in json.loads(INTENTS_FILE.read_text(encoding="utf-8"))["intents"]]
        self.system = build_system_prompt(examples)
        if provider == "local":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            torch.set_num_threads(max(1, os.cpu_count() or 1))
            self.tok = AutoTokenizer.from_pretrained(self.model)
            self.lm = AutoModelForCausalLM.from_pretrained(self.model, torch_dtype=torch.float32)
            self.lm.eval()
        elif provider == "groq":
            try:
                self.pool = pool()
            except GroqError as e:
                raise SystemExit(str(e))

    def _ask(self, question):
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": f"Q: {question}\nA:"}]
        if self.provider == "local":
            import torch
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
            with torch.no_grad():
                out = self.lm.generate(ids, max_new_tokens=8, do_sample=False, pad_token_id=self.tok.eos_token_id)
            return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        params = {"temperature": 0, "max_tokens": 12, **MODEL_PARAMS.get(self.model, {})}
        out = self.pool.chat(self.model, msgs, budget=self.budget, **params)
        self.last_usage = out["usage"]
        return out["content"]

    def classify(self, question):
        """(intent or None, detail). None = ask to rephrase."""
        oos, why = scope_guard.check(question)
        if oos:
            return "out_of_scope", "guard: " + why
        try:
            raw = self._ask(question)
        except Exception as e:                       # API down / bad key: never guess
            return None, f"API connection error ({type(e).__name__})"
        text = raw.strip().lower()
        if re.search(r"\bunsure\b", text):
            return None, f"llm said {raw.strip()!r}: unsure, ask to rephrase"
        found = [lab for lab in self.labels if re.search(r"(?<![a-z_])" + lab + r"(?![a-z_])", text)]
        if len(found) == 1:
            return found[0], f"llm said {raw.strip()!r}"
        return None, f"llm said {raw.strip()[:60]!r}: not exactly one label, ask to rephrase"
