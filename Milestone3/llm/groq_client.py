"""Groq chat client that spreads calls over several API keys (round-robin).

Keys come from Milestone3/.env (or the environment): GROQ_API_KEY_1, GROQ_API_KEY_2, ... and/or GROQ_API_KEY.
Each call starts at the next key in turn. A key that answers 429 (rate limit) is rested for the time Groq asks
(Retry-After) and the call moves on to the next key; a key that answers 401/403 is dropped for the session.
Only when every key is resting does the call wait, once, for the first key to come back.
Keys are never printed: they are shown as key#1, key#2, ...
"""
import itertools
import os
import threading
import time
from pathlib import Path

import requests

URL = "https://api.groq.com/openai/v1/chat/completions"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
MAX_WAIT = 60          # seconds to wait when all keys are rate-limited
APP_BUDGET = 15        # the app's calls give up after this many seconds in all (evaluation scripts pass no budget)


def load_env(path=ENV_FILE):
    """Read KEY=VALUE lines into os.environ without overriding variables that are already set."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def find_keys():
    load_env()
    numbered = sorted((k for k in os.environ if k.startswith("GROQ_API_KEY_")), key=lambda k: int(k.rsplit("_", 1)[1])
                      if k.rsplit("_", 1)[1].isdigit() else 99)
    only = os.environ.get("GROQ_KEYS")                          # e.g. GROQ_KEYS=11,12,13: use only these numbered keys
    if only:
        wanted = {n.strip() for n in only.split(",")}
        return [os.environ[k] for k in numbered if k.rsplit("_", 1)[1] in wanted and os.environ[k]]
    keys = [os.environ[k] for k in numbered] + ([os.environ["GROQ_API_KEY"]] if os.environ.get("GROQ_API_KEY") else [])
    return list(dict.fromkeys(k for k in keys if k))          # drop empties and duplicates, keep order


class GroqError(RuntimeError):
    pass


class GroqPool:
    def __init__(self, keys=None, timeout=30):
        self.keys = keys or find_keys()
        if not self.keys:
            raise GroqError("No Groq key found: fill GROQ_API_KEY_1..3 in Milestone3/.env")
        self.timeout = timeout
        self._next = itertools.cycle(range(len(self.keys)))
        self._rest_until = [0.0] * len(self.keys)
        self._dead = set()
        self._lock = threading.Lock()
        self.calls = [0] * len(self.keys)                       # per-key call count, for the log

    def _order(self):
        with self._lock:
            start = next(self._next)
        n = len(self.keys)
        return [(start + i) % n for i in range(n) if (start + i) % n not in self._dead]

    def chat(self, model, messages, budget=None, **params):
        """One chat completion. Returns {"content", "usage", "key", "latency_s"}. Raises GroqError on failure.
        budget = seconds this call may take in all, waits and timeouts included (None: no limit; 0: no call)."""
        body = {"model": model, "messages": messages, **params}
        last = "every key was resting"
        end = None if budget is None else time.time() + budget
        for attempt in range(2):
            order = self._order()
            if not order:
                raise GroqError("every Groq key was rejected (401/403)")
            for i in order:
                if time.time() < self._rest_until[i]:
                    continue
                if end is not None and time.time() >= end:
                    raise GroqError(f"time budget of {budget}s used up; last: {last}")
                t0 = time.perf_counter()
                try:
                    r = requests.post(URL, json=body, timeout=self.timeout if end is None else min(self.timeout, end - time.time()),
                                      headers={"Authorization": f"Bearer {self.keys[i]}"})
                except requests.RequestException as e:
                    last = f"key#{i + 1}: {type(e).__name__}"
                    continue
                self.calls[i] += 1
                if r.status_code == 200:
                    j = r.json()
                    return {"content": j["choices"][0]["message"]["content"], "usage": j.get("usage", {}),
                            "key": f"key#{i + 1}", "latency_s": round(time.perf_counter() - t0, 3)}
                if r.status_code == 429:
                    wait = float(r.headers.get("retry-after", 5) or 5)
                    # rest at most MAX_WAIT: a long retry-after (per-day limits) would otherwise keep the key out of use
                    # for hours after it has recovered; a key still limited just answers 429 again and rests again
                    self._rest_until[i] = time.time() + min(wait, MAX_WAIT)
                    last = f"key#{i + 1}: rate limited ({wait:.0f}s)"
                elif r.status_code in (401, 403):
                    self._dead.add(i)
                    last = f"key#{i + 1}: rejected ({r.status_code})"
                else:
                    last = f"key#{i + 1}: HTTP {r.status_code} {r.text[:200]}"
                    if r.status_code < 500:                    # bad request / unknown model: other keys won't help
                        raise GroqError(last)
            if attempt == 0:                                     # all keys resting: wait for the first to come back
                alive = [self._rest_until[i] for i in range(len(self.keys)) if i not in self._dead]
                wait = min(MAX_WAIT, max(0.0, min(alive) - time.time())) if alive else 0
                if end is not None and time.time() + wait >= end:     # would outlast the budget: give up now
                    raise GroqError(f"time budget of {budget}s: all keys rate-limited; last: {last}")
                time.sleep(wait)
        raise GroqError(f"all Groq keys failed; last: {last}")


_pool = None


def pool():
    """Shared pool for the whole app (one rotation across intent classification and answer generation)."""
    global _pool
    if _pool is None:
        _pool = GroqPool()
    return _pool


if __name__ == "__main__":                                       # python groq_client.py  -> quick key check
    p = pool()
    print(f"{len(p.keys)} key(s) found")
    for _ in range(len(p.keys)):
        out = p.chat("llama-3.1-8b-instant", [{"role": "user", "content": "Reply with the word ok."}], max_tokens=3, temperature=0)
        print(out["key"], repr(out["content"]), out["usage"].get("total_tokens"), f"{out['latency_s']}s")
