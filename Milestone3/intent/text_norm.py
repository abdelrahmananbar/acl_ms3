"""Text normalisation shared by the scope guard and all classifiers: fold accents / case, then fix small typos.

A word of 5+ letters that is not a known word is replaced by the closest known word if they are very similar
("driverz" -> "drivers", "britsh" -> "british", "podiuim" -> "podium"). Known words are the F1 lexicon
(driver / team / circuit / race / nationality names) plus the keywords the rules and the guard use.
Short words are never changed, so "Q3", "P1", "GP" are safe.
"""
import difflib
import re
from functools import lru_cache
from pathlib import Path

from lexicon import fold, lexicon

_EXTRA_VOCAB = set()
COMMON = set("""about after again against average before between career change changed compare could count drive driven
driving every first given happened highest history lowest number other place points races scored season seasons since
their there these think those through times total under which while would years still might maybe never often always
world winning winner winners started starts versus where whose ranking ranked percentage participated""".split())


def add_vocab(words):
    _EXTRA_VOCAB.update(w for w in words if len(w) >= 4)
    _vocab.cache_clear()
    _vocab_list.cache_clear()
    _fix_word.cache_clear()


def words_in_patterns(*patterns):
    """alphabetic words inside regex sources, used to register rule keywords as known words"""
    out = set()
    for p in patterns:
        out.update(re.findall(r"[a-z]{4,}", p if isinstance(p, str) else p.pattern))
    return out


@lru_cache(maxsize=1)
def _vocab():
    import rule_classifier  # noqa: F401  (registers the rule and guard keywords, whoever calls normalize first)
    v = set(COMMON) | _EXTRA_VOCAB
    for term in lexicon():
        v.update(w for w in term.split() if w.isalpha())
    return v


@lru_cache(maxsize=1)
def english_rank():
    """word -> frequency rank (0 = most common) of the whole words of the BERT uncased vocabulary (~21k English words).
    Read from data/english_words.txt (committed; that vocabulary, filtered as below, in its frequency order), else from
    the MiniLM model's vocab.txt. Empty if both are missing."""
    root = Path(__file__).resolve().parents[1]
    hub = root.parent / "models" / "hf" / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2"
    files = [f for f in [root / "data" / "english_words.txt"] if f.exists()] or list(hub.rglob("vocab.txt"))
    if not files:
        return {}
    words = [w for w in files[0].read_text(encoding="utf-8").split() if w.isalpha() and len(w) >= 3]
    return {w: i for i, w in reversed(list(enumerate(words)))}


@lru_cache(maxsize=1)
def english_words():
    """A word found here is a real word and is never 'corrected'."""
    return frozenset(english_rank())


def known_word(w):
    """F1 lexicon word or a keyword of the rules / guard (the typo fixer's vocabulary)."""
    return w in _vocab()


@lru_cache(maxsize=1)
def _vocab_list():
    return sorted(_vocab())


@lru_cache(maxsize=4096)
def _fix_word(w):
    if len(w) < 5 or not w.isalpha() or w in _vocab() or w in english_words():
        return w
    m = difflib.get_close_matches(w, [x for x in _vocab_list() if abs(len(x) - len(w)) <= 2 and x[0] == w[0]], n=1, cutoff=0.84)
    return m[0] if m else w


def corrections(text):
    """[(typed, fixed)] for every word normalize() changes: 'Britsh GP' -> [('Britsh', 'British')]. The fixer is
    unchanged; this only reports what it did, so the assistant can say what it assumed."""
    plain = re.sub("[‐-―−]", "-", text).replace("’", "'")
    out = []
    for m in re.finditer(r"[^\W\d_]+", plain):
        w = fold(m.group(0))
        if re.fullmatch(r"[a-z]+", w) and _fix_word(w) != w:
            fixed = _fix_word(w)
            out.append((m.group(0), fixed.capitalize() if m.group(0)[:1].isupper() else fixed))
    return out


def normalize(text):
    """fold + typo fix; returns lower-case text with the same words, so lexicon / regex matching works on it."""
    t = re.sub("[‐-―−]", "-", fold(text)).replace("’", "'")
    return re.sub(r"[a-z]+", lambda m: _fix_word(m.group(0)), t)
