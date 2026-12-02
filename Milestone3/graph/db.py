"""Neo4j connection for the MS2 knowledge graph.

Credentials: NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD (/ NEO4J_DATABASE) from the environment or Milestone3/.env;
otherwise the MS2 file Deliverables/config.txt (URI= / USERNAME= / PASSWORD= / DATABASE=). Neither file is committed.
The password is never printed or logged.
"""
import os
import time
from functools import lru_cache
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / "Milestone3" / ".env"
CONFIG_FILE = ROOT / "Deliverables" / "config.txt"


def _read_kv(path):
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def settings():
    env = {**_read_kv(ENV_FILE), **os.environ}
    if env.get("NEO4J_URI"):
        return env["NEO4J_URI"], env.get("NEO4J_USERNAME", "neo4j"), env.get("NEO4J_PASSWORD", ""), env.get("NEO4J_DATABASE")
    cfg = _read_kv(CONFIG_FILE)
    if not cfg.get("URI"):
        raise RuntimeError("No Neo4j settings: add NEO4J_URI/NEO4J_USERNAME/NEO4J_PASSWORD to Milestone3/.env")
    return cfg["URI"], cfg.get("USERNAME", "neo4j"), cfg.get("PASSWORD", ""), cfg.get("DATABASE") or None


@lru_cache(maxsize=1)
def driver():
    uri, user, password, _ = settings()
    d = GraphDatabase.driver(uri, auth=(user, password))
    d.verify_connectivity()
    return d


def run(cypher, params):
    """-> (rows as dicts, seconds). Parameters only: user text is never concatenated into Cypher."""
    database = settings()[3]
    t0 = time.perf_counter()
    records = driver().execute_query(cypher, params, database_=database).records
    return [_plain(r.data()) for r in records], round(time.perf_counter() - t0, 3)


def _plain(v):
    """Neo4j dates / durations -> ISO strings, recursively, so rows go straight into prompts, logs and JSON."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_plain(x) for x in v]
    return v.iso_format() if hasattr(v, "iso_format") else v
