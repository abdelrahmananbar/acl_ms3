"""The nodes and relationships behind a template's result rows: the template's own MATCH clauses and filters (same
parameters), with every pattern returned as a path, in ONE bounded query. At most CAP nodes are kept."""
import re
from collections import Counter

from db import driver, settings
from templates import T, prepare

CAP, PATHS = 40, 300
CLAUSE = re.compile(r"(OPTIONAL MATCH|MATCH)\s+(.*?)(?=\s(?:WHERE|OPTIONAL MATCH|MATCH)\s|$)", re.S)
NAMES = ("forename", "surname", "constructor_name", "circuit_name", "name", "status", "year", "positionText")


def graphical(rows):
    """rows that name entities (drivers, teams, races, ...) are graphical; numbers only (a count, an average) are not"""
    return any(isinstance(v, str) for r in rows for v in r.values())


def _patterns(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += (ch in "([{") - (ch in ")]}")
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return out + [cur.strip()]


def query(qtype):
    """the template's leading MATCH / WHERE part with each pattern named as a path; None if it starts otherwise"""
    text = T[qtype].strip()
    head = re.split(r"\n\s*(?:WITH|RETURN|UNWIND|ORDER BY|CALL)\b", text)[0]
    if not head.startswith(("MATCH", "UNWIND")):          # UNWIND [$driver_id, $driver2_id]: the head-to-head ids
        return None
    paths = []

    def name(m):
        parts = _patterns(m.group(2))
        names = [f"p{len(paths) + i}" for i in range(len(parts))]
        paths.extend(names)
        return m.group(1) + " " + ", ".join(f"{p} = {x}" for p, x in zip(names, parts))
    head = CLAUSE.sub(name, head)
    return (f"{head}\nWITH [x IN [{', '.join(paths)}] WHERE x IS NOT NULL] AS ps UNWIND ps AS p\n"
            f"WITH nodes(p)[0] AS s, collect(p) AS g UNWIND range(0, size(g) - 1) AS i\n"   # round-robin over the
            f"WITH g[i] AS p, i ORDER BY i WITH collect(p) AS ps\n"                           # start nodes (A, B, ...)
            f"UNWIND ps AS p UNWIND nodes(p) AS n\n"
            f"WITH ps, count(DISTINCT n) AS total RETURN ps[..$paths] AS paths, total")


def label(n):
    p = dict(n)
    key = next((k for k in p if k.endswith("Id")), None)
    return {"id": n.element_id, "label": next(iter(n.labels)), "key": f"{key}={p[key]}" if key else "",
            "name": " ".join(str(p[k]) for k in NAMES if k in p)}


def subgraph(qtype, params):
    """-> {"nodes", "edges", "statements", "total", "cypher"} or None when the template starts otherwise"""
    q = query(qtype)
    if q is None:
        return None
    recs = driver().execute_query(q, {**prepare(qtype, params), "paths": PATHS}, database_=settings()[3]).records
    if not recs:
        return {"nodes": [], "edges": [], "statements": {}, "total": 0, "cypher": q}
    nodes, rels = {}, {}
    for p in recs[0]["paths"]:                       # whole paths, until the next one would pass CAP nodes
        new = {n.element_id: n for n in p.nodes if n.element_id not in nodes}
        if len(nodes) + len(new) > CAP:
            break
        nodes |= new
        rels |= {r.element_id: r for r in p.relationships}
    nodes = {k: label(n) for k, n in nodes.items()}
    edges = [{"from": nodes[r.start_node.element_id]["name"] or nodes[r.start_node.element_id]["label"],
              "relationship": r.type, "to": nodes[r.end_node.element_id]["name"] or nodes[r.end_node.element_id]["label"],
              "_s": r.start_node.element_id, "_e": r.end_node.element_id} for r in rels.values()]
    statements = Counter(f"({nodes[e['_s']]['label']})-[:{e['relationship']}]->({nodes[e['_e']]['label']})" for e in edges)
    return {"nodes": list(nodes.values()), "edges": edges, "statements": dict(statements), "total": recs[0]["total"],
            "cypher": q}
