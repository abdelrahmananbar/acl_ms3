"""The nodes and relationships behind a template's result rows: the template's own MATCH clauses and filters (same
parameters), with every pattern returned as a path, in ONE bounded query. At most CAP nodes are kept."""
import re
from collections import Counter

from db import driver, settings
from templates import LISTS_ENTITIES, T, prepare

CAP, PATHS = 40, 300                 # answer subgraph: small enough to read
FULL_CAP, FULL_PATHS = 1000, 6000    # full graph: everything the template matched (up to 1000 nodes)
DETAIL = {"Result": ("positionText", "position", "points", "grid", "laps"), "Qualifying": ("position", "q1", "q2", "q3"),
          "PitStop": ("stop", "lap", "duration"), "Race": ("year", "round", "date")}   # kept for captions and sentences
CLAUSE = re.compile(r"(OPTIONAL MATCH|MATCH)\s+(.*?)(?=\s(?:WHERE|OPTIONAL MATCH|MATCH)\s|$)", re.S)
NAMES = ("forename", "surname", "constructor_name", "circuit_name", "name", "status", "year", "positionText")


AGGREGATE = re.compile(r"\b(?:count|sum|avg|max|min|percentileCont|stDev)\s*\(", re.I)


def graphical(rows, qtype=None):
    """rows that name entities (drivers, teams, races, ...) are graphical; numbers only (a count, an average) are not.
    A template that computes its answer (count / sum / avg / max / min in its own Cypher) returns a value, not nodes and
    edges: the brief (5.3) shows such a result as the value ("a maximum or an average"), not as a drawing. The types in
    LISTS_ENTITIES answer with nodes (a lineup, a debut, a bio) even though they also count, so they are drawn"""
    if qtype in LISTS_ENTITIES:
        return bool(rows)
    if qtype in T and AGGREGATE.search(T[qtype]):
        return False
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
            f"WITH p, reduce(h = 0, n IN nodes(p) | h + size([k IN keys(n) WHERE "        # hit = answer values the
            f"toLower(toString(n[k])) IN $values])) AS hit ORDER BY hit DESC\n"           # path shows (most first)
            f"WITH last(nodes(p)) AS e, collect([p, hit]) AS c UNWIND range(0, size(c) - 1) AS j\n"  # j = rank among
            f"WITH c[j][0] AS p, c[j][1] AS hit, j ORDER BY hit DESC, j\n"                 # paths with the same end
            f"WITH nodes(p)[0] AS s, collect([p, hit, j]) AS g UNWIND range(0, size(g) - 1) AS i\n"  # round-robin
            f"WITH g[i][0] AS p, i ORDER BY i, g[i][2], g[i][1] DESC WITH collect(p) AS ps\n"  # over start nodes
            f"UNWIND ps AS p UNWIND nodes(p) AS n\n"
            f"WITH ps, count(DISTINCT n) AS total RETURN ps[..$paths] AS paths, total")


def label(n):
    p = dict(n)
    key = next((k for k in p if k.endswith("Id")), None)
    lab = next(iter(n.labels))
    return {"id": n.element_id, "label": lab, "key": f"{key}={p[key]}" if key else "",
            "name": " ".join(str(p[k]) for k in NAMES if k in p),
            "detail": {k: str(p[k]) for k in DETAIL.get(lab, ()) if p.get(k) is not None}}


def _values(rows):
    """every name / number / date in the answer rows, lower-case (nested lists and maps included)"""
    out = set()

    def walk(v):
        if isinstance(v, dict):
            [walk(x) for x in v.values()]
        elif isinstance(v, (list, tuple)):
            [walk(x) for x in v]
        elif v is not None and not isinstance(v, bool):
            out.add(str(v).lower())
    walk(rows)
    return out


def _shows(p, values):
    """the answer values a path's nodes carry (a property, or a driver's full name)"""
    texts = set()
    for n in p.nodes:
        props = dict(n)
        texts |= {str(x).lower() for x in props.values()}
        if "forename" in props:
            texts.add(f"{props['forename']} {props.get('surname', '')}".lower())
    return texts & values


def _shows_node(n, values):
    props = dict(n)
    texts = {str(x).lower() for x in props.values()}
    if "forename" in props:
        texts.add(f"{props['forename']} {props.get('surname', '')}".lower())
    return bool(texts & values)


def subgraph(qtype, params, rows=None, cap=CAP, paths=PATHS):
    """-> {"nodes", "edges", "statements", "total", "cypher"} or None when the template starts otherwise.
    rows = the template's result: the paths that show most of the answer are kept first, so a cut subgraph still
    draws the answer (the debut race, the seasons and teams) rather than the first CAP nodes the query returns.
    cap / paths: FULL_CAP / FULL_PATHS give the full graph (every node the template matched, up to FULL_CAP).
    Each node carries "answer": True when it holds a value of the result rows (it is highlighted in the drawing)"""
    q = query(qtype)
    if q is None:
        return None
    values = _values(rows or [])
    recs = driver().execute_query(q, {**prepare(qtype, params), "paths": paths, "values": sorted(values)},
                                  database_=settings()[3]).records
    if not recs:
        return {"nodes": [], "edges": [], "statements": {}, "total": 0, "cypher": q}
    pool = list(recs[0]["paths"])
    shows = [_shows(p, values) for p in pool]
    ids = [{n.element_id for n in p.nodes} for p in pool]
    starts = [p.nodes[0].element_id for p in pool]
    order, covered, drawn = [], set(), set()
    while pool:      # next: the path showing most answer values not yet drawn, then one growing from a drawn node
        i = max(range(len(pool)),   # (a result's race, then its driver: whole rows), then one touching the drawing
                key=lambda j: (len(shows[j] - covered), starts[j] in drawn, bool(ids[j] & drawn)))  # ties: query order
        covered |= shows.pop(i)
        drawn |= ids.pop(i)
        starts.pop(i)
        order.append(pool.pop(i))
    nodes, rels = {}, {}
    for p in order:                                  # whole paths, until the next one would pass CAP nodes
        new = {n.element_id: n for n in p.nodes if n.element_id not in nodes}
        if len(nodes) + len(new) > cap:
            break
        nodes |= new
        rels |= {r.element_id: r for r in p.relationships}
    hits = {n.element_id for p in order for n in p.nodes if _shows_node(n, values)}
    nodes = {k: {**label(n), "answer": k in hits} for k, n in nodes.items()}
    edges = [{"from": nodes[r.start_node.element_id]["name"] or nodes[r.start_node.element_id]["label"],
              "relationship": r.type, "to": nodes[r.end_node.element_id]["name"] or nodes[r.end_node.element_id]["label"],
              "_s": r.start_node.element_id, "_e": r.end_node.element_id} for r in rels.values()]
    statements = Counter(f"({nodes[e['_s']]['label']})-[:{e['relationship']}]->({nodes[e['_e']]['label']})" for e in edges)
    return {"nodes": list(nodes.values()), "edges": edges, "statements": dict(statements), "total": recs[0]["total"],
            "cypher": q}
