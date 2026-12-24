"""The graph route to the operator's notes, and checks of claims about a cancellation (Session 9, Stage 21).

    gozo-graph-retrieve search --query Q [--route hybrid] [--k 3]   the evidence for a question, with the path used
    gozo-graph-retrieve eval [--k 3]                                every route on the six questions
    gozo-graph-retrieve verify --subject S --predicate P --object O a claim: supported, contradicted or unknown

Linking: each run of words in the question is matched against the names the graph already holds for vessels, ports
and reasons (skos:prefLabel, skos:altLabel, skos:hiddenLabel) and against the reviewed vessel names of other
operators (kg/operator_map.csv). The longest match wins. A word that names a reason and a broader reason (staff say
"fog" for both Fog and Visibility) is taken as the narrower one; any other word with two meanings is left unlinked.

Expansion follows one kind of edge only: from a reason up skos:broader (gale warning -> wind -> weather). A vessel
is taken as itself; a port links no notes. The graph route refuses a question with two anchors (a vessel AND a
reason) rather than treat them as "either".

Routes: vector and dense (Stage 20); direct (only notes linked to the entity named, no expansion: the ablation);
graph (with expansion); hybrid (graph when it finds something, otherwise vector).
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd
from rdflib import RDF
from rdflib.namespace import SKOS

from gozo_ferry import retrieval as r
from gozo_ferry.graph import GOZO, open_store

OPERATOR_MAP = Path("kg/operator_map.csv")
ROUTES = r.ROUTES + ("direct", "graph", "hybrid")
LINKED_TYPES = (GOZO.Vessel, GOZO.Port, GOZO.Reason)


def words(value):
    """Lower case, accents and punctuation removed: 'M.V. Ramla' and 'MV Ramla' both become words."""
    value = unicodedata.normalize("NFKD", str(value).casefold())
    return tuple(re.findall(r"[a-z0-9]+", value.encode("ascii", "ignore").decode()))


def rel(node):
    return str(node).removeprefix(str(GOZO))


def broader(g, start, max_depth=4):
    """The reason and every broader reason, each with the path of skos:broader edges that reaches it."""
    paths = {start: []}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if len(paths[node]) >= max_depth:
            continue
        for parent in sorted(g.objects(node, SKOS.broader), key=str):
            if parent not in paths:
                paths[parent] = paths[node] + [[rel(node), "skos:broader", rel(parent)]]
                queue.append(parent)
    return paths


def names(g):
    """Every name the graph holds for a vessel, port or reason, and the reviewed names other operators use."""
    result = defaultdict(set)
    for typ in LINKED_TYPES:
        for node in g.subjects(RDF.type, typ):
            for p in (SKOS.prefLabel, SKOS.altLabel, SKOS.hiddenLabel):
                for label in g.objects(node, p):
                    if words(label):
                        result[words(label)].add(node)
    if OPERATOR_MAP.exists():
        reviewed = pd.read_csv(OPERATOR_MAP, dtype=str, keep_default_na=False)
        for written, vessel in zip(reviewed["vessel_as_reported"], reviewed["vessel"]):
            node = GOZO[f"vessel/{vessel}"]
            if not any(g.objects(node, RDF.type)):
                raise ValueError(f"kg/operator_map.csv maps {written!r} to an unknown vessel {vessel}")
            result[words(written)].add(node)
    return result


def narrowest(g, nodes):
    """Of candidates on one broader chain, the narrowest; None if they are not on one chain."""
    for node in nodes:
        if set(nodes) <= set(broader(g, node)):
            return node
    return None


def link(g, query, mapping):
    tokens = words(query)
    found, i = [], 0
    while i < len(tokens):
        spans = [key for key in mapping if tokens[i:i + len(key)] == key]
        if not spans:
            i += 1
            continue
        key = max(spans, key=len)
        nodes = sorted(mapping[key], key=str)
        entity = nodes[0] if len(nodes) == 1 else narrowest(g, nodes)
        found.append({"mention": " ".join(key), "candidates": [rel(n) for n in nodes],
                      "entity": rel(entity) if entity is not None else None})
        i += len(key)
    return found


def expand(g, node):
    """The entities whose notes may hold evidence, each with the path from the anchor."""
    if (node, RDF.type, GOZO.Reason) in g:
        return broader(g, node)
    if (node, RDF.type, GOZO.Vessel) in g:
        return {node: []}
    return {}


class GraphIndex(r.TextIndex):
    def __init__(self):
        super().__init__()
        self.g = open_store(r.STORE_PATH)
        self.mapping = names(self.g)

    def graph_rank(self, query, k, direct=False):
        mentions = link(self.g, query, self.mapping)
        if any(m["entity"] is None for m in mentions):
            return []  # a word with two unrelated meanings: do not guess
        anchors = {GOZO[m["entity"]] for m in mentions} - set(self.g.subjects(RDF.type, GOZO.Port))
        if len(anchors) != 1:
            return []  # nothing linked, or two anchors: no implicit "either"
        node = next(iter(anchors))
        targets = {node: []} if direct else expand(self.g, node)
        text = {x["id"]: x["score"] for x in self.rank(query, "vector", len(self.ids))}
        results = []
        for doc in self.docs.values():
            paths = [(e, targets[GOZO[e]]) for e in doc["entities"] if GOZO[e] in targets]
            if paths:
                entity, path = min(paths, key=lambda x: (len(x[1]), x[0]))
                results.append({"id": doc["id"], "score": round(1 / (1 + len(path)), 8), "anchor": rel(node),
                                "linked_entity": entity, "path": path})
        # Nearer the anchor first; between notes at the same distance, the one sharing more words with the question.
        return sorted(results, key=lambda x: (-x["score"], -text.get(x["id"], 0), x["id"]))[:k]

    def retrieve(self, query, route="hybrid", k=3):
        if route in r.ROUTES:
            return self.rank(query, route, k)
        if route == "direct":
            return self.graph_rank(query, k, direct=True)
        found = self.graph_rank(query, k)
        if route == "graph":
            return found
        if route != "hybrid":
            raise ValueError(f"Unknown route {route}")
        # Graph first; text only when the graph finds nothing. The two scores mean different things, so they are
        # never added together or compared.
        if found:
            return [dict(x, route_used="graph") for x in found]
        return [dict(x, route_used="vector-fallback") for x in self.rank(query, "vector", k)]

    def evidence(self, query, route="hybrid", k=3):
        return {"kg_release": self.data["kg_release"], "kg_sha256": self.data["kg_sha256"],
                "corpus_version": self.data["corpus_version"], "corpus_sha256": self.data["corpus_sha256"],
                "query": query, "mentions": link(self.g, query, self.mapping), "route": route,
                "evidence": [dict(x, title=self.docs[x["id"]]["title"], text=self.docs[x["id"]]["text"])
                             for x in self.retrieve(query, route, k)]}


CLAIMS = {"reportedBy": GOZO.reportedBy, "becauseOf": GOZO.becauseOf, "onVessel": GOZO.onVessel,
          "departsFrom": GOZO.departsFrom}


def verify(g, subject, predicate, obj):
    """A claim about one cancellation, as IRIs relative to the gozo namespace. Supported when the graph states it,
    or, for becauseOf, when the recorded reason is a narrower kind of the one claimed.

    Contradicted (becauseOf only; decided 16 Dec, see README): the shapes require exactly one reason, so when the
    one recorded reason is neither the claimed reason, nor a narrower kind of it, nor a broader one (the record may
    be less specific than the claim), the claim is false. Everything else stays unknown: the graph is open-world,
    so a missing statement is not a false one."""
    if predicate not in CLAIMS:
        raise ValueError(f"Unsupported predicate; use one of {', '.join(CLAIMS)}")
    s, p, o = GOZO[subject], CLAIMS[predicate], GOZO[obj]
    if (s, RDF.type, GOZO.Cancellation) not in g or not any(g.objects(o, RDF.type)):
        return {"status": "unknown", "evidence": [], "reason": "Unrecognised cancellation or object"}
    if (s, p, o) in g:
        return {"status": "supported", "evidence": [[subject, predicate, obj]]}
    if predicate == "becauseOf":
        recorded = sorted(g.objects(s, p), key=str)
        for reason in recorded:
            path = broader(g, reason).get(o)
            if path is not None:
                return {"status": "supported", "evidence": [[subject, predicate, rel(reason)]] + path,
                        "reason": "The recorded reason is a narrower kind of the one claimed"}
        if len(recorded) == 1 and recorded[0] not in broader(g, o):
            return {"status": "contradicted", "evidence": [[subject, predicate, rel(recorded[0])]],
                    "reason": "A cancellation has exactly one reason (kg/shapes.ttl), and the recorded one is "
                              "neither the claimed reason nor a kind of it"}
    return {"status": "unknown", "evidence": [], "reason": "No statement or path supports it (open world)"}


def main(argv=None):
    p = argparse.ArgumentParser(description="The graph route to the operator's notes, and claim checks.")
    p.add_argument("command", choices=["search", "eval", "verify"])
    p.add_argument("--query", default="")
    p.add_argument("--route", choices=ROUTES, default="hybrid")
    p.add_argument("--k", type=int, choices=range(1, 9), default=3)
    p.add_argument("--subject", default="")
    p.add_argument("--predicate", default="")
    p.add_argument("--object", default="")
    p.add_argument("--json", action="store_true", help="print the full evaluation as JSON")
    a = p.parse_args(argv)
    try:
        idx = GraphIndex()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    if a.command == "eval":
        results = r.evaluate(idx, ROUTES, a.k)
        print(json.dumps(results, indent=2) if a.json else r.summary(results, a.k))
        return 0
    if a.command == "verify":
        out = dict(verify(idx.g, a.subject, a.predicate, a.object), kg_release=idx.data["kg_release"],
                   kg_sha256=idx.data["kg_sha256"])
    else:
        out = idx.evidence(a.query, a.route, a.k)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
