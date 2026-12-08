"""Retrieving the operator's notes (Session 9, Stage 20): a document snapshot bound to the knowledge release, and two
text-vector baselines.

    gozo-retrieve index                      check the notes and their links, and write retrieval/build/index.json
    gozo-retrieve search --query Q [--route vector|dense] [--k 3]
    gozo-retrieve eval [--k 3]               every route on the six questions of retrieval/questions.yaml

The index records the release and SHA-256 of the graph store and the SHA-256 of the notes it was built from. Every
search first rebuilds that record from the files as they are now; if anything differs, the index is stale and the
search stops, so no answer can come from notes or knowledge older than the release.

The two routes:
    vector  TF-IDF over words and word pairs: a note scores by the words it shares with the question
    dense   the same vectors reduced to a few dimensions (LSA), so notes with related words can match
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import yaml
from rdflib import RDF
from rdflib.namespace import OWL
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from gozo_ferry.graph import GOZO, RELEASE, STORE_PATH, open_store

DOCS = Path("retrieval/documents.yaml")
QUESTIONS = Path("retrieval/questions.yaml")
INDEX = Path("retrieval/build/index.json")
ROUTES = ("vector", "dense")
INDEX_SPEC = "tfidf-word-1-2+lsa-4-v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_yaml(path):
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc


def snapshot():
    """What an index built now would record: the release, the two fingerprints and the notes. Raises if a note is
    malformed or links to something the graph does not have."""
    if not STORE_PATH.exists():
        raise ValueError("No graph store. Run make kg-check first.")
    g = open_store(STORE_PATH)
    versions = list(g.objects(RELEASE, OWL.versionInfo))
    if len(versions) != 1:
        raise ValueError("Expected exactly one knowledge release in the store.")
    corpus = read_yaml(DOCS)
    if not isinstance(corpus, dict) or not isinstance(corpus.get("version"), str):
        raise ValueError("The notes need a string version.")
    docs = corpus.get("documents")
    if not isinstance(docs, list) or not docs:
        raise ValueError("The notes need a non-empty documents list.")
    for d in docs:
        if (not isinstance(d, dict)
                or any(not isinstance(d.get(f), str) or not d[f].strip() for f in ("id", "title", "text", "kind"))
                or not isinstance(d.get("entities"), list)):
            raise ValueError(f"Invalid note: {d!r}")
        for entity in d["entities"]:
            if not isinstance(entity, str) or not any(g.objects(GOZO[entity], RDF.type)):
                raise ValueError(f"Note {d['id']} links to {entity!r}, which is not in the graph")
    ids = [d["id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("Two notes share an ID.")
    return {"kg_release": str(versions[0]), "kg_sha256": sha(STORE_PATH), "corpus_version": corpus["version"],
            "corpus_sha256": sha(DOCS), "index_spec": INDEX_SPEC, "documents": docs}


def build_index():
    data = snapshot()
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


class TextIndex:
    def __init__(self):
        if not INDEX.exists():
            raise ValueError("No index. Run make retrieval-index.")
        self.data = json.loads(INDEX.read_text(encoding="utf-8"))
        if self.data != snapshot():
            raise ValueError("Stale index: the notes or the knowledge changed since it was built. "
                             "Rebuild with make retrieval-index.")
        self.docs = {d["id"]: d for d in self.data["documents"]}
        self.ids = sorted(self.docs)
        texts = [self.docs[i]["title"] + " " + self.docs[i]["text"] for i in self.ids]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", strip_accents="unicode")
        self.matrix = self.vectorizer.fit_transform(texts)
        # Eight notes: four dimensions keeps some room to group related words without keeping every note apart.
        self.svd = TruncatedSVD(n_components=4, random_state=42)
        self.dense = normalize(self.svd.fit_transform(self.matrix))

    def rank(self, query, route="vector", k=3):
        q = self.vectorizer.transform([query])
        if route == "vector":
            scores = (self.matrix @ q.T).toarray().ravel()
        elif route == "dense":
            if q.nnz == 0:
                return []  # no word of the question is in the notes: nothing to place in the reduced space
            scores = self.dense @ normalize(self.svd.transform(q))[0]
        else:
            raise ValueError(f"Unknown route {route}")
        ranked = sorted(zip(self.ids, scores), key=lambda x: (-x[1], x[0]))
        return [{"id": i, "score": round(float(s), 8)} for i, s in ranked if s > 1e-8][:k]

    def retrieve(self, query, route="vector", k=3):
        return self.rank(query, route, k)


def evaluate(index, routes, k=3):
    """Precision, recall and reciprocal rank at k on the answerable questions, and whether each route returns
    nothing for the question no note answers."""
    questions = read_yaml(QUESTIONS)["questions"]
    qids = [q["id"] for q in questions]
    if len(qids) != len(set(qids)) or any(not set(q["relevant"]) <= index.docs.keys() for q in questions):
        raise ValueError("Invalid question IDs or relevance labels.")
    results = {}
    for route in routes:
        rows = []
        for q in questions:
            start = perf_counter()
            got = [r["id"] for r in index.retrieve(q["query"], route, k)]
            elapsed = (perf_counter() - start) * 1000
            gold = set(q["relevant"])
            hits = len(set(got) & gold)
            rr = next((1 / i for i, d in enumerate(got, 1) if d in gold), 0)
            rows.append({"id": q["id"], "returned": got, "gold": sorted(gold), "precision": hits / k,
                         "recall": hits / len(gold) if gold else None, "rr": rr, "ms": round(elapsed, 3)})
        answerable = [r for r in rows if r["gold"]]
        results[route] = {
            "precision_at_k": round(sum(r["precision"] for r in answerable) / len(answerable), 4),
            "recall_at_k": round(sum(r["recall"] for r in answerable) / len(answerable), 4),
            "mrr_at_k": round(sum(r["rr"] for r in answerable) / len(answerable), 4),
            "empty_on_unanswerable": sum(not r["returned"] for r in rows if not r["gold"]),
            "unanswerable_count": sum(not r["gold"] for r in rows),
            "rows": rows}
    return results


def summary(results, k):
    """One line per route, then what each route returned for each question."""
    lines = [f"{'route':<8} P@{k:<5} R@{k:<5} MRR    empty on no-evidence"]
    for route, m in results.items():
        lines.append(f"{route:<8} {m['precision_at_k']:<6.3f} {m['recall_at_k']:<6.3f} {m['mrr_at_k']:<6.3f} "
                     f"{m['empty_on_unanswerable']}/{m['unanswerable_count']}")
    for route, m in results.items():
        lines.append(f"\n{route}:")
        for r in m["rows"]:
            lines.append(f"  {r['id']}  returned {r['returned']}  relevant {r['gold']}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Retrieve the operator's notes.")
    p.add_argument("command", choices=["index", "search", "eval"])
    p.add_argument("--query", default="")
    p.add_argument("--route", choices=ROUTES, default="vector")
    p.add_argument("--k", type=int, choices=range(1, 9), default=3)
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = p.parse_args(argv)
    try:
        if a.command == "index":
            data = build_index()
            print(f"index: knowledge release {data['kg_release']} (store sha256 {data['kg_sha256'][:16]}), notes "
                  f"{data['corpus_version']} (sha256 {data['corpus_sha256'][:16]}), {len(data['documents'])} notes")
            return 0
        idx = TextIndex()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    if a.command == "search":
        print(json.dumps([dict(r, **idx.docs[r["id"]]) for r in idx.retrieve(a.query, a.route, a.k)], indent=2,
                         ensure_ascii=False))
    else:
        results = evaluate(idx, ROUTES, a.k)
        print(json.dumps(results, indent=2) if a.json else summary(results, a.k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
