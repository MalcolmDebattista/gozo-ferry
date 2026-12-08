"""The notes index (Session 9, Stage 20): bound to the knowledge release, refused when stale, rebuilt the same way,
and the two text routes scored on the six frozen questions. Every test works on a store and an index in a temporary
folder; kg/build and retrieval/build are never touched."""
import pytest
from rdflib import Graph

from gozo_ferry import retrieval as r
from gozo_ferry.config import load_config
from gozo_ferry.graph import add_knowledge, inputs, save_store


@pytest.fixture()
def index(tmp_path, monkeypatch):
    store = tmp_path / "gozo.nt"
    kg, linked = inputs(load_config())
    save_store(add_knowledge(Graph(), kg, linked), store)
    monkeypatch.setattr(r, "STORE_PATH", store)
    monkeypatch.setattr(r, "INDEX", tmp_path / "index.json")
    r.build_index()
    return r.TextIndex()


def test_the_index_records_the_release_and_both_fingerprints(index):
    assert index.data["kg_release"] == "1.1"
    assert index.data["corpus_version"] == "1.0"
    assert len(index.data["kg_sha256"]) == len(index.data["corpus_sha256"]) == 64
    assert len(index.docs) == 8


def test_text_routes_find_a_note_by_its_words_and_nothing_for_nonsense(index):
    for route in r.ROUTES:
        assert index.retrieve("departure board at the terminal", route, 3)[0]["id"] == "note-passengers"
        assert index.retrieve("xyzzyquux", route, 3) == []


def test_a_changed_store_makes_the_index_stale(index):
    r.STORE_PATH.write_text(r.STORE_PATH.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Stale index"):
        r.TextIndex()


def test_a_changed_note_makes_the_index_stale(index, tmp_path, monkeypatch):
    notes = tmp_path / "documents.yaml"
    notes.write_text(r.DOCS.read_text(encoding="utf-8").replace("force 7", "force 6"), encoding="utf-8")
    monkeypatch.setattr(r, "DOCS", notes)
    with pytest.raises(ValueError, match="Stale index"):
        r.TextIndex()


def test_a_note_linked_to_something_unknown_is_refused(index, tmp_path, monkeypatch):
    notes = tmp_path / "documents.yaml"
    notes.write_text(r.DOCS.read_text(encoding="utf-8").replace("vessel/ramla", "vessel/gaudos"), encoding="utf-8")
    monkeypatch.setattr(r, "DOCS", notes)
    with pytest.raises(ValueError, match="vessel/gaudos"):
        r.build_index()


def test_the_index_rebuilds_byte_for_byte(index):
    first = r.INDEX.read_bytes()
    r.build_index()
    assert r.INDEX.read_bytes() == first


def test_the_text_baselines_on_the_six_questions(index):
    """The Stage 20 numbers recorded in the README. A change to the notes, the questions or the routes that moves
    them must be made on purpose."""
    results = r.evaluate(index, r.ROUTES)
    assert [len(results[route]["rows"]) for route in r.ROUTES] == [6, 6]
    assert (results["vector"]["recall_at_k"], results["dense"]["recall_at_k"]) == (0.5, 0.8)
    # Neither text route can see that a gale warning is a kind of wind: q01 finds no relevant note.
    assert results["vector"]["rows"][0]["rr"] == results["dense"]["rows"][0]["rr"] == 0
