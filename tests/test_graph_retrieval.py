"""The graph route and the claim checks (Session 9, Stage 21), on a store and an index in a temporary folder."""
import pytest
from rdflib import Graph

from gozo_ferry import graph_retrieval as gr
from gozo_ferry import retrieval as r
from gozo_ferry.config import load_config
from gozo_ferry.graph import add_knowledge, inputs, save_store

HARBOUR_LINK_DWEJRA = "cancellation/2025-12-03/0700/dwejra"  # accepted in Session 8, reason gale warning
LOG_CALYPSO = "cancellation/2025-01-03/1345/calypso"          # from the operator's own log


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    folder = tmp_path_factory.mktemp("retrieval")
    store = folder / "gozo.nt"
    kg, linked = inputs(load_config())
    save_store(add_knowledge(Graph(), kg, linked), store)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(r, "STORE_PATH", store)
        mp.setattr(r, "INDEX", folder / "index.json")
        r.build_index()
        yield gr.GraphIndex()


def test_a_different_spelling_of_a_vessel_links_to_it(index):
    for written in ("What about the M.V. Ramla?", "Is MV Ramla running?", "ramla"):
        assert [m["entity"] for m in gr.link(index.g, written, index.mapping)] == ["vessel/ramla"]
    # Harbour Link's spelling, from the reviewed operator map
    assert gr.link(index.g, "M.V. Dwejra", index.mapping)[0]["entity"] == "vessel/dwejra"


def test_a_word_for_a_reason_and_its_broader_reason_takes_the_narrower(index):
    mention = gr.link(index.g, "Why do sailings stop in fog?", index.mapping)[0]
    assert set(mention["candidates"]) == {"reason/fog", "reason/visibility"}
    assert mention["entity"] == "reason/fog"


def test_the_graph_follows_the_reason_hierarchy_and_records_the_path(index):
    found = index.retrieve("What happens to the crossings when there is a gale warning?", "graph", 3)
    assert [x["id"] for x in found] == ["note-wind", "note-weather"]
    assert found[1]["path"] == [["reason/gale-warning", "skos:broader", "reason/wind"],
                                ["reason/wind", "skos:broader", "reason/weather"]]


def test_without_expansion_the_graph_misses_the_broader_notes(index):
    assert index.retrieve("Why do sailings stop in fog?", "direct", 3) == []


def test_two_anchors_are_not_read_as_either(index):
    assert index.retrieve("Did MV Ramla cancel for a gale warning?", "graph", 3) == []


def test_hybrid_falls_back_to_text_when_the_graph_finds_nothing(index):
    found = index.retrieve("Where can passengers check for news of a cancelled crossing?", "hybrid", 3)
    assert found[0]["id"] == "note-passengers" and found[0]["route_used"] == "vector-fallback"


def test_the_routes_on_the_six_questions(index):
    """The Stage 21 numbers recorded in the README."""
    results = r.evaluate(index, gr.ROUTES)
    recall = {route: results[route]["recall_at_k"] for route in gr.ROUTES}
    assert recall == {"vector": 0.5, "dense": 0.8, "direct": 0.2, "graph": 0.7, "hybrid": 0.9}
    # Only the graph routes return nothing for the question no note answers.
    assert {route: results[route]["empty_on_unanswerable"] for route in gr.ROUTES} == {
        "vector": 0, "dense": 0, "direct": 1, "graph": 1, "hybrid": 0}


def test_a_claim_of_source_is_supported_or_unknown(index):
    assert gr.verify(index.g, HARBOUR_LINK_DWEJRA, "reportedBy", "operator/harbour-link")["status"] == "supported"
    # The log row has no reportedBy at all. In an open world that is unknown, not false.
    assert gr.verify(index.g, LOG_CALYPSO, "reportedBy", "operator/harbour-link")["status"] == "unknown"


def test_a_claim_of_a_broader_weather_reason_is_supported_with_its_path(index):
    result = gr.verify(index.g, HARBOUR_LINK_DWEJRA, "becauseOf", "reason/weather")
    assert result["status"] == "supported"
    assert result["evidence"][0] == [HARBOUR_LINK_DWEJRA, "becauseOf", "reason/gale-warning"]


def test_a_claim_of_another_reason_is_contradicted_by_the_one_recorded(index):
    # Decided 16 Dec: the shapes allow exactly one reason, and gale warning is not a kind of sea.
    result = gr.verify(index.g, HARBOUR_LINK_DWEJRA, "becauseOf", "reason/sea")
    assert result["status"] == "contradicted"
    assert result["evidence"] == [[HARBOUR_LINK_DWEJRA, "becauseOf", "reason/gale-warning"]]


def test_a_claim_narrower_than_the_record_stays_unknown(index):
    # No record in the data has a broad reason, so one is made in a copy: "weather" may have been recorded for wind.
    g = Graph() + index.g
    s, p = gr.GOZO[HARBOUR_LINK_DWEJRA], gr.CLAIMS["becauseOf"]
    g.set((s, p, gr.GOZO["reason/weather"]))
    assert gr.verify(g, HARBOUR_LINK_DWEJRA, "becauseOf", "reason/wind")["status"] == "unknown"
    assert gr.verify(g, HARBOUR_LINK_DWEJRA, "becauseOf", "reason/engine-fault")["status"] == "contradicted"


def test_an_unsupported_predicate_is_refused(index):
    with pytest.raises(ValueError, match="Unsupported predicate"):
        gr.verify(index.g, HARBOUR_LINK_DWEJRA, "inBatch", "batch/harbour-link-2025-12-v2")
