"""The shapes (Session 8, Stage 18): the operator's own knowledge conforms, and each fault the exercise names is
reported with the resource and the condition. No test writes to kg/ or the store."""
import pytest
from rdflib import Graph, Literal, Namespace
from rdflib.namespace import RDF, SKOS

from gozo_ferry.config import load_config
from gozo_ferry.graph import GOZO, vessel_iri
from gozo_ferry.intake import SHAPES_PATH, check, knowledge_graph

SH = Namespace("http://www.w3.org/ns/shacl#")
BATCH = "incoming/harbour-link-2025-12.csv"


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture()
def graph(config):
    return knowledge_graph(config)


def test_every_class_that_can_be_wrong_has_a_shape():
    shapes = Graph().parse(SHAPES_PATH, format="turtle")
    targets = set(shapes.objects(None, SH.targetClass))
    assert targets == {GOZO.Cancellation, GOZO.Vessel, GOZO.Port, GOZO.Reason, GOZO.Operator, GOZO.Batch}


def test_the_operators_own_knowledge_conforms(graph):
    assert check(graph) == []


def test_a_cancellation_without_a_reason_is_named(graph):
    one = next(graph.subjects(RDF.type, GOZO.Cancellation))
    graph.remove((one, GOZO.becauseOf, None))
    violations = check(graph)
    assert [(v[1], v[2]) for v in violations] == [
        ("gozo:becauseOf", "A cancellation has exactly one reason from the operator's taxonomy.")]
    assert violations[0][0] in str(one)


def test_a_vessel_with_an_empty_name_is_named(graph):
    graph.set((vessel_iri("ramla"), SKOS.prefLabel, Literal("")))
    assert [v[2] for v in check(graph)] == ["A vessel has one name, at least one character long."]


def test_the_second_operators_batch_fails_on_the_two_faulty_rows(config):
    """Stage 18, as the batch first arrived: no vessel map, nothing accepted from it yet."""
    before = dict(config, operator_reports_path="")
    violations = check(knowledge_graph(before, BATCH, use_map=False))
    assert {v[0].split("/")[-1] for v in violations} == {"unlinked-m-v-dwejra", "ramla"}
    assert ("gozo:onVessel", "A cancellation names exactly one vessel of the fleet.") in [v[1:] for v in violations]
    assert ("gozo:reasonAsReported", "The reason as reported is empty.") in [v[1:] for v in violations]
