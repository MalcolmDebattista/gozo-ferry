"""Accepting a batch from another operator (Session 8, Stage 19). Every test writes only to a temporary file:
data/operator_reports.csv, kg/ and the store are never changed."""
import pandas as pd
import pytest

from gozo_ferry.config import load_config
from gozo_ferry.intake import accept, batch_entry, check, knowledge_graph, link_batch, load_batch
from gozo_ferry.knowledge import load_knowledge, load_operator_map

RAW = "incoming/harbour-link-2025-12.csv"
FIXED = "incoming/harbour-link-2025-12-v2.csv"


@pytest.fixture()
def config(tmp_path):
    """The project's settings, with the accepted reports in a new, empty temporary file."""
    return dict(load_config(), operator_reports_path=str(tmp_path / "operator_reports.csv"))


def test_both_batches_are_registered_to_harbour_link():
    kg = load_knowledge()
    assert batch_entry(kg, RAW)["operator"] == batch_entry(kg, FIXED)["operator"] == "harbour-link"
    assert batch_entry(kg, "incoming/nobody.csv") is None


def test_the_map_links_their_spelling_of_dwejra():
    kg = load_knowledge()
    rows = link_batch(load_batch(RAW), kg, load_operator_map("harbour-link"))
    dwejra = next(r for r in rows if r["vessel_as_reported"] == "M.V. Dwejra")
    assert (dwejra["vessel"], dwejra["vessel_via"]) == ("dwejra", "map")


def test_with_the_map_only_the_empty_reason_is_left(config):
    violations = check(knowledge_graph(config, RAW))
    assert {v[0] for v in violations} == {"cancellation/2025-12-10/1530/ramla"}


def test_the_first_batch_is_refused_and_nothing_is_written(config):
    assert accept(config, RAW) == 1
    assert not pd.io.common.file_exists(config["operator_reports_path"])


def test_the_fixed_batch_is_accepted_once_with_its_source(config):
    assert accept(config, FIXED) == 0
    assert accept(config, FIXED) == 0  # a second run adds nothing
    reports = pd.read_csv(config["operator_reports_path"], dtype=str, keep_default_na=False)
    assert len(reports) == 5
    assert set(reports["batch"]) == {"harbour-link-2025-12-v2"}
    assert set(reports["received"]) == {"2026-01-05"}
    dwejra = reports[reports["vessel_as_reported"] == "M.V. Dwejra"].iloc[0]
    assert dwejra["vessel"] == "MV Dwejra"


def test_after_accepting_the_whole_graph_still_conforms(config):
    accept(config, FIXED)
    assert check(knowledge_graph(config)) == []
