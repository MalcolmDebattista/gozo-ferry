"""Checking a batch from another operator against the shapes, and accepting it (Session 8, Stages 18 and 19).

    gozo-intake validate               check the knowledge graph (kg/ and the log) against kg/shapes.ttl
    gozo-intake validate --batch FILE  the same, with a batch of cancellations added in memory first
    gozo-intake plan --batch FILE      row by row: what each word was linked to, and what would be accepted
    gozo-intake accept --batch FILE    add the batch's new cancellations to data/operator_reports.csv, with where each
                                       came from; only if the result conforms to the shapes. Safe to run again
    gozo-intake source                 every cancellation from another operator in the store: who, which batch, when
    gozo-intake propose --batch FILE   ask a local language model which vessel and reason each row means. It only
                                       proposes: the output is for the person who writes kg/operator_map.csv

validate and plan write nothing. A batch row whose vessel, port or reason cannot be linked is still added in memory,
without that link, so that the shapes can name what is missing instead of the link stopping at the first problem.

Two files decide what is accepted, and a person writes both, through a reviewed pull request:
    kg/operators.yaml     which operators send batches, and each batch: its file and the date it was received
    kg/operator_map.csv   each operator's vessel names, to the vessels of our fleet
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import httpx
import pandas as pd
from pyshacl import validate as shacl_validate
from rdflib import RDF, RDFS, XSD, Graph, Literal, Namespace

from gozo_ferry.config import load_config
from gozo_ferry.graph import (GOZO, STORE_PATH, add_knowledge, batch_iri, inputs, open_store, operator_iri, port_iri,
                              reason_iri, vessel_iri)
from gozo_ferry.knowledge import REPORT_COLUMNS, label_index, load_operator_map
from gozo_ferry.logging_setup import setup_logging

SH = Namespace("http://www.w3.org/ns/shacl#")
SHAPES_PATH = Path("kg/shapes.ttl")
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def load_batch(path):
    """A batch as the operator sent it: every value a string, nothing guessed."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def batch_entry(kg, path):
    """The batch in kg/operators.yaml whose file is this one, or None if nobody has registered it."""
    wanted = Path(path).as_posix()
    return next((dict(b, id=bid) for bid, b in kg.batches.items() if Path(b["file"]).as_posix() == wanted), None)


def tidy_time(text):
    """5:00 and 05:00 are the same departure (as in the log); anything else is kept as written."""
    try:
        hours, minutes = text.strip().split(":")
        return f"{int(hours):02d}:{int(minutes):02d}"
    except ValueError:
        return text.strip()


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "unnamed"


def link_batch(batch, kg, vessel_map=None):
    """Each row with the identifiers its words mean, or None where nothing matches. The vessel is looked up in the
    fleet's own labels first, then in the reviewed map of this operator's names (Stage 19), if one is given."""
    ports, vessels, reasons = label_index(kg.ports), label_index(kg.vessels), label_index(kg.reasons)
    vessel_map = vessel_map or {}
    rows = []
    for raw in batch.to_dict("records"):
        written = raw["vessel"].strip()
        rows.append({
            "date": raw["date"].strip(),
            "time": tidy_time(raw["time"]),
            "vessel_as_reported": raw["vessel"],
            "departure_as_reported": raw["departure"],
            "reason_as_reported": raw["reason"],
            "vessel": vessels.get(written) or vessel_map.get(written),
            "vessel_via": "fleet" if written in vessels else ("map" if written in vessel_map else None),
            "port": ports.get(raw["departure"].strip()),
            "reason": reasons.get(raw["reason"].strip()),
        })
    return rows


def row_key(row):
    """The key of a cancellation (ADR 0001): date, scheduled time, vessel."""
    return f"{row['date']}|{row['time']}|{row['vessel']}"


def row_iri(row):
    """As the key, but an unlinked vessel keeps its own words, so two unlinked rows never share an IRI."""
    vessel = row["vessel"] or f"unlinked-{slug(row['vessel_as_reported'])}"
    return GOZO[f"cancellation/{row['date']}/{row['time'].replace(':', '')}/{vessel}"]


def add_batch(g, rows, entry=None):
    """Add the batch's rows to g as cancellations, with every link that could be made, the words as reported, and,
    for a registered batch, the operator and the batch."""
    for row in rows:
        node = row_iri(row)
        g.add((node, RDF.type, GOZO.Cancellation))
        date = row["date"]
        g.add((node, GOZO.date, Literal(date, datatype=XSD.date) if ISO_DATE.match(date) else Literal(date)))
        g.add((node, GOZO.scheduledTime, Literal(f"{row['time']}:00", datatype=XSD.time)))
        if row["port"]:
            g.add((node, GOZO.departsFrom, port_iri(row["port"])))
        if row["vessel"]:
            g.add((node, GOZO.onVessel, vessel_iri(row["vessel"])))
        if row["reason"]:
            g.add((node, GOZO.becauseOf, reason_iri(row["reason"])))
        g.add((node, GOZO.reasonAsReported, Literal(row["reason_as_reported"].strip())))
        g.add((node, RDFS.comment, Literal(f"{row['departure_as_reported']}; {row['reason_as_reported']}")))
        if entry:
            g.add((node, GOZO.reportedBy, operator_iri(entry["operator"])))
            g.add((node, GOZO.inBatch, batch_iri(entry["id"])))
            g.add((node, GOZO.vesselAsReported, Literal(row["vessel_as_reported"])))
    return g


def check(g, shapes_path=SHAPES_PATH):
    """Validate g against the shapes. Returns the violations as (resource, property, message), sorted."""
    shapes = Graph().parse(shapes_path, format="turtle")
    conforms, results, _ = shacl_validate(g, shacl_graph=shapes, inference="none")
    found = []
    for result in results.subjects(RDF.type, SH.ValidationResult):
        focus = str(results.value(result, SH.focusNode)).replace(str(GOZO), "")
        path = results.value(result, SH.resultPath)
        message = str(results.value(result, SH.resultMessage))
        found.append((focus, g.namespace_manager.normalizeUri(path) if path else "", message))
    return sorted(found)


def batch_context(kg, batch_path, use_map=True):
    """The batch's registry entry (or None) and the vessel map of its operator."""
    entry = batch_entry(kg, batch_path)
    vessel_map = load_operator_map(entry["operator"]) if entry and use_map else {}
    return entry, vessel_map


def knowledge_graph(config, batch_path=None, use_map=True):
    """The knowledge graph built in memory, with the batch added if one is given."""
    kg, linked = inputs(config)
    g = add_knowledge(Graph(), kg, linked)
    if batch_path:
        entry, vessel_map = batch_context(kg, batch_path, use_map)
        add_batch(g, link_batch(load_batch(batch_path), kg, vessel_map), entry)
    return g


def print_report(g, violations):
    if not violations:
        print(f"{len(g)} triples checked: the knowledge conforms to {SHAPES_PATH.as_posix()}")
        return 0
    print(f"{len(g)} triples checked: {len(violations)} violation(s) of {SHAPES_PATH.as_posix()}")
    for focus, path, message in violations:
        print(f"  {focus:<48} {path:<22} {message}")
    return 1


def plan(config, batch_path):
    """Row by row, what each word was linked to and what would happen to the row. Writes nothing."""
    kg, linked = inputs(config)
    entry, vessel_map = batch_context(kg, batch_path)
    if not entry:
        print(f"{batch_path} is not a batch in kg/operators.yaml: register it before it can be accepted.")
        return 1
    print(f"batch {entry['id']} from {kg.operators[entry['operator']]['name']}, received {entry['received']}")
    known, problems = set(linked["key"]), 0
    for row in link_batch(load_batch(batch_path), kg, vessel_map):
        vessel = f"{row['vessel']} (via {row['vessel_via']})" if row["vessel"] else "NOT LINKED"
        reason = row["reason"] or ("EMPTY" if not row["reason_as_reported"].strip() else "NOT LINKED")
        port = row["port"] or "NOT LINKED"
        faulty = not (row["vessel"] and row["reason"] and row["port"])
        problems += faulty
        action = "problem" if faulty else ("already known" if row_key(row) in known else "add")
        print(f"  {row['date']} {row['time']}  {row['vessel_as_reported']!r:<15} -> {vessel:<19} "
              f"{row['reason_as_reported']!r:<16} -> {reason:<14} {port:<9} {action}")
    return 1 if problems else 0


def accept(config, batch_path):
    """Add the batch's new cancellations to the accepted reports, with their source. The whole batch is checked
    first, with the knowledge it would join; if anything does not conform, nothing is written."""
    kg, linked = inputs(config)
    entry, vessel_map = batch_context(kg, batch_path)
    if not entry:
        print(f"Not accepted: {batch_path} is not a batch in kg/operators.yaml.")
        return 1
    g = knowledge_graph(config, batch_path)
    violations = check(g)
    if violations:
        print("Not accepted: the batch would not conform to the shapes. Nothing was written.")
        print_report(g, violations)
        return 1
    known = set(linked["key"])
    rows_in = link_batch(load_batch(batch_path), kg, vessel_map)
    new = [r for r in rows_in if row_key(r) not in known]
    path = Path(config["operator_reports_path"])
    rows = pd.DataFrame([{
        "date": r["date"], "time": r["time"], "vessel": kg.vessels[r["vessel"]]["name"],
        "departure": r["departure_as_reported"], "reason": r["reason_as_reported"], "operator": entry["operator"],
        "batch": entry["id"], "received": entry["received"], "vessel_as_reported": r["vessel_as_reported"],
    } for r in new], columns=REPORT_COLUMNS)
    if new:
        rows.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8", lineterminator="\n")
    print(f"batch {entry['id']}: {len(new)} cancellation(s) accepted, {len(rows_in) - len(new)} already known; "
          f"written to {path.as_posix()}")
    return 0


SOURCES = """
PREFIX gozo: <https://ari3217.example.org/gozo/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT ?c ?operator ?batch ?received ?written WHERE {
  ?c gozo:reportedBy/skos:prefLabel ?operator ;
     gozo:inBatch ?b ;
     gozo:vesselAsReported ?written .
  ?b gozo:received ?received .
  BIND(STRAFTER(STR(?b), "batch/") AS ?batch)
}
ORDER BY ?c
"""


def source():
    """Every cancellation from another operator, read from the store: who reported it, in which batch, and when."""
    if not STORE_PATH.exists():
        print(f"No graph store yet at {STORE_PATH.as_posix()}: run make kg-load first.", file=sys.stderr)
        return 1
    rows = list(open_store().query(SOURCES))
    print(f"{len(rows)} cancellation(s) reported by another operator")
    for r in rows:
        key = str(r["c"]).replace(str(GOZO) + "cancellation/", "")
        print(f"  {key:<28} {str(r['operator']):<22} {str(r['batch']):<26} received {r['received']}  "
              f"vessel written {str(r['written'])!r}")
    return 0


PROMPT = """A ferry operator reported a cancelled crossing. Map it to our identifiers.
Vessel as they wrote it: {vessel!r}
Reason as they wrote it: {reason!r}
Our vessels: {vessels}
Our reasons: {reasons}
Reply with JSON only, in this form: {{"vessel": "<one of our vessels>", "reason": "<one of our reasons>"}}"""


def propose(config, batch_path):
    """For each row, ask the language model which vessel and reason it means, and print where it differs from the
    links the pipeline made. Writes the proposals to a working file beside the batch. Nothing it says is used."""
    kg, _ = inputs(config)
    entry, vessel_map = batch_context(kg, batch_path)
    settings = config.get("llm", {})
    url = os.environ.get("LLM_URL", settings.get("url", "http://localhost:11434"))
    model = os.environ.get("LLM_MODEL", settings.get("model", "llama3.2:3b"))
    out, invalid, differ = [], 0, 0
    print(f"proposals from {model} at {url}")
    for row in link_batch(load_batch(batch_path), kg, vessel_map):
        prompt = PROMPT.format(vessel=row["vessel_as_reported"], reason=row["reason_as_reported"],
                               vessels=sorted(kg.vessels), reasons=sorted(kg.reasons))
        try:
            reply = httpx.post(f"{url}/api/generate", timeout=120, json={
                "model": model, "prompt": prompt, "stream": False, "format": "json"}).json()["response"]
        except httpx.HTTPError as error:
            print(f"The model cannot be reached: {error}", file=sys.stderr)
            return 1
        try:
            proposed = json.loads(reply)
            proposed = proposed if isinstance(proposed, dict) else {}
        except json.JSONDecodeError:
            proposed, invalid = {}, invalid + 1
        line = {"date": row["date"], "time": row["time"], "vessel_as_reported": row["vessel_as_reported"],
                "reason_as_reported": row["reason_as_reported"], "vessel": row["vessel"] or "",
                "reason": row["reason"] or "", "proposed_vessel": str(proposed.get("vessel", "")),
                "proposed_reason": str(proposed.get("reason", "")), "reply": reply.strip()}
        out.append(line)
        for field_name in ("vessel", "reason"):
            if line[f"proposed_{field_name}"] != line[field_name]:
                differ += 1
                print(f"  {row['date']} {row['time']}  {field_name:<6} linked {line[field_name] or '-':<15} "
                      f"proposed {line[f'proposed_{field_name}'] or '-'}")
    path = Path(batch_path).with_suffix(".proposed.csv")
    pd.DataFrame(out).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"{len(out)} rows, {differ} proposed value(s) differ from the links, {invalid} reply(ies) not valid JSON; "
          f"all proposals in {path.as_posix()}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check a batch from another operator, and accept it.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "plan", "accept", "propose"):
        p = sub.add_parser(name)
        p.add_argument("--batch", required=name != "validate", help="a CSV of cancellations from another operator")
    sub.add_parser("source")
    args = parser.parse_args(argv)
    setup_logging(os.environ.get("LOG_LEVEL", "WARNING"))
    config = load_config()
    if args.command == "validate":
        g = knowledge_graph(config, args.batch)
        return print_report(g, check(g))
    if args.command == "plan":
        return plan(config, args.batch)
    if args.command == "accept":
        return accept(config, args.batch)
    if args.command == "propose":
        return propose(config, args.batch)
    return source()


if __name__ == "__main__":
    sys.exit(main())
