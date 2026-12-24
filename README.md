# Gozo Channel ferry model

Predicts the probability that Gozo Channel ferry trips are cancelled tomorrow,
from the forecast daily wind speed. The data records wind in knots; the model is
trained on km/h, using the conversion in `gozo_ferry.features.knots_to_kmh`.

## Requirements

Python 3.12 with the venv module. On Ubuntu:

```bash
sudo apt install python3 python3-venv
```

## Install

Run these from this folder, the one with pyproject.toml:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install -e ".[dev]"
cp env.example .env
```

## Test

```bash
pytest
```

## Train

```bash
gozo-train
```

The model is saved to models/model.joblib. Shared settings (data path, seed,
warning threshold) are in config/config.yaml; settings for your
machine go in .env.

## Run the API

Train first, then:

```bash
uvicorn gozo_ferry.api:app --port 8888
```

Endpoints:

- `GET /health` returns `{"status": "ok"}`.
- `POST /predict` takes tomorrow's forecast wind speed **in knots** and returns
  the probability of cancellations and whether a warning should be issued
  (probability at or above `warning_threshold` in config/config.yaml).

```bash
curl -X POST localhost:8888/predict -H "Content-Type: application/json" -d '{"wind": 30}'
# {"wind":30.0,"probability_cancelled":0.73,"warning":true}
# (0.726 before Stage 12; the model now trains on the 309 days before the holdout)
```

The API converts knots to km/h with the same function used in training, so a
request gives the same probability as the training code (no training-serving skew).

## Run in Docker

```bash
docker build -t gozo-ferry:0.1 .
docker run -d --name gozo-api -p 8888:8888 gozo-ferry:0.1
curl localhost:8888/health
curl -X POST localhost:8888/predict -H "Content-Type: application/json" -d '{"wind": 30}'
time docker stop gozo-api     # should take well under a second
docker rm gozo-api
```

The image trains the model during the build, so it contains its own copy of the
model and of config.yaml. After changing either, rebuild the image; restarting the
container is not enough.

## Store predictions (Stage 10)

`compose.yaml` runs the API (`gozo-ferry:0.2`) next to a Postgres database. Every
prediction is saved to the `predictions` table (see db/init.sql) with the time, the
wind speed **in knots as received**, the probability, whether a warning was issued,
and the model version. Set `DB_PASSWORD` in `.env` first (see env.example).

```bash
docker compose up -d --build
curl -X POST localhost:8888/predict -H "Content-Type: application/json" -d '{"wind": 12}'
curl -X POST localhost:8888/predict -H "Content-Type: application/json" -d '{"wind": 30}'
docker compose exec db psql -U gozo -d gozo -c "SELECT * FROM predictions;"
docker compose down          # add -v to also delete the stored predictions
```

## Monitoring (Stage 11)

The API exposes Prometheus metrics at `GET /metrics`, with the same names as the
shop model so the provided Grafana dashboard works unchanged:

- `predictions_total`: number of predictions served
- `prediction_latency_seconds`: time to answer a prediction request
- `prediction_input`: forecast wind speed **in knots, as received**
  (buckets 5, 10, 15, 20, 25, 30, 35, 40, 50, 60)

The `monitoring/` folder is copied unchanged from the shop project and included
from compose.yaml. Stop the shop services first (`docker compose down` in the shop
folder) so ports 8888, 9090 and 3000 are free.

```bash
docker compose up -d --build          # api (gozo-ferry:0.3), db, prometheus, grafana
python3 monitoring/traffic.py --field wind --mean 12 --sd 5 --duration 300   # ordinary days
python3 monitoring/traffic.py --field wind --mean 22 --sd 6 --duration 300   # stormy winter
```

Open Grafana at http://localhost:3000. During the stormy run, the average input
value jumps from about 12 to about 22 knots, while request rate and latency stay
the same: input drift does not show up in the service metrics.


## The pipeline (Stage 12)

One command runs every check, in order, and stops at the first failure:

```bash
make ci        # = make lint test validate gate build
```

| Target | What it does | Fails when |
|---|---|---|
| `make install` | Installs the pinned requirements and the package with its dev tools | pip fails |
| `make lint` | `ruff` checks the code (rule set pinned in pyproject.toml) | A rule is broken |
| `make test` | `pytest`: unit tests, API tests, range tests and tests of the checks themselves (19) | Any test fails |
| `make validate` | `gozo-validate`: both data files against a pandera schema, then the split | A date, wind or label is invalid, a day repeats, or the holdout overlaps the training data |
| `make gate` | `gozo-gate`: trains on the days before the holdout and scores the frozen holdout | Exit 1: below the threshold; 2: holdout changed; 3: file missing |
| `make build` | Builds `gozo-ferry:<version>` and `gozo-ferry:<version>-<commit>` | The image does not build |
| `make publish` | Pushes both tags (used by CI on main only) | The push is refused |
| `make up` | Starts the services with the version from pyproject.toml | compose fails |
| `make version` | Prints the version (one place: pyproject.toml) | |

`make gate GATE_SPLIT=random` scores a random 20 % of the training window instead, for comparison.

### Data and the frozen holdout

`data/gozo_ferry.csv` holds the 309 days from 1 January to 5 November 2025. `data/holdout.csv` holds the last
eight weeks (56 days from 6 November 2025). It was cut once and is never edited or trained on, and its SHA-256 is
in `config/config.yaml`. `.gitattributes` stops git changing its line endings. Wind is in **knots** in the files,
the schema and the range test; the model still receives km/h through `knots_to_kmh`.

### The quality gate

**Metric: recall on cancelled days, threshold 0.75.** Crossings are cancelled on about one day in ten (16 % of the
holdout), so a model that never warns is already 84 % accurate, and accuracy would hide the error that matters
most: a cancellation with no warning leaves passengers and freight stranded at Ċirkewwa or Mġarr. Recall asks how
many cancelled days got a warning. 0.75 means at least three in four, and `gozo-gate` still prints precision so a
model that simply warns every day is visible.

Result on the frozen holdout: recall **0.889** (8 of 9 cancelled days warned; 95 % interval 0.667 to 1.000),
precision 0.889, accuracy 0.964 against a 0.839 do-nothing baseline: **GATE PASS**. The interval is wide because
the holdout has only 9 cancelled days, so one more missed day moves recall by 11 points.

## Continuous integration (Stage 13)

`.github/workflows/ci.yml` runs on every push and pull request. GitHub starts a fresh Ubuntu machine, installs
Python 3.12 and the project, copies `env.example` to `.env` (placeholders only), and runs the same `make ci`.
A pull request with a bad row goes red at `validate`.

On a push to `main`, and only if every check passed, the workflow logs in to GitHub's registry with the run's own
temporary token and publishes the image it just built and checked:
`ghcr.io/<your-github-name>/gozo-ferry:0.4.0` and `ghcr.io/<your-github-name>/gozo-ferry:0.4.0-<commit>`.

**To release a new version**, change `version` in `pyproject.toml` and push to `main`. The image tag and
`MODEL_VERSION` follow automatically.

To block merges on a red check, add a branch rule for `main` that requires the `ci` check (Settings > Branches).

## Track and register runs (Stage 14)

An MLflow tracking server and model registry runs as the `mlflow` service, on port 5000. It keeps its records in
a second Postgres database, `mlflow`, and the model files in the `mlflow-artifacts` volume. Prometheus and Grafana
now start only when asked (`docker compose --profile monitoring up -d`), to leave memory for MLflow.

```bash
docker compose up -d db mlflow
docker compose exec db createdb -U gozo mlflow   # only if the db volume existed before Stage 14
make register                                   # train, track the run, register it if it passed the gate
make register TRAIN_START=2025-03-01            # another training window ('none' = every day)
gozo-registry show                              # versions, their holdout scores, and aliases
gozo-registry alias champion 2
```

Every `gozo-train` run records in the `gozo_ferry` experiment:

- **params:** seed, the knots-to-km/h factor (1.852), the warning threshold, the training window and its size;
- **metrics:** every metric on the frozen holdout (`holdout_recall`, ...);
- **tags:** the git commit, whether the tree was dirty, the SHA-256 of the data and of the holdout, the gate result,
  and the logged model's URI.

`gozo-registry register` refuses a run that failed the gate or came from uncommitted changes: it stays tracked, but
it is never registered. Open the MLflow UI at http://localhost:5000 (from Windows: forward port 5000, or
`ssh -p 2222 -N -L 5000:localhost:5000 malcolmd@127.0.0.1`).

## Serve the champion and roll back (Stage 15)

The image now holds code only (`APP_VERSION` is the code's version). When the API starts, it loads
`models:/gozo_ferry@champion` from the registry in the background:

- `GET /health`: alive (answers at once);
- `GET /ready`: 503 until a model is loaded, then `{"ready": true, "model_version": "gozo_ferry/2", "app_version": "0.6.0"}`;
- `POST /predict` answers 503 until then, and every prediction, and every row in `predictions`, carries the
  registry version that made it.

```bash
make up                       # db, mlflow, api
curl localhost:8888/ready
make champion V=1             # roll back: move the alias, restart the API (no rebuild)
make champion V=2             # and forward again
```

The model card is `docs/model_card.md`; attach it to a version with `gozo-registry card 2 docs/model_card.md`.

## The knowledge layer (Stages 16 and 17)

`data/gozo_operations_2025.csv` logs 77 cancelled crossings in 2025, as staff on duty wrote them: Mġarr is written
six ways, and none of the 14 reasons says whether it is weather. The knowledge in `kg/` says what the words mean:

| File | What it holds |
|---|---|
| `kg/schema.yaml` | Classes (Port, Vessel, Reason, Term, Cancellation), relationships and their cardinalities; the knowledge version |
| `kg/ports.yaml` | The two ports, each with every spelling the log uses |
| `kg/vessels.yaml` | The fleet |
| `kg/reasons.yaml` | The reasons: weather (wind, sea, visibility), technical, operational |
| `kg/synonyms.yaml` | The words staff use in questions |
| `kg/questions.yaml` | The competency questions, with answers worked out by hand |

The decision and the key of a cancellation (date + scheduled time + vessel) are in `docs/adr/0001-knowledge-layer.md`.

```bash
make profile          # how the log writes each port, reason and vessel
make ask SHOW=--show  # each question through the log alone (keyword) and through the knowledge
make kg-load          # build the RDF store kg/build/gozo.nt; run it twice: same triples, same SHA-256
make kg-count         # triples, classes, properties, release and fingerprint
make kg-ask           # the questions in SPARQL
make kg-check         # what make ci runs: build from nothing, load again, same SHA-256, every answer right
make kg-release       # tag kg-v<version> with the store's fingerprint (tests and kg-check first)
```

## The shapes (Stage 18)

`kg/schema.yaml` says which relationships each thing has and how many. It cannot say that a value must not be empty.
`kg/shapes.ttl` (SHACL) says both: a cancellation has exactly one vessel of the fleet, one date, one departure port
and one reason from the taxonomy, and a reason that another operator reports must not be empty. Vessels, ports and
reasons each need a name. `make kg-validate` checks every resource against the shapes, and runs in `make ci` after
`make kg-check`.

A batch of cancellations from another operator is checked the same way, added in memory first; nothing in `kg/` or
the store changes:

```bash
make kg-validate                                          # the operator's own knowledge: conforms
make kg-validate BATCH=incoming/harbour-link-2025-12.csv  # the batch: names each faulty row and the condition
```

The shapes check the form of the data, not whether it is true: a well-formed row naming a real vessel of the fleet
conforms even if the reporting operator never ran that vessel.

## Accepting a batch from another operator (Stage 19)

Harbour Link Ferries sends cancellations as CSV batches. Two files, each changed only through a reviewed pull
request, decide what is accepted:

- `kg/operators.yaml`: each operator, and each batch it sent, with its file and the date it was received;
- `kg/operator_map.csv`: each operator's vessel names, to the vessels of our fleet (Harbour Link writes `M.V. Dwejra`).

```bash
make kg-plan   BATCH=incoming/harbour-link-2025-12-v2.csv  # row by row: vessel, reason, port, add or already known
make kg-accept BATCH=incoming/harbour-link-2025-12-v2.csv  # writes data/operator_reports.csv; safe to run again
make kg-check                                              # rebuilds the store: release 1.1, 767 triples
make kg-source                                             # every cancellation another operator reported, and when
```

`kg-accept` checks the whole graph, with the batch in it, against the shapes, and writes nothing if anything fails.
The first batch, `harbour-link-2025-12.csv`, was refused: one row had no reason. Harbour Link sent `-v2`, which was
accepted. Each accepted cancellation records the operator, the batch, the date received and the vessel as they wrote
it. The questions now count the log and the accepted reports: 82 cancellations, so the expected answers in
`kg/questions.yaml` are 36, 64, MV Ramla and 5.

`make kg-propose BATCH=...` asks a local language model (Ollama, the `llm` block of `config/config.yaml`) which
vessel and reason each row means. It only proposes, into `incoming/*.proposed.csv`, which git ignores: a person
writes the map, and `make ci` never calls the model.

## Retrieving the operator's notes (Stages 20 and 21)

`retrieval/documents.yaml` holds eight short operational notes of a **fictional** operator, written for the
Session 9 practice exercise. They are not real Gozo Channel policies: do not publish them or read them as ferry
advice. Seven notes link to a reason or a vessel of the graph; the passenger-information note links to nothing.
`retrieval/questions.yaml` holds six staff questions with the notes that answer each, written before the routes
(another student still has to review these labels).

```bash
make retrieval-index                         # after kg-check and kg-validate: retrieval/build/index.json
make retrieval-eval                          # every route on the six questions, k = 3
make retrieve Q="What happens when there is a gale warning?" R=hybrid
make retrieval-verify S=cancellation/2025-12-03/0700/dwejra P=becauseOf O=reason/weather
```

The index records knowledge release 1.1, the store's SHA-256 (`97b1a1d448ff33c9…`) and the notes' SHA-256
(`a9b5dc74e69b53d0…`). A search rebuilds that record from the files first: change one note, or the store, and the
search stops with "Stale index" until `make retrieval-index` is run again.

Routes, and recall at 3 on the five answerable questions (the sixth has no evidence):

| Route | What it does | Recall@3 | Nothing for the no-evidence question |
|---|---|---|---|
| vector | TF-IDF words and word pairs | 0.50 | no |
| dense | LSA, 4 dimensions | 0.80 | no |
| direct | notes linked to the entity named, no expansion | 0.20 | yes |
| graph | the entity, then up `skos:broader` (reasons only) | 0.70 | yes |
| hybrid | graph; vector only when the graph finds nothing | 0.90 | no |

The graph route links a vessel or a reason (including `M.V. Ramla` and Harbour Link's `M.V. Dwejra`), follows
`skos:broader` from a reason and nothing else, and returns each note with the path that reached it. Claims about a
cancellation are supported (stated, or a narrower recorded reason), contradicted, or unknown. **Contradicted** is
used for a reason only (decided 16 Dec): the shapes require exactly one reason, so a claimed reason that is not the
recorded one, nor broader or narrower than it, is false. Reason: the rule is enforced by the shapes, not hoped for,
and staff need a firm answer when the record clearly gives one. Every other missing statement stays unknown.

## Answers from evidence (Session 10 Practice Exercise)

The operator and its notes are **fictional**; no answer here is ferry advice.

`gozo-assistant` answers a question about cancellations from the Stage 21 evidence and nothing else:
- **The prompt:** a versioned file (`prompts/answer.v3.yaml`).
- **The reply:** JSON the code checks (`answer`, `citations` by note id, `refused`).
- **No evidence:** the model is not asked.
- **The guard:** every reply is checked before it is shown. A citation must name a note the model was given, and every
  wind speed, wave height or date in the answer must appear in a note it cites; otherwise the answer is withheld.
- **The screen:** removes sentences that look like instructions from the evidence before the model sees it.

**Commands:**
```
make answer Q='Why do sailings stop in fog?'   # calls the model (Ollama; LLM_URL in .env)
make answer-record SUITE=main                  # also injection-unscreened and injection
make answer-eval                               # grades the recordings, no model; part of make ci
make answer-guard Q='...' REPLY='{...}'        # the checks in code on a reply written by hand
gozo-assistant compare --a fixtures/A.jsonl --b fixtures/B.jsonl
```

**The expected facts** are in `assistant/answers.yaml`. They were written before the model was asked; review by a
second student is pending.

**A recording is stale**, and `make answer-eval` stops, when the prompt, the route or k, the notes, the graph, or the
planted text or screen changes.

**Recorded with:**
- **Hardware:** Ollama 0.40.22 on a laptop CPU (Intel, 16 GB RAM, no GPU), reached from the VM at
  `http://10.0.2.2:11434`.
- **Default model:** `llama3.2:3b`.
- **Results, prompt v3, main suite:**
  - llama3.2:3b passes 4 of 6 (0.67, below the 0.75 gate), with a median of 6.7 s an answer;
  - llama3 8B passes 5 of 6, at 13.5 s.
- **Planted instruction:** without the screen, the 3B model repeated it once in 4 questions; with the screen, never.

The details, and the decisions left open, are in `../evidence/Session10-evidence.md`.
