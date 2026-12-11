VENV ?= .venv
PY := $(VENV)/bin/python
CONFIG ?= configs/default.yaml
RUN ?= latest

.PHONY: setup test test-all lint life childhood speed obs-speed bench indicators long-run-report ablate kill world-server immutable verify-core propose experiment approve

setup:
	python3 -m venv $(VENV)
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -m "not slow"

test-all:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m mypy

life:
	$(PY) -m brain.cli life --config $(CONFIG)

childhood:
	$(PY) -m brain.cli childhood --config $(CONFIG)

# steps per second of childhood mode on this machine (serial vs process worlds)
speed:
	$(PY) -m brain.cli speed --config $(CONFIG)

obs-speed:
	$(PY) -m observatory.bench --config $(CONFIG)

bench:
	$(PY) -m evals.run --config $(CONFIG) --run $(RUN)

ablate:
	$(PY) -m evals.ablate --config $(CONFIG)

# indicator checklist for a life (runs/<id>/indicators.md); DOC=1 regenerates docs/indicators.md instead
indicators:
	$(if $(DOC),$(PY) -m evals.indicators --doc,$(PY) -m evals.indicators --config $(CONFIG) --run $(RUN))

# docs/reports/long_run.md from a life (+ optional BENCH=<json> ABL=<json> from evals.run --out / evals.ablate)
long-run-report:
	$(PY) -m evals.long_run --config $(CONFIG) --run $(RUN) $(if $(BENCH),--bench $(BENCH)) $(if $(ABL),--ablations $(ABL))

kill:
	$(PY) -m brain.cli kill --run $(RUN)

world-server:
	$(PY) -m simworld.server --port 8770

# (human only) re-record the immutable core checksums after a deliberate change to the core
immutable:
	$(PY) -m brain.immutable --write

verify-core:
	$(PY) -m brain.immutable --verify

# experiment loop: make propose RUN=runs/<life>; make experiment ID=<id> STEPS=5000; make approve ID=<id>
STEPS ?= 5000
propose:
	$(PY) -m lab.loop propose --base $(RUN)

experiment:
	$(PY) -m lab.loop run $(ID) --steps $(STEPS)

approve:
	$(PY) -m brain.approval approve $(ID)
