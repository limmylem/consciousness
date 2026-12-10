VENV ?= .venv
PY := $(VENV)/bin/python
CONFIG ?= configs/default.yaml
RUN ?= latest

.PHONY: setup test test-all lint life childhood bench ablate kill world-server immutable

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

bench:
	$(PY) -m evals.run --config $(CONFIG) --run $(RUN)

ablate:
	$(PY) -m evals.ablate --config $(CONFIG)

kill:
	$(PY) -m brain.cli kill --run $(RUN)

world-server:
	$(PY) -m simworld.server --port 8770

immutable:
	$(PY) -m brain.immutable --write
