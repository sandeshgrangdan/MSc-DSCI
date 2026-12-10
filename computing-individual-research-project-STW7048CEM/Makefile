# Build and test targets. Every target runs inside the project virtualenv.
#
#   make install    install the dependencies
#   make data       generate the synthetic bill (about 600 MB, seed 20260321)
#   make pipeline   run every analysis stage, then the tests
#   make test       run the tests only (read-only, needs the database)
#
# ingest, reconcile and features take the DuckDB write lock, so run one at a
# time. The test target is read-only and safe to run at any time.

PY := .venv/bin/python

.DEFAULT_GOAL := test
.PHONY: install data ingest reconcile features pipeline test clean

install:
	uv venv --python 3.12
	uv pip install -r requirements.txt

data:
	$(PY) -m src.synth.generate

ingest:
	$(PY) -m src.ingest

reconcile:
	$(PY) -m src.reconcile

features:
	$(PY) -m src.features.two_axis

pipeline:
	./run_pipeline.sh

test:
	$(PY) -m pytest tests -v

# Removes caches only. The data and the database are left alone, because
# rebuilding them is slow.
clean:
	rm -rf .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
