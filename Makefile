# make demo     open the recommender in your browser; needs only Python 3.12 or newer
# make test     every test (browser tests are skipped if no browser is installed)
# make lint     check the code and that the docs match the saved results
# make bench    choose settings, run the test, time requests, refresh the tables: about 10 minutes
# make record   re-record the screenshot, video and static replay
PY := .venv/bin/python

.PHONY: demo test lint bench record
demo: .venv/ready
	$(PY) -m recsys.server

test: .venv/dev
	$(PY) -m pytest -q

lint: .venv/dev
	$(PY) -m ruff check .
	$(PY) -m bench.report --check

bench: .venv/dev
	$(PY) -m bench.tune
	$(PY) -m bench.experiment
	$(PY) -m bench.latency
	$(PY) -m bench.report

record: .venv/dev
	$(PY) -m scripts.record_demo

.venv/ready: requirements.txt
	python3 -m venv .venv
	$(PY) -m pip install -q --disable-pip-version-check -r requirements.txt
	touch $@

.venv/dev: .venv/ready requirements-dev.txt
	$(PY) -m pip install -q --disable-pip-version-check -r requirements-dev.txt
	touch $@
