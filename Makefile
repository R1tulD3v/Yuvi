# Targets assume a POSIX shell. On Windows use the equivalent python commands in README.md.
PY ?= python
export PYTHONPATH := src

.PHONY: install run demo-dev test serve docker docker-run clean

install:
	$(PY) -m pip install --no-deps -r requirements.lock

run:            ## full 100k demo on the frozen test family (C)
	$(PY) -m voiceguard demo

demo-dev:       ## same on the dev family (B), used for error analysis
	$(PY) -m voiceguard demo --family B --calls 20000 --reports reports/dev

test:
	$(PY) -m pytest tests

serve:
	$(PY) -m voiceguard serve --host 127.0.0.1 --port 8000

docker:
	docker build -t voiceguard .

docker-run: docker
	docker run --rm voiceguard

clean:
	rm -rf out data artifacts work .pytest_cache .hypothesis
