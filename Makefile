PY ?= .venv/bin/python
CONFIG ?= configs/default.yaml

.PHONY: install data train-retrieval rqvae rerank eval all serve test lint format docker-build docker-run clean

install:            ## create venv and install with dev tools
	python3.12 -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -e ".[dev]"

data:               ## generate / cache the synthetic dataset
	$(PY) -m recsys.pipelines.make_data --config $(CONFIG)

train-retrieval:    ## Stage 1: Two-Tower + Faiss index benchmark
	$(PY) -m recsys.pipelines.train_retrieval --config $(CONFIG)

rqvae:              ## Semantic IDs via RQ-VAE
	$(PY) -m recsys.pipelines.train_rqvae --config $(CONFIG)

rerank:             ## Stage 2: reranker trained on val-window candidates
	$(PY) -m recsys.pipelines.train_reranker --config $(CONFIG)

eval:               ## test-window benchmark -> results.md (+ MLflow)
	$(PY) -m recsys.pipelines.evaluate --config $(CONFIG)

all: data train-retrieval rqvae rerank eval   ## full pipeline

serve:              ## FastAPI on :8000
	RECSYS_CONFIG=$(CONFIG) .venv/bin/uvicorn recsys.serving.app:app --port 8000

test:
	$(PY) -m pytest

lint:
	.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests

format:
	.venv/bin/ruff check --fix src tests && .venv/bin/ruff format src tests

docker-build:
	docker build -t recsys-semantic-ids .

docker-run:
	docker run --rm -p 8000:8000 -v "$(PWD)/artifacts:/app/artifacts" recsys-semantic-ids

clean:
	rm -rf artifacts .pytest_cache .ruff_cache
