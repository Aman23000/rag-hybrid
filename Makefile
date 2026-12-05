.PHONY: install test up down logs ingest eval eval-free

install:
	python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt

test:
	pytest -q

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f api

ingest:
	python scripts/ingest_dir.py $(DIR) --acl $(or $(ACL),public)

eval:
	python scripts/eval.py $(or $(FILE),eval/questions.example.jsonl)

eval-free:
	python scripts/eval.py $(or $(FILE),eval/questions.example.jsonl) --retrieval-only --out eval/latest.results.json
