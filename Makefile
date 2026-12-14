.PHONY: install test lint run

install:
	pip install -r requirements.txt pytest ruff

test:
	pytest -q

lint:
	ruff check .

run:
	python app.py
