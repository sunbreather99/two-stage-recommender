.PHONY: help data train eval test serve docker-build docker-run

help:
	@echo "Available commands: data, train, eval, test, serve, docker-build, docker-run"

data:
	python scripts/download_data.py --max-interactions 75000 --seed 42

train:
	python scripts/train_pipeline.py --seed 42

eval:
	python scripts/evaluate.py

test:
	pytest tests/ -v

serve:
	uvicorn src.api.app:app --host 0.0.0.0 --port 8001 --reload

docker-build:
	docker build -t two-stage-recommender:latest .

docker-run:
	docker run -p 8001:8001 two-stage-recommender:latest
