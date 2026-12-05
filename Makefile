.PHONY: install run test eval docker native

install:
	pip install -e ".[dev]"

run:
	uvicorn app.api:app --reload

test:
	pytest -q

eval:
	python -m evals.run_eval

docker:
	docker build -t rag-policy-assistant . && docker run --rm -p 8000:8000 rag-policy-assistant

native:
	mkdir -p build && $(CC) -O3 -shared -fPIC -o build/libfastscore.so native/fastscore.c
