.PHONY: demo test

demo:
	bash scripts/run_demo.sh

test:
	python3 -m pytest -v
