PYTHON ?= python3
export PYTHONPATH := src

.PHONY: help test list run verify clean

help:
	@echo "make test    run the test suite"
	@echo "make list    list registered paper tasks"
	@echo "make run     run every task with the offline fixture adapter"
	@echo "make verify  replay the most recent fixture report"

test:
	$(PYTHON) -m pytest -q

list:
	$(PYTHON) -m equaliser.cli list

run:
	$(PYTHON) -m equaliser.cli run --model fixture --out reports

verify:
	@latest=$$(ls -t reports/*.json 2>/dev/null | head -1); \
	if [ -z "$$latest" ]; then echo "no report yet: run 'make run' first"; exit 1; fi; \
	echo "verifying $$latest"; \
	$(PYTHON) -m equaliser.cli verify "$$latest"

clean:
	rm -rf reports __pycache__ .pytest_cache src/*.egg-info
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +

.PHONY: compare trace

compare:
	@ls -t reports/*.json | sed -n '1p;2p' | xargs -n2 $(PYTHON) -m equaliser.cli compare

trace:
	$(PYTHON) -m equaliser.cli run --model fixture --out reports --trace reports/trace.jsonl
