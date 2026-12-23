PYTHON ?= python3
TESTS := test_model test_tokenizer test_data test_train test_harness test_align test_pipeline \
         test_docs

.PHONY: check lint diagrams hooks $(TESTS)

# What every change passes. `make -j4 check` runs the parts side by side.
check: lint $(TESTS)

lint:
	$(PYTHON) -m ruff check .

$(TESTS):
	$(PYTHON) -m tests.$@

# Redraws docs/assets from scripts/draw_diagrams.py.
diagrams:
	$(PYTHON) scripts/draw_diagrams.py

# Runs `make check` before every push.
hooks:
	git config core.hooksPath .githooks
