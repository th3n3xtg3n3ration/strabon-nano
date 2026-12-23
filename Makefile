PYTHON ?= python3
TESTS := test_model test_tokenizer test_data test_train test_harness test_align test_pipeline

.PHONY: check hooks $(TESTS)

# What every change passes. `make -j3 check` runs the suites side by side.
check: $(TESTS)

$(TESTS):
	$(PYTHON) -m tests.$@

# Runs `make check` before every push.
hooks:
	git config core.hooksPath .githooks
