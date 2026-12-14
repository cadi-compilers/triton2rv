SHELL := /bin/bash
PYTHON ?= python3

.PHONY: check smoke test
check:
	$(PYTHON) tools/check_corpus.py
	$(PYTHON) -m compileall -q a100c a100_support tools ops

smoke: check
	source a100_support/env.sh && $(PYTHON) tools/smoke.py

test: smoke
	set -e; source a100_support/env.sh; \
	for test in frontend_surface tir_verifier mir_verifier runtime_smoke worker_policy ime_evidence; do \
	  $(PYTHON) "a100c/tests/test_$$test.py"; \
	done
