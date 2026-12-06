PYTHON ?= python3
PYTEST ?= pytest

.PHONY: help book-check book-html book-pdf book-preview test

help:
	@printf "%s\n" \
		"book-check  : validate book structure, citations, cross-refs, and prose style" \
		"book-html   : render HTML book into book/_book via Quarto" \
		"book-pdf    : render publication PDF via Quarto + XeLaTeX" \
		"book-preview: live preview Quarto book locally" \
		"test        : run book structure tests with pytest"

book-check:
	$(PYTHON) scripts/validate_book.py

book-html:
	@command -v quarto >/dev/null 2>&1 || { printf "%s\n" "Error: quarto CLI is not installed." >&2; exit 1; }
	quarto render book --to html

book-pdf:
	@command -v quarto >/dev/null 2>&1 || { printf "%s\n" "Error: quarto CLI is not installed." >&2; exit 1; }
	quarto render book --to pdf

book-preview:
	@command -v quarto >/dev/null 2>&1 || { printf "%s\n" "Error: quarto CLI is not installed." >&2; exit 1; }
	quarto preview book

test:
	$(PYTEST) tests/test_book_structure.py
