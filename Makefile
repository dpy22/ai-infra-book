PYTHON ?= python3
PYTEST ?= pytest
NPM ?= npm

.PHONY: help book-check web-prep web-build web-dev web-preview book-html book-pdf book-preview test

help:
	@printf "%s\n" \
		"book-check  : validate book structure, citations, cross-refs, and prose style" \
		"web-prep    : generate VitePress Markdown and SVG assets from book/" \
		"web-build   : generate VitePress site and build static HTML into site/.vitepress/dist" \
		"web-dev     : live preview modern VitePress book locally" \
		"web-preview : preview production VitePress build locally" \
		"book-pdf    : compile publication PDF via Windows/local XeLaTeX + Inkscape" \
		"book-html   : render legacy HTML book into book/_book via Quarto" \
		"test        : run book structure and simulation tests with pytest"

book-check:
	$(PYTHON) scripts/validate_book.py

web-prep:
	$(PYTHON) scripts/build_vitepress_docs.py

web-build: web-prep
	$(NPM) run docs:build

web-dev:
	$(NPM) run docs:dev

web-preview:
	$(NPM) run docs:preview

book-pdf:
	$(PYTHON) scripts/build_book_pdf.py

book-html:
	@command -v quarto >/dev/null 2>&1 || { printf "%s\n" "Error: quarto CLI is not installed." >&2; exit 1; }
	quarto render book --to html

book-preview:
	@command -v quarto >/dev/null 2>&1 || { printf "%s\n" "Error: quarto CLI is not installed." >&2; exit 1; }
	quarto preview book

test:
	$(PYTEST) tests
