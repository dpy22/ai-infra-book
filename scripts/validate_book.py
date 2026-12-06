"""Validate Quarto book structure, BibTeX citations, and publishing compliance."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

CROSSREF_PREFIXES = (
    "fig-",
    "tbl-",
    "eq-",
    "sec-",
    "lst-",
    "thm-",
    "lem-",
    "cor-",
    "prp-",
    "cnj-",
    "def-",
    "exm-",
    "exr-",
    "alg-",
)

FORBIDDEN_PHRASES = (
    "同居的悲剧",
    "渣土车",
    "分家另过",
    "姚明走进幼儿园",
    "相亲打分",
    "分西瓜",
    "当场暴毙",
    "零智商降级",
    "黑魔法",
    "白嫖",
    "摸鱼",
    "外卖小哥",
)

FORBIDDEN_PATHS = (
    "/root/",
    "D:\\Temp",
    "D:/Temp",
    "artifacts/benchmarks/",
    "artifacts/initialization/",
)

DRAFT_CHAPTER_MARKER = "编写状态与素材来源"
LEARNING_MAP_MARKER = "本章学习地图"
MAX_BODY_LIST_RATIO = 0.15
MAX_MANUAL_STYLE_ITEMS = 2
MIN_LIST_TRANSITION_CHARS = 60
MAX_TABLE_COLUMNS = 6

YAML_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+\s*:")
QMD_ENTRY_RE = re.compile(r"^\s*-\s+([^\s#]+\.qmd)\s*$")
BIB_ENTRY_RE = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")
CITE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_./\\])@([A-Za-z][A-Za-z0-9_:-]*)")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
URL_RE = re.compile(r"https?://\S+")
IMAGE_LINE_RE = re.compile(r"^\s*!\[[^\]]*\]\([^)]+\)(?:\s*\{[^}]*\})?\s*$")
CROSSREF_DEF_RE = re.compile(r"\{[^{}]*#((?:sec|fig|tbl|eq)-[A-Za-z0-9_-]+)(?=[\s}])")
CELL_LABEL_DEF_RE = re.compile(r"^\s*%%\|\s*label:\s*((?:sec|fig|tbl|eq)-[A-Za-z0-9_-]+)\s*$", re.M)
CJK_GLUED_AT_BEFORE_RE = re.compile(r"[\u4e00-\u9fff]@[A-Za-z][A-Za-z0-9_:-]*")
CJK_GLUED_AT_AFTER_RE = re.compile(r"(?<![A-Za-z0-9_./\\])@[A-Za-z][A-Za-z0-9_:-]*[\u4e00-\u9fff]")
TABLE_PIPE_SPLIT_RE = re.compile(r"(?<!\\)\|")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
EXCLUDED_SECTION_TITLE_RE = re.compile(r"^(?:本章习题|课后习题|延伸阅读|参考文献)(?:\s|$|\{)")
BLOCKQUOTE_PREFIX_RE = re.compile(r"^(?:\s*>\s*)+")
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
LIST_MARKER_RE = re.compile(r"^([ \t]*)(?:([-*+])|(\d+)([.)]))\s+")
MANUAL_STYLE_LIST_RE = re.compile(
    r"^\s*(?:[-*+]|\d+[.)])\s+\*\*[^*\n]+"
    r"(?:[：:。]\*\*|\*\*\s*(?:[（(][^）)\n]+[）)]\s*)?(?:[：:。]|——|—|-\s+))"
)
HTML_TAG_RE = re.compile(r"<[^>]+>")
MARKDOWN_DECOR_RE = re.compile(r"[\s*_`~]+")
SENTENCE_END_RE = re.compile(r"[。！？!?]|(?<!\d)\.(?=$|[\s\)\"'’”\]）])")
HR_RE = re.compile(r"^\s*(?:---+|\*\*\*+|___+)\s*$")
RAW_MERMAID_FENCE_RE = re.compile(r"^(`{3,}|~{3,})\s*mermaid(?:\s|$)")


@dataclass(frozen=True)
class ProseStyleStats:
    """Prose density, manual-style list, and consecutive-list metrics for a finished book file."""

    body_line_count: int
    list_line_count: int
    manual_style_count: int
    consecutive_list_block_count: int = 0

    @property
    def list_ratio(self) -> float:
        """Return fraction of body prose lines that are Markdown list items."""
        if self.body_line_count == 0:
            return 0.0
        return self.list_line_count / self.body_line_count


@dataclass
class ValidationResult:
    """Result of validating a Quarto book directory."""

    checked_files: list[Path] = field(default_factory=list)
    bib_keys: set[str] = field(default_factory=set)
    cited_keys: set[str] = field(default_factory=set)
    style_stats: dict[str, ProseStyleStats] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Return True when no validation errors were recorded."""
        return not self.errors


def parse_quarto_qmd_entries(quarto_yml: Path) -> list[str]:
    """Extract all .qmd relative file paths declared in _quarto.yml."""
    entries: list[str] = []
    for line in quarto_yml.read_text(encoding="utf-8").splitlines():
        stripped = line.split("#", 1)[0]
        match = QMD_ENTRY_RE.match(stripped)
        if match:
            entries.append(match.group(1))
    return entries


def parse_bib_keys(bib_path: Path) -> set[str]:
    """Extract all citation keys defined in a BibTeX file."""
    content = bib_path.read_text(encoding="utf-8")
    return set(BIB_ENTRY_RE.findall(content))


def strip_yaml_frontmatter(text: str) -> str:
    """Remove leading Quarto/Pandoc YAML frontmatter block if present."""
    lines = text.splitlines()
    if not lines or lines[0].lstrip("\ufeff").strip() != "---":
        return text

    for idx in range(1, len(lines)):
        if lines[idx].strip() in ("---", "..."):
            yaml_block = lines[1:idx]
            if not any(ln.strip() for ln in yaml_block) or any(
                YAML_KEY_RE.match(ln) for ln in yaml_block
            ):
                return "\n".join(lines[idx + 1 :])
            return text
    return text


def _strip_blockquote_prefix(line: str) -> tuple[int, str]:
    """Return (quote_depth, unquoted_text) after stripping leading Markdown '>' markers."""
    quote_match = BLOCKQUOTE_PREFIX_RE.match(line)
    if not quote_match:
        return 0, line
    return quote_match.group(0).count(">"), line[quote_match.end() :]


def find_raw_mermaid_fences(text: str) -> int:
    """Count top-level raw '```mermaid' fences (which Quarto renders as code, not diagrams)."""
    count = 0
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_quote_depth = 0

    for line in text.splitlines():
        quote_depth, unquoted = _strip_blockquote_prefix(line)
        stripped = unquoted.lstrip()
        if not in_fence:
            if stripped.startswith(("```", "~~~")):
                char = stripped[0]
                ticks = len(stripped) - len(stripped.lstrip(char))
                rest = stripped[ticks:]
                if char == "`" and "`" in rest:
                    continue
                if RAW_MERMAID_FENCE_RE.match(stripped):
                    count += 1
                in_fence = True
                fence_char = char
                fence_len = ticks
                fence_quote_depth = quote_depth
            continue

        if quote_depth == fence_quote_depth and stripped.startswith(fence_char * fence_len):
            ticks = len(stripped) - len(stripped.lstrip(fence_char))
            rest = stripped[ticks:].strip()
            if ticks >= fence_len and not rest:
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_quote_depth = 0

    return count


def strip_fenced_code_blocks(text: str) -> tuple[str, bool]:
    """Remove backtick/tilde fenced code blocks and check whether fences are balanced."""
    kept_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_quote_depth = 0

    for line in text.splitlines():
        quote_depth, unquoted = _strip_blockquote_prefix(line)
        stripped = unquoted.lstrip()
        if not in_fence:
            if stripped.startswith(("```", "~~~")):
                char = stripped[0]
                ticks = len(stripped) - len(stripped.lstrip(char))
                rest = stripped[ticks:]
                if char == "`" and "`" in rest:
                    kept_lines.append(line)
                    continue
                in_fence = True
                fence_char = char
                fence_len = ticks
                fence_quote_depth = quote_depth
                continue
            kept_lines.append(line)
            continue

        if quote_depth == fence_quote_depth and stripped.startswith(fence_char * fence_len):
            ticks = len(stripped) - len(stripped.lstrip(fence_char))
            rest = stripped[ticks:].strip()
            if ticks >= fence_len and not rest:
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_quote_depth = 0
                continue

    return "\n".join(kept_lines), not in_fence


def has_balanced_fenced_divs(prose_without_fences: str) -> bool:
    """Return True when Quarto fenced divs (':::') are properly opened and closed."""
    in_html_comment = False
    in_math = False
    div_depth = 0

    for line in prose_without_fences.splitlines():
        stripped = line.strip()

        if in_html_comment:
            if "-->" in stripped:
                in_html_comment = False
            continue
        if stripped.startswith("<!--"):
            if "-->" not in stripped:
                in_html_comment = True
            continue

        if in_math:
            if "$$" in stripped:
                in_math = False
            continue
        if stripped.startswith("$$"):
            if "$$" not in stripped[2:]:
                in_math = True
            continue

        if stripped.startswith(":::"):
            after_colons = stripped.lstrip(":").strip()
            if after_colons:
                div_depth += 1
            else:
                div_depth -= 1
                if div_depth < 0:
                    return False

    return div_depth == 0


def extract_citations(prose_without_fences: str) -> set[str]:
    """Extract BibTeX citation keys from markdown prose (excluding crossrefs and code)."""
    cleaned = INLINE_CODE_RE.sub(" ", prose_without_fences)
    citations: set[str] = set()
    for match in CITE_TOKEN_RE.finditer(cleaned):
        key = match.group(1)
        if key.startswith(CROSSREF_PREFIXES):
            continue
        citations.add(key)
    return citations


def extract_crossref_definitions(
    prose_without_fences: str, raw_without_frontmatter: str = ""
) -> set[str]:
    """Extract all sec/fig/tbl/eq anchor IDs from prose attributes and Quarto cell labels."""
    cleaned = INLINE_CODE_RE.sub(" ", prose_without_fences)
    defs = set(CROSSREF_DEF_RE.findall(cleaned))
    if raw_without_frontmatter:
        defs.update(CELL_LABEL_DEF_RE.findall(raw_without_frontmatter))
    return defs


def extract_crossref_references(prose_without_fences: str) -> set[str]:
    """Extract all '@sec-/-fig-/-tbl-/-eq-' cross-reference targets used in markdown prose."""
    cleaned = INLINE_CODE_RE.sub(" ", prose_without_fences)
    refs: set[str] = set()
    for match in CITE_TOKEN_RE.finditer(cleaned):
        key = match.group(1)
        if key.startswith(("sec-", "fig-", "tbl-", "eq-")):
            refs.add(key)
    return refs


def find_cjk_glued_at_refs(prose_without_fences: str) -> list[str]:
    """Find any '@cite/@ref' token glued directly to a CJK character before or after."""
    cleaned = INLINE_CODE_RE.sub(" ", prose_without_fences)
    return CJK_GLUED_AT_BEFORE_RE.findall(cleaned) + CJK_GLUED_AT_AFTER_RE.findall(cleaned)


def find_oversized_tables(
    prose_without_fences: str, max_columns: int = MAX_TABLE_COLUMNS
) -> list[tuple[int, int]]:
    """Return list of (line_no, col_count) for Markdown pipe-table rows exceeding max_columns."""
    violations: list[tuple[int, int]] = []
    for line_no, line in enumerate(prose_without_fences.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and len(stripped) >= 2:
            cols = len(TABLE_PIPE_SPLIT_RE.split(stripped[1:-1]))
            if cols > max_columns:
                violations.append((line_no, cols))
    return violations


def has_level1_heading(prose_without_fences: str) -> bool:
    """Check whether markdown prose contains at least one level-1 heading."""
    return any(line.startswith("# ") for line in prose_without_fences.splitlines())


def is_draft_skeleton(raw_text: str) -> bool:
    """Return True when a chapter contains the unwritten draft skeleton marker."""
    return DRAFT_CHAPTER_MARKER in raw_text


def should_check_prose_style(entry: str, raw_text: str) -> bool:
    """Return True when a declared book file is subject to prose-style gates."""
    if entry.startswith("appendices/"):
        return False
    return not is_draft_skeleton(raw_text)


def _is_heading_learning_map(lines: list[str], start_idx: int) -> bool:
    """Return True if the first non-empty line inside a div is a learning-map heading."""
    for idx in range(start_idx + 1, len(lines)):
        candidate = lines[idx].strip()
        if not candidate:
            continue
        if candidate.startswith(":::"):
            return False
        heading_match = HEADING_RE.match(candidate)
        return bool(heading_match and LEARNING_MAP_MARKER in heading_match.group(2))
    return False


def _parse_list_marker(unquoted: str) -> tuple[int, str, int | None] | None:
    """Return (indent_width, list_kind, ordered_num) if line starts a Markdown list item."""
    match = LIST_MARKER_RE.match(unquoted)
    if not match:
        return None
    indent = len(match.group(1).expandtabs(4))
    unordered_bullet = match.group(2)
    ordered_digits = match.group(3)
    ordered_delim = match.group(4)
    if unordered_bullet:
        return indent, f"ul:{unordered_bullet}", None
    return indent, f"ol:{ordered_delim}", int(ordered_digits)


def _prose_transition_metrics(unquoted: str) -> tuple[int, bool]:
    """Return (visible_char_count, has_sentence_terminator) for a prose line."""
    no_tags = HTML_TAG_RE.sub("", unquoted)
    no_link_urls = MD_LINK_RE.sub(r"\1", no_tags)
    no_urls = URL_RE.sub("", no_link_urls)
    visible = MARKDOWN_DECOR_RE.sub("", no_urls)
    sentence_text = INLINE_CODE_RE.sub(" ", no_urls)
    return len(visible), bool(SENTENCE_END_RE.search(sentence_text))


def _line_indent(text: str) -> int:
    """Return leading whitespace width (tabs expanded to 4 spaces)."""
    leading = text[: len(text) - len(text.lstrip(" \t"))]
    return len(leading.expandtabs(4))


def _analyze_body(prose_or_raw: str) -> tuple[list[tuple[str, bool, bool]], int]:
    """Classify body lines and count consecutive list blocks lacking prose transition."""
    cleaned_text = strip_yaml_frontmatter(prose_or_raw)
    lines = cleaned_text.splitlines()
    classified: list[tuple[str, bool, bool]] = []
    in_code_fence = False
    fence_char = ""
    fence_len = 0
    fence_quote_depth = 0
    in_math = False
    math_quote_depth = 0
    in_html_comment = False
    in_learning_map = False
    learning_map_depth = 0
    excluded_section_level: int | None = None
    in_list_item = False
    list_stack: list[tuple[int, str, int | None]] = []
    current_list_quote_depth = 0
    seen_list_in_section = False
    transition_chars = 0
    transition_has_sentence_end = False
    consecutive_list_block_count = 0

    def _maybe_close_list_for_block(quote_depth: int, block_indent: int) -> None:
        nonlocal in_list_item
        in_list_item = False
        if not list_stack:
            return
        if quote_depth != current_list_quote_depth or block_indent <= list_stack[0][0]:
            list_stack.clear()

    for idx, line in enumerate(lines):
        quote_depth, unquoted = _strip_blockquote_prefix(line)
        stripped = line.strip()
        unquoted_stripped = unquoted.strip()
        unquoted_lstripped = unquoted.lstrip()
        block_indent = _line_indent(unquoted)

        if in_code_fence:
            if quote_depth == fence_quote_depth and unquoted_lstripped.startswith(
                fence_char * fence_len
            ):
                ticks = len(unquoted_lstripped) - len(unquoted_lstripped.lstrip(fence_char))
                rest = unquoted_lstripped[ticks:].strip()
                if ticks >= fence_len and not rest:
                    in_code_fence = False
                    fence_char = ""
                    fence_len = 0
                    fence_quote_depth = 0
            continue

        if in_html_comment:
            if "-->" in unquoted_stripped:
                in_html_comment = False
            continue

        if unquoted_lstripped.startswith(("```", "~~~")):
            char = unquoted_lstripped[0]
            ticks = len(unquoted_lstripped) - len(unquoted_lstripped.lstrip(char))
            rest = unquoted_lstripped[ticks:]
            if not (char == "`" and "`" in rest):
                in_code_fence = True
                fence_char = char
                fence_len = ticks
                fence_quote_depth = quote_depth
                _maybe_close_list_for_block(quote_depth, block_indent)
                continue

        if unquoted_stripped.startswith("<!--"):
            in_list_item = False
            if "-->" not in unquoted_stripped:
                in_html_comment = True
            continue

        if in_math:
            if quote_depth == math_quote_depth and "$$" in unquoted_stripped:
                in_math = False
                math_quote_depth = 0
            continue
        if unquoted_stripped.startswith("$$"):
            _maybe_close_list_for_block(quote_depth, block_indent)
            if "$$" not in unquoted_stripped[2:]:
                in_math = True
                math_quote_depth = quote_depth
            continue

        if in_learning_map:
            if unquoted_stripped.startswith(":::"):
                after_colons = unquoted_stripped.lstrip(":").strip()
                if not after_colons:
                    learning_map_depth -= 1
                    if learning_map_depth <= 0:
                        in_learning_map = False
                else:
                    learning_map_depth += 1
            continue
        if unquoted_stripped.startswith(":::"):
            after_colons = unquoted_stripped.lstrip(":").strip()
            _maybe_close_list_for_block(quote_depth, block_indent)
            if after_colons and (
                LEARNING_MAP_MARKER in unquoted_stripped or _is_heading_learning_map(lines, idx)
            ):
                in_learning_map = True
                learning_map_depth = 1
            continue

        heading_match = HEADING_RE.match(unquoted_stripped)
        if heading_match:
            in_list_item = False
            list_stack.clear()
            seen_list_in_section = False
            transition_chars = 0
            transition_has_sentence_end = False
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            if excluded_section_level is not None and level <= excluded_section_level:
                excluded_section_level = None
            if level >= 2 and EXCLUDED_SECTION_TITLE_RE.match(title):
                excluded_section_level = level
            continue

        if excluded_section_level is not None:
            continue

        if not stripped:
            in_list_item = False
            if current_list_quote_depth > 0:
                list_stack.clear()
            continue

        if not unquoted_stripped:
            in_list_item = False
            if quote_depth != current_list_quote_depth:
                list_stack.clear()
            continue

        if (
            HR_RE.match(unquoted_stripped)
            or unquoted_stripped.startswith("|")
            or unquoted_stripped.startswith(": ")
            or IMAGE_LINE_RE.match(unquoted_stripped)
        ):
            _maybe_close_list_for_block(quote_depth, block_indent)
            continue

        marker = _parse_list_marker(unquoted)
        if marker is not None:
            indent, kind, ordered_num = marker
            continues_current = False
            if list_stack and quote_depth == current_list_quote_depth:
                while list_stack and list_stack[-1][0] > indent:
                    list_stack.pop()
                if list_stack:
                    top_indent, top_kind, top_num = list_stack[-1]
                    if indent > top_indent:
                        list_stack.append((indent, kind, ordered_num))
                        continues_current = True
                    elif indent == top_indent and kind == top_kind:
                        ordered_reset = ordered_num == 1 and top_num is not None and top_num > 1
                        if not ordered_reset:
                            list_stack[-1] = (indent, kind, ordered_num)
                            continues_current = True
            if not continues_current:
                if seen_list_in_section and not (
                    transition_chars >= MIN_LIST_TRANSITION_CHARS and transition_has_sentence_end
                ):
                    consecutive_list_block_count += 1
                seen_list_in_section = True
                transition_chars = 0
                transition_has_sentence_end = False
                if list_stack and quote_depth == current_list_quote_depth:
                    if list_stack[-1][0] == indent:
                        list_stack[-1] = (indent, kind, ordered_num)
                    else:
                        list_stack = [(indent, kind, ordered_num)]
                else:
                    list_stack = [(indent, kind, ordered_num)]
                current_list_quote_depth = quote_depth
            in_list_item = True
            is_manual = bool(MANUAL_STYLE_LIST_RE.match(unquoted))
            classified.append((line, True, is_manual))
        elif (
            list_stack
            and quote_depth == current_list_quote_depth
            and (in_list_item or block_indent > list_stack[0][0])
        ):
            in_list_item = True
            classified.append((line, True, False))
        else:
            in_list_item = False
            list_stack.clear()
            if seen_list_in_section:
                chars, has_end = _prose_transition_metrics(unquoted)
                transition_chars += chars
                transition_has_sentence_end = transition_has_sentence_end or has_end
            classified.append((line, False, False))

    return classified, consecutive_list_block_count


def _classify_body_lines(prose_without_fences: str) -> list[tuple[str, bool, bool]]:
    """Classify body lines as (line, is_list_line, is_manual_style)."""
    classified, _ = _analyze_body(prose_without_fences)
    return classified


def extract_body_lines(prose_without_fences: str) -> list[str]:
    """Extract body prose lines, excluding tables, math, learning map, exercises, and readings."""
    return [line for line, _, _ in _classify_body_lines(prose_without_fences)]


def analyze_prose_style(prose_or_raw: str) -> ProseStyleStats:
    """Compute body list density, manual-style list counts, and consecutive list violations."""
    classified, consecutive_list_block_count = _analyze_body(prose_or_raw)
    return ProseStyleStats(
        body_line_count=len(classified),
        list_line_count=sum(1 for _, is_list, _ in classified if is_list),
        manual_style_count=sum(1 for _, _, is_manual in classified if is_manual),
        consecutive_list_block_count=consecutive_list_block_count,
    )


def validate_book(book_dir: Path) -> ValidationResult:
    """Validate Quarto config, chapter files, references, and compliance rules."""
    result = ValidationResult()
    quarto_yml = book_dir / "_quarto.yml"
    bib_path = book_dir / "references.bib"

    if not quarto_yml.is_file():
        result.errors.append(f"Missing Quarto config: {quarto_yml}")
        return result

    declared_entries = parse_quarto_qmd_entries(quarto_yml)
    if not declared_entries:
        result.errors.append(f"No .qmd chapter entries found in {quarto_yml}")
        return result

    if bib_path.is_file():
        result.bib_keys = parse_bib_keys(bib_path)
    else:
        result.errors.append(f"Missing bibliography file: {bib_path}")

    declared_paths = {book_dir / entry for entry in declared_entries}

    # Check for orphan .qmd files under chapters/ and appendices/
    for subdir_name in ("chapters", "appendices"):
        subdir = book_dir / subdir_name
        if subdir.is_dir():
            for qmd_file in sorted(subdir.glob("*.qmd")):
                if qmd_file not in declared_paths:
                    rel = qmd_file.relative_to(book_dir)
                    result.errors.append(f"Orphan .qmd file not listed in _quarto.yml: {rel}")

    defined_crossref_ids: set[str] = set()
    referenced_crossref_ids: list[tuple[str, set[str]]] = []

    for entry in declared_entries:
        qmd_path = book_dir / entry
        if not qmd_path.is_file():
            result.errors.append(f"Declared .qmd file does not exist: {entry}")
            continue

        result.checked_files.append(qmd_path)
        raw_text = qmd_path.read_text(encoding="utf-8")
        content_without_frontmatter = strip_yaml_frontmatter(raw_text)
        prose, fences_balanced = strip_fenced_code_blocks(content_without_frontmatter)

        if not fences_balanced:
            result.errors.append(f"Unclosed fenced code block in {entry}")

        raw_mermaid_count = find_raw_mermaid_fences(content_without_frontmatter)
        if raw_mermaid_count > 0:
            result.errors.append(
                f"Non-executable Mermaid fence ('```mermaid') in {entry}: "
                f"{raw_mermaid_count} block(s); use Quarto syntax '```{{mermaid}}'"
            )

        if not has_balanced_fenced_divs(prose):
            result.errors.append(f"Unclosed or unbalanced fenced div (':::') in {entry}")

        if not has_level1_heading(prose):
            result.errors.append(f"Missing level-1 heading ('# ') in {entry}")

        defined_crossref_ids.update(
            extract_crossref_definitions(prose, content_without_frontmatter)
        )
        crossrefs = extract_crossref_references(prose)
        if crossrefs:
            referenced_crossref_ids.append((entry, crossrefs))
        for glued in find_cjk_glued_at_refs(prose):
            result.errors.append(f"Missing space around reference/citation '{glued}' in {entry}")

        oversized_tables = find_oversized_tables(prose)
        if oversized_tables:
            max_found = max(cols for _, cols in oversized_tables)
            result.errors.append(
                f"Oversized table in {entry}: {max_found} columns exceed limit {MAX_TABLE_COLUMNS}"
            )

        citations = extract_citations(prose)
        result.cited_keys.update(citations)
        for key in sorted(citations):
            if key not in result.bib_keys:
                result.errors.append(f"Undefined citation '@{key}' in {entry}")

        # Compliance checks across all book files
        for phrase in FORBIDDEN_PHRASES:
            if phrase in raw_text:
                result.errors.append(f"Forbidden colloquial phrase '{phrase}' in {entry}")
        for bad_path in FORBIDDEN_PATHS:
            if bad_path in raw_text:
                result.errors.append(f"Leaked private path '{bad_path}' in {entry}")

        # Prose-first style gate on finished chapters and frontmatter
        if should_check_prose_style(entry, prose):
            stats = analyze_prose_style(content_without_frontmatter)
            result.style_stats[entry] = stats
            if stats.list_ratio > MAX_BODY_LIST_RATIO:
                result.errors.append(
                    f"Excessive body list density in {entry}: "
                    f"{stats.list_line_count}/{stats.body_line_count} "
                    f"({stats.list_ratio:.1%} > {MAX_BODY_LIST_RATIO:.0%})"
                )
            if stats.manual_style_count > MAX_MANUAL_STYLE_ITEMS:
                result.errors.append(
                    f"Manual-style bold-lead lists in {entry}: "
                    f"{stats.manual_style_count} item(s) exceed limit {MAX_MANUAL_STYLE_ITEMS}"
                )
            if stats.consecutive_list_block_count > 0:
                result.errors.append(
                    f"Consecutive list blocks without substantial prose transition in {entry}: "
                    f"{stats.consecutive_list_block_count} violation(s)"
                )

    for entry, crossrefs in referenced_crossref_ids:
        for ref_id in sorted(crossrefs):
            if ref_id not in defined_crossref_ids:
                result.errors.append(f"Undefined cross-reference '@{ref_id}' in {entry}")

    return result


def main() -> int:
    """CLI entry point for validating the repository Quarto book."""
    parser = argparse.ArgumentParser(description="Validate Quarto book structure and compliance.")
    parser.add_argument(
        "--book-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "book",
        help="Path to the Quarto book directory.",
    )
    args = parser.parse_args()

    result = validate_book(args.book_dir)
    if result.ok:
        print(
            f"Book validation passed: {len(result.checked_files)} files checked "
            f"({len(result.style_stats)} finished prose files style-verified), "
            f"{len(result.cited_keys)} unique citations verified against "
            f"{len(result.bib_keys)} BibTeX entries."
        )
        return 0

    print(f"Book validation failed with {len(result.errors)} error(s):", file=sys.stderr)
    for err in result.errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
