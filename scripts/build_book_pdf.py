#!/usr/bin/env python3
"""Compile the full Quarto book manuscript in ``book/`` into a typeset Chinese PDF.

Uses Inkscape to vector-convert editorial SVGs into PDF figures and XeLaTeX + BibTeX
to typeset a traditional monochrome print-grade ``ctexbook`` PDF without modifying
``book/`` source files. Supports ``--mode digital`` (default balanced single-sided
layout) and ``--mode print`` (two-sided binding layout with inner/outer margins).
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import keyword
import re
import shutil
import subprocess
from pathlib import Path

DEFAULT_INKSCAPE_PATHS = (
    Path("/mnt/c/Program Files/Inkscape/bin/inkscape.exe"),
    Path("/mnt/c/Program Files (x86)/Inkscape/bin/inkscape.exe"),
)

DEFAULT_TEX_BIN_DIRS = (
    Path("/mnt/d/Applications/texlive/2026/bin/windows"),
    Path("/mnt/c/texlive/2026/bin/windows"),
    Path("/mnt/c/texlive/2025/bin/windows"),
)

DEFAULT_WORK_DIR = Path("/mnt/d/Temp/ai_infra_book_pdf_build")

_INTERACTIVE_TITLE_SUFFIX_RE = re.compile(r"\s*[（(]点击展开[^）)]*[）)]\s*$")
_PART_PREFIX_RE = re.compile(r"^第[一二三四五六七八九十百零\d]+篇[：:\s]*")
_PYTHON_KEYWORDS = frozenset(keyword.kwlist) | {"self", "cls", "True", "False", "None"}
_BASH_KEYWORDS = frozenset(
    {
        "if",
        "then",
        "else",
        "elif",
        "fi",
        "for",
        "in",
        "do",
        "done",
        "while",
        "case",
        "esac",
        "export",
        "python",
        "python3",
        "pytest",
        "make",
        "nsys",
        "profile",
    }
)


@dataclasses.dataclass(frozen=True)
class BookPart:
    """Ordered book part containing chapter paths relative to ``book/``."""

    title: str
    chapters: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class BookManifest:
    """Parsed structure from ``book/_quarto.yml``."""

    title: str
    subtitle: str
    author: str
    date: str
    preface: str | None
    parts: tuple[BookPart, ...]
    appendices: tuple[str, ...]
    bibliography: str


def find_executable(candidates: tuple[Path, ...], fallback_name: str) -> Path:
    """Locate a Windows or Linux executable path."""
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    resolved = shutil.which(fallback_name)
    if resolved:
        return Path(resolved)
    raise FileNotFoundError(
        f"Could not find {fallback_name} in {[str(p) for p in candidates]} or PATH."
    )


def format_chinese_date(raw_date: str) -> str:
    """Format ISO date strings like ``2026-12-06`` into ``2026 年 12 月``."""
    stripped = raw_date.strip()
    m = re.match(r"^(\d{4})-(\d{1,2})(?:-\d{1,2})?$", stripped)
    if m:
        year = m.group(1)
        month = int(m.group(2))
        return f"{year} 年 {month} 月"
    m_year = re.match(r"^(\d{4})$", stripped)
    if m_year:
        return f"{m_year.group(1)} 年"
    return stripped


def strip_part_prefix(title: str) -> str:
    """Strip redundant ``第一篇：`` prefix when ``ctexbook`` emits ``第X篇``."""
    cleaned = _PART_PREFIX_RE.sub("", title.strip())
    return cleaned if cleaned else title.strip()


def parse_quarto_manifest(quarto_yml: Path) -> BookManifest:
    """Parse title, chapters, parts, and appendices from ``book/_quarto.yml``."""
    text = quarto_yml.read_text(encoding="utf-8")
    lines = text.splitlines()

    def extract_scalar(key: str, default: str = "") -> str:
        match = re.search(rf'^\s*{re.escape(key)}:\s*"([^"]*)"', text, re.M)
        return match.group(1) if match else default

    title = extract_scalar("title", "大模型推理系统：从第一性原理到大规模工程实践")
    subtitle = extract_scalar("subtitle", "")
    author = extract_scalar("author", "Peiyao Duan")
    date = extract_scalar("date", "2026")
    bib_match = re.search(r"^bibliography:\s*(\S+)", text, re.M)
    bibliography = bib_match.group(1) if bib_match else "references.bib"

    preface: str | None = None
    parts: list[BookPart] = []
    appendices: list[str] = []

    section: str | None = None
    current_part_title: str | None = None
    current_part_chapters: list[str] = []

    for line in lines:
        if re.match(r"^  chapters:\s*$", line):
            section = "chapters"
            continue
        if re.match(r"^  appendices:\s*$", line):
            if current_part_title is not None:
                parts.append(BookPart(current_part_title, tuple(current_part_chapters)))
                current_part_title = None
                current_part_chapters = []
            section = "appendices"
            continue
        if re.match(r"^[a-zA-Z0-9_-]+:", line):
            if current_part_title is not None:
                parts.append(BookPart(current_part_title, tuple(current_part_chapters)))
                current_part_title = None
                current_part_chapters = []
            section = None
            continue

        if section == "chapters":
            part_match = re.match(r'^\s*-\s*part:\s*"([^"]+)"', line)
            if part_match:
                if current_part_title is not None:
                    parts.append(BookPart(current_part_title, tuple(current_part_chapters)))
                current_part_title = part_match.group(1)
                current_part_chapters = []
                continue
            item_match = re.match(r"^\s*-\s*([^\s#:]+\.qmd)\s*$", line)
            if item_match:
                rel = item_match.group(1)
                if rel == "index.qmd":
                    continue
                if rel == "preface.qmd":
                    preface = rel
                elif current_part_title is not None:
                    current_part_chapters.append(rel)
        elif section == "appendices":
            item_match = re.match(r"^\s*-\s*([^\s#:]+\.qmd)\s*$", line)
            if item_match:
                appendices.append(item_match.group(1))

    if current_part_title is not None:
        parts.append(BookPart(current_part_title, tuple(current_part_chapters)))

    return BookManifest(
        title=title,
        subtitle=subtitle,
        author=author,
        date=date,
        preface=preface,
        parts=tuple(parts),
        appendices=tuple(appendices),
        bibliography=bibliography,
    )


def convert_svgs_to_pdf(
    svg_dir: Path,
    out_dir: Path,
    inkscape_exe: Path,
    *,
    force: bool = False,
) -> dict[str, Path]:
    """Convert all SVG files in ``svg_dir`` to PDF files in ``out_dir`` via Inkscape."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    svgs = sorted(svg_dir.glob("*.svg"))
    to_convert: list[tuple[Path, Path]] = []

    for svg in svgs:
        pdf_path = out_dir / f"{svg.stem}.pdf"
        result[svg.stem] = pdf_path
        copied_svg = out_dir / svg.name
        shutil.copy2(svg, copied_svg)
        if not force and pdf_path.is_file() and pdf_path.stat().st_mtime >= svg.stat().st_mtime:
            continue
        to_convert.append((copied_svg, pdf_path))

    if to_convert:
        print(f"Converting {len(to_convert)} SVG figures to PDF via Inkscape...")
        for copied_svg, pdf_path in to_convert:
            cmd = [
                str(inkscape_exe),
                copied_svg.name,
                "--export-type=pdf",
                f"--export-filename={pdf_path.name}",
            ]
            proc = subprocess.run(
                cmd,
                cwd=out_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not pdf_path.is_file():
                raise RuntimeError(
                    f"Inkscape failed on {copied_svg.name}: {proc.stderr or proc.stdout}"
                )
    return result


UNICODE_TEXT_MAP: dict[str, str] = {
    "→": r"\ensuremath{\rightarrow}",
    "←": r"\ensuremath{\leftarrow}",
    "↔": r"\ensuremath{\leftrightarrow}",
    "⇒": r"\ensuremath{\Rightarrow}",
    "≈": r"\ensuremath{\approx}",
    "≤": r"\ensuremath{\le}",
    "≥": r"\ensuremath{\ge}",
    "×": r"\ensuremath{\times}",
    "÷": r"\ensuremath{\div}",
    "±": r"\ensuremath{\pm}",
    "∈": r"\ensuremath{\in}",
    "∉": r"\ensuremath{\notin}",
    "⊆": r"\ensuremath{\subseteq}",
    "⊙": r"\ensuremath{\odot}",
    "★": r"\ensuremath{\bigstar}",
    "☆": r"\ensuremath{\star}",
    "γ": r"\ensuremath{\gamma}",
    "¹": r"\textsuperscript{1}",
    "ᵀ": r"\textsuperscript{T}",
    "⁻": r"\textsuperscript{-}",
    "₁": r"\textsubscript{1}",
    "₂": r"\textsubscript{2}",
    "①": r"\textcircled{\scriptsize 1}",
    "②": r"\textcircled{\scriptsize 2}",
    "③": r"\textcircled{\scriptsize 3}",
    "④": r"\textcircled{\scriptsize 4}",
}

UNICODE_CODE_MAP: dict[str, str] = {
    "→": "->",
    "←": "<-",
    "↔": "<->",
    "⇒": "=>",
    "≈": "~=",
    "≤": "<=",
    "≥": ">=",
    "×": "x",
    "÷": "/",
    "±": "+/-",
    "⊙": "*",
    "★": "*",
    "☆": "*",
    "γ": "gamma",
    "ᵀ": "^T",
    "⁻": "-",
    "₁": "1",
    "₂": "2",
    "①": "(1)",
    "②": "(2)",
    "③": "(3)",
    "④": "(4)",
    "\u0303": "~",
}


def sanitize_code_text(text: str) -> str:
    """Replace characters unsupported by monospace fonts in Verbatim blocks."""
    out = text
    for src, dst in UNICODE_CODE_MAP.items():
        out = out.replace(src, dst)
    return out


def escape_latex_plain(text: str) -> str:
    """Escape plain LaTeX special characters and normalize tricky Unicode symbols."""
    text = text.replace("\u0303", "~")
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "&": r"\&",
        "#": r"\#",
        "_": r"\_",
        "%": r"\%",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    chars: list[str] = []
    for ch in text:
        if ch in replacements:
            chars.append(replacements[ch])
        elif ch in UNICODE_TEXT_MAP:
            chars.append(UNICODE_TEXT_MAP[ch])
        else:
            chars.append(ch)
    return "".join(chars)


def escape_inline_code(code: str) -> str:
    """Escape inline code for ``\\texttt{}`` with soft break points at delimiters."""
    code = sanitize_code_text(code)
    escaped = escape_latex_plain(code)
    # Insert \hspace{0pt} after natural code delimiters so long identifiers wrap cleanly
    out: list[str] = []
    break_chars = set("./-:=,()")
    i = 0
    n = len(escaped)
    while i < n:
        if escaped.startswith(r"\_", i):
            out.append(r"\_")
            if i + 2 < n:
                out.append(r"\hspace{0pt}")
            i += 2
            continue
        if escaped.startswith(r"\{", i) or escaped.startswith(r"\}", i):
            out.append(escaped[i : i + 2])
            i += 2
            continue
        if escaped.startswith(r"\text", i):
            brace_end = escaped.find("}", i)
            if brace_end != -1:
                out.append(escaped[i : brace_end + 1])
                i = brace_end + 1
                continue
        ch = escaped[i]
        out.append(ch)
        if ch in break_chars and i + 1 < n and escaped[i + 1] != " ":
            out.append(r"\hspace{0pt}")
        i += 1
    return "".join(out)


def _escape_fvextra_token(token: str) -> str:
    """Escape ``\\``, ``{``, ``}`` for ``Verbatim[commandchars=\\\\\\{\\}]``."""
    out: list[str] = []
    for ch in token:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "{":
            out.append(r"\{")
        elif ch == "}":
            out.append(r"\}")
        else:
            out.append(ch)
    return "".join(out)


def _wrap_macro_words(macro: str, text: str) -> str:
    """Apply a styling macro word-by-word so ``fvextra`` can break long lines safely."""
    parts = re.split(r"(\s+)", text)
    rendered: list[str] = []
    for part in parts:
        if not part:
            continue
        if part.isspace():
            rendered.append(part)
        else:
            rendered.append(rf"\{macro}{{{_escape_fvextra_token(part)}}}")
    return "".join(rendered)


def _highlight_python_line(line: str) -> str:
    """Highlight one Python line in traditional monochrome print style."""
    token_re = re.compile(
        r"""
        (?P<comment>\#[^\n]*)
        |(?P<string>(?:[rRbBfFuU]{0,2})(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'))
        |(?P<decorator>@[A-Za-z_][A-Za-z0-9_.]*)
        |(?P<ident>[A-Za-z_][A-Za-z0-9_]*)
        |(?P<number>\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)
        """,
        re.VERBOSE,
    )
    out: list[str] = []
    pos = 0
    for m in token_re.finditer(line):
        if m.start() > pos:
            out.append(_escape_fvextra_token(line[pos : m.start()]))
        kind = m.lastgroup
        val = m.group(0)
        if kind == "comment":
            out.append(_wrap_macro_words("codecm", val))
        elif kind == "string":
            out.append(_wrap_macro_words("codestr", val))
        elif kind == "decorator":
            out.append(rf"\codedec{{{_escape_fvextra_token(val)}}}")
        elif kind == "ident":
            if val in _PYTHON_KEYWORDS:
                out.append(rf"\codekw{{{_escape_fvextra_token(val)}}}")
            else:
                out.append(_escape_fvextra_token(val))
        elif kind == "number":
            out.append(rf"\codenum{{{_escape_fvextra_token(val)}}}")
        pos = m.end()
    if pos < len(line):
        out.append(_escape_fvextra_token(line[pos:]))
    return "".join(out)


def _highlight_bash_line(line: str) -> str:
    """Highlight one Bash line in traditional monochrome print style."""
    token_re = re.compile(
        r"""
        (?P<comment>\#[^\n]*)
        |(?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
        |(?P<flag>--?[A-Za-z0-9_-]+)
        |(?P<ident>[A-Za-z_][A-Za-z0-9_-]*)
        |(?P<number>\b\d+(?:\.\d+)?\b)
        """,
        re.VERBOSE,
    )
    out: list[str] = []
    pos = 0
    for m in token_re.finditer(line):
        if m.start() > pos:
            out.append(_escape_fvextra_token(line[pos : m.start()]))
        kind = m.lastgroup
        val = m.group(0)
        if kind == "comment":
            out.append(_wrap_macro_words("codecm", val))
        elif kind == "string":
            out.append(_wrap_macro_words("codestr", val))
        elif kind == "flag":
            out.append(rf"\codestr{{{_escape_fvextra_token(val)}}}")
        elif kind == "ident" and val in _BASH_KEYWORDS:
            out.append(rf"\codekw{{{_escape_fvextra_token(val)}}}")
        elif kind == "number":
            out.append(rf"\codenum{{{_escape_fvextra_token(val)}}}")
        else:
            out.append(_escape_fvextra_token(val))
        pos = m.end()
    if pos < len(line):
        out.append(_escape_fvextra_token(line[pos:]))
    return "".join(out)


def _highlight_bibtex_line(line: str) -> str:
    """Highlight one BibTeX line in traditional monochrome print style."""
    m_entry = re.match(r"^(@[a-zA-Z]+)\{([^,]+),(.*)$", line)
    if m_entry:
        return (
            rf"\codekw{{{_escape_fvextra_token(m_entry.group(1))}}}\{{"
            rf"\codedec{{{_escape_fvextra_token(m_entry.group(2))}}},"
            f"{_escape_fvextra_token(m_entry.group(3))}"
        )
    m_field = re.match(r"^(\s*)([a-zA-Z]+)(\s*=\s*)(.*)$", line)
    if m_field:
        return (
            f"{m_field.group(1)}"
            rf"\codekw{{{_escape_fvextra_token(m_field.group(2))}}}"
            f"{_escape_fvextra_token(m_field.group(3))}"
            f"{_escape_fvextra_token(m_field.group(4))}"
        )
    return _escape_fvextra_token(line)


def _highlight_text_line(line: str) -> str:
    """Highlight benchmark/log output headers & comments in monochrome print style."""
    stripped = line.lstrip()
    if stripped.startswith(("#", "===")):
        return _wrap_macro_words("codecm", line)
    return _escape_fvextra_token(line)


def highlight_code_latex(body: str, lang: str) -> str:
    """Convert code block body into monochrome-highlighted ``fvextra`` Verbatim content."""
    cleaned = sanitize_code_text(body)
    clean_lang = re.sub(r"^\{|\}$", "", lang.strip()).lower()
    lines = cleaned.splitlines()
    out_lines: list[str] = []
    for ln in lines:
        if clean_lang == "python":
            out_lines.append(_highlight_python_line(ln))
        elif clean_lang in {"bash", "sh", "shell"}:
            out_lines.append(_highlight_bash_line(ln))
        elif clean_lang == "bibtex":
            out_lines.append(_highlight_bibtex_line(ln))
        else:
            out_lines.append(_highlight_text_line(ln))
    return "\n".join(out_lines)


def to_pdf_bookmark_plain(raw_heading: str) -> str:
    """Produce a clean, human-readable Unicode string safe for ``hyperref`` PDF bookmarks."""
    text = raw_heading.strip()
    text = re.sub(r"`([^`\n]+)`", r"\1", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"\1", text)
    text = re.sub(
        r"（第\s*@sec-ch(\d+)-exercises\s*节）",
        lambda m: f"（见第 {int(m.group(1))} 章习题）",
        text,
    )
    text = re.sub(r"\$([^$]+)\$", lambda m: m.group(1), text)
    replacements = {
        r"\leftrightarrow": "↔",
        r"\rightarrow": "→",
        r"\times": "×",
        r"\sqrt": "√",
        r"\alpha": "α",
        r"\beta": "β",
        "^2": "²",
        "^3": "³",
        r"\\": "",
        "{": "",
        "}": "",
        "$": "",
        "^": "",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    # Escape only TeX specials that break \texorpdfstring arguments, keeping Unicode intact
    for src, dst in (("#", r"\#"), ("%", r"\%"), ("&", r"\&"), ("_", r"\_")):
        text = text.replace(src, dst)
    return re.sub(r"\s+", " ", text).strip()


class LatexConverter:
    """Convert Quarto `.qmd` prose into structured LaTeX chapters/appendices."""

    def __init__(self, mermaid_pdf_dir: Path | None = None) -> None:
        self.mermaid_pdf_dir = mermaid_pdf_dir
        self._placeholders: list[str] = []
        self._callout_stack: list[str] = []

    def _stash(self, latex_snippet: str) -> str:
        token = f"@@LATEXPH{len(self._placeholders)}@@"
        self._placeholders.append(latex_snippet)
        return token

    def _unstash(self, text: str) -> str:
        for _ in range(4):
            if "@@LATEXPH" not in text:
                break
            text = re.sub(
                r"@@LATEXPH(\d+)@@",
                lambda m: self._placeholders[int(m.group(1))],
                text,
            )
        return text

    def convert_inline(self, text: str) -> str:
        """Convert inline Markdown, math, crossrefs, citations, and evidence badges."""
        local_stash: list[str] = []

        def hold(val: str) -> str:
            tok = f"\x00INL{len(local_stash)}\x00"
            local_stash.append(val)
            return tok

        # 1. Restore any pre-stashed block tokens untouched
        text = re.sub(r"@@LATEXPH\d+@@", lambda m: hold(m.group(0)), text)

        # 2. Inline HTML badges and line breaks
        text = re.sub(
            r'<span class="evidence-tag">(.*?)</span>',
            lambda m: hold(rf"\evidencetag{{{escape_latex_plain(m.group(1))}}}"),
            text,
        )
        text = text.replace("<br/>", hold(r"\\ "))

        # 3. Inline code spans
        text = re.sub(
            r"`([^`\n]+)`",
            lambda m: hold(rf"\texttt{{{escape_inline_code(m.group(1))}}}"),
            text,
        )

        # 4. Inline math $...$ (avoid matching escaped \$ or empty $$)
        def hold_math(match: re.Match[str]) -> str:
            inner = match.group(1)
            return hold(f"${inner}$")

        text = re.sub(
            r"(?<!\\)\$(?!\$)((?:[^$\n\\]|\\.)+?)(?<!\\)\$",
            hold_math,
            text,
        )

        # 5. Markdown links [label](url)
        def hold_link(match: re.Match[str]) -> str:
            label = match.group(1)
            url = match.group(2).replace("#", r"\#").replace("%", r"\%").replace("&", r"\&")
            emph_label = self._apply_emphasis(label, local_stash)
            rendered_label = self._render_plain_segment(emph_label, local_stash)
            if rendered_label == url or url.endswith(label):
                return hold(rf"\url{{{url}}}")
            return hold(rf"\href{{{url}}}{{{rendered_label}}}")

        text = re.sub(r"(?<!!)\[([^\]]+)\]\((https?://[^)\s]+)\)", hold_link, text)

        # 6. Cross-references (@sec-, @fig-, @tbl-, @eq-)
        text = re.sub(
            r"(?<![a-zA-Z0-9_])@(sec-[a-zA-Z0-9_-]+)",
            lambda m: hold(rf"\ref{{{m.group(1)}}}"),
            text,
        )
        text = re.sub(
            r"(?<![a-zA-Z0-9_])@(fig-[a-zA-Z0-9_-]+)",
            lambda m: hold(rf"图~\ref{{{m.group(1)}}}"),
            text,
        )
        text = re.sub(
            r"(?<![a-zA-Z0-9_])@(tbl-[a-zA-Z0-9_-]+)",
            lambda m: hold(rf"表~\ref{{{m.group(1)}}}"),
            text,
        )
        text = re.sub(
            r"(?<![a-zA-Z0-9_])@(eq-[a-zA-Z0-9_-]+)",
            lambda m: hold(rf"式~\eqref{{{m.group(1)}}}"),
            text,
        )

        # 7. Citations: [@a; @b] or single @key
        def hold_bracket_cite(match: re.Match[str]) -> str:
            keys = re.findall(r"@([a-zA-Z][a-zA-Z0-9_-]*)", match.group(1))
            if not keys:
                return match.group(0)
            return hold(rf"\cite{{{','.join(keys)}}}")

        text = re.sub(r"\[((?:@[a-zA-Z][a-zA-Z0-9_-]*[;,\s]*)+)\]", hold_bracket_cite, text)
        text = re.sub(
            r"(?<![a-zA-Z0-9_.])@([a-zA-Z][a-zA-Z0-9_-]*\d{4}[a-zA-Z0-9_-]*)",
            lambda m: hold(rf"\cite{{{m.group(1)}}}"),
            text,
        )

        # 8. Bold and Italic
        text = self._apply_emphasis(text, local_stash)

        return self._render_plain_segment(text, local_stash)

    def _apply_emphasis(self, text: str, local_stash: list[str]) -> str:
        def hold(val: str) -> str:
            tok = f"\x00INL{len(local_stash)}\x00"
            local_stash.append(val)
            return tok

        def hold_bold(match: re.Match[str]) -> str:
            inner = self._render_plain_segment(match.group(1), local_stash)
            return hold(rf"\textbf{{{inner}}}")

        def hold_italic(match: re.Match[str]) -> str:
            inner = self._render_plain_segment(match.group(1), local_stash)
            return hold(rf"\emph{{{inner}}}")

        text = re.sub(r"\*\*(.+?)\*\*", hold_bold, text)
        return re.sub(r"(?<!\*)\*([^\n*]+?)\*(?!\*)", hold_italic, text)

    def _render_plain_segment(self, text: str, local_stash: list[str]) -> str:
        parts = re.split(r"(\x00INL\d+\x00)", text)
        rebuilt: list[str] = []
        for part in parts:
            if part.startswith("\x00INL") and part.endswith("\x00"):
                idx = int(part[4:-1])
                rebuilt.append(local_stash[idx])
            else:
                rebuilt.append(escape_latex_plain(part))
        return "".join(rebuilt)

    @staticmethod
    def _estimate_math_plain(expr: str) -> str:
        s = re.sub(r"\\(?:mathrm|mathbf|text|operatorname|mathcal|mathbb)\{([^}]*)\}", r"\1", expr)
        s = re.sub(r"\\(?:to|rightarrow|leftarrow|leftrightarrow|implies)\b", "->", s)
        s = re.sub(r"\\(?:approx|le|ge|neq|equiv|cdot|times|wedge|vee)\b", "x", s)
        s = re.sub(r"\\(?:lceil|rceil|lfloor|rfloor|big|Big|bigl|bigr|left|right)\b", "|", s)
        s = re.sub(r"\\[,;!]", "", s)
        s = re.sub(r"\\[a-zA-Z]+", "X", s)
        return re.sub(r"[{}_^]", "", s)

    @classmethod
    def _visible_display_width(cls, cell: str) -> float:
        visible = re.sub(r"\$([^$]*)\$", lambda m: cls._estimate_math_plain(m.group(1)), cell)
        visible = re.sub(r"[`*]", "", visible)
        visible = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", visible)
        score = 0.0
        for ch in visible:
            score += 1.8 if ord(ch) > 127 else 1.0
        return min(score, 58.0)

    @classmethod
    def _min_unbreakable_fraction(cls, cell: str) -> float:
        """Estimate min column fraction so unbreakable math/ASCII tokens do not overflow."""
        max_pt = 0.0
        for m in re.finditer(r"\$([^$]+)\$", cell):
            math_plain = cls._estimate_math_plain(m.group(1))
            for seg in re.split(r"(?:->|,\s+)", math_plain):
                seg_s = seg.strip()
                if seg_s:
                    w_pt = sum(9.5 if ord(c) > 127 else 5.8 for c in seg_s)
                    max_pt = max(max_pt, w_pt)
        plain = re.sub(r"\$[^$]+\$", " ", cell)
        plain = re.sub(
            r"`([^`\n]+)`", lambda m: " ".join(re.split(r"[./\-:=,()_]+", m.group(1))), plain
        )
        plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain)
        plain = plain.replace("*", "")
        for tok in re.split(r"[\s/()（）【】、，。：；]+", plain):
            if tok and all(ord(c) < 128 for c in tok):
                max_pt = max(max_pt, len(tok) * 5.8)
        if max_pt <= 0.0:
            return 0.09
        return min(0.36, max(0.09, (max_pt + 12.0) / 462.0))

    def _render_table(self, table_lines: list[str], caption: str, label: str | None) -> str:
        def split_row(row: str) -> list[str]:
            stripped = row.strip()
            if stripped.startswith("|"):
                stripped = stripped[1:]
            if stripped.endswith("|"):
                stripped = stripped[:-1]
            return [c.strip() for c in stripped.split("|")]

        headers = split_row(table_lines[0])
        align_cells = split_row(table_lines[1])
        body_rows = [split_row(r) for r in table_lines[2:]]
        ncols = len(headers)

        max_lens = [max(self._visible_display_width(h), 6.0) for h in headers]
        min_fracs = [self._min_unbreakable_fraction(h) for h in headers]
        for row in body_rows:
            for i in range(min(len(row), ncols)):
                max_lens[i] = max(max_lens[i], self._visible_display_width(row[i]))
                min_fracs[i] = max(min_fracs[i], self._min_unbreakable_fraction(row[i]))

        weights = [max(w**0.72, 2.5) for w in max_lens]
        total_weight = sum(weights)
        # Subtract 2\tabcolsep explicitly so exact table width fits 0.98\linewidth
        avail = 0.98
        raw_widths = [max(min_fracs[i], avail * (w / total_weight)) for i, w in enumerate(weights)]
        excess = sum(raw_widths) - avail
        if excess > 1e-6:
            reducible = [max(0.0, raw_widths[i] - min_fracs[i]) for i in range(ncols)]
            total_reducible = sum(reducible)
            if total_reducible >= excess and total_reducible > 1e-6:
                widths = [
                    raw_widths[i] - excess * (reducible[i] / total_reducible) for i in range(ncols)
                ]
            else:
                scale = avail / sum(raw_widths)
                widths = [w * scale for w in raw_widths]
        else:
            widths = raw_widths

        col_specs: list[str] = []
        for i, raw_align in enumerate(align_cells[:ncols]):
            width = widths[i]
            dim_expr = rf"\dimexpr {width:.4f}\linewidth - 2\tabcolsep\relax"
            if raw_align.startswith(":") and raw_align.endswith(":"):
                col_specs.append(rf">{{\centering\arraybackslash\hspace{{0pt}}}}p{{{dim_expr}}}")
            elif raw_align.endswith(":"):
                col_specs.append(rf">{{\raggedleft\arraybackslash\hspace{{0pt}}}}p{{{dim_expr}}}")
            else:
                col_specs.append(rf">{{\raggedright\arraybackslash\hspace{{0pt}}}}p{{{dim_expr}}}")
        while len(col_specs) < ncols:
            dim_expr = rf"\dimexpr {avail / ncols:.4f}\linewidth - 2\tabcolsep\relax"
            col_specs.append(rf">{{\raggedright\arraybackslash\hspace{{0pt}}}}p{{{dim_expr}}}")

        lines_out = [
            "{",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{longtable}{" + "".join(col_specs) + "}",
        ]
        if caption:
            lbl = rf"\label{{{label}}}" if label else ""
            lines_out.append(rf"\caption{{{self.convert_inline(caption)}}}{lbl} \\")
        lines_out.append(r"\toprule")
        hdr_rendered = " & ".join(rf"\textbf{{{self.convert_inline(c)}}}" for c in headers)
        lines_out.append(hdr_rendered + r" \\")
        lines_out.append(r"\midrule")
        lines_out.append(r"\endfirsthead")
        lines_out.append(r"\toprule")
        lines_out.append(hdr_rendered + r" \\")
        lines_out.append(r"\midrule")
        lines_out.append(r"\endhead")
        lines_out.append(r"\bottomrule")
        lines_out.append(r"\endfoot")

        for row in body_rows:
            padded = (row + [""] * ncols)[:ncols]
            row_tex = " & ".join(self.convert_inline(cell) for cell in padded)
            lines_out.append(row_tex + r" \\")
        lines_out.append(r"\end{longtable}")
        lines_out.append("}")
        return "\n".join(lines_out)

    def _render_mermaid(self, code: str) -> str:
        label_m = re.search(r"^%%\|\s*label:\s*(\S+)", code, re.M)
        cap_m = re.search(r'^%%\|\s*fig-cap:\s*"([^"]+)"', code, re.M)
        label = label_m.group(1) if label_m else None
        caption = cap_m.group(1) if cap_m else "系统流程与架构示意"

        if self.mermaid_pdf_dir and label:
            pdf_candidate = self.mermaid_pdf_dir / f"{label}.pdf"
            if pdf_candidate.is_file():
                lbl = rf"\label{{{label}}}"
                cap_tex = self.convert_inline(caption)
                return (
                    r"\begin{figure}[htbp]"
                    "\n"
                    r"\centering"
                    "\n"
                    rf"\includegraphics[width=0.94\linewidth,height=0.48\textheight,keepaspectratio]{{mermaid/{pdf_candidate.name}}}"
                    "\n"
                    rf"\caption{{{cap_tex}}}{lbl}"
                    "\n"
                    r"\end{figure}"
                )

        body_lines = [
            ln for ln in code.splitlines() if not ln.strip().startswith("%%|") and ln.strip()
        ]
        cleaned_code = sanitize_code_text("\n".join(body_lines))
        lbl = rf"\label{{{label}}}" if label else ""
        cap_tex = self.convert_inline(caption)
        return (
            r"\begin{figure}[htbp]"
            "\n"
            r"\begin{tcolorbox}[colback=papertint,colframe=rulegray,boxrule=0.5pt,arc=1.5pt,"
            r"left=8pt,right=8pt,top=6pt,bottom=6pt]"
            "\n"
            r"{\small\textbf{架构流程图文本描述：}}"
            "\n"
            r"\begin{Verbatim}[fontsize=\footnotesize,breaklines=true,breakanywhere=true]"
            "\n" + cleaned_code + "\n"
            r"\end{Verbatim}"
            "\n"
            r"\end{tcolorbox}"
            "\n"
            rf"\caption{{{cap_tex}}}{lbl}"
            "\n"
            r"\end{figure}"
        )

    def convert_document(self, qmd_text: str, *, unnumbered_chapter: bool = False) -> str:
        """Convert one `.qmd` chapter/preface/appendix into LaTeX body text."""
        self._placeholders = []
        text = qmd_text.replace("\r\n", "\n")

        if text.startswith("---\n"):
            text = re.sub(r"^---\n.*?\n---\n+", "", text, count=1, flags=re.S)

        # 1. Extract Code fences (with monochrome print syntax highlighting)
        def repl_fence(match: re.Match[str]) -> str:
            lang = match.group(1).strip()
            body = match.group(2).rstrip("\n")
            if lang in {"mermaid", "{mermaid}"}:
                return self._stash(self._render_mermaid(body))
            highlighted = highlight_code_latex(body, lang)
            box = (
                r"\begin{tcolorbox}[breakable,colback=codebg,colframe=rulegray,"
                r"boxrule=0.5pt,leftrule=0.5pt,arc=1.5pt,"
                r"left=7pt,right=7pt,top=5pt,bottom=5pt,pad at break=3pt]"
                "\n"
                r"\begin{Verbatim}[commandchars=\\\{\},fontsize=\footnotesize,"
                r"breaklines=true,breakanywhere=true]"
                "\n" + highlighted + "\n"
                r"\end{Verbatim}"
                "\n"
                r"\end{tcolorbox}"
            )
            return self._stash(box)

        text = re.sub(r"```([^\n]*)\n(.*?)```", repl_fence, text, flags=re.S)

        # 2. Extract Display Math $$ ... $$ {#eq-...}
        def repl_eq(match: re.Match[str]) -> str:
            body = match.group(1).strip()
            eq_label = match.group(2)
            if eq_label:
                return self._stash(
                    f"\\begin{{equation}}\\label{{{eq_label}}}\n{body}\n\\end{{equation}}"
                )
            return self._stash(f"\\[\n{body}\n\\]")

        text = re.sub(
            r"\$\$\n?(.*?)\n?\$\$(?:\s*\{#(eq-[a-zA-Z0-9_-]+)\})?",
            repl_eq,
            text,
            flags=re.S,
        )

        # 3. Extract Figures ![cap](path){#fig-...}
        def repl_fig(match: re.Match[str]) -> str:
            caption = match.group(1).strip()
            rel_path = match.group(2).strip()
            attrs = match.group(3) or ""
            label_m = re.search(r"#(fig-[a-zA-Z0-9_-]+)", attrs)
            stem = Path(rel_path).stem
            lbl = rf"\label{{{label_m.group(1)}}}" if label_m else ""
            cap_tex = self.convert_inline(caption)
            return self._stash(
                r"\begin{figure}[htbp]"
                "\n"
                r"\centering"
                "\n"
                rf"\includegraphics[width=0.94\linewidth,height=0.48\textheight,keepaspectratio]{{figures/{stem}.pdf}}"
                "\n"
                rf"\caption{{{cap_tex}}}{lbl}"
                "\n"
                r"\end{figure}"
            )

        text = re.sub(
            r"!\[(.*?)\]\(([^)]+)\)(?:\{([^}]*)\})?",
            repl_fig,
            text,
        )

        # 4. Line-by-line structural conversion
        lines = text.splitlines()
        out: list[str] = []
        i = 0
        list_stack: list[str] = []

        def close_lists(target_depth: int = 0) -> None:
            while len(list_stack) > target_depth:
                env = list_stack.pop()
                out.append(rf"\end{{{env}}}")

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            if not stripped:
                out.append("")
                i += 1
                continue

            # Horizontal rules: omit right before headings; use subtle centered break elsewhere
            if stripped in {"---", "***", "___"}:
                close_lists(0)
                k = i + 1
                while k < len(lines) and not lines[k].strip():
                    k += 1
                if k < len(lines) and re.match(r"^#{1,4}\s+", lines[k].strip()):
                    i += 1
                    continue
                out.append(
                    r"\par\vspace{0.45em}\noindent\hspace*{\fill}"
                    r"{\color{rulegray}\rule{0.24\linewidth}{0.4pt}}"
                    r"\hspace*{\fill}\par\vspace{0.45em}"
                )
                i += 1
                continue

            # Callout start: ::: {.callout-xxx ...}
            callout_m = re.match(
                r"^:::\s*\{\.callout-(note|tip|warning|important)([^}]*)\}\s*$", stripped
            )
            if callout_m:
                close_lists(0)
                kind = callout_m.group(1)
                attrs = callout_m.group(2)
                title_m = re.search(r'title="([^"]*)"', attrs)
                raw_title = title_m.group(1) if title_m else kind.title()
                raw_title = _INTERACTIVE_TITLE_SUFFIX_RE.sub("", raw_title).strip()
                title_tex = self.convert_inline(raw_title)

                # Measure callout body to keep short/medium callouts unbreakable
                body_lines_cnt = 0
                body_chars_cnt = 0
                scan = i + 1
                while scan < len(lines):
                    sc_s = lines[scan].strip()
                    if sc_s == ":::" or sc_s.startswith(":::END_"):
                        break
                    if sc_s:
                        body_lines_cnt += 1
                        body_chars_cnt += len(sc_s)
                    scan += 1
                opt = "[breakable]" if (body_lines_cnt > 12 or body_chars_cnt > 650) else ""
                out.append(rf"\begin{{callout{kind}}}{opt}{{{title_tex}}}")
                i += 1
                continue

            if stripped == ":::":
                close_lists(0)
                if self._callout_stack:
                    kind = self._callout_stack.pop()
                    out.append(rf"\end{{callout{kind}}}")
                i += 1
                continue

            # Headings (#, ##, ###, ####)
            hdr_m = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
            if hdr_m:
                close_lists(0)
                level = len(hdr_m.group(1))
                raw_heading = hdr_m.group(2)
                attr_m = re.search(r"\s*\{([^}]*)\}\s*$", raw_heading)
                attrs = attr_m.group(1) if attr_m else ""
                clean_title = (
                    raw_heading[: attr_m.start()].strip() if attr_m else raw_heading.strip()
                )
                title_tex = self.convert_inline(clean_title)
                bookmark_plain = to_pdf_bookmark_plain(clean_title)
                heading_arg = (
                    rf"\texorpdfstring{{{title_tex}}}{{{bookmark_plain}}}"
                    if title_tex != bookmark_plain
                    else title_tex
                )
                lbl_m = re.search(r"#(sec-[a-zA-Z0-9_-]+)", attrs)
                is_unnumbered = ".unnumbered" in attrs or unnumbered_chapter

                if level == 1:
                    if is_unnumbered:
                        out.append(rf"\chapter*{{{heading_arg}}}")
                        out.append(rf"\addcontentsline{{toc}}{{chapter}}{{{heading_arg}}}")
                        out.append(rf"\markboth{{{bookmark_plain}}}{{{bookmark_plain}}}")
                    else:
                        out.append(rf"\chapter{{{heading_arg}}}")
                elif level == 2:
                    cmd = r"\section*" if is_unnumbered else r"\section"
                    out.append(rf"{cmd}{{{heading_arg}}}")
                elif level == 3:
                    cmd = r"\subsection*" if is_unnumbered else r"\subsection"
                    out.append(rf"{cmd}{{{heading_arg}}}")
                else:
                    out.append(rf"\subsubsection*{{{heading_arg}}}")

                if lbl_m:
                    out.append(rf"\label{{{lbl_m.group(1)}}}")
                i += 1
                continue

            # Markdown Table
            if (
                stripped.startswith("|")
                and i + 1 < len(lines)
                and re.match(r"^\|[\s:|-]+\|\s*$", lines[i + 1].strip())
            ):
                close_lists(0)
                tbl_lines = [lines[i], lines[i + 1]]
                j = i + 2
                while j < len(lines) and lines[j].strip().startswith("|"):
                    tbl_lines.append(lines[j])
                    j += 1
                caption = ""
                tbl_label: str | None = None
                k = j
                while k < len(lines) and not lines[k].strip():
                    k += 1
                if k < len(lines) and lines[k].strip().startswith(": "):
                    cap_line = lines[k].strip()[2:].strip()
                    lbl_m = re.search(r"\s*\{#(tbl-[a-zA-Z0-9_-]+)\}\s*$", cap_line)
                    if lbl_m:
                        tbl_label = lbl_m.group(1)
                        caption = cap_line[: lbl_m.start()].strip()
                    else:
                        caption = cap_line
                    j = k + 1
                out.append(self._render_table(tbl_lines, caption, tbl_label))
                i = j
                continue

            # List items (- or 1.)
            list_m = re.match(r"^(\s*)(-|\d+\.)\s+(.*)$", line)
            if list_m:
                indent = len(list_m.group(1))
                kind = "itemize" if list_m.group(2) == "-" else "enumerate"
                depth = 1 if indent < 2 else 2
                while len(list_stack) >= depth and (
                    len(list_stack) > depth or list_stack[-1] != kind
                ):
                    out.append(rf"\end{{{list_stack.pop()}}}")
                while len(list_stack) < depth:
                    out.append(rf"\begin{{{kind}}}")
                    list_stack.append(kind)
                out.append(rf"\item {self.convert_inline(list_m.group(3))}")
                i += 1
                continue

            if list_stack and line.startswith("  ") and stripped:
                out.append(self.convert_inline(stripped))
                i += 1
                continue

            close_lists(0)
            if stripped.startswith("> "):
                out.append(rf"\begin{{quote}}{self.convert_inline(stripped[2:])}\end{{quote}}")
            else:
                out.append(self.convert_inline(line))
            i += 1

        close_lists(0)
        return self._unstash("\n".join(out))

    def convert_with_callout_stack(self, qmd_text: str, *, unnumbered_chapter: bool = False) -> str:
        """Convert while tracking callout types cleanly via an explicit stack."""
        self._callout_stack = []
        text_lines = qmd_text.splitlines()
        cleaned_lines: list[str] = []
        stack: list[str] = []
        for ln in text_lines:
            s = ln.strip()
            cm = re.match(r"^:::\s*\{\.callout-(note|tip|warning|important)([^}]*)\}\s*$", s)
            if cm:
                stack.append(cm.group(1))
                cleaned_lines.append(ln)
            elif s == ":::" and stack:
                kind = stack.pop()
                cleaned_lines.append(f":::END_{kind}:::")
            else:
                cleaned_lines.append(ln)

        result = self.convert_document(
            "\n".join(cleaned_lines), unnumbered_chapter=unnumbered_chapter
        )
        for kind in ("note", "tip", "warning", "important"):
            result = result.replace(f":::END\\_{kind}:::", rf"\end{{callout{kind}}}")
        return result


def build_font_and_geometry_preamble(mode: str) -> str:
    """Return geometry (placed before fancyhdr) and clean modern font definitions."""
    if mode not in {"digital", "print"}:
        raise ValueError(f"Unsupported PDF layout mode: {mode!r}")

    if mode == "print":
        geom_opts = (
            "a4paper,twoside,top=25mm,bottom=25mm,inner=27mm,outer=20mm,"
            "headheight=24pt,headsep=14pt,footskip=24pt"
        )
    else:
        geom_opts = (
            "a4paper,top=25mm,bottom=25mm,left=23mm,right=23mm,"
            "headheight=24pt,headsep=14pt,footskip=24pt"
        )

    return rf"""
\usepackage{{geometry}}
\geometry{{{geom_opts}}}

% 字体配置：优先使用 TeX Live / 系统完整字重字体，杜绝 SimSun / FangSong / lmroman 警告
\IfFontExistsTF{{TeX Gyre Termes}}{{%
  \setmainfont{{TeX Gyre Termes}}%
}}{{}}
\IfFontExistsTF{{TeX Gyre Heros}}{{%
  \setsansfont{{TeX Gyre Heros}}%
}}{{}}
\IfFontExistsTF{{Consolas}}{{%
  \setmonofont[Scale=0.88]{{Consolas}}%
}}{{%
  \IfFontExistsTF{{DejaVu Sans Mono}}{{%
    \setmonofont[Scale=0.86]{{DejaVu Sans Mono}}%
  }}{{%
    \IfFontExistsTF{{TeX Gyre Cursor}}{{%
      \setmonofont[Scale=0.90]{{TeX Gyre Cursor}}%
    }}{{}}%
  }}%
}}
\IfFontExistsTF{{Noto Serif CJK SC}}{{%
  \setCJKmainfont{{Noto Serif CJK SC}}[BoldFont={{* Bold}},%
    ItalicFont={{FandolKai-Regular.otf}},BoldItalicFont={{* Bold}}]%
  \setCJKsansfont{{Noto Sans CJK SC}}[BoldFont={{* Bold}}]%
}}{{%
  \IfFontExistsTF{{FandolSong-Regular.otf}}{{%
    \setCJKmainfont{{FandolSong-Regular.otf}}[BoldFont=FandolSong-Bold.otf,%
      ItalicFont=FandolKai-Regular.otf,BoldItalicFont=FandolHei-Bold.otf]%
    \setCJKsansfont{{FandolHei-Regular.otf}}[BoldFont=FandolHei-Bold.otf]%
  }}{{}}%
}}
"""


BOOK_TEX_PREAMBLE = r"""
\usepackage{longtable}
\usepackage{graphicx}
\usepackage{fancyvrb}
\usepackage{fvextra}
\usepackage{enumitem}
\usepackage{caption}
\usepackage[numbers,sort&compress]{natbib}
\usepackage{xurl}
\usepackage{hyperref}

\hypersetup{
  colorlinks=true,
  linkcolor=inkblack,
  citecolor=inkdark,
  urlcolor=inkdark,
  pdftitle={大模型推理系统：从第一性原理到大规模工程实践},
  pdfauthor={Peiyao Duan}
}

\pdfstringdefDisableCommands{%
  \def\texttt#1{#1}%
  \def\textbf#1{#1}%
  \def\emph#1{#1}%
  \def\evidencetag#1{[#1]}%
  \def\ensuremath#1{#1}%
  \def\textsuperscript#1{^#1}%
  \def\textsubscript#1{_#1}%
  \def\textcircled#1{#1}%
  \def\hspace#1{}%
}

\setlist[itemize]{leftmargin=1.8em,itemsep=2pt,topsep=4pt}
\setlist[enumerate]{leftmargin=2.0em,itemsep=2pt,topsep=4pt}
\setlength{\LTcapwidth}{\linewidth}
\captionsetup{font=small,labelfont=bf,justification=raggedright,singlelinecheck=true}

% 代码高亮宏（传统黑白印刷阶梯：关键字加粗、注释斜体浅灰、字符串与数字深灰）
\newcommand{\codekw}[1]{\textbf{\textcolor{inkblack}{#1}}}
\newcommand{\codecm}[1]{\textit{\textcolor{inkmuted}{#1}}}
\newcommand{\codestr}[1]{\textcolor{inkdark}{#1}}
\newcommand{\codenum}[1]{\textcolor{inkdark}{#1}}
\newcommand{\codedec}[1]{\textbf{\textcolor{inkdark}{#1}}}

% 教学卡片盒：统一采用四边细框线与单色灰阶顶栏，禁用左侧粗色条
\newtcolorbox{calloutnote}[2][]{%
  enhanced,parbox=false,
  colback=white,colframe=rulegray,colbacktitle=headertint,coltitle=inkblack,
  fonttitle=\bfseries\small,title={#2},
  boxrule=0.5pt,leftrule=0.5pt,titlerule=0.4pt,arc=1.5pt,
  top=6pt,bottom=6pt,left=8pt,right=8pt,pad at break=3pt,
  before upper={\clubpenalty=10000\widowpenalty=10000\setlength{\parskip}{0.35em}},
  #1
}
\newtcolorbox{callouttip}[2][]{%
  enhanced,parbox=false,
  colback=papertint,colframe=rulegray,colbacktitle=headertint,coltitle=inkblack,
  fonttitle=\bfseries\small,title={#2},
  boxrule=0.5pt,leftrule=0.5pt,titlerule=0.4pt,arc=1.5pt,
  top=6pt,bottom=6pt,left=8pt,right=8pt,pad at break=3pt,
  before upper={\clubpenalty=10000\widowpenalty=10000\setlength{\parskip}{0.35em}},
  #1
}
\newtcolorbox{calloutwarning}[2][]{%
  enhanced,parbox=false,
  colback=white,colframe=ruledark,colbacktitle=headertint,coltitle=inkblack,
  fonttitle=\bfseries\small,title={#2},
  boxrule=0.6pt,leftrule=0.6pt,titlerule=0.45pt,arc=1.5pt,
  top=6pt,bottom=6pt,left=8pt,right=8pt,pad at break=3pt,
  before upper={\clubpenalty=10000\widowpenalty=10000\setlength{\parskip}{0.35em}},
  #1
}
\newtcolorbox{calloutimportant}[2][]{%
  enhanced,parbox=false,
  colback=papertint,colframe=inkblack,colbacktitle=headertint,coltitle=inkblack,
  fonttitle=\bfseries\small,title={#2},
  boxrule=0.7pt,leftrule=0.7pt,titlerule=0.5pt,arc=1.5pt,
  top=6pt,bottom=6pt,left=8pt,right=8pt,pad at break=3pt,
  before upper={\clubpenalty=10000\widowpenalty=10000\setlength{\parskip}{0.35em}},
  #1
}

\newcommand{\evidencetag}[1]{%
  \tcbox[on line,colback=papertint,colframe=ruledark,boxrule=0.4pt,arc=1.5pt,
         left=2.5pt,right=2.5pt,top=0.8pt,bottom=0.8pt]{\scriptsize\bfseries\color{inkblack}#1}%
}
\xeCJKsetup{CJKmath=true}
"""


def _build_title_page(manifest: BookManifest, mode: str) -> str:
    """Build a traditional monochrome textbook cover and optional print verso page."""
    formatted_date = format_chinese_date(manifest.date)
    cover = [
        r"\begin{titlepage}",
        r"\thispagestyle{empty}",
        r"\noindent{\color{inkblack}\rule{\linewidth}{1.2pt}}\\[2pt]",
        r"\noindent{\color{rulegray}\rule{\linewidth}{0.4pt}}",
        r"\vspace{2.6cm}",
        r"\begin{flushleft}",
        r"{\small\scshape\color{inkmuted} OPEN-SOURCE MONOGRAPH SERIES · 第一版\par}",
        r"\vspace{0.9cm}",
        rf"{{\fontsize{{26}}{{34}}\selectfont\bfseries\color{{inkblack}} "
        rf"{escape_latex_plain(html.unescape(manifest.title))}\par}}",
        r"\vspace{0.65cm}",
        rf"{{\Large\color{{inkdark}} {escape_latex_plain(manifest.subtitle)}\par}}"
        if manifest.subtitle
        else "",
        r"\vspace{0.9cm}",
        r"{\color{ruledark}\rule{4.5cm}{0.8pt}}",
        r"\vspace{1.6cm}",
        rf"{{\large\bfseries\color{{inkblack}} "
        rf"{escape_latex_plain(manifest.author)} \quad 著\par}}",
        r"\vspace{0.35cm}",
        rf"{{\normalsize\color{{inkmuted}} {escape_latex_plain(formatted_date)}\par}}",
        r"\end{flushleft}",
        r"\vfill",
        r"\noindent{\color{rulegray}\rule{\linewidth}{0.4pt}}\\[6pt]",
        r"{\small\color{inkmuted} 本书文字、原创矢量配图与习题采用 \textbf{CC BY-NC-SA 4.0} "
        r"国际许可协议发布（仅限个人学习与非商业学术教学用途）。\\[4pt]",
        r"在线电子书：\url{https://dpy22.github.io/ai-infra-book/} \quad "
        r"公开仓库：\url{https://github.com/dpy22/ai-infra-book}\par}",
        r"\end{titlepage}",
    ]
    if mode == "print":
        cover.extend(
            [
                r"\newpage",
                r"\thispagestyle{empty}",
                r"\vspace*{\fill}",
                r"\begin{flushleft}",
                r"{\small\color{inkmuted}",
                rf"\textbf{{{escape_latex_plain(html.unescape(manifest.title))}}}\\[4pt]",
                rf"作者：{escape_latex_plain(manifest.author)}\\[2pt]",
                rf"版本日期：{escape_latex_plain(formatted_date)}（传统双面装订印刷版）\\[6pt]",
                r"许可协议：Creative Commons Attribution-NonCommercial-ShareAlike 4.0 "
                r"International (CC BY-NC-SA 4.0)\\[2pt]",
                r"项目主页：\url{https://github.com/dpy22/ai-infra-book}",
                r"}",
                r"\end{flushleft}",
                r"\clearpage",
            ]
        )
    return "\n".join(line for line in cover if line)


def build_latex_source(
    repo_root: Path,
    work_dir: Path,
    manifest: BookManifest,
    *,
    mermaid_pdf_dir: Path | None = None,
    mode: str = "digital",
) -> Path:
    """Assemble ``main.tex`` inside ``work_dir`` alongside preamble and bibliography."""
    if mode not in {"digital", "print"}:
        raise ValueError(f"Unsupported PDF layout mode: {mode!r}")

    book_dir = repo_root / "book"
    user_preamble = (book_dir / "latex" / "preamble.tex").read_text(encoding="utf-8")
    shutil.copy2(book_dir / manifest.bibliography, work_dir / manifest.bibliography)

    side_opt = "twoside,openright" if mode == "print" else "oneside,openany"
    converter = LatexConverter(mermaid_pdf_dir=mermaid_pdf_dir)

    tex_parts: list[str] = [
        rf"\documentclass[a4paper,12pt,UTF8,{side_opt},fontset=fandol]{{ctexbook}}",
        build_font_and_geometry_preamble(mode),
        user_preamble,
        BOOK_TEX_PREAMBLE,
        r"\begin{document}",
        _build_title_page(manifest, mode),
        r"\frontmatter",
        r"\tableofcontents",
        r"\listoffigures",
        r"\listoftables",
    ]

    if manifest.preface:
        pref_text = (book_dir / manifest.preface).read_text(encoding="utf-8")
        tex_parts.append(converter.convert_with_callout_stack(pref_text, unnumbered_chapter=True))

    tex_parts.append(r"\mainmatter")
    for part in manifest.parts:
        clean_part_title = strip_part_prefix(part.title)
        part_tex = escape_latex_plain(clean_part_title)
        part_plain = to_pdf_bookmark_plain(clean_part_title)
        part_arg = (
            rf"\texorpdfstring{{{part_tex}}}{{{part_plain}}}"
            if part_tex != part_plain
            else part_tex
        )
        tex_parts.append(rf"\part{{{part_arg}}}")
        for ch_rel in part.chapters:
            ch_text = (book_dir / ch_rel).read_text(encoding="utf-8")
            tex_parts.append(converter.convert_with_callout_stack(ch_text))

    tex_parts.append(r"\appendix")
    tex_parts.append(r"\ctexset{chapter={name={附录,},number={\Alph{chapter}}}}")
    for app_rel in manifest.appendices:
        app_text = (book_dir / app_rel).read_text(encoding="utf-8")
        tex_parts.append(converter.convert_with_callout_stack(app_text))

    tex_parts.extend(
        [
            r"\backmatter",
            r"\bibliographystyle{unsrtnat}",
            rf"\bibliography{{{Path(manifest.bibliography).stem}}}",
            r"\end{document}",
        ]
    )

    main_tex = work_dir / "main.tex"
    main_tex.write_text("\n\n".join(p for p in tex_parts if p), encoding="utf-8")
    return main_tex


def compile_xelatex(work_dir: Path, tex_bin_dir: Path) -> Path:
    """Run XeLaTeX -> BibTeX -> XeLaTeX -> XeLaTeX inside ``work_dir``."""
    xelatex_exe = tex_bin_dir / (
        "xelatex.exe" if (tex_bin_dir / "xelatex.exe").is_file() else "xelatex"
    )
    bibtex_exe = tex_bin_dir / (
        "bibtex.exe" if (tex_bin_dir / "bibtex.exe").is_file() else "bibtex"
    )

    def run_step(cmd: list[str], label: str) -> None:
        print(f"Running {label}...")
        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            log_tail = "\n".join(proc.stdout.splitlines()[-40:])
            raise RuntimeError(f"{label} failed (rc={proc.returncode}):\n{log_tail}\n{proc.stderr}")

    xelatex_cmd = [str(xelatex_exe), "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    run_step(xelatex_cmd, "xelatex pass 1")
    run_step([str(bibtex_exe), "main"], "bibtex")
    run_step(xelatex_cmd, "xelatex pass 2")
    run_step(xelatex_cmd, "xelatex pass 3")

    out_pdf = work_dir / "main.pdf"
    if not out_pdf.is_file():
        raise RuntimeError(f"Expected compiled PDF at {out_pdf}")
    return out_pdf


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Compile full Quarto textbook into PDF via XeLaTeX."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root containing book/.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="Staging directory accessible by Windows TeX Live (e.g., /mnt/d/Temp/...).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Final output PDF path (default: <repo-root>/dist/ai-infra-book.pdf).",
    )
    parser.add_argument(
        "--mode",
        choices=("digital", "print"),
        default="digital",
        help=(
            "PDF layout mode: 'digital' (single-sided A4, default) or 'print' (two-sided binding)."
        ),
    )
    parser.add_argument(
        "--mermaid-dir",
        type=Path,
        default=None,
        help="Optional directory with pre-rendered Mermaid SVG/PDF diagrams.",
    )
    parser.add_argument(
        "--tex-bin-dir",
        type=Path,
        default=None,
        help="Directory containing xelatex and bibtex executables.",
    )
    parser.add_argument(
        "--inkscape",
        type=Path,
        default=None,
        help="Path to Inkscape executable.",
    )
    parser.add_argument(
        "--force-svg",
        action="store_true",
        help="Re-convert all SVGs even if cached PDFs look up-to-date.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    repo_root: Path = args.repo_root.resolve()
    book_dir = repo_root / "book"
    work_dir: Path = args.work_dir
    output_pdf: Path = (args.output or (repo_root / "dist" / "ai-infra-book.pdf")).resolve()

    if args.tex_bin_dir:
        tex_bin_dir = args.tex_bin_dir
    else:
        found = next((d for d in DEFAULT_TEX_BIN_DIRS if d.is_dir()), None)
        if found is None:
            xe = shutil.which("xelatex")
            if not xe:
                raise FileNotFoundError(
                    "Could not locate TeX Live bin directory or xelatex on PATH."
                )
            tex_bin_dir = Path(xe).parent
        else:
            tex_bin_dir = found

    inkscape_exe = args.inkscape or find_executable(DEFAULT_INKSCAPE_PATHS, "inkscape")
    manifest = parse_quarto_manifest(book_dir / "_quarto.yml")

    work_dir.mkdir(parents=True, exist_ok=True)
    convert_svgs_to_pdf(
        book_dir / "assets" / "figures",
        work_dir / "figures",
        inkscape_exe,
        force=args.force_svg,
    )

    mermaid_pdf_dir: Path | None = None
    if args.mermaid_dir and args.mermaid_dir.is_dir():
        mermaid_pdf_dir = work_dir / "mermaid"
        convert_svgs_to_pdf(args.mermaid_dir, mermaid_pdf_dir, inkscape_exe, force=args.force_svg)
        for existing_pdf in args.mermaid_dir.glob("*.pdf"):
            shutil.copy2(existing_pdf, mermaid_pdf_dir / existing_pdf.name)

    build_latex_source(
        repo_root,
        work_dir,
        manifest,
        mermaid_pdf_dir=mermaid_pdf_dir,
        mode=args.mode,
    )
    compiled_pdf = compile_xelatex(work_dir, tex_bin_dir)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(compiled_pdf, output_pdf)
    size_mb = output_pdf.stat().st_size / (1024 * 1024)
    print(f"Built textbook PDF ({args.mode} mode): {output_pdf} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
