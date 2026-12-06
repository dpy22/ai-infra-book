#!/usr/bin/env python3
"""Compile the full Quarto book manuscript in ``book/`` into a typeset Chinese PDF.

Uses Inkscape on Windows (WSL host path) to vector-convert editorial SVGs into PDF
figures and XeLaTeX + BibTeX from Windows TeX Live 2026 to typeset a publication-grade
``ctexbook`` PDF without modifying ``book/`` source files.
"""

from __future__ import annotations

import argparse
import dataclasses
import html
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
    """Replace characters unsupported by monospace Typewriter fonts in Verbatim blocks."""
    out = text
    for src, dst in UNICODE_CODE_MAP.items():
        out = out.replace(src, dst)
    return out


def escape_latex_plain(text: str) -> str:
    """Escape plain LaTeX special characters and normalize tricky Unicode symbols."""
    # Remove stray combining tilde attached to plain letters if any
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
    """Escape text cleanly for ``\\texttt{}``."""
    code = sanitize_code_text(code)
    return escape_latex_plain(code)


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

        # 3. Inline code spans (handles optional double backticks)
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
            rendered_label = self.convert_inline(label) if "`" not in label else label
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

        # 8. Bold + Italic, Bold, Italic
        # Note: parse inside carefully after escaping plain text?
        # Hold bold/italic recursively so math/code inside **...** remains intact.
        def hold_bold(match: re.Match[str]) -> str:
            inner = self._render_plain_segment(match.group(1), local_stash)
            return hold(rf"\textbf{{{inner}}}")

        def hold_italic(match: re.Match[str]) -> str:
            inner = self._render_plain_segment(match.group(1), local_stash)
            return hold(rf"\emph{{{inner}}}")

        text = re.sub(r"\*\*(.+?)\*\*", hold_bold, text)
        text = re.sub(r"(?<!\*)\*([^\n*]+?)\*(?!\*)", hold_italic, text)

        out = self._render_plain_segment(text, local_stash)
        return out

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

        # Compute balanced proportional column widths (sum ~= 0.94\linewidth)
        max_lens = [max(len(h), 4) for h in headers]
        for row in body_rows:
            for i in range(min(len(row), ncols)):
                # Measure clean visible characters without TeX/URL bloat
                visible = re.sub(r"\$[^$]*\$", "XXXX", row[i])
                visible = re.sub(r"[`*]", "", visible)
                max_lens[i] = max(max_lens[i], min(len(visible), 42))

        total_weight = sum(max(w**0.72, 2.0) for w in max_lens)
        avail = max(0.88, 0.95 - 0.015 * ncols)
        col_specs: list[str] = []
        for i, raw_align in enumerate(align_cells[:ncols]):
            weight = max(max_lens[i] ** 0.72, 2.0) / total_weight
            width = max(0.08, avail * weight)
            if raw_align.startswith(":") and raw_align.endswith(":"):
                col_specs.append(rf">{{\centering\arraybackslash}}p{{{width:.3f}\linewidth}}")
            elif raw_align.endswith(":"):
                col_specs.append(rf">{{\raggedleft\arraybackslash}}p{{{width:.3f}\linewidth}}")
            else:
                col_specs.append(rf">{{\raggedright\arraybackslash}}p{{{width:.3f}\linewidth}}")
        while len(col_specs) < ncols:
            col_specs.append(rf">{{\raggedright\arraybackslash}}p{{{avail / ncols:.3f}\linewidth}}")

        lines_out = [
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

        # Fallback structured diagram card (preserves figure numbering and @fig crossrefs)
        body_lines = [
            ln for ln in code.splitlines() if not ln.strip().startswith("%%|") and ln.strip()
        ]
        cleaned_code = sanitize_code_text("\n".join(body_lines))
        lbl = rf"\label{{{label}}}" if label else ""
        cap_tex = self.convert_inline(caption)
        return (
            r"\begin{figure}[htbp]"
            "\n"
            r"\begin{tcolorbox}[colback=boxbg,colframe=bordergray,boxrule=0.6pt,arc=3pt,"
            r"left=8pt,right=8pt,top=6pt,bottom=6pt]"
            "\n"
            r"{\small\textbf{架构流程图文本描述（在线版可查看交互矢量图）：}}"
            "\n"
            r"\begin{Verbatim}[fontsize=\scriptsize,breaklines=true,breakanywhere=true]"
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

        # Strip optional YAML frontmatter
        if text.startswith("---\n"):
            text = re.sub(r"^---\n.*?\n---\n+", "", text, count=1, flags=re.S)

        # 1. Extract Mermaid & Code fences
        def repl_fence(match: re.Match[str]) -> str:
            lang = match.group(1).strip()
            body = match.group(2).rstrip("\n")
            if lang in {"mermaid", "{mermaid}"}:
                return self._stash(self._render_mermaid(body))
            clean_body = sanitize_code_text(body)
            box = (
                r"\begin{tcolorbox}[breakable,colback=boxbg,colframe=bordergray,boxrule=0.5pt,arc=2pt,"
                r"left=6pt,right=6pt,top=4pt,bottom=4pt]"
                "\n"
                r"\begin{Verbatim}[fontsize=\footnotesize,breaklines=true,breakanywhere=true]"
                "\n" + clean_body + "\n"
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

        # 4. Line-by-line structural conversion (headings, callouts, lists, tables, hr, quotes)
        lines = text.splitlines()
        out: list[str] = []
        i = 0
        list_stack: list[str] = []  # "itemize" or "enumerate"

        def close_lists(target_depth: int = 0) -> None:
            while len(list_stack) > target_depth:
                env = list_stack.pop()
                out.append(rf"\end{{{env}}}")

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # Blank line
            if not stripped:
                out.append("")
                i += 1
                continue

            # Horizontal rule
            if stripped in {"---", "***", "___"}:
                close_lists(0)
                out.append(r"\par\vspace{0.4em}\noindent\rule{\linewidth}{0.4pt}\vspace{0.4em}")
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
                title_tex = self.convert_inline(raw_title)
                out.append(rf"\begin{{callout{kind}}}{{{title_tex}}}")
                i += 1
                continue

            if stripped == ":::":
                close_lists(0)
                # Close the innermost active callout environment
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
                lbl_m = re.search(r"#(sec-[a-zA-Z0-9_-]+)", attrs)
                is_unnumbered = ".unnumbered" in attrs or (level == 1 and unnumbered_chapter)

                if level == 1:
                    if is_unnumbered:
                        out.append(rf"\chapter*{{{title_tex}}}")
                        out.append(rf"\addcontentsline{{toc}}{{chapter}}{{{title_tex}}}")
                        out.append(rf"\markboth{{{title_tex}}}{{{title_tex}}}")
                    else:
                        out.append(rf"\chapter{{{title_tex}}}")
                elif level == 2:
                    cmd = r"\section*" if ".unnumbered" in attrs else r"\section"
                    out.append(rf"{cmd}{{{title_tex}}}")
                elif level == 3:
                    cmd = r"\subsection*" if ".unnumbered" in attrs else r"\subsection"
                    out.append(rf"{cmd}{{{title_tex}}}")
                else:
                    out.append(rf"\subsubsection*{{{title_tex}}}")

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
                # Optional Quarto caption `: Caption {#tbl-...}` after blank lines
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

            # Indented continuation line inside a list
            if list_stack and line.startswith("  ") and stripped:
                out.append(self.convert_inline(stripped))
                i += 1
                continue

            # Regular paragraph / block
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
        self._callout_stack: list[str] = []
        # Patch: intercept callouts cleanly in convert_document by pushing kind onto stack
        # Re-implemented with stack update during callout open:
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


BOOK_TEX_PREAMBLE = r"""
\usepackage{geometry}
\geometry{a4paper,top=24mm,bottom=24mm,left=22mm,right=22mm}
\usepackage{longtable}
\usepackage{graphicx}
\usepackage{fancyvrb}
\usepackage{fvextra}
\usepackage{enumitem}
\usepackage{caption}
\usepackage[numbers,sort&compress]{natbib}
\usepackage{hyperref}

\hypersetup{
  colorlinks=true,
  linkcolor=techblue,
  citecolor=techblue,
  urlcolor=techblue,
  pdftitle={大模型推理系统：从第一性原理到大规模工程实践},
  pdfauthor={Peiyao Duan}
}

\setlist[itemize]{leftmargin=1.8em,itemsep=2pt,topsep=4pt}
\setlist[enumerate]{leftmargin=2.0em,itemsep=2pt,topsep=4pt}
\captionsetup{font=small,labelfont=bf}

\definecolor{tipgreen}{HTML}{1E6B52}
\definecolor{tipgreenbg}{HTML}{F0F8F5}
\definecolor{warnorange}{HTML}{9A4D00}
\definecolor{warnorangebg}{HTML}{FFF8F0}
\definecolor{impcrimson}{HTML}{8B1E3F}
\definecolor{impcrimsonbg}{HTML}{FDF2F5}

\newtcolorbox{calloutnote}[1]{%
  breakable,enhanced,
  colback=techbluelight,colframe=techblue,
  fonttitle=\bfseries\small,title={#1},
  boxrule=0.6pt,leftrule=3pt,arc=2pt,top=6pt,bottom=6pt,left=8pt,right=8pt
}
\newtcolorbox{callouttip}[1]{%
  breakable,enhanced,
  colback=tipgreenbg,colframe=tipgreen,
  fonttitle=\bfseries\small,title={#1},
  boxrule=0.6pt,leftrule=3pt,arc=2pt,top=6pt,bottom=6pt,left=8pt,right=8pt
}
\newtcolorbox{calloutwarning}[1]{%
  breakable,enhanced,
  colback=warnorangebg,colframe=warnorange,
  fonttitle=\bfseries\small,title={#1},
  boxrule=0.6pt,leftrule=3pt,arc=2pt,top=6pt,bottom=6pt,left=8pt,right=8pt
}
\newtcolorbox{calloutimportant}[1]{%
  breakable,enhanced,
  colback=impcrimsonbg,colframe=impcrimson,
  fonttitle=\bfseries\small,title={#1},
  boxrule=0.6pt,leftrule=3pt,arc=2pt,top=6pt,bottom=6pt,left=8pt,right=8pt
}

\newcommand{\evidencetag}[1]{%
  \tcbox[on line,colback=techbluelight,colframe=techblue,boxrule=0.5pt,arc=2pt,
         left=3pt,right=3pt,top=1pt,bottom=1pt]{\scriptsize\bfseries\color{techblue}#1}%
}
\xeCJKsetup{CJKmath=true}
"""


def build_latex_source(
    repo_root: Path,
    work_dir: Path,
    manifest: BookManifest,
    *,
    mermaid_pdf_dir: Path | None = None,
) -> Path:
    """Assemble ``main.tex`` inside ``work_dir`` alongside preamble and bibliography."""
    book_dir = repo_root / "book"
    user_preamble = (book_dir / "latex" / "preamble.tex").read_text(encoding="utf-8")
    shutil.copy2(book_dir / manifest.bibliography, work_dir / manifest.bibliography)

    converter = LatexConverter(mermaid_pdf_dir=mermaid_pdf_dir)
    tex_parts: list[str] = [
        r"\documentclass[a4paper,10.5pt,UTF8]{ctexbook}",
        user_preamble,
        BOOK_TEX_PREAMBLE,
        r"\begin{document}",
        r"\begin{titlepage}",
        r"\centering",
        r"\vspace*{3.5cm}",
        rf"{{\Huge\bfseries\color{{techblue}} {html.unescape(manifest.title)}\par}}",
        r"\vspace{0.8cm}",
        rf"{{\Large {manifest.subtitle}\par}}" if manifest.subtitle else "",
        r"\vspace{2.0cm}",
        rf"{{\large {manifest.author}\par}}",
        rf"{{\normalsize {manifest.date} 年\par}}",
        r"\vfill",
        r"{\small\color{gray} 本书采用 CC BY-NC-SA 4.0 国际许可协议发布（仅限非商业用途）\\[4pt]",
        r"在线版本与教学脚本：\url{https://dpy22.github.io/ai-infra-book/}\par}",
        r"\end{titlepage}",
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
        tex_parts.append(rf"\part{{{escape_latex_plain(part.title)}}}")
        for ch_rel in part.chapters:
            ch_text = (book_dir / ch_rel).read_text(encoding="utf-8")
            tex_parts.append(converter.convert_with_callout_stack(ch_text))

    tex_parts.append(r"\appendix")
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

    build_latex_source(repo_root, work_dir, manifest, mermaid_pdf_dir=mermaid_pdf_dir)
    compiled_pdf = compile_xelatex(work_dir, tex_bin_dir)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(compiled_pdf, output_pdf)
    size_mb = output_pdf.stat().st_size / (1024 * 1024)
    print(f"Built textbook PDF: {output_pdf} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
