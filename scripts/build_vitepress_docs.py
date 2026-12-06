#!/usr/bin/env python3
"""Generate VitePress documentation files and SVG assets from ``book/``."""

from __future__ import annotations

import base64
import dataclasses
import html
import json
import posixpath
import re
import shutil
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class BookPart:
    """Book part title and ordered relative chapter paths."""

    title: str
    chapters: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class BookManifest:
    """Structure parsed from ``book/_quarto.yml``."""

    title: str
    subtitle: str
    preface: str | None
    parts: tuple[BookPart, ...]
    appendices: tuple[str, ...]
    bibliography: str


@dataclasses.dataclass(frozen=True)
class TargetInfo:
    """Cross-reference target destination and display label."""

    route: str
    anchor: str
    label: str
    number: str


@dataclasses.dataclass(frozen=True)
class BibEntry:
    """Parsed BibTeX bibliography entry."""

    key: str
    author: str
    title: str
    venue: str
    year: str
    note: str


def parse_quarto_manifest(quarto_yml: Path) -> BookManifest:
    """Parse chapters, parts, and appendices cleanly from ``_quarto.yml``."""
    text = quarto_yml.read_text(encoding="utf-8")
    lines = text.splitlines()

    def extract_scalar(key: str, default: str = "") -> str:
        m = re.search(rf'^\s*{re.escape(key)}:\s*"([^"]*)"', text, re.M)
        return m.group(1) if m else default

    title = extract_scalar("title", "大模型推理系统：从第一性原理到大规模工程实践")
    subtitle = extract_scalar("subtitle", "")
    bib_m = re.search(r"^bibliography:\s*(\S+)", text, re.M)
    bibliography = bib_m.group(1) if bib_m else "references.bib"

    preface: str | None = None
    parts: list[BookPart] = []
    appendices: list[str] = []
    section: str | None = None
    current_part: str | None = None
    current_chapters: list[str] = []

    for line in lines:
        if re.match(r"^  chapters:\s*$", line):
            section = "chapters"
            continue
        if re.match(r"^  appendices:\s*$", line):
            if current_part is not None:
                parts.append(BookPart(current_part, tuple(current_chapters)))
                current_part = None
                current_chapters = []
            section = "appendices"
            continue
        if re.match(r"^[a-zA-Z0-9_-]+:", line):
            if current_part is not None:
                parts.append(BookPart(current_part, tuple(current_chapters)))
                current_part = None
                current_chapters = []
            section = None
            continue

        if section == "chapters":
            pm = re.match(r'^\s*-\s*part:\s*"([^"]+)"', line)
            if pm:
                if current_part is not None:
                    parts.append(BookPart(current_part, tuple(current_chapters)))
                current_part = pm.group(1)
                current_chapters = []
                continue
            cm = re.match(r"^\s*-\s*([^\s#:]+\.qmd)\s*$", line)
            if cm:
                rel = cm.group(1)
                if rel == "index.qmd":
                    continue
                if rel == "preface.qmd":
                    preface = rel
                elif current_part is not None:
                    current_chapters.append(rel)
        elif section == "appendices":
            am = re.match(r"^\s*-\s*([^\s#:]+\.qmd)\s*$", line)
            if am:
                appendices.append(am.group(1))

    if current_part is not None:
        parts.append(BookPart(current_part, tuple(current_chapters)))

    return BookManifest(
        title=title,
        subtitle=subtitle,
        preface=preface,
        parts=tuple(parts),
        appendices=tuple(appendices),
        bibliography=bibliography,
    )


def _clean_bib_value(raw: str) -> str:
    val = raw.strip()
    replacements = {
        r"{\'e}": "é",
        r"\'e": "é",
        r"{\'o}": "ó",
        r"\'o": "ó",
        r"{\'I}": "Í",
        r"\'I": "Í",
        r"{\~n}": "ñ",
        r"\~n": "ñ",
        r"{\L}": "Ł",
        r"\&": "&",
    }
    for src, dst in replacements.items():
        val = val.replace(src, dst)
    val = re.sub(r"[{}]", "", val)
    return re.sub(r"\s+", " ", val).strip()


def parse_bibtex(bib_path: Path) -> dict[str, BibEntry]:
    """Parse ``references.bib`` into structured citation entries."""
    text = bib_path.read_text(encoding="utf-8")
    entries: dict[str, BibEntry] = {}

    pos = 0
    while True:
        start = text.find("@", pos)
        if start == -1:
            break
        brace_open = text.find("{", start)
        if brace_open == -1:
            break
        depth = 0
        idx = brace_open
        while idx < len(text):
            if text[idx] == "{":
                depth += 1
            elif text[idx] == "}":
                depth -= 1
                if depth == 0:
                    break
            idx += 1
        block = text[brace_open + 1 : idx]
        pos = idx + 1
        comma = block.find(",")
        if comma == -1:
            continue
        key = block[:comma].strip()
        body = block[comma + 1 :]

        fields: dict[str, str] = {}
        fpos = 0
        while fpos < len(body):
            fm = re.search(r"([a-zA-Z]+)\s*=\s*", body[fpos:])
            if not fm:
                break
            fname = fm.group(1).lower()
            vstart = fpos + fm.end()
            while vstart < len(body) and body[vstart].isspace():
                vstart += 1
            if vstart >= len(body):
                break
            if body[vstart] == "{":
                fdepth = 0
                vidx = vstart
                while vidx < len(body):
                    if body[vidx] == "{":
                        fdepth += 1
                    elif body[vidx] == "}":
                        fdepth -= 1
                        if fdepth == 0:
                            break
                    vidx += 1
                fields[fname] = _clean_bib_value(body[vstart + 1 : vidx])
                fpos = vidx + 1
            elif body[vstart] == '"':
                vidx = body.find('"', vstart + 1)
                if vidx == -1:
                    break
                fields[fname] = _clean_bib_value(body[vstart + 1 : vidx])
                fpos = vidx + 1
            else:
                vm = re.match(r"[^,\n}]+", body[vstart:])
                if not vm:
                    break
                fields[fname] = _clean_bib_value(vm.group(0))
                fpos = vstart + vm.end()

        venue = (
            fields.get("booktitle")
            or fields.get("journal")
            or fields.get("howpublished")
            or fields.get("note")
            or ""
        )
        entries[key] = BibEntry(
            key=key,
            author=fields.get("author", ""),
            title=fields.get("title", key),
            venue=venue,
            year=fields.get("year", ""),
            note=fields.get("note", ""),
        )
    return entries


def qmd_rel_to_route(rel: str) -> str:
    """Convert e.g. ``chapters/01-tour-of-inference.qmd`` to ``/chapters/01-tour-of-inference``."""
    return "/" + rel[:-4]


def qmd_rel_to_out_path(site_dir: Path, rel: str) -> Path:
    """Convert ``chapters/01-tour-of-inference.qmd`` to ``site/chapters/01-tour-of-inference.md``."""
    return site_dir / (rel[:-4] + ".md")


def extract_doc_title(qmd_text: str, fallback: str) -> str:
    """Read the first H1 heading without Quarto attributes."""
    for line in qmd_text.splitlines():
        m = re.match(r"^#\s+(.+?)\s*$", line)
        if m:
            title = re.sub(r"\s*\{[^}]*\}\s*$", "", m.group(1)).strip()
            return title
    return fallback


def index_document_targets(
    rel: str,
    qmd_text: str,
    chap_code: str | None,
    targets: dict[str, TargetInfo],
) -> None:
    """Collect heading, figure, table, and equation numbers/anchors across a document."""
    route = qmd_rel_to_route(rel)
    text_no_code = re.sub(r"```([^\n]*)\n(.*?)```", lambda m: _keep_mermaid_only(m), qmd_text, flags=re.S)

    sec_sub = 0
    sec_subsub = 0
    fig_cnt = 0
    tbl_cnt = 0
    eq_cnt = 0

    for line in text_no_code.splitlines():
        hm = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
        if hm:
            lvl = len(hm.group(1))
            raw = hm.group(2)
            attr_m = re.search(r"\s*\{([^}]*)\}\s*$", raw)
            attrs = attr_m.group(1) if attr_m else ""
            lbl_m = re.search(r"#(sec-[a-zA-Z0-9_-]+)", attrs)
            if ".unnumbered" in attrs or chap_code is None:
                num_str = ""
            elif lvl == 1:
                num_str = chap_code
            elif lvl == 2:
                sec_sub += 1
                sec_subsub = 0
                num_str = f"{chap_code}.{sec_sub}"
            else:
                sec_subsub += 1
                num_str = f"{chap_code}.{sec_sub}.{sec_subsub}"
            if lbl_m:
                sid = lbl_m.group(1)
                label_txt = num_str if num_str else re.sub(r"\s*\{[^}]*\}\s*$", "", raw).strip()
                targets[sid] = TargetInfo(route=route, anchor=f"#{sid}", label=label_txt, number=num_str)

    # Scan figures (SVG images + Mermaid diagrams in appearance order)
    prefix = f"{chap_code}." if chap_code else ""
    fig_pattern = re.compile(
        r"```\{?mermaid\}?\n.*?%%\|\s*label:\s*(fig-[a-zA-Z0-9_-]+).*?```"
        r"|!\[[^\]]*\]\([^)]+\)\s*\{[^}]*#(fig-[a-zA-Z0-9_-]+)[^}]*\}",
        re.S,
    )
    for fm in fig_pattern.finditer(text_no_code):
        fid = fm.group(1) or fm.group(2)
        if fid:
            fig_cnt += 1
            num = f"{prefix}{fig_cnt}"
            targets[fid] = TargetInfo(route=route, anchor=f"#{fid}", label=f"图 {num}", number=num)

    for tm in re.finditer(r"^:\s+.*?\{#(tbl-[a-zA-Z0-9_-]+)\}", text_no_code, re.M):
        tid = tm.group(1)
        tbl_cnt += 1
        num = f"{prefix}{tbl_cnt}"
        targets[tid] = TargetInfo(route=route, anchor=f"#{tid}", label=f"表 {num}", number=num)

    for em in re.finditer(r"\$\$.*?\$\$\s*\{#(eq-[a-zA-Z0-9_-]+)\}", text_no_code, re.S):
        eid = em.group(1)
        eq_cnt += 1
        num = f"{prefix}{eq_cnt}"
        targets[eid] = TargetInfo(route=route, anchor=f"#{eid}", label=f"式 ({num})", number=num)


def _keep_mermaid_only(match: re.Match[str]) -> str:
    lang = match.group(1).strip()
    if lang in {"mermaid", "{mermaid}"}:
        return match.group(0)
    return ""


def convert_qmd_to_vitepress(
    rel: str,
    qmd_text: str,
    chap_code: str | None,
    targets: dict[str, TargetInfo],
    bib_entries: dict[str, BibEntry],
    *,
    is_appendix: bool = False,
) -> str:
    """Transform a Quarto `.qmd` document into VitePress Markdown."""
    route = qmd_rel_to_route(rel)
    text = qmd_text.replace("\r\n", "\n")
    if text.startswith("---\n"):
        text = re.sub(r"^---\n.*?\n---\n+", "", text, count=1, flags=re.S)

    placeholders: list[str] = []

    def stash(snippet: str) -> str:
        tok = f"@@VPPH{len(placeholders)}@@"
        placeholders.append(snippet)
        return tok

    # 1. Stash code fences (converting mermaid into <MermaidBlock> components)
    def repl_fence(match: re.Match[str]) -> str:
        lang = match.group(1).strip()
        body = match.group(2).rstrip("\n")
        if lang in {"mermaid", "{mermaid}"}:
            lbl_m = re.search(r"^%%\|\s*label:\s*(\S+)", body, re.M)
            cap_m = re.search(r'^%%\|\s*fig-cap:\s*"([^"]+)"', body, re.M)
            fid = lbl_m.group(1) if lbl_m else ""
            cap = cap_m.group(1) if cap_m else "架构流程图"
            fig_lbl = targets[fid].label if fid in targets else "图"
            diagram_lines = [ln for ln in body.splitlines() if not ln.strip().startswith("%%|")]
            b64 = base64.b64encode("\n".join(diagram_lines).strip().encode("utf-8")).decode("ascii")
            return stash(
                f'<MermaidBlock id="{html.escape(fid, quote=True)}" '
                f'label="{html.escape(fig_lbl, quote=True)}" '
                f'caption="{html.escape(cap, quote=True)}" '
                f'code-b64="{b64}" />'
            )

        clean_lang = re.sub(r"^\{|\}$", "", lang)
        if clean_lang == "text":
            clean_lang = ""
        return stash(f"```{clean_lang}\n{body}\n```")

    text = re.sub(r"```([^\n]*)\n(.*?)```", repl_fence, text, flags=re.S)

    # 2. Stash Display Math $$ ... $$ {#eq-...}
    def repl_eq(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        eid = match.group(2)
        if eid and eid in targets:
            tag_num = targets[eid].number
            return stash(
                f'<div id="{html.escape(eid, quote=True)}" class="eq-anchor"></div>\n\n'
                f"$$\n{body} \\tag{{{tag_num}}}\n$$"
            )
        return stash(f"$$\n{body}\n$$")

    text = re.sub(
        r"\$\$\n?(.*?)\n?\$\$(?:\s*\{#(eq-[a-zA-Z0-9_-]+)\})?",
        repl_eq,
        text,
        flags=re.S,
    )

    # 3. Stash inline code and inline math so @refs inside them are never modified
    def repl_inline_code(match: re.Match[str]) -> str:
        return stash(match.group(0))

    text = re.sub(r"`[^`\n]+`", repl_inline_code, text)

    def repl_inline_math(match: re.Match[str]) -> str:
        return stash(match.group(0))

    text = re.sub(r"(?<!\\)\$(?!\$)((?:[^$\n\\]|\\.)+?)(?<!\\)\$", repl_inline_math, text)

    # 4. Stash Figures ![cap](../assets/figures/foo.svg){#fig-...}
    # Note: render caption via Markdown slot so $math$ and `code` inside captions work natively.
    def repl_fig(match: re.Match[str]) -> str:
        cap = match.group(1).strip()
        rel_path = match.group(2).strip()
        attrs = match.group(3) or ""
        lbl_m = re.search(r"#(fig-[a-zA-Z0-9_-]+)", attrs)
        fid = lbl_m.group(1) if lbl_m else ""
        fig_lbl = targets[fid].label if fid in targets else "图"
        svg_name = Path(rel_path).name
        plain_alt = re.sub(r"[`$]", "", cap)
        return stash(
            f'<BookFigure id="{html.escape(fid, quote=True)}" '
            f'src="/figures/{html.escape(svg_name, quote=True)}" '
            f'label="{html.escape(fig_lbl, quote=True)}" '
            f'caption="{html.escape(plain_alt, quote=True)}">\n\n'
            f"**{fig_lbl}**：{cap}\n\n"
            "</BookFigure>"
        )

    text = re.sub(r"!\[(.*?)\]\(([^)]+)\)(?:\{([^}]*)\})?", repl_fig, text)

    # 5. Track citations cleanly per page
    cited_order: list[str] = []
    cite_num: dict[str, int] = {}

    def register_cite(key: str) -> int:
        if key not in cite_num:
            cited_order.append(key)
            cite_num[key] = len(cited_order)
        return cite_num[key]

    def repl_bracket_cite(match: re.Match[str]) -> str:
        keys = re.findall(r"@([a-zA-Z][a-zA-Z0-9_-]*)", match.group(1))
        valid = [k for k in keys if k in bib_entries]
        if not valid:
            return match.group(0)
        links = [f"[[{register_cite(k)}](#ref-{k})]" for k in valid]
        return " ".join(links)

    text = re.sub(r"\[((?:@[a-zA-Z][a-zA-Z0-9_-]*[;,\s]*)+)\]", repl_bracket_cite, text)

    def repl_single_cite(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in bib_entries:
            return match.group(0)
        num = register_cite(key)
        return f"[[{num}](#ref-{key})]"

    text = re.sub(r"(?<![a-zA-Z0-9_.])@([a-zA-Z][a-zA-Z0-9_-]*\d{4}[a-zA-Z0-9_-]*)", repl_single_cite, text)

    # 6. Resolve cross-references (@sec-, @fig-, @tbl-, @eq-)
    def repl_xref(match: re.Match[str]) -> str:
        key = match.group(1)
        target = targets.get(key)
        if target is None:
            return match.group(0)
        href = target.anchor if target.route == route else f"{target.route}{target.anchor}"
        return f"[{target.label}]({href})"

    text = re.sub(r"(?<![a-zA-Z0-9_])@((?:sec|fig|tbl|eq)-[a-zA-Z0-9_-]+)", repl_xref, text)

    # 6b. Rewrite internal .qmd links to clean VitePress routes
    cur_dir = posixpath.dirname(rel)

    def repl_qmd_link(match: re.Match[str]) -> str:
        label = match.group(1)
        raw_path = match.group(2)
        frag = match.group(3) or ""
        joined = posixpath.normpath(posixpath.join(cur_dir, raw_path)) if cur_dir else posixpath.normpath(raw_path)
        target_route = "/" if joined == "index.qmd" else qmd_rel_to_route(joined)
        return f"[{label}]({target_route}{frag})"

    text = re.sub(r"(?<!!)\[([^\]]+)\]\(([^()\s:]+\.qmd)(#[a-zA-Z0-9_-]+)?\)", repl_qmd_link, text)

    # 7. Transform headings, callouts, and table wrappers line by line
    lines = text.splitlines()
    out: list[str] = []
    sec_sub = 0
    sec_subsub = 0
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Callouts -> VitePress custom containers
        cm = re.match(r"^:::\s*\{\.callout-(note|tip|warning|important)([^}]*)\}\s*$", stripped)
        if cm:
            kind = cm.group(1)
            attrs = cm.group(2)
            title_m = re.search(r'title="([^"]*)"', attrs)
            raw_title = title_m.group(1) if title_m else kind.title()
            if 'collapse="true"' in attrs:
                vp_type = "details"
            else:
                vp_type = {
                    "note": "info",
                    "tip": "tip",
                    "warning": "warning",
                    "important": "danger",
                }[kind]
            out.append(f"::: {vp_type} {raw_title}")
            i += 1
            continue

        # Headings with automatic numbering + VitePress {#sec-...} anchors
        hm = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
        if hm:
            lvl = len(hm.group(1))
            raw_heading = hm.group(2)
            attr_m = re.search(r"\s*\{([^}]*)\}\s*$", raw_heading)
            attrs = attr_m.group(1) if attr_m else ""
            clean_title = raw_heading[: attr_m.start()].strip() if attr_m else raw_heading.strip()
            lbl_m = re.search(r"#(sec-[a-zA-Z0-9_-]+)", attrs)
            anchor_suffix = f" {{#{lbl_m.group(1)}}}" if lbl_m else ""

            if ".unnumbered" in attrs or chap_code is None:
                display_title = clean_title
            elif lvl == 1:
                if is_appendix:
                    display_title = f"附录 {chap_code}：{clean_title}"
                else:
                    display_title = f"第 {chap_code} 章：{clean_title}"
            elif lvl == 2:
                sec_sub += 1
                sec_subsub = 0
                display_title = f"{chap_code}.{sec_sub} {clean_title}"
            elif lvl == 3:
                sec_subsub += 1
                display_title = f"{chap_code}.{sec_sub}.{sec_subsub} {clean_title}"
            else:
                display_title = clean_title

            out.append(f"{'#' * lvl} {display_title}{anchor_suffix}")
            i += 1
            continue

        # Markdown Table + optional `: Caption {#tbl-...}`
        if (
            stripped.startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|[\s:|-]+\|\s*$", lines[i + 1].strip())
        ):
            tbl_lines = [lines[i], lines[i + 1]]
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                tbl_lines.append(lines[j])
                j += 1
            k = j
            while k < len(lines) and not lines[k].strip():
                k += 1
            caption_md = ""
            tbl_id = ""
            if k < len(lines) and lines[k].strip().startswith(": "):
                cap_line = lines[k].strip()[2:].strip()
                lbl_m = re.search(r"\s*\{#(tbl-[a-zA-Z0-9_-]+)\}\s*$", cap_line)
                if lbl_m:
                    tbl_id = lbl_m.group(1)
                    cap_txt = cap_line[: lbl_m.start()].strip()
                    tbl_lbl = targets[tbl_id].label if tbl_id in targets else "表"
                    caption_md = f"**{tbl_lbl}**：{cap_txt}"
                else:
                    caption_md = cap_line
                j = k + 1

            id_attr = f' id="{html.escape(tbl_id, quote=True)}"' if tbl_id else ""
            out.append(f'<div{id_attr} class="book-table-wrap">')
            out.append("")
            out.extend(tbl_lines)
            if caption_md:
                out.extend(["", '<div class="book-table-caption">', "", caption_md, "", "</div>"])
            out.append("")
            out.append("</div>")
            i = j
            continue

        out.append(line)
        i += 1

    # Append local References section if this chapter cited BibTeX works
    if cited_order:
        out.extend(["", "---", "", "## 参考文献", "", '<ol class="book-refs">'])
        for key in cited_order:
            ent = bib_entries.get(key)
            if ent is None:
                continue
            parts = [p for p in (ent.author, f"*{ent.title}*", ent.venue, ent.year) if p]
            # Render bold/italic inline cleanly inside HTML <li> via Markdown italic spans
            joined = ". ".join(parts)
            joined = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", joined)
            out.append(f'  <li id="ref-{html.escape(key, quote=True)}">{joined}</li>')
        out.append("</ol>")

    # Fix CommonMark CJK punctuation boundary emphasis edge cases outside code/math placeholders
    rebuilt_raw = "\n".join(out)
    rebuilt_raw = re.sub(r"([\u4e00-\u9fff])\*\*([（(“「《【\[])", r"\1 **\2", rebuilt_raw)
    rebuilt_raw = re.sub(r"([）)”」》】\]%！？。])\*\*(?=[\u4e00-\u9fff])", r"\1** ", rebuilt_raw)

    rebuilt = rebuilt_raw
    for _ in range(4):
        if "@@VPPH" not in rebuilt:
            break
        rebuilt = re.sub(r"@@VPPH(\d+)@@", lambda m: placeholders[int(m.group(1))], rebuilt)

    # Protect any literal double braces {{ in plain Markdown prose/tables outside code/math?
    # Note: placeholders are restored cleanly; let's check build output with VitePress!
    return rebuilt + "\n"


def estimate_reading_stats(qmd_text: str) -> tuple[int, int]:
    """Estimate character/word count and reading minutes for a chapter."""
    no_code = re.sub(r"```.*?```", " ", qmd_text, flags=re.S)
    no_math = re.sub(r"\$\$.*?\$\$", " ", no_code, flags=re.S)
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", no_math))
    ascii_words = len(re.findall(r"[a-zA-Z0-9_]+", no_math))
    word_count = cjk_chars + ascii_words
    reading_minutes = max(3, round(word_count / 380))
    return word_count, reading_minutes


SIDEBAR_TITLES: dict[str, str] = {
    "01-tour-of-inference.qmd": "请求的一生",
    "02-transformer-anatomy.qmd": "Transformer 与解码采样",
    "03-gpu-and-roofline.qmd": "GPU 硬件与 Roofline",
    "04-prefill-decode-kv-cache.qmd": "Prefill/Decode 与 KV Cache",
    "05-memory-accounting-and-batching.qmd": "显存全景账本与容量规划",
    "06-continuous-batching.qmd": "连续批处理与分块预填充",
    "07-paged-attention-prefix-cache.qmd": "PagedAttention 与前缀缓存",
    "08-flash-attention-decoding.qmd": "FlashAttention 与 Decoding",
    "09-cuda-graph-fusion-triton.qmd": "CUDA Graph 与算子融合",
    "10-weight-quantization-w4a16.qmd": "W4A16 量化与 GPTQ/AWQ",
    "11-low-precision-compute-fp8-kv.qmd": "FP8 算力、KV 量化与 FP4",
    "12-speculative-decoding.qmd": "投机采样与树状验证",
    "13-mini-vllm-capstone.qmd": "Mini-vLLM 引擎实战",
    "14-collective-comm-and-tp.qmd": "集合通信与张量并行",
    "15-pipeline-parallelism.qmd": "流水线并行与气泡消除",
    "16-pd-disaggregation.qmd": "Prefill-Decode 物理解耦",
    "17-moe-and-expert-parallelism.qmd": "MoE 与专家并行（EP）",
    "18-mla-and-kv-compression.qmd": "DeepSeek MLA 极限压缩",
    "19-context-parallelism-ring.qmd": "Context Parallelism 与 Ring",
    "20-structured-decoding-fsm.qmd": "XGrammar 与约束解码",
    "21-vlm-and-long-cot.qmd": "多模态与长思维链调度",
    "22-cluster-routing-kv-pool.qmd": "KV-Aware 路由与分级缓存",
    "23-profiling-sla-goodput.qmd": "Profiling、SLA 与成本核算",
    "24-serving-engines-panorama.qmd": "主流推理引擎全景对比",
    "a-notation.qmd": "符号表、单位与标本模型",
    "b-reproducibility.qmd": "仿真、教学脚本与可复现说明",
    "c-exercise-hints.qmd": "课后习题提示与关键解答",
    "d-glossary.qmd": "中英文术语对照索引",
}


def shorten_sidebar_title(rel_path: str, raw_title: str, max_len: int = 18) -> str:
    """Keep sidebar chapter labels concise while preserving full page H1 titles."""
    name = Path(rel_path).name
    if name in SIDEBAR_TITLES:
        return SIDEBAR_TITLES[name]
    head = raw_title.split("：", 1)[0].strip()
    if len(head) <= max_len:
        return head
    return head[: max_len - 1].rstrip() + "…"


def wrap_page_frontmatter(
    md_body: str,
    *,
    part_title: str,
    chapter_label: str,
    reading_minutes: int,
    word_count: int,
) -> str:
    """Prepend clean VitePress YAML frontmatter for the editorial chapter header."""
    esc_part = part_title.replace('"', '\\"')
    esc_label = chapter_label.replace('"', '\\"')
    fm = (
        "---\n"
        f'part: "{esc_part}"\n'
        f'chapterLabel: "{esc_label}"\n'
        f"readingMinutes: {reading_minutes}\n"
        f"wordCount: {word_count}\n"
        "---\n\n"
    )
    return fm + md_body


def build_home_index(
    manifest: BookManifest,
    index_qmd_text: str,
    targets: dict[str, TargetInfo],
    bib_entries: dict[str, BibEntry],
) -> str:
    """Create a calm, editorial VitePress landing page for the book."""
    del manifest, index_qmd_text, targets, bib_entries
    return """---
layout: home

hero:
  name: "大模型推理系统"
  text: "从第一性原理到大规模工程实践"
  tagline: "四篇 24 章 · 29 幅矢量图表 · 17 份纯 Python 可复现脚本。从单条请求生命周期讲起，打通单卡极限调度、分布式并行与大规模生产集群。"
  actions:
    - theme: brand
      text: 开始阅读 · 前言
      link: /preface
    - theme: alt
      text: 第 1 章：请求的一生
      link: /chapters/01-tour-of-inference
    - theme: alt
      text: Mini-vLLM 实战
      link: /chapters/13-mini-vllm-capstone

features:
  - title: 第一篇 · 建立物理直觉
    details: 请求的一生、Transformer 计算与采样、GPU Roofline 屋顶线、KV Cache 二象性与单卡显存账本（第 1–5 章）。
    link: /chapters/01-tour-of-inference
  - title: 第二篇 · 压榨单卡极限
    details: 连续批处理、PagedAttention、FlashDecoding、CUDA Graph、W4A16/FP8 量化、投机采样与 Mini-vLLM（第 6–13 章）。
    link: /chapters/06-continuous-batching
  - title: 第三篇 · 分布式与超大规模
    details: 集合通信与 TP/SP、PP 气泡理论、PD 物理解耦、MoE 专家并行、DeepSeek MLA 与 Ring Attention（第 14–19 章）。
    link: /chapters/14-collective-comm-and-tp
  - title: 第四篇 · 走向生产工程
    details: XGrammar 约束解码、VLM 与长思维链（CoT）、KV-Aware 集群路由、Profiling 与四大引擎全景横评（第 20–24 章）。
    link: /chapters/20-structured-decoding-fsm
---

<div class="home-editorial">

## 按你的背景选择阅读路径

<div class="home-path-grid">
  <a class="home-path-card" href="/ai-infra-book/preface">
    <div class="home-path-kicker">零基础 / 后端与全栈工程师</div>
    <div class="home-path-title">从第 1 章起循序建立系统地图</div>
    <p class="home-path-desc">无需事先学过 CUDA 或分布式训练。先读前言与第 1–5 章建立算力、带宽与显存账本直觉，再随小尺度算例推演完整服务架构。</p>
    <span class="home-path-link">从前言与第 1 章开始 →</span>
  </a>
  <a class="home-path-card" href="/ai-infra-book/chapters/03-gpu-and-roofline">
    <div class="home-path-kicker">算法 / 模型研发背景</div>
    <div class="home-path-title">补齐硬件边界与系统工程视角</div>
    <p class="home-path-desc">快速略过前两章计算图温习，直入第 3–5 章 Roofline 与显存规划，重点精读第二篇单卡调度量化与第三篇分布式架构。</p>
    <span class="home-path-link">直达第 3 章硬件模型 →</span>
  </a>
  <a class="home-path-card" href="/ai-infra-book/appendices/a-notation">
    <div class="home-path-kicker">AI Infra 一线实践者</div>
    <div class="home-path-title">按生产痛点直查公式与基准对照</div>
    <p class="home-path-desc">从附录 A 速查全书三大贯通标本模型（0.5B / 70B / 671B）口径，直接定位到 PD 解耦、MLA 吸收、前缀路由与 Profiling 排障章节。</p>
    <span class="home-path-link">查看附录 A 速查表 →</span>
  </a>
</div>

## 全书篇章结构

| 篇次 | 章节范围 | 核心脉络与关键机制 | 入口 |
| :--- | :--- | :--- | :--- |
| **第一篇** | 第 01–05 章 | 请求生命周期、Transformer 与采样、GPU 与 Roofline、Prefill/Decode 与 KV Cache、显存账本 | [进入第一篇](/chapters/01-tour-of-inference) |
| **第二篇** | 第 06–13 章 | 连续批处理、PagedAttention 与前缀缓存、FlashDecoding、CUDA Graph、W4A16/FP8、投机采样、Mini-vLLM | [进入第二篇](/chapters/06-continuous-batching) |
| **第三篇** | 第 14–19 章 | 集合通信与 TP/SP、流水线并行 PP、PD 解耦、MoE 与专家并行、DeepSeek MLA、Ring Attention | [进入第三篇](/chapters/14-collective-comm-and-tp) |
| **第四篇** | 第 20–24 章 | XGrammar 约束解码、VLM 与长思维链、KV-Aware 集群路由、Profiling/Goodput、四大引擎全景 | [进入第四篇](/chapters/20-structured-decoding-fsm) |
| **附录** | 附录 A–D | 符号表与标本模型、纯 Python 仿真脚本说明、全书 24 章习题解答、中英文术语索引 | [查阅附录 A](/appendices/a-notation) |

## 证据严谨性与可复现承诺

全书正文中出现的所有定量数字与对比表，均明确标注四类证据级别之一——<span class="evidence-tag">真实 GPU 实测</span>、<span class="evidence-tag">数值验证</span>、<span class="evidence-tag">离散仿真</span> 或 <span class="evidence-tag">解析估算</span>，不将理论推演混同于硬件实测。仓库 `scripts/` 目录内附 17 份纯 Python 仿真与验证脚本，可在个人电脑零 GPU 集群依赖直接复现全书数值推导与教学图表。

## 版权许可与引用说明

本书文字、原创 SVG 矢量配图与配套教学脚本采用 **[CC BY-NC-SA 4.0（署名-非商业性使用-相同方式共享 4.0 国际）](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)** 许可协议发布：个人学习、高校非商业课程与开源社区均可免费阅读与署名分享；**未经事先书面授权，禁止任何形式的商业使用**（详见仓库 `LICENSE` 与 `CITATION.cff`）。

- **GB/T 7714**：`Peiyao Duan. 大模型推理系统：从第一性原理到大规模工程实践 [EB/OL]. (2026). https://dpy22.github.io/ai-infra-book/.`
- **APA**：`Duan, P. (2026). LLM Inference Systems: From First Principles to Large-Scale Engineering Practice. https://dpy22.github.io/ai-infra-book/`

```bibtex
@book{duan2026llminferencesystems,
  author    = {Peiyao Duan},
  title     = {大模型推理系统：从第一性原理到大规模工程实践},
  publisher = {GitHub Pages (Online Open Textbook)},
  year      = {2026},
  url       = {https://dpy22.github.io/ai-infra-book/},
  note      = {Licensed under CC BY-NC-SA 4.0 (Non-Commercial)}
}
```

</div>
"""


def main() -> int:
    """Entrypoint: generate all VitePress Markdown files, SVG assets, and sidebar config."""
    repo_root = Path(__file__).resolve().parents[1]
    book_dir = repo_root / "book"
    site_dir = repo_root / "site"
    public_figures = site_dir / "public" / "figures"

    manifest = parse_quarto_manifest(book_dir / "_quarto.yml")
    bib_entries = parse_bibtex(book_dir / manifest.bibliography)

    # Clean generated directories inside site/ while preserving site/.vitepress/theme and config.mts
    for rel_dir in ("chapters", "appendices", "public"):
        target_dir = site_dir / rel_dir
        if target_dir.exists():
            shutil.rmtree(target_dir)
    for rel_file in ("index.md", "preface.md"):
        fpath = site_dir / rel_file
        if fpath.exists():
            fpath.unlink()

    public_figures.mkdir(parents=True, exist_ok=True)
    svg_files = sorted((book_dir / "assets" / "figures").glob("*.svg"))
    for svg in svg_files:
        shutil.copy2(svg, public_figures / svg.name)

    mermaid_bundle = repo_root / "node_modules" / "mermaid" / "dist" / "mermaid.min.js"
    if mermaid_bundle.is_file():
        vendor_dir = site_dir / "public" / "vendor"
        vendor_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mermaid_bundle, vendor_dir / "mermaid.min.js")

    # Pass 1: build global cross-reference index
    targets: dict[str, TargetInfo] = {}
    doc_specs: list[tuple[str, str | None, bool]] = []
    if manifest.preface:
        doc_specs.append((manifest.preface, None, False))

    chap_idx = 0
    for part in manifest.parts:
        for ch_rel in part.chapters:
            chap_idx += 1
            doc_specs.append((ch_rel, str(chap_idx), False))

    for app_idx, app_rel in enumerate(manifest.appendices):
        app_code = chr(ord("A") + app_idx)
        doc_specs.append((app_rel, app_code, True))

    raw_texts: dict[str, str] = {}
    for rel, chap_code, _ in doc_specs:
        raw = (book_dir / rel).read_text(encoding="utf-8")
        raw_texts[rel] = raw
        index_document_targets(rel, raw, chap_code, targets)

    # Pass 2: emit Markdown pages
    sidebar: list[dict[str, object]] = [
        {
            "text": "导读",
            "items": [
                {"text": "全书概览", "link": "/"},
                {"text": "前言", "link": "/preface"},
            ],
        }
    ]

    if manifest.preface:
        pref_raw = raw_texts[manifest.preface]
        pref_words, pref_mins = estimate_reading_stats(pref_raw)
        pref_md = convert_qmd_to_vitepress(
            manifest.preface,
            pref_raw,
            None,
            targets,
            bib_entries,
        )
        pref_md = wrap_page_frontmatter(
            pref_md,
            part_title="导读",
            chapter_label="前言",
            reading_minutes=pref_mins,
            word_count=pref_words,
        )
        out_pref = qmd_rel_to_out_path(site_dir, manifest.preface)
        out_pref.parent.mkdir(parents=True, exist_ok=True)
        out_pref.write_text(pref_md, encoding="utf-8")

    chap_counter = 0
    for part in manifest.parts:
        part_items: list[dict[str, str]] = []
        for ch_rel in part.chapters:
            chap_counter += 1
            code = str(chap_counter)
            ch_raw = raw_texts[ch_rel]
            ch_words, ch_mins = estimate_reading_stats(ch_raw)
            ch_md = convert_qmd_to_vitepress(
                ch_rel,
                ch_raw,
                code,
                targets,
                bib_entries,
            )
            ch_md = wrap_page_frontmatter(
                ch_md,
                part_title=part.title,
                chapter_label=f"第 {code} 章",
                reading_minutes=ch_mins,
                word_count=ch_words,
            )
            out_ch = qmd_rel_to_out_path(site_dir, ch_rel)
            out_ch.parent.mkdir(parents=True, exist_ok=True)
            out_ch.write_text(ch_md, encoding="utf-8")

            raw_title = extract_doc_title(ch_raw, ch_rel)
            short_title = shorten_sidebar_title(ch_rel, raw_title)
            part_items.append({"text": f"{chap_counter:02d}. {short_title}", "link": qmd_rel_to_route(ch_rel)})

        sidebar.append({"text": part.title, "collapsed": True, "items": part_items})

    app_items: list[dict[str, str]] = []
    for app_idx, app_rel in enumerate(manifest.appendices):
        code = chr(ord("A") + app_idx)
        app_raw = raw_texts[app_rel]
        app_words, app_mins = estimate_reading_stats(app_raw)
        app_md = convert_qmd_to_vitepress(
            app_rel,
            app_raw,
            code,
            targets,
            bib_entries,
            is_appendix=True,
        )
        app_md = wrap_page_frontmatter(
            app_md,
            part_title="全书附录与索引",
            chapter_label=f"附录 {code}",
            reading_minutes=app_mins,
            word_count=app_words,
        )
        out_app = qmd_rel_to_out_path(site_dir, app_rel)
        out_app.parent.mkdir(parents=True, exist_ok=True)
        out_app.write_text(app_md, encoding="utf-8")

        raw_title = extract_doc_title(app_raw, app_rel)
        short_title = shorten_sidebar_title(app_rel, raw_title, max_len=16)
        app_items.append({"text": f"{code}. {short_title}", "link": qmd_rel_to_route(app_rel)})

    sidebar.append({"text": "附录", "collapsed": True, "items": app_items})

    # Home page
    home_raw = (book_dir / "index.qmd").read_text(encoding="utf-8")
    home_md = build_home_index(manifest, home_raw, targets, bib_entries)
    (site_dir / "index.md").write_text(home_md, encoding="utf-8")

    sidebar_path = site_dir / ".vitepress" / "sidebar.generated.json"
    sidebar_path.parent.mkdir(parents=True, exist_ok=True)
    sidebar_path.write_text(json.dumps(sidebar, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Generated VitePress site: {chap_counter} chapters, {len(manifest.appendices)} appendices, "
        f"{len(svg_files)} SVG figures, {len(targets)} indexed targets."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
