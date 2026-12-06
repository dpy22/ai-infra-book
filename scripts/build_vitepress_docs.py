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
    val = val.replace(r"{\'e}", "é").replace(r"{\L}", "Ł").replace(r"\&", "&")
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
    def repl_fig(match: re.Match[str]) -> str:
        cap = match.group(1).strip()
        rel_path = match.group(2).strip()
        attrs = match.group(3) or ""
        lbl_m = re.search(r"#(fig-[a-zA-Z0-9_-]+)", attrs)
        fid = lbl_m.group(1) if lbl_m else ""
        fig_lbl = targets[fid].label if fid in targets else "图"
        svg_name = Path(rel_path).name
        return stash(
            f'<BookFigure id="{html.escape(fid, quote=True)}" '
            f'src="/figures/{html.escape(svg_name, quote=True)}" '
            f'label="{html.escape(fig_lbl, quote=True)}" '
            f'caption="{html.escape(cap, quote=True)}" />'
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
            caption_html = ""
            tbl_id = ""
            if k < len(lines) and lines[k].strip().startswith(": "):
                cap_line = lines[k].strip()[2:].strip()
                lbl_m = re.search(r"\s*\{#(tbl-[a-zA-Z0-9_-]+)\}\s*$", cap_line)
                if lbl_m:
                    tbl_id = lbl_m.group(1)
                    cap_txt = cap_line[: lbl_m.start()].strip()
                    tbl_lbl = targets[tbl_id].label if tbl_id in targets else "表"
                    caption_html = f'<p class="table-caption book-table-caption"><strong>{tbl_lbl}</strong>：{cap_txt}</p>'
                else:
                    caption_html = f'<p class="table-caption book-table-caption">{cap_line}</p>'
                j = k + 1

            id_attr = f' id="{html.escape(tbl_id, quote=True)}"' if tbl_id else ""
            out.append(f'<div{id_attr} class="book-table-wrap">')
            out.append("")
            out.extend(tbl_lines)
            if caption_html:
                out.append("")
                out.append(caption_html)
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

    rebuilt = "\n".join(out)
    for _ in range(4):
        if "@@VPPH" not in rebuilt:
            break
        rebuilt = re.sub(r"@@VPPH(\d+)@@", lambda m: placeholders[int(m.group(1))], rebuilt)

    # Protect any literal double braces {{ in plain Markdown prose/tables outside code/math?
    # Note: placeholders are restored cleanly; let's check build output with VitePress!
    return rebuilt + "\n"


def build_home_index(
    manifest: BookManifest,
    index_qmd_text: str,
    targets: dict[str, TargetInfo],
    bib_entries: dict[str, BibEntry],
) -> str:
    """Create a modern VitePress home page incorporating ``book/index.qmd`` sections."""
    converted_body = convert_qmd_to_vitepress(
        "index.qmd",
        index_qmd_text,
        None,
        targets,
        bib_entries,
    )
    # Remove duplicate H1 from index.qmd body since VitePress Hero renders title
    converted_body = re.sub(r"^#\s+.*\n+", "", converted_body, count=1)

    frontmatter = """---
layout: home

hero:
  name: "大模型推理系统"
  text: "从第一性原理到大规模工程实践"
  tagline: "面向零基础自学者与系统工程师的开源中文教材 · 四篇 24 章 · 29 幅教学矢量图 · 全套纯 Python 可复现仿真脚本"
  actions:
    - theme: brand
      text: 开始阅读（前言）
      link: /preface
    - theme: alt
      text: 第 1 章：请求的一生
      link: /chapters/01-tour-of-inference
    - theme: alt
      text: Mini-vLLM 实战
      link: /chapters/13-mini-vllm-capstone
    - theme: alt
      text: GitHub 仓库
      link: https://github.com/dpy22/ai-infra-book

features:
  - title: 第一篇 · 物理直觉与算力边界
    details: 从一个请求的一生讲起，手算 Transformer、Roofline 屋顶线与 KV Cache 显存全景账本（第 1–5 章）。
    link: /chapters/01-tour-of-inference
  - title: 第二篇 · 单卡极致调度与内核优化
    details: 连续批处理、PagedAttention、FlashDecoding、CUDA Graph、W4A16/FP8 量化、投机采样与 Mini-vLLM 闭环（第 6–13 章）。
    link: /chapters/06-continuous-batching
  - title: 第三篇 · 分布式并行与大规模架构
    details: 集合通信原语、TP/SP、PP 气泡理论、Prefill-Decode 物理解耦、MoE/EP、DeepSeek MLA 与 Ring Attention（第 14–19 章）。
    link: /chapters/14-collective-comm-and-tp
  - title: 第四篇 · 生产系统工程与前沿负载
    details: XGrammar 约束解码、VLM 与长思维链（CoT）、KV-Aware 集群路由、Profiling 与四大引擎横评（第 20–24 章）。
    link: /chapters/20-structured-decoding-fsm
---

<div class="vp-doc" style="max-width: 960px; margin: 2.5rem auto 0; padding: 0 24px;">

"""
    return frontmatter + converted_body + "\n</div>\n"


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
        pref_md = convert_qmd_to_vitepress(
            manifest.preface,
            raw_texts[manifest.preface],
            None,
            targets,
            bib_entries,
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
            ch_md = convert_qmd_to_vitepress(
                ch_rel,
                raw_texts[ch_rel],
                code,
                targets,
                bib_entries,
            )
            out_ch = qmd_rel_to_out_path(site_dir, ch_rel)
            out_ch.parent.mkdir(parents=True, exist_ok=True)
            out_ch.write_text(ch_md, encoding="utf-8")

            raw_title = extract_doc_title(raw_texts[ch_rel], ch_rel)
            part_items.append({"text": f"{code}. {raw_title}", "link": qmd_rel_to_route(ch_rel)})

        sidebar.append({"text": part.title, "collapsed": False, "items": part_items})

    app_items: list[dict[str, str]] = []
    for app_idx, app_rel in enumerate(manifest.appendices):
        code = chr(ord("A") + app_idx)
        app_md = convert_qmd_to_vitepress(
            app_rel,
            raw_texts[app_rel],
            code,
            targets,
            bib_entries,
            is_appendix=True,
        )
        out_app = qmd_rel_to_out_path(site_dir, app_rel)
        out_app.parent.mkdir(parents=True, exist_ok=True)
        out_app.write_text(app_md, encoding="utf-8")

        raw_title = extract_doc_title(raw_texts[app_rel], app_rel)
        app_items.append({"text": f"附录 {code}：{raw_title}", "link": qmd_rel_to_route(app_rel)})

    sidebar.append({"text": "附录", "collapsed": False, "items": app_items})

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
