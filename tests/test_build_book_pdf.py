"""Tests for PDF LaTeX generation, monochrome print aesthetic, and BibTeX casing."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"


def _load_build_pdf() -> Any:
    spec = importlib.util.spec_from_file_location(
        "build_book_pdf", _SCRIPTS_DIR / "build_book_pdf.py"
    )
    assert spec is not None and spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    sys.modules["build_book_pdf"] = mod
    spec.loader.exec_module(mod)
    return mod


build_pdf = _load_build_pdf()


def test_date_and_part_prefix_formatting() -> None:
    assert build_pdf.format_chinese_date("2026-12-06") == "2026 年 12 月"
    assert build_pdf.format_chinese_date("2026-01-15") == "2026 年 1 月"
    assert build_pdf.format_chinese_date("2026") == "2026 年"

    assert build_pdf.strip_part_prefix("第一篇：建立直觉——大模型推理的第一性原理") == (
        "建立直觉——大模型推理的第一性原理"
    )
    assert build_pdf.strip_part_prefix("第四篇: 走向生产") == "走向生产"
    assert build_pdf.strip_part_prefix("无前缀标题") == "无前缀标题"


def test_inline_code_soft_breaks_and_highlight_escaping() -> None:
    long_ident = build_pdf.escape_inline_code("scripts/m2_serving_kernels_sim.py")
    assert r"\hspace{0pt}" in long_ident
    assert r"\_\hspace{0pt}" in long_ident

    py_tex = build_pdf.highlight_code_latex(
        '@jit\ndef foo(x: str = "{a}") -> int:\n    # 注释 % $ _\n    return 42\n',
        "python",
    )
    assert r"\codedec{@jit}" in py_tex
    assert r"\codekw{def}" in py_tex
    assert r"\codekw{return}" in py_tex
    assert r"\codenum{42}" in py_tex
    assert r"\codecm{#}" in py_tex
    assert r"\{a\}" in py_tex


def test_bookmark_plain_removes_math_and_formats_exercise_refs() -> None:
    assert build_pdf.to_pdf_bookmark_plain("Query 及 $\\sqrt{d_k}$ 原理") == r"Query 及 √d\_k 原理"
    assert build_pdf.to_pdf_bookmark_plain("从 $O(T^2)$ 重算") == "从 O(T²) 重算"
    assert (
        build_pdf.to_pdf_bookmark_plain("第 1 章习题解答（第 @sec-ch01-exercises 节）")
        == "第 1 章习题解答（见第 1 章习题）"
    )
    assert (
        build_pdf.to_pdf_bookmark_plain("混合批次（`cu_seqlens_q`）")
        == r"混合批次（cu\_seqlens\_q）"
    )


def test_inline_link_with_code_and_math_table_width() -> None:
    conv = build_pdf.LatexConverter()
    linked = conv.convert_inline("参考 [`foo_bar`](https://example.com) 说明")
    assert "`" not in linked
    assert r"\href{https://example.com}{\texttt{foo\_\hspace{0pt}bar}}" in linked

    bold_linked = conv.convert_inline("参考 [**`foo_bar`**](https://example.com) 说明")
    assert r"\href{https://example.com}{\textbf{\texttt{foo\_\hspace{0pt}bar}}}" in bold_linked

    tbl_tex = conv._render_table(
        [
            "| 缓存层级 | 单节点容量 | 有效带宽 | 说明 |",
            "| :--- | :---: | :---: | :--- |",
            "| L1 HBM3 | $640\\,\\mathrm{GiB}$ | $3{,}350\\,\\mathrm{GB/s}$ | "
            + ("很长的中文说明文字" * 6)
            + " |",
        ],
        "带宽表",
        "tbl-bw",
    )
    widths = [float(w) for w in re.findall(r"\\dimexpr ([0-9.]+)\\linewidth", tbl_tex)]
    assert len(widths) == 4
    assert widths[2] >= 0.14, f"Math bandwidth column squeezed too narrow: {widths[2]}"


def test_converter_callouts_rules_and_tables() -> None:
    conv = build_pdf.LatexConverter()
    sample_qmd = (
        """# 前言 {.unnumbered}

## 导读子节

---

## 下一个子节

::: {.callout-note collapse="true" title="停下来想一想 1.1：为什么会这样？（点击展开解析）"}
简短解析只有两行。
:::

::: {.callout-warning title="常见误区：长篇分析"}
"""
        + "\n".join(
            [
                f"第 {i} 段详细解释推理系统中的显存碎片与调度权衡问题，"
                "确保内容足够长以允许跨页断行。"
                for i in range(1, 14)
            ]
        )
        + """
:::

| 列一 | 列二 | 列三 |
| :--- | :---: | ---: |
| `scripts/long_script_name.py` | 中文测试单元格 | 100 |

: 测试表 {#tbl-test}
"""
    )
    tex = conv.convert_with_callout_stack(sample_qmd, unnumbered_chapter=True)
    assert r"\section*{导读子节}" in tex
    assert r"\section{导读子节}" not in tex
    assert "点击展开解析" not in tex
    assert r"\begin{calloutnote}{停下来想一想 1.1：为什么会这样？}" in tex
    assert r"\begin{calloutwarning}[breakable]{常见误区：长篇分析}" in tex
    assert r"\rule{\linewidth}" not in tex
    assert r"\setlength{\tabcolsep}{4pt}" in tex
    assert r"- 2\tabcolsep\relax" in tex


def test_full_book_latex_build_digital_and_print_modes(tmp_path: Path) -> None:
    manifest = build_pdf.parse_quarto_manifest(_REPO_ROOT / "book" / "_quarto.yml")

    digital_dir = tmp_path / "digital"
    digital_dir.mkdir()
    digital_tex = build_pdf.build_latex_source(
        _REPO_ROOT, digital_dir, manifest, mode="digital"
    ).read_text(encoding="utf-8")

    assert (
        r"\documentclass[a4paper,12pt,UTF8,oneside,openany,fontset=fandol]{ctexbook}" in digital_tex
    )
    assert "headheight=24pt" in digital_tex
    assert digital_tex.index(r"\usepackage{geometry}") < digital_tex.index(r"\usepackage{fancyhdr}")
    assert r"\makeatletter" in digital_tex
    assert r"\if@twoside" in digital_tex
    assert r"\fancyhead[R]" not in digital_tex
    assert "2026 年 12 月" in digital_tex
    assert "2026-12-06 年" not in digital_tex
    assert "leftrule=3pt" not in digital_tex
    assert "10.5pt" not in digital_tex
    assert "（点击展开" not in digital_tex
    body_tex = digital_tex.split(r"\begin{document}", 1)[1]
    assert "第一部分" not in body_tex
    assert "0.1 一、" not in body_tex
    assert "D.1 一、" not in body_tex
    assert len(re.findall(r"\\includegraphics\[.*?\]\{figures/[^}]+\}", digital_tex)) == 47
    assert r"\rule{\linewidth}" not in digital_tex.split(r"\end{titlepage}", 1)[1]

    print_dir = tmp_path / "print"
    print_dir.mkdir()
    print_tex = build_pdf.build_latex_source(
        _REPO_ROOT, print_dir, manifest, mode="print"
    ).read_text(encoding="utf-8")
    assert (
        r"\documentclass[a4paper,12pt,UTF8,twoside,openright,fontset=fandol]{ctexbook}" in print_tex
    )
    assert "inner=27mm,outer=20mm" in print_tex
    assert "headheight=24pt" in print_tex
    assert "传统双面装订印刷版" in print_tex

    with pytest.raises(ValueError, match="Unsupported PDF layout mode"):
        build_pdf.build_latex_source(_REPO_ROOT, digital_dir, manifest, mode="invalid")


def test_bibtex_protects_technical_acronyms() -> None:
    bib = (_REPO_ROOT / "book" / "references.bib").read_text(encoding="utf-8")
    for protected in (
        "{GPTQ}",
        "{AWQ}",
        "{LLM}",
        "{FP8}",
        "{KV}",
        "{PagedAttention}",
        "{FlashAttention}",
        "{SGLang}",
    ):
        assert protected in bib, f"Missing braced BibTeX acronym {protected}"
