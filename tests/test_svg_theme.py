"""Tests for editorial SVG theming, visual consistency across 29 book figures, and metadata."""

from __future__ import annotations

import importlib.util
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"


def _load_svg_theme() -> Any:
    spec = importlib.util.spec_from_file_location("svg_theme", _SCRIPTS_DIR / "svg_theme.py")
    assert spec is not None and spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    sys.modules["svg_theme"] = mod
    spec.loader.exec_module(mod)
    return mod


svg_theme = _load_svg_theme()


def test_editorial_svg_header_and_polish_unit_behavior() -> None:
    lines = svg_theme.editorial_svg_header(
        600,
        360,
        "Test <Chart> & Scale",
        defs=(
            '    <marker id="m" viewBox="0 0 10 10" refX="8" refY="5" '
            'markerWidth="6" markerHeight="6" orient="auto">'
            '<path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/></marker>'
        ),
    )
    lines.append('  <line stroke-width="1" stroke="#e2e8f0" x1="60" y1="80" x2="540" y2="80"/>')
    lines.append(
        '  <line x1="60" y1="120" x2="540" y2="120" stroke="#e2e8f0" '
        'stroke-width="1" stroke-dasharray="4,4"/>'
    )
    lines.append('  <polyline points="60,200 300,150 540,120" fill="none" stroke="#1d4ed8"/>')
    lines.append(
        '  <circle stroke="#ffffff" fill="#dc2626" r="5" cy="150" cx="300" stroke-width="1.5"/>'
    )
    lines.append(
        '  <rect fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2" '
        'rx="8" width="140" height="54" x="400" y="240"/>'
    )
    lines.append('  <rect fill="#1d4ed8" width="40" height="80" x="100" y="180"/>')
    lines.append('  <rect x="160" y="180" width="60" height="28" rx="4" fill="#dbeafe"/>')
    lines.append('  <rect x="240" y="180" width="8" height="8" fill="#0f766e"/>')
    lines.append(
        '  <polygon points="100,100 220,100 230,140 90,140" fill="#1e3a8a" stroke="#1e293b"/>'
    )
    lines.append("</svg>")
    raw_svg = "\n".join(lines) + "\n"

    polished = svg_theme.polish_editorial_svg(raw_svg)
    root = ET.fromstring(polished)
    assert root.tag.endswith("svg")
    assert root.attrib["shape-rendering"] == "geometricPrecision"

    # Gridlines retain stroke="#e2e8f0" while becoming delicate dotted lines without dup attrs
    assert 'stroke-dasharray="2.5,3"' in polished
    assert polished.count('stroke-dasharray="4,4"') == 1
    # Curves get rounded caps/joins and harmonized editorial cobalt color
    assert 'stroke="#234e85"' in polished
    assert 'stroke-linecap="round"' in polished
    assert 'stroke-linejoin="round"' in polished
    # Arrowhead upgraded to tapered chevron
    assert 'd="M 0 1 L 9.5 5 L 0 9 L 2.2 5 Z"' in polished
    # Solid bar, tinted block, and large trapezoid receive vertical tonal gradients
    assert 'fill="url(#ed-bar-cobalt)"' in polished
    assert 'fill="url(#ed-tint-cobalt)"' in polished
    assert 'fill="url(#ed-bar-navy)"' in polished
    # Floating card (even with reversed attr order and rx="8") receives drop shadow
    assert 'filter="url(#ed-card-shadow)"' in polished
    # Square data marker gets crisp rounded corner
    assert 'width="8" height="8" fill="#1d6f63" rx="1.6"' in polished
    # Data circle marker (even with reversed attr order) receives concentric halo ring
    assert '<circle cx="300" cy="150" r="8.4" fill="#b83b2a" opacity="0.16"/>' in polished

    # Non-SVG / missing </defs> passthrough safety
    assert svg_theme.polish_editorial_svg("<svg/>") == "<svg/>"


def test_area_under_curve_path_edge_cases() -> None:
    assert svg_theme.area_under_curve_path([], 300.0) == ""
    assert svg_theme.area_under_curve_path([(10.0, 20.0)], 300.0) == ""
    path = svg_theme.area_under_curve_path(
        [(10.0, 120.0), (50.0, 80.0), (90.0, 60.0)], 300.0, "ed-area-teal"
    )
    assert 'd="M 10.0,300.0 L 10.0,120.0 L 50.0,80.0 L 90.0,60.0 L 90.0,300.0 Z"' in path
    assert 'fill="url(#ed-area-teal)"' in path


def test_all_47_book_svg_figures_use_editorial_design_system() -> None:
    fig_dir = _REPO_ROOT / "book" / "assets" / "figures"
    svg_files = sorted(fig_dir.glob("*.svg"))
    assert len(svg_files) == 47

    unharmonized_primaries = ("#1d4ed8", "#dc2626", "#d97706")
    raw_ascii_math_re = re.compile(r"\b(lambda|eta|alpha_call)\b")
    tag_re = re.compile(r"<([a-zA-Z0-9_-]+)\s+([^>]+)>")
    attr_name_re = re.compile(r'([a-zA-Z0-9_:-]+)="')

    shadow_fig_count = 0
    area_fig_count = 0
    gradient_fig_count = 0

    for svg_path in svg_files:
        text = svg_path.read_text(encoding="utf-8")
        root = ET.fromstring(text)
        assert root.tag.endswith("svg")
        assert root.attrib.get("shape-rendering") == "geometricPrecision"
        assert 'id="ed-canvas-grad"' in text
        assert 'id="ed-header-grad"' in text
        assert 'id="ed-top-accent"' in text

        # Zero duplicate XML attributes on any tag
        for m in tag_re.finditer(text):
            names = attr_name_re.findall(m.group(2))
            assert len(names) == len(set(names)), (
                f"Duplicate XML attributes in <{m.group(1)}> of {svg_path.name}: {names}"
            )

        # Zero raw ASCII math identifiers in visible SVG text labels
        for elem in root.iter("{http://www.w3.org/2000/svg}text"):
            visible = "".join(elem.itertext())
            assert not raw_ascii_math_re.search(visible), (
                f"Raw ASCII math symbol in {svg_path.name}: {visible!r}"
            )

        defs_end = text.find("</defs>")
        assert defs_end != -1
        body = text[defs_end:]
        for raw_hex in unharmonized_primaries:
            assert raw_hex not in body.lower(), (
                f"Unharmonized primary color {raw_hex} leaked into body of {svg_path.name}"
            )
        if 'filter="url(#ed-card-shadow)"' in body:
            shadow_fig_count += 1
        if 'fill="url(#ed-area-' in body:
            area_fig_count += 1
        if 'fill="url(#ed-bar-' in body or 'fill="url(#ed-tint-' in body:
            gradient_fig_count += 1

    # Verify broad editorial depth across the entire 47-figure suite
    assert shadow_fig_count >= 15
    assert area_fig_count == 8
    assert gradient_fig_count >= 25


def test_license_author_citation_mermaid_and_scaffolding_consistency() -> None:
    license_text = (_REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "CC-BY-NC-SA-4.0" in license_text
    assert "Peiyao Duan" in license_text
    assert "NonCommercial" in license_text
    assert "All rights reserved" not in license_text

    citation_text = (_REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert 'family-names: "Duan"' in citation_text
    assert 'given-names: "Peiyao"' in citation_text
    assert 'license: "CC-BY-NC-SA-4.0"' in citation_text

    quarto_text = (_REPO_ROOT / "book" / "_quarto.yml").read_text(encoding="utf-8")
    assert 'author: "Peiyao Duan"' in quarto_text
    assert "page-footer:" in quarto_text
    assert "CC BY-NC-SA 4.0" in quarto_text
    assert "theme: default" not in quarto_text

    index_text = (_REPO_ROOT / "book" / "index.qmd").read_text(encoding="utf-8")
    assert "Peiyao Duan" in index_text
    assert "CC BY-NC-SA 4.0" in index_text
    assert "@book{duan2026llminferencesystems" in index_text
    assert "publisher = {GitHub Pages (Online Open Textbook)}" in index_text
    assert "Matplotlib" not in index_text

    readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "publisher = {GitHub Pages (Online Open Textbook)}" in readme_text

    scss_text = (_REPO_ROOT / "book" / "styles" / "book.scss").read_text(encoding="utf-8")
    assert "$mermaid-node-bg-color:" not in scss_text
    assert ".mermaid" not in scss_text
    assert 'img[src$=".svg"]' in scss_text

    # Every chapter has core intuition & pitfall; Ch01..Ch23 all have self-check pause boxes;
    # zero Mermaid fences remain (all replaced by unified static editorial SVGs).
    chapters_dir = _REPO_ROOT / "book" / "chapters"
    for idx, ch_path in enumerate(sorted(chapters_dir.glob("*.qmd")), start=1):
        ch_text = ch_path.read_text(encoding="utf-8")
        assert "```{mermaid}" not in ch_text, f"{ch_path.name} still contains Mermaid block"
        assert "```mermaid" not in ch_text, f"{ch_path.name} still contains raw Mermaid block"
        assert "核心直觉" in ch_text, f"{ch_path.name} missing 核心直觉"
        assert "常见误区" in ch_text, f"{ch_path.name} missing 常见误区"
        if idx <= 23:
            assert "停下来想一想" in ch_text, f"{ch_path.name} missing 停下来想一想"
