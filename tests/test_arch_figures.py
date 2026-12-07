"""Tests for deterministic architecture SVG generation and Roofline label collision checks."""

from __future__ import annotations

import importlib.util
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_FIG_DIR = _REPO_ROOT / "book" / "assets" / "figures"


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


arch_gen = _load_script("generate_arch_figures")


def _est_text_w(text: str, font_size: float, *, bold: bool = False) -> float:
    w = 0.0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef":
            w += font_size * 1.05
        elif ch in " ilI1.,:;!|()[]/":
            w += font_size * 0.45
        elif ch in "MWmw@%":
            w += font_size * 0.85
        elif ch.isupper():
            w += font_size * 0.72
        else:
            w += font_size * 0.60
    return w * (1.06 if bold else 1.0)


def test_generate_18_arch_figures_valid_xml_and_synced_with_repo(tmp_path: Path) -> None:
    generated = arch_gen.generate_all_arch_figures(tmp_path)
    assert len(generated) == 18
    assert len(arch_gen.ARCH_FIGURE_FILENAMES) == 18

    for gen_path in generated:
        svg_text = gen_path.read_text(encoding="utf-8")
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")
        assert "viewBox" in root.attrib
        assert len(list(root)) > 4

        committed = _FIG_DIR / gen_path.name
        assert committed.is_file(), f"Missing committed architecture figure: {committed}"
        assert committed.read_text(encoding="utf-8") == svg_text, (
            f"Committed figure {committed.name} is out of sync with generate_arch_figures.py"
        )


def test_all_18_arch_figures_have_no_overlap_oob_or_card_overflow() -> None:
    class_fs = {
        "title": 16.0,
        "subtitle": 12.0,
        "axis-label": 12.0,
        "tick": 11.0,
        "label": 11.5,
        "label-bold": 11.5,
        "label-muted": 10.5,
        "mono": 11.0,
    }
    for name in arch_gen.ARCH_FIGURE_FILENAMES:
        root = ET.fromstring((_FIG_DIR / name).read_text(encoding="utf-8"))
        vb = [float(v) for v in root.attrib["viewBox"].split()]
        vw, vh = vb[2], vb[3]

        cards: list[tuple[float, float, float, float]] = []
        pills: list[tuple[float, float, float, float]] = []
        groups: list[tuple[float, float, float, float]] = []
        for elem in root.iter("{http://www.w3.org/2000/svg}rect"):
            rx = float(elem.attrib.get("rx", 0))
            w = float(elem.attrib.get("width", 0))
            h = float(elem.attrib.get("height", 0))
            x = float(elem.attrib["x"])
            y = float(elem.attrib["y"])
            if rx == 6.0 and w < vw - 10.0:
                cards.append((x, y, x + w, y + h))
            elif rx == 4.0:
                pills.append((x, y, x + w, y + h))
            elif rx == 8.0:
                groups.append((x, y, x + w, y + h))

        boxes: list[tuple[float, float, float, float, str]] = []
        non_pill_boxes: list[tuple[float, float, float, float, str]] = []
        for elem in root.iter("{http://www.w3.org/2000/svg}text"):
            txt = "".join(elem.itertext()).strip()
            if not txt:
                continue
            x = float(elem.attrib["x"])
            y = float(elem.attrib["y"])
            cls = elem.attrib.get("class", "")
            fs = float(elem.attrib.get("font-size", class_fs.get(cls, 11.5)))
            bold = elem.attrib.get("font-weight") in {"600", "700"} or cls in {
                "label-bold",
                "axis-label",
                "title",
            }
            w = _est_text_w(txt, fs, bold=bold)
            anc = elem.attrib.get("text-anchor", "start")
            x0 = x if anc == "start" else (x - w / 2 if anc == "middle" else x - w)
            x1 = x0 + w
            y0, y1 = y - fs * 0.85, y + fs * 0.25
            assert x0 >= 2.0 and x1 <= vw - 2.0 and y0 >= 2.0 and y1 <= vh - 2.0, (
                f"Out-of-bounds text in {name}: {txt!r} ({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f})"
            )
            for rx0, ry0, rx1, ry1 in cards:
                if rx0 <= x <= rx1 and ry0 <= y <= ry1:
                    assert x0 >= rx0 + 6.0 and x1 <= rx1 - 6.0, (
                        f"Card overflow or tight detail clearance in {name}: {txt!r} "
                        f"[{x0:.1f}..{x1:.1f}] vs [{rx0:.1f}..{rx1:.1f}]"
                    )
                    if bold:
                        assert x0 >= rx0 + 10.0 and x1 <= rx1 - 10.0, (
                            f"Tight card title clearance in {name}: {txt!r} "
                            f"[{x0:.1f}..{x1:.1f}] vs [{rx0:.1f}..{rx1:.1f}]"
                        )
            for gx0, gy0, gx1, gy1 in groups:
                if gx0 <= x <= gx1 and gy0 <= y <= gy1 and cls == "label-bold":
                    assert x0 >= gx0 + 4.0 and x1 <= gx1 - 4.0, (
                        f"Group title overflow in {name}: {txt!r} "
                        f"[{x0:.1f}..{x1:.1f}] vs [{gx0:.1f}..{gx1:.1f}]"
                    )
            boxes.append((x0, y0, x1, y1, txt))
            if not any(px0 <= x <= px1 and py0 <= y <= py1 for px0, py0, px1, py1 in pills):
                non_pill_boxes.append((x0, y - fs * 0.8, x1, y + fs * 0.2, txt))

        for i, (ax0, ay0, ax1, ay1, atxt) in enumerate(boxes):
            for bx0, by0, bx1, by1, btxt in boxes[i + 1 :]:
                assert not (
                    min(ax1, bx1) - max(ax0, bx0) > 0.5 and min(ay1, by1) - max(ay0, by0) > 0.5
                ), f"Overlapping text in {name}: {atxt!r} vs {btxt!r}"

        for path in root.iter("{http://www.w3.org/2000/svg}path"):
            d = path.attrib.get("d", "")
            if not d.startswith("M "):
                continue
            pts = [tuple(map(float, m.split(","))) for m in re.findall(r"([0-9.-]+,[0-9.-]+)", d)]
            for i in range(len(pts) - 1):
                ax, ay = pts[i]
                bx, by = pts[i + 1]
                for k in range(1, 20):
                    t = k / 20.0
                    px, py = ax + (bx - ax) * t, ay + (by - ay) * t
                    for rx0, ry0, rx1, ry1 in cards:
                        assert not (rx0 + 3.0 < px < rx1 - 3.0 and ry0 + 3.0 < py < ry1 - 3.0), (
                            f"Arrow crosses card interior in {name}: "
                            f"({ax:.0f},{ay:.0f})->({bx:.0f},{by:.0f})"
                        )
                    for tx0, ty0, tx1, ty1, txt in non_pill_boxes:
                        assert not (tx0 <= px <= tx1 and ty0 <= py <= ty1), (
                            f"Arrow crosses text in {name}: "
                            f"({ax:.0f},{ay:.0f})->({bx:.0f},{by:.0f}) hits {txt!r}"
                        )


def test_ch03_roofline_has_no_label_curve_or_ridge_line_collisions() -> None:
    root = ET.fromstring((_FIG_DIR / "ch03-roofline-dual-gpu.svg").read_text(encoding="utf-8"))
    class_fs = {
        "title": 16.0,
        "subtitle": 12.0,
        "axis-label": 12.0,
        "tick": 11.0,
        "label": 11.5,
        "label-bold": 11.5,
        "label-muted": 10.5,
        "mono": 11.0,
    }
    curves = [
        [tuple(map(float, p.split(","))) for p in elem.attrib["points"].split()]
        for elem in root.iter("{http://www.w3.org/2000/svg}polyline")
    ]
    assert len(curves) == 2

    # Locate the two vertical ridge dashed lines inside the plot
    ridge_xs: list[float] = []
    for elem in root.iter("{http://www.w3.org/2000/svg}line"):
        x1, x2 = float(elem.attrib["x1"]), float(elem.attrib["x2"])
        y2 = float(elem.attrib["y2"])
        if abs(x1 - x2) < 0.2 and y2 == 396.0 and elem.attrib.get("stroke-dasharray") == "3,3":
            ridge_xs.append(x1)
    assert len(ridge_xs) == 2

    for elem in root.iter("{http://www.w3.org/2000/svg}text"):
        if "transform" in elem.attrib:
            continue
        txt = "".join(elem.itertext())
        x, y = float(elem.attrib["x"]), float(elem.attrib["y"])
        # Skip axis ticks, regime headers outside data area, and legend text inside card
        if y < 100.0 or y > 396.0 or x < 84.0 or y >= 325.0 and x >= 404.0:
            continue
        fs = class_fs.get(elem.attrib.get("class", ""), 11.5)
        w = _est_text_w(txt, fs)
        anc = elem.attrib.get("text-anchor", "start")
        x0 = x if anc == "start" else (x - w / 2 if anc == "middle" else x - w)
        x1 = x0 + w
        y0, y1 = y - fs * 0.85, y + fs * 0.2
        for rx in ridge_xs:
            assert not (x0 <= rx <= x1 and y1 >= 110.4), (
                f"Label {txt!r} crosses ridge dashed line at x={rx:.1f}"
            )
        for ci, pts in enumerate(curves):
            for px, py in pts:
                assert not (x0 - 2.0 <= px <= x1 + 2.0 and y0 - 2.0 <= py <= y1 + 2.0), (
                    f"Label {txt!r} collides with Roofline curve {ci} at ({px:.1f}, {py:.1f})"
                )
