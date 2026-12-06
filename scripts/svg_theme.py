"""Shared publication-grade editorial SVG design system for the textbook figures.

Inspired by modern technical editorial design systems (clean 1px hairlines,
curated cool-warm academic palette with burnt-terracotta focal accents,
warm archival paper surfaces, tabular numerals, tactile subtle gradients,
elevated panel/legend cards, and full grayscale-print compatibility).
Zero external dependencies.
"""

from __future__ import annotations

import re
from xml.sax.saxutils import escape

FONT_SANS = (
    "'Inter', 'Noto Sans SC', 'PingFang SC', 'Hiragino Sans GB', "
    "'Microsoft YaHei', 'DejaVu Sans', sans-serif"
)
FONT_MONO = "'JetBrains Mono', 'SF Mono', 'Fira Code', 'DejaVu Sans Mono', Consolas, monospace"

# Cool-warm academic editorial palette mapping (grayscale luminance-ordered)
_COLOR_MAP: dict[str, str] = {
    # Primary blues -> Deep Academic Cobalt
    "#1d4ed8": "#234e85",
    "#2563eb": "#2b5c99",
    "#1e3a8a": "#17345c",
    "#1e40af": "#1d4173",
    "#0284c7": "#24668a",
    "#0369a1": "#1f5a7a",
    "#60a5fa": "#5c88bd",
    "#93c5fd": "#8fb2d9",
    "#bfdbfe": "#c2d6ec",
    "#dbeafe": "#dde8f5",
    "#eff6ff": "#eef4fa",
    "#e0f2fe": "#e8f2f7",
    # Teals & Greens -> Deep Pine Teal & Forest Sage
    "#0f766e": "#1d6f63",
    "#14b8a6": "#2a8b7d",
    "#99f6e4": "#a8d9d0",
    "#ccfbf1": "#d6eee9",
    "#f0fdfa": "#edf7f5",
    "#047857": "#226b54",
    "#065f46": "#185240",
    "#15803d": "#2b6e4d",
    "#4d7c0f": "#4a6e2b",
    "#d1fae5": "#d9efe6",
    "#dcfce7": "#dfefe7",
    "#ecfdf5": "#eef7f3",
    "#ecfccb": "#eff5e1",
    # Reds & Oranges -> Editorial Burnt Terracotta & Rust Crimson
    "#dc2626": "#b83b2a",
    "#b91c1c": "#9c3022",
    "#991b1b": "#7d251b",
    "#be123c": "#a63246",
    "#9f1239": "#822536",
    "#be185d": "#99345c",
    "#c2410c": "#c2552d",
    "#fca5a5": "#e3a79d",
    "#fee2e2": "#f8e5e1",
    "#fef2f2": "#fcf3f1",
    "#fff5f5": "#fdf6f4",
    "#fce7f3": "#f7e8ef",
    "#ffedd5": "#faeadc",
    # Ambers -> Warm Ochre
    "#d97706": "#b57418",
    "#b45309": "#945c12",
    "#92400e": "#75470d",
    "#fcd34d": "#e6c26b",
    "#fef3c7": "#f9efd9",
    "#fffbeb": "#fdf8ec",
    "#fefce8": "#fbf8e8",
    # Purples -> Muted Editorial Plum
    "#6d28d9": "#5b4a8a",
    "#5b21b6": "#493a73",
    "#4c1d95": "#3a2d5e",
    "#ddd6fe": "#d3cce8",
    "#ede9fe": "#f1eef9",
    # Neutrals & Papers -> Archival Warm-Cool Ink & Stone
    "#0f172a": "#181c24",
    "#1e293b": "#252c38",
    "#334155": "#3d4756",
    "#475569": "#525e70",
    "#64748b": "#647084",
    "#94a3b8": "#939ca8",
    "#cbd5e1": "#d4d0c7",
    "#f1f5f9": "#f1efe9",
    "#f8fafc": "#f7f6f2",
    "#fafafa": "#faf9f5",
}

_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}\b")
_ATTR_RE = re.compile(r'([a-zA-Z0-9_:-]+)="([^"]*)"')
_SVG_WIDTH_RE = re.compile(r'<svg[^>]*\bwidth="([0-9.]+)"')
_LINE_TAG_RE = re.compile(r"<line\s+([^>]*?)/>")
_POLYLINE_TAG_RE = re.compile(r"<polyline\s+([^>]*?)/>")
_RECT_TAG_RE = re.compile(r"<rect\s+([^>]*?)/>")
_POLYGON_TAG_RE = re.compile(r"<polygon\s+([^>]*?)/>")
_CIRCLE_TAG_RE = re.compile(r"<circle\s+([^>]*?)/>")
_ARROW_PATH_RE = re.compile(
    r'd="M0,0 L(?:8,3 L0,6|9,3\.5 L0,7|6,2\.5 L0,5|7,3 L0,6|8,3\.5 L0,7) Z"'
)
_ARROW_10_PATH_RE = re.compile(r'd="M 0 1 L 10 5 L 0 9 [zZ]"')

_BAR_GRADIENT_BY_HEX: dict[str, str] = {
    "#234e85": "url(#ed-bar-cobalt)",
    "#2b5c99": "url(#ed-bar-cobalt)",
    "#1d4173": "url(#ed-bar-cobalt)",
    "#17345c": "url(#ed-bar-navy)",
    "#8fb2d9": "url(#ed-bar-sky)",
    "#1d6f63": "url(#ed-bar-teal)",
    "#226b54": "url(#ed-bar-sage)",
    "#2b6e4d": "url(#ed-bar-sage)",
    "#b83b2a": "url(#ed-bar-crimson)",
    "#9c3022": "url(#ed-bar-crimson)",
    "#a63246": "url(#ed-bar-crimson)",
    "#c2552d": "url(#ed-bar-terracotta)",
    "#b57418": "url(#ed-bar-ochre)",
    "#945c12": "url(#ed-bar-ochre)",
    "#5b4a8a": "url(#ed-bar-plum)",
    "#3d4756": "url(#ed-bar-slate)",
}

_TINT_GRADIENT_BY_HEX: dict[str, str] = {
    "#dde8f5": "url(#ed-tint-cobalt)",
    "#e8f2f7": "url(#ed-tint-sky)",
    "#dfefe7": "url(#ed-tint-teal)",
    "#d6eee9": "url(#ed-tint-teal)",
    "#d9efe6": "url(#ed-tint-teal)",
    "#f8e5e1": "url(#ed-tint-crimson)",
    "#faeadc": "url(#ed-tint-crimson)",
    "#f9efd9": "url(#ed-tint-ochre)",
    "#f1eef9": "url(#ed-tint-plum)",
}


def editorial_svg_header(
    width: int,
    height: int,
    title: str,
    defs: str = "",
    *,
    header_height: int = 65,
) -> list[str]:
    """Build a publication-grade editorial SVG header with archival paper framing."""
    w = width
    h = height
    hh = header_height
    shared_defs = "\n".join(
        [
            '    <linearGradient id="ed-canvas-grad" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#ffffff"/>',
            '      <stop offset="100%" stop-color="#faf9f5"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-header-grad" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#f7f6f1"/>',
            '      <stop offset="100%" stop-color="#f2f0e8"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-top-accent" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#17345c"/>',
            '      <stop offset="68%" stop-color="#234e85"/>',
            '      <stop offset="100%" stop-color="#c2552d"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-bar-cobalt" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#2c5f9e"/>',
            '      <stop offset="100%" stop-color="#1e4475"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-bar-navy" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#204373"/>',
            '      <stop offset="100%" stop-color="#132b4d"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-bar-sky" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#a2c2e4"/>',
            '      <stop offset="100%" stop-color="#7fa5cf"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-bar-teal" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#258274"/>',
            '      <stop offset="100%" stop-color="#185e54"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-bar-sage" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#2b7d63"/>',
            '      <stop offset="100%" stop-color="#1d5b47"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-bar-terracotta" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#d46338"/>',
            '      <stop offset="100%" stop-color="#ad4722"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-bar-crimson" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#c94735"/>',
            '      <stop offset="100%" stop-color="#a13122"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-bar-ochre" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#c98522"/>',
            '      <stop offset="100%" stop-color="#9e6312"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-bar-plum" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#6b599e"/>',
            '      <stop offset="100%" stop-color="#4d3e78"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-bar-slate" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#4c5869"/>',
            '      <stop offset="100%" stop-color="#323b48"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-tint-cobalt" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#eaf1fa"/>',
            '      <stop offset="100%" stop-color="#d4e2f3"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-tint-sky" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#f2f7fc"/>',
            '      <stop offset="100%" stop-color="#e0edf5"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-tint-teal" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#eaf6f0"/>',
            '      <stop offset="100%" stop-color="#d2e9df"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-tint-crimson" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#fcf0ec"/>',
            '      <stop offset="100%" stop-color="#f3dcd6"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-tint-ochre" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#fdf6e6"/>',
            '      <stop offset="100%" stop-color="#f4e6c8"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-tint-plum" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#f7f4fc"/>',
            '      <stop offset="100%" stop-color="#e8e2f5"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-area-cobalt" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#234e85" stop-opacity="0.16"/>',
            '      <stop offset="100%" stop-color="#234e85" stop-opacity="0.01"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-area-teal" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#1d6f63" stop-opacity="0.14"/>',
            '      <stop offset="100%" stop-color="#1d6f63" stop-opacity="0.01"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-area-terracotta" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#c2552d" stop-opacity="0.16"/>',
            '      <stop offset="100%" stop-color="#c2552d" stop-opacity="0.01"/>',
            "    </linearGradient>",
            '    <linearGradient id="ed-area-ochre" x1="0" y1="0" x2="0" y2="1">',
            '      <stop offset="0%" stop-color="#b57418" stop-opacity="0.13"/>',
            '      <stop offset="100%" stop-color="#b57418" stop-opacity="0.01"/>',
            "    </linearGradient>",
            '    <filter id="ed-card-shadow" x="-8%" y="-12%" width="116%" height="132%">',
            '      <feDropShadow dx="0" dy="1.5" stdDeviation="2.2" '
            'flood-color="#181c24" flood-opacity="0.07"/>',
            "    </filter>",
        ]
    )
    merged_defs = f"{shared_defs}\n{defs}" if defs else shared_defs
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}" '
            'shape-rendering="geometricPrecision">'
        ),
        f"  <title>{escape(title)}</title>",
        "  <defs>",
        "    <style>",
        (
            f"      .title {{ font-family: {FONT_SANS}; font-size: 16px; font-weight: 700; "
            "fill: #181c24; letter-spacing: -0.012em; }"
        ),
        f"      .subtitle {{ font-family: {FONT_SANS}; font-size: 12px; fill: #525e70; }}",
        (
            f"      .axis-label {{ font-family: {FONT_SANS}; font-size: 12px; font-weight: 600; "
            "fill: #252c38; }"
        ),
        (
            f"      .tick {{ font-family: {FONT_MONO}; font-size: 11px; fill: #4a5568; "
            "font-variant-numeric: tabular-nums; }"
        ),
        f"      .label {{ font-family: {FONT_SANS}; font-size: 11.5px; fill: #181c24; }}",
        (
            f"      .label-bold {{ font-family: {FONT_SANS}; font-size: 11.5px; "
            "font-weight: 700; fill: #181c24; }"
        ),
        f"      .label-muted {{ font-family: {FONT_SANS}; font-size: 10.5px; fill: #525e70; }}",
        (
            f"      .mono {{ font-family: {FONT_MONO}; font-size: 11px; fill: #181c24; "
            "font-variant-numeric: tabular-nums; }"
        ),
        "    </style>",
        merged_defs,
        "  </defs>",
        (
            f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="10" '
            'fill="url(#ed-canvas-grad)" stroke="#d8d4ca" stroke-width="1.2"/>'
        ),
        (
            f'  <path d="M 1.6,10 Q 1.6,1.6 10,1.6 L {w - 10},1.6 Q {w - 1.6},1.6 '
            f'{w - 1.6},10 L {w - 1.6},{hh} L 1.6,{hh} Z" fill="url(#ed-header-grad)"/>'
        ),
        (
            f'  <path d="M 10,2.2 L {w - 10},2.2" fill="none" stroke="url(#ed-top-accent)" '
            'stroke-width="3.2" stroke-linecap="round"/>'
        ),
        (
            f'  <path d="M 1.6,{hh} L {w - 1.6},{hh}" fill="none" stroke="#e3dfd6" '
            'stroke-width="1"/>'
        ),
        (
            '  <path d="M 16,19 L 16,54" fill="none" stroke="#c2552d" '
            'stroke-width="3" stroke-linecap="round"/>'
        ),
    ]


def area_under_curve_path(
    points: list[tuple[float, float]],
    baseline_y: float,
    gradient_id: str = "ed-area-cobalt",
) -> str:
    """Create a subtle translucent area fill path beneath a quantitative curve."""
    if len(points) < 2:
        return ""
    coords = " ".join(f"L {x:.1f},{y:.1f}" for x, y in points[1:])
    x0, y0 = points[0]
    xn = points[-1][0]
    return (
        f'  <path d="M {x0:.1f},{baseline_y:.1f} L {x0:.1f},{y0:.1f} {coords} '
        f'L {xn:.1f},{baseline_y:.1f} Z" fill="url(#{gradient_id})" stroke="none"/>'
    )


def _parse_attrs(attr_str: str) -> dict[str, str]:
    return dict(_ATTR_RE.findall(attr_str))


def _set_or_add_attr(attr_str: str, key: str, value: str) -> str:
    pattern = re.compile(rf'\b{re.escape(key)}="[^"]*"')
    if pattern.search(attr_str):
        return pattern.sub(f'{key}="{value}"', attr_str, count=1)
    return f'{attr_str.rstrip()} {key}="{value}"'


def _safe_float(val: str | None, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _remap_hex(match: re.Match[str]) -> str:
    token = match.group(0).lower()
    return _COLOR_MAP.get(token, match.group(0))


def _upgrade_line(match: re.Match[str]) -> str:
    attr_str = match.group(1)
    attrs = _parse_attrs(attr_str)
    if (
        attrs.get("stroke", "").lower() == "#e2e8f0"
        and _safe_float(attrs.get("stroke-width"), -1.0) == 1.0
        and "stroke-dasharray" not in attrs
    ):
        updated = _set_or_add_attr(attr_str, "stroke-dasharray", "2.5,3")
        updated = _set_or_add_attr(updated, "stroke-opacity", "0.88")
        return f"<line {updated}/>"
    return match.group(0)


def _upgrade_polyline(match: re.Match[str]) -> str:
    attr_str = match.group(1)
    attrs = _parse_attrs(attr_str)
    updated = attr_str
    if "stroke-linecap" not in attrs:
        updated = _set_or_add_attr(updated, "stroke-linecap", "round")
    if "stroke-linejoin" not in attrs:
        updated = _set_or_add_attr(updated, "stroke-linejoin", "round")
    return f"<polyline {updated}/>"


def _upgrade_circle(match: re.Match[str]) -> str:
    full = match.group(0)
    attrs = _parse_attrs(match.group(1))
    fill = attrs.get("fill", "")
    stroke = attrs.get("stroke", "").lower()
    r = _safe_float(attrs.get("r"), 0.0)
    if (
        stroke == "#ffffff"
        and _HEX_RE.fullmatch(fill)
        and fill.lower() != "#ffffff"
        and 3.5 <= r <= 8.0
        and "cx" in attrs
        and "cy" in attrs
    ):
        halo_r = r + 3.4
        return (
            f'<circle cx="{attrs["cx"]}" cy="{attrs["cy"]}" r="{halo_r:.1f}" '
            f'fill="{fill}" opacity="0.16"/>\n  {full}'
        )
    return full


def _make_rect_upgrader(canvas_w: float) -> object:
    def _upgrade_rect(match: re.Match[str]) -> str:
        attr_str = match.group(1)
        attrs = _parse_attrs(attr_str)
        w = _safe_float(attrs.get("width"), 0.0)
        h = _safe_float(attrs.get("height"), 0.0)
        rx = _safe_float(attrs.get("rx"), 0.0)
        fill = attrs.get("fill", "").lower()
        stroke = attrs.get("stroke", "").lower()
        updated = attr_str

        # Skip full outer canvas frame
        if w >= canvas_w - 10.0:
            return match.group(0)

        # 1. Floating legend boxes & editorial container cards -> subtle drop shadow elevation
        if (
            rx >= 5.0
            and w >= 100.0
            and h >= 36.0
            and fill in ("#ffffff", "#f7f6f2")
            and stroke in ("#d4d0c7", "#d8d4ca")
            and "filter" not in attrs
        ):
            if fill == "#ffffff" and "fill-opacity" not in attrs:
                updated = _set_or_add_attr(updated, "fill-opacity", "0.97")
            updated = _set_or_add_attr(updated, "filter", "url(#ed-card-shadow)")
            return f"<rect {updated}/>"

        # 2. Square data-series markers -> crisp rounded corners
        if (
            6.0 <= w <= 10.5
            and abs(w - h) < 0.25
            and rx == 0.0
            and _HEX_RE.fullmatch(fill)
            and fill != "#ffffff"
        ):
            updated = _set_or_add_attr(updated, "rx", "1.6")
            return f"<rect {updated}/>"

        # 3. Solid editorial bars & diagram blocks -> vertical tonal gradient
        if w >= 14.0 and h >= 12.0 and fill in _BAR_GRADIENT_BY_HEX:
            updated = _set_or_add_attr(updated, "fill", _BAR_GRADIENT_BY_HEX[fill])
            return f"<rect {updated}/>"

        # 4. Tinted semantic bars, Gantt slices & module cards -> subtle pastel vertical gradient
        if w >= 18.0 and h >= 14.0 and fill in _TINT_GRADIENT_BY_HEX:
            updated = _set_or_add_attr(updated, "fill", _TINT_GRADIENT_BY_HEX[fill])
            return f"<rect {updated}/>"

        return match.group(0)

    return _upgrade_rect


def _upgrade_polygon(match: re.Match[str]) -> str:
    attr_str = match.group(1)
    attrs = _parse_attrs(attr_str)
    fill = attrs.get("fill", "").lower()
    pts_raw = attrs.get("points", "").strip().split()
    # Only shade large 4+-vertex shapes (e.g. pyramid trapezoids, flow blocks), not small markers
    if len(pts_raw) < 4:
        return match.group(0)
    xs: list[float] = []
    ys: list[float] = []
    for pt in pts_raw:
        if "," in pt:
            sx, sy = pt.split(",", 1)
            xs.append(_safe_float(sx))
            ys.append(_safe_float(sy))
    if not xs or not ys or (max(xs) - min(xs)) < 40.0 or (max(ys) - min(ys)) < 24.0:
        return match.group(0)

    grad = _BAR_GRADIENT_BY_HEX.get(fill) or _TINT_GRADIENT_BY_HEX.get(fill)
    if not grad:
        return match.group(0)
    updated = _set_or_add_attr(attr_str, "fill", grad)
    return f"<polygon {updated}/>"


def polish_editorial_svg(svg_text: str) -> str:
    """Apply consistent editorial color harmonization and typographic/vector polish.

    Uses attribute-order-independent tag processors so enhancements apply reliably
    across all figures without duplicating attributes or breaking geometry contracts
    (such as keeping gridline stroke='#e2e8f0' intact).
    """
    defs_end = svg_text.find("</defs>")
    if defs_end == -1:
        return svg_text
    head_part = svg_text[: defs_end + len("</defs>")]
    body_part = svg_text[defs_end + len("</defs>") :]

    w_match = _SVG_WIDTH_RE.search(head_part)
    canvas_w = _safe_float(w_match.group(1), 800.0) if w_match else 800.0

    # Inside <defs>, only upgrade custom markers/patterns after our shared filter block
    marker_split = head_part.find("</filter>")
    if marker_split != -1:
        shared_head = head_part[: marker_split + len("</filter>")]
        custom_defs = head_part[marker_split + len("</filter>") :]
        custom_defs = _HEX_RE.sub(_remap_hex, custom_defs)
        custom_defs = _ARROW_PATH_RE.sub('d="M0,0.6 L8.2,3.5 L0,6.4 L2.0,3.5 Z"', custom_defs)
        custom_defs = _ARROW_10_PATH_RE.sub('d="M 0 1 L 9.5 5 L 0 9 L 2.2 5 Z"', custom_defs)
        head_part = shared_head + custom_defs

    # Harmonize body colors to our cool-warm editorial palette
    body_part = _HEX_RE.sub(_remap_hex, body_part)

    # Upgrade Tufte-style dotted gridlines (preserve stroke="#e2e8f0" for tests!)
    body_part = _LINE_TAG_RE.sub(_upgrade_line, body_part)

    # Smooth line joins and caps on all polylines
    body_part = _POLYLINE_TAG_RE.sub(_upgrade_polyline, body_part)

    # Tactile gradients on bars/blocks, elevation on floating cards, rounded square markers
    rect_upgrader = _make_rect_upgrader(canvas_w)
    body_part = _RECT_TAG_RE.sub(rect_upgrader, body_part)  # type: ignore[arg-type]

    # Subtle vertical shading on large trapezoid/tier polygons (e.g. memory pyramid)
    body_part = _POLYGON_TAG_RE.sub(_upgrade_polygon, body_part)

    # Crisp soft halo rings behind data-series circle markers
    body_part = _CIRCLE_TAG_RE.sub(_upgrade_circle, body_part)

    return head_part + body_part
