"""Generate publication-grade, grayscale-compatible SVG figures for Chapters 14-19 (M4).

Uses pure Python standard library (zero external plotting dependencies) and derives
all numeric curves, timelines, and ratios directly from m4_distributed_sim, pd_pp_sim,
moe_ep_sim, and mla_absorption_sim to guarantee strict consistency across prose, tables,
and figures.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import m4_distributed_sim as m4_sim  # noqa: E402
import mla_absorption_sim as mla_sim  # noqa: E402
import moe_ep_sim as moe_sim  # noqa: E402
import pd_pp_sim as pdpp_sim  # noqa: E402
import svg_theme  # noqa: E402

FONT_SANS = svg_theme.FONT_SANS
FONT_MONO = svg_theme.FONT_MONO

FIGURE_FILENAMES: tuple[str, ...] = (
    "ch14-collective-primitives.svg",
    "ch14-nvlink-vs-pcie-latency.svg",
    "ch15-pp-gantt-schedule.svg",
    "ch15-pp-bubble-convergence.svg",
    "ch16-pd-serial-vs-overlap.svg",
    "ch17-ep-tbo-timeline.svg",
    "ch18-mla-kv-comparison.svg",
    "ch19-ulysses-vs-ring.svg",
    "ch19-zigzag-load-balance.svg",
)


def _svg_header(width: int, height: int, title: str, defs: str = "") -> list[str]:
    return svg_theme.editorial_svg_header(width, height, title, defs=defs)


def _arrow_defs() -> str:
    return (
        '    <marker id="arrow-dark" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/></marker>\n'
        '    <marker id="arrow-blue" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/></marker>'
    )


# =============================================================================
# Fig 14.1: Six Collective Communication Primitives (2 x 3 Grid)
# =============================================================================


def build_ch14_collective_primitives_svg() -> str:
    """Build 2x3 diagram of six core collective communication primitives."""
    width, height = 880, 560
    lines = _svg_header(width, height, "六大集合通信原语语义与数据分布图谱", defs=_arrow_defs())
    lines.append(
        '  <text x="28" y="34" class="title">'
        "分布式推理六大集合通信原语：3 卡张量变换与单卡通信量公式</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        "每格左侧为通信前各 GPU 持有切片，右侧为通信后状态；M 为全量张量字节数，N 为卡数</text>"
    )

    # 6 panels: (title, formula, accent, fill, before_rows, after_rows)
    # Each row is (gpu_label, cells) where cells is list of (text, bg, stroke)
    c_a = ("#dbeafe", "#1d4ed8")
    c_b = ("#dcfce7", "#15803d")
    c_c = ("#fef3c7", "#b45309")
    c_s = ("#ede9fe", "#6d28d9")
    c_e = ("#f8fafc", "#cbd5e1")

    panels = [
        (
            "1. Broadcast（广播）",
            "树步数 ceil(log2 N) | 逐跳传 M",
            "#1d4ed8",
            [("G0", [("A", *c_a)]), ("G1", [("-", *c_e)]), ("G2", [("-", *c_e)])],
            [("G0", [("A", *c_a)]), ("G1", [("A", *c_a)]), ("G2", [("A", *c_a)])],
        ),
        (
            "2. Reduce（单根规约）",
            "树步数 ceil(log2 N) | 汇至 G0",
            "#0f766e",
            [("G0", [("A0", *c_a)]), ("G1", [("A1", *c_b)]), ("G2", [("A2", *c_c)])],
            [("G0", [("Sum", *c_s)]), ("G1", [("-", *c_e)]), ("G2", [("-", *c_e)])],
        ),
        (
            "3. All-Gather（全收集）",
            "Ring 流量 (N-1)/N * M",
            "#15803d",
            [("G0", [("A0", *c_a)]), ("G1", [("A1", *c_b)]), ("G2", [("A2", *c_c)])],
            [
                ("G0", [("A0", *c_a), ("A1", *c_b), ("A2", *c_c)]),
                ("G1", [("A0", *c_a), ("A1", *c_b), ("A2", *c_c)]),
                ("G2", [("A0", *c_a), ("A1", *c_b), ("A2", *c_c)]),
            ],
        ),
        (
            "4. Reduce-Scatter（规约散射）",
            "Ring 流量 (N-1)/N * M",
            "#b45309",
            [
                ("G0", [("A0", *c_a), ("B0", *c_b), ("C0", *c_c)]),
                ("G1", [("A1", *c_a), ("B1", *c_b), ("C1", *c_c)]),
                ("G2", [("A2", *c_a), ("B2", *c_b), ("C2", *c_c)]),
            ],
            [
                ("G0", [("SA", *c_a)]),
                ("G1", [("SB", *c_b)]),
                ("G2", [("SC", *c_c)]),
            ],
        ),
        (
            "5. All-Reduce（全规约）",
            "Ring 流量 2*(N-1)/N * M",
            "#6d28d9",
            [("G0", [("A0", *c_a)]), ("G1", [("A1", *c_b)]), ("G2", [("A2", *c_c)])],
            [("G0", [("Sum", *c_s)]), ("G1", [("Sum", *c_s)]), ("G2", [("Sum", *c_s)])],
        ),
        (
            "6. All-to-All（全交换洗牌）",
            "均匀跨卡流量 (N-1)/N * M",
            "#be123c",
            [
                ("G0", [("00", *c_a), ("01", *c_b), ("02", *c_c)]),
                ("G1", [("10", *c_a), ("11", *c_b), ("12", *c_c)]),
                ("G2", [("20", *c_a), ("21", *c_b), ("22", *c_c)]),
            ],
            [
                ("G0", [("00", *c_a), ("10", *c_a), ("20", *c_a)]),
                ("G1", [("01", *c_b), ("11", *c_b), ("21", *c_b)]),
                ("G2", [("02", *c_c), ("12", *c_c), ("22", *c_c)]),
            ],
        ),
    ]

    pw, ph = 266, 224
    gap_x, gap_y = 14, 16
    start_x, start_y = 26, 72

    for idx, (ptitle, formula, accent, before, after) in enumerate(panels):
        col = idx % 3
        row = idx // 3
        px = start_x + col * (pw + gap_x)
        py = start_y + row * (ph + gap_y)

        lines.append(
            f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" '
            'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{px + 12}" y="{py + 22}" class="label-bold" fill="{accent}">'
            f"{escape(ptitle)}</text>"
        )
        lines.append(
            f'  <text x="{px + 12}" y="{py + 40}" class="label-muted">{escape(formula)}</text>'
        )

        # Column headers
        lines.append(
            f'  <text x="{px + 68}" y="{py + 62}" text-anchor="middle" class="label-muted">'
            "通信前</text>"
        )
        lines.append(
            f'  <text x="{px + 200}" y="{py + 62}" text-anchor="middle" class="label-muted">'
            "通信后</text>"
        )

        # Central arrow
        mid_y = py + 134
        lines.append(
            f'  <line x1="{px + 126}" y1="{mid_y}" x2="{px + 146}" y2="{mid_y}" '
            'stroke="#334155" stroke-width="1.8" marker-end="url(#arrow-dark)"/>'
        )

        for r_idx in range(3):
            ry = py + 76 + r_idx * 42
            g_lbl, b_cells = before[r_idx]
            _, a_cells = after[r_idx]
            lines.append(
                f'  <text x="{px + 10}" y="{ry + 20}" class="mono" fill="#475569">'
                f"{escape(g_lbl)}</text>"
            )

            # Draw before cells in x = [px+34 .. px+118] (width 84)
            bw_cell = 84.0 / len(b_cells)
            for ci, (ctext, cfill, cstroke) in enumerate(b_cells):
                cx = px + 34 + ci * bw_cell
                lines.append(
                    f'  <rect x="{cx + 1:.1f}" y="{ry}" width="{bw_cell - 2:.1f}" height="30" '
                    f'rx="3" fill="{cfill}" stroke="{cstroke}" stroke-width="1.0"/>'
                )
                lines.append(
                    f'  <text x="{cx + bw_cell / 2:.1f}" y="{ry + 19}" text-anchor="middle" '
                    f'class="mono" font-size="10">{escape(ctext)}</text>'
                )

            # Draw after cells in x = [px+154 .. px+256] (width 102)
            aw_cell = 102.0 / len(a_cells)
            for ci, (ctext, cfill, cstroke) in enumerate(a_cells):
                cx = px + 154 + ci * aw_cell
                lines.append(
                    f'  <rect x="{cx + 1:.1f}" y="{ry}" width="{aw_cell - 2:.1f}" height="30" '
                    f'rx="3" fill="{cfill}" stroke="{cstroke}" stroke-width="1.0"/>'
                )
                lines.append(
                    f'  <text x="{cx + aw_cell / 2:.1f}" y="{ry + 19}" text-anchor="middle" '
                    f'class="mono" font-size="10">{escape(ctext)}</text>'
                )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 14.2: NVLink 4.0 vs PCIe 5.0 vs PCIe 4.0 Log-Log Latency Curve
# =============================================================================


def build_ch14_nvlink_vs_pcie_svg() -> str:
    """Build log-log curve of 80-layer TP=8 All-Reduce latency across interconnects."""
    width, height = 840, 480
    lines = _svg_header(width, height, "NVLink 4.0 与 PCIe 总线在 80 层 TP=8 下的延迟曲线对比")
    lines.append(
        '  <text x="28" y="34" class="title">'
        "Llama-3-70B（80 层，TP=8）：NVLink 4.0 与 PCIe 4.0/5.0 通信延迟生死线</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        "[解析估算] 每层 2 次全规约（共 160 次，含单次起步延迟 α_call），"
        "对数坐标呈现延迟区向带宽区跃迁</text>"
    )

    tokens_grid = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
    sweep = m4_sim.analyze_tp_interconnect_sweep(token_counts=tokens_grid)
    series_map: dict[str, list[m4_sim.TPCommPoint]] = {}
    for pt in sweep:
        series_map.setdefault(pt.interconnect, []).append(pt)

    # Plot box
    x0, x1 = 92.0, 606.0
    y0, y1 = 84.0, 396.0
    log_x_min, log_x_max = math.log10(1.0), math.log10(8192.0)
    log_y_min, log_y_max = math.log10(0.1), math.log10(2000.0)

    def _px(tok: float) -> float:
        return x0 + (math.log10(tok) - log_x_min) / (log_x_max - log_x_min) * (x1 - x0)

    def _py(ms: float) -> float:
        return y1 - (math.log10(ms) - log_y_min) / (log_y_max - log_y_min) * (y1 - y0)

    # Shaded regions: Latency-bound (<= 24 tok) vs Bandwidth-bound (>= 256 tok)
    x_lat_end = _px(24.0)
    x_bw_start = _px(256.0)
    lines.append(
        f'  <rect x="{x0:.1f}" y="{y0:.1f}" width="{x_lat_end - x0:.1f}" height="{y1 - y0:.1f}" '
        'fill="#eff6ff" stroke="none"/>'
    )
    lines.append(
        f'  <rect x="{x_bw_start:.1f}" y="{y0:.1f}" width="{x1 - x_bw_start:.1f}" '
        f'height="{y1 - y0:.1f}" fill="#fefce8" stroke="none"/>'
    )
    lines.append(
        f'  <text x="{(x0 + x_lat_end) / 2:.1f}" y="{y0 + 18:.1f}" text-anchor="middle" '
        'class="label-bold" fill="#1d4ed8">Decode 延迟受限区</text>'
    )
    lines.append(
        f'  <text x="{(x_bw_start + x1) / 2:.1f}" y="{y0 + 18:.1f}" text-anchor="middle" '
        'class="label-bold" fill="#b45309">Prefill 带宽受限区</text>'
    )

    # Grid lines
    for y_val in (0.1, 1.0, 10.0, 100.0, 1000.0):
        gy = _py(y_val)
        lines.append(
            f'  <line x1="{x0:.1f}" y1="{gy:.1f}" x2="{x1:.1f}" y2="{gy:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lbl = f"{y_val:g}" if y_val >= 1 else f"{y_val:.1f}"
        lines.append(
            f'  <text x="{x0 - 10:.1f}" y="{gy + 4:.1f}" text-anchor="end" class="tick">'
            f"{lbl}</text>"
        )

    for x_val in (1, 8, 64, 512, 4096):
        gx = _px(float(x_val))
        lines.append(
            f'  <line x1="{gx:.1f}" y1="{y0:.1f}" x2="{gx:.1f}" y2="{y1:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{gx:.1f}" y="{y1 + 20:.1f}" text-anchor="middle" class="tick">'
            f"{x_val}</text>"
        )

    # Axes border
    lines.append(
        f'  <rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" '
        'fill="none" stroke="#334155" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <text x="{(x0 + x1) / 2:.1f}" y="{y1 + 46:.1f}" text-anchor="middle" '
        'class="axis-label">单步同步词元数 B * S（单卡载荷 16 KiB 至 128 MiB）</text>'
    )
    lines.append(
        f'  <text x="34" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 34 {(y0 + y1) / 2:.1f})">80 层总通信耗时 (ms, 对数轴)</text>'
    )

    styles = [
        ("PCIe 4.0", "#be123c", "6,3", "square"),
        ("PCIe 5.0", "#b45309", "3,2", "diamond"),
        ("NVLink 4.0", "#1d4ed8", "", "circle"),
    ]
    for name, color, dash, marker in styles:
        pts = series_map[name]
        xy_pts = [(_px(float(p.tokens)), _py(p.total_80_layer_ms)) for p in pts]
        if name == "NVLink 4.0":
            lines.append(svg_theme.area_under_curve_path(xy_pts, y1, "ed-area-cobalt"))
        elif name == "PCIe 4.0":
            lines.append(svg_theme.area_under_curve_path(xy_pts, y1, "ed-area-terracotta"))
        poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy_pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'  <polyline points="{poly_pts}" fill="none" stroke="{color}" '
            f'stroke-width="2.4"{dash_attr}/>'
        )
        for p in pts:
            if p.tokens in (1, 16, 256, 4096):
                cx, cy = _px(float(p.tokens)), _py(p.total_80_layer_ms)
                if marker == "circle":
                    lines.append(
                        f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{color}" '
                        'stroke="#ffffff" stroke-width="1"/>'
                    )
                elif marker == "square":
                    lines.append(
                        f'  <rect x="{cx - 3.8:.1f}" y="{cy - 3.8:.1f}" width="7.6" height="7.6" '
                        f'fill="{color}" stroke="#ffffff" stroke-width="1"/>'
                    )
                else:
                    d_pts = (
                        f"{cx:.1f},{cy - 4.8:.1f} {cx + 4.8:.1f},{cy:.1f} "
                        f"{cx:.1f},{cy + 4.8:.1f} {cx - 4.8:.1f},{cy:.1f}"
                    )
                    lines.append(
                        f'  <polygon points="{d_pts}" fill="{color}" '
                        'stroke="#ffffff" stroke-width="1"/>'
                    )

    # Right-hand legend & key readout card (cleanly outside plot area)
    lx, ly, lw, lh = 622, 84, 198, 312
    lines.append(
        f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    lines.append(f'  <text x="{lx + 12}" y="{ly + 24}" class="label-bold">图例与关键算账</text>')

    nv1 = next(p for p in series_map["NVLink 4.0"] if p.tokens == 1).total_80_layer_ms
    nv4k = next(p for p in series_map["NVLink 4.0"] if p.tokens == 4096).total_80_layer_ms
    p5_1 = next(p for p in series_map["PCIe 5.0"] if p.tokens == 1).total_80_layer_ms
    p5_4k = next(p for p in series_map["PCIe 5.0"] if p.tokens == 4096).total_80_layer_ms
    p4_1 = next(p for p in series_map["PCIe 4.0"] if p.tokens == 1).total_80_layer_ms
    p4_4k = next(p for p in series_map["PCIe 4.0"] if p.tokens == 4096).total_80_layer_ms

    legend_blocks = [
        (
            "PCIe 4.0 (28 GB/s)",
            "#be123c",
            "6,3",
            f"1 tok: {p4_1:.2f} ms",
            f"4K tok: {p4_4k:.1f} ms",
        ),
        (
            "PCIe 5.0 (56 GB/s)",
            "#b45309",
            "3,2",
            f"1 tok: {p5_1:.2f} ms",
            f"4K tok: {p5_4k:.1f} ms",
        ),
        ("NVLink 4 (450 GB/s)", "#1d4ed8", "", f"1 tok: {nv1:.2f} ms", f"4K tok: {nv4k:.1f} ms"),
    ]
    for idx, (lbl, col, dash, s1, s2) in enumerate(legend_blocks):
        by = ly + 46 + idx * 78
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'  <line x1="{lx + 10}" y1="{by}" x2="{lx + 32}" y2="{by}" '
            f'stroke="{col}" stroke-width="2.4"{dash_attr}/>'
        )
        lines.append(
            f'  <text x="{lx + 38}" y="{by + 4}" class="label-bold" fill="{col}">'
            f"{escape(lbl)}</text>"
        )
        lines.append(f'  <text x="{lx + 16}" y="{by + 24}" class="mono">{escape(s1)}</text>')
        lines.append(f'  <text x="{lx + 16}" y="{by + 42}" class="mono">{escape(s2)}</text>')

    lines.append(
        f'  <text x="{lx + 12}" y="{ly + 286}" class="label-muted">拐点 M* 约 312~377 KiB</text>'
    )
    lines.append(
        f'  <text x="{lx + 12}" y="{ly + 302}" class="label-muted">4K 词元鸿沟达 16.1x</text>'
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 15.1: PP=4 Forward-Only Gantt Schedule (M=1 vs M=8)
# =============================================================================


def build_ch15_pp_gantt_svg() -> str:
    """Build P=4 unidirectional forward-only pipeline schedule comparing M=1 vs M=8."""
    width, height = 840, 504
    r1 = pdpp_sim.simulate_pp_schedule(num_stages=4, num_micro_batches=1)
    r8 = pdpp_sim.simulate_pp_schedule(num_stages=4, num_micro_batches=8)

    lines = _svg_header(width, height, "P=4 纯前向推理流水线微批次时空甘特图")
    lines.append(
        '  <text x="28" y="34" class="title">'
        "纯前向推理流水线（P=4）：无微批次（M=1）与微批次流水（M=8）时空甘特图</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        "[离散仿真] 无反向传播无需 1F1B；每格耗时 t_stage = 10 ms，虚线框为闲置算力气泡</text>"
    )

    def _draw_panel(
        py: float,
        ph: float,
        heading: str,
        summary: str,
        m_count: int,
        total_slots: int,
        accent: str,
    ) -> None:
        lines.append(
            f'  <rect x="26" y="{py:.1f}" width="788" height="{ph:.1f}" rx="6" '
            'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="40" y="{py + 22:.1f}" class="label-bold" fill="{accent}">'
            f"{escape(heading)}</text>"
        )
        lines.append(
            f'  <text x="800" y="{py + 22:.1f}" text-anchor="end" class="mono" fill="{accent}">'
            f"{escape(summary)}</text>"
        )

        gx0 = 110.0
        gw = 664.0
        cell_w = gw / total_slots
        row_h = 28.0
        row_gap = 6.0
        grid_y0 = py + 38.0

        # Palette for micro-batches (grayscale-distinguishable via border & label)
        fills = [
            ("#dbeafe", "#1d4ed8"),
            ("#dcfce7", "#15803d"),
            ("#fef3c7", "#b45309"),
            ("#ede9fe", "#6d28d9"),
            ("#fce7f3", "#be185d"),
            ("#e0f2fe", "#0369a1"),
            ("#ecfccb", "#4d7c0f"),
            ("#ffedd5", "#c2410c"),
        ]

        for s in range(4):
            ry = grid_y0 + s * (row_h + row_gap)
            lines.append(
                f'  <text x="98" y="{ry + 18:.1f}" text-anchor="end" class="mono">Stage {s}</text>'
            )
            for t in range(total_slots):
                cx = gx0 + t * cell_w
                mb_idx = t - s
                if 0 <= mb_idx < m_count:
                    bg, bd = fills[mb_idx % len(fills)]
                    lines.append(
                        f'  <rect x="{cx + 1:.1f}" y="{ry:.1f}" width="{cell_w - 2:.1f}" '
                        f'height="{row_h:.1f}" rx="3" fill="{bg}" stroke="{bd}" '
                        'stroke-width="1.2"/>'
                    )
                    lines.append(
                        f'  <text x="{cx + cell_w / 2:.1f}" y="{ry + 18:.1f}" '
                        f'text-anchor="middle" class="mono" font-size="10">MB{mb_idx}</text>'
                    )
                else:
                    lines.append(
                        f'  <rect x="{cx + 1:.1f}" y="{ry:.1f}" width="{cell_w - 2:.1f}" '
                        f'height="{row_h:.1f}" rx="3" fill="#ffffff" stroke="#cbd5e1" '
                        'stroke-width="1.0" stroke-dasharray="3,2"/>'
                    )
                    if cell_w >= 46:
                        lines.append(
                            f'  <text x="{cx + cell_w / 2:.1f}" y="{ry + 18:.1f}" '
                            'text-anchor="middle" class="label-muted" font-size="9.5">气泡</text>'
                        )

        # Time ticks along bottom of panel (kept cleanly inside panel border)
        ty = grid_y0 + 4 * (row_h + row_gap) + 12
        for t in range(total_slots + 1):
            tx = gx0 + t * cell_w
            if total_slots <= 6 or t in (0, 3, 8, 11):
                lines.append(
                    f'  <text x="{tx:.1f}" y="{ty:.1f}" text-anchor="middle" class="tick">'
                    f"{t * 10}ms</text>"
                )

    _draw_panel(
        72,
        198,
        "A. 朴素串行（M = 1）：单批次依次接力，75% 算力陷入围观空转",
        f"总耗时 {r1.total_time_ms:.0f} ms | 气泡率 {r1.simulated_bubble_ratio * 100:.2f}%",
        m_count=1,
        total_slots=4,
        accent="#be123c",
    )
    _draw_panel(
        286,
        198,
        "B. 微批次流水（M = 8）：第 30~80 ms 进入 4 阶段满载稳态，吞吐提速 2.91x",
        f"总耗时 {r8.total_time_ms:.0f} ms | 气泡率 {r8.simulated_bubble_ratio * 100:.2f}%",
        m_count=8,
        total_slots=11,
        accent="#0f766e",
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 15.2: PP Bubble Ratio Convergence Curve (P=2, 4, 8)
# =============================================================================


def build_ch15_pp_bubble_convergence_svg() -> str:
    """Build bubble ratio convergence curve eta = (P-1)/(P-1+M) for P=2, 4, 8."""
    width, height = 840, 460
    lines = _svg_header(width, height, "流水线并行气泡率随微批次数 M 收敛曲线")
    lines.append(
        '  <text x="28" y="34" class="title">'
        "流水线并行气泡率收敛曲线：η = (P - 1) / (P - 1 + M)</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        "[离散仿真] 实心圆点标出 pd_pp_sim.py 在 P=4 下 "
        "M = 1, 2, 4, 8, 16 的离散事件仿真结果</text>"
    )

    x0, x1 = 92.0, 610.0
    y0, y1 = 84.0, 386.0
    m_max = 32.0

    def _px(m: float) -> float:
        return x0 + (m - 1.0) / (m_max - 1.0) * (x1 - x0)

    def _py(pct: float) -> float:
        return y1 - (pct / 100.0) * (y1 - y0)

    # Grid lines
    for yv in (0, 20, 40, 60, 80, 100):
        gy = _py(float(yv))
        lines.append(
            f'  <line x1="{x0:.1f}" y1="{gy:.1f}" x2="{x1:.1f}" y2="{gy:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x0 - 10:.1f}" y="{gy + 4:.1f}" text-anchor="end" class="tick">'
            f"{yv}%</text>"
        )
    for xv in (1, 4, 8, 16, 24, 32):
        gx = _px(float(xv))
        lines.append(
            f'  <line x1="{gx:.1f}" y1="{y0:.1f}" x2="{gx:.1f}" y2="{y1:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{gx:.1f}" y="{y1 + 20:.1f}" text-anchor="middle" class="tick">{xv}</text>'
        )

    # 10% target reference line
    gy10 = _py(10.0)
    lines.append(
        f'  <line x1="{x0:.1f}" y1="{gy10:.1f}" x2="{x1:.1f}" y2="{gy10:.1f}" '
        'stroke="#0f766e" stroke-width="1.2" stroke-dasharray="4,3"/>'
    )

    lines.append(
        f'  <rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" '
        'fill="none" stroke="#334155" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <text x="{(x0 + x1) / 2:.1f}" y="{y1 + 44:.1f}" text-anchor="middle" '
        'class="axis-label">微批次数 M（Micro-batches）</text>'
    )
    lines.append(
        f'  <text x="32" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 32 {(y0 + y1) / 2:.1f})">流水线气泡占比 η (%)</text>'
    )

    curves = [
        (8, "#be123c", "6,3", "P = 8（跨 8 节点）"),
        (4, "#1d4ed8", "", "P = 4（核心仿真基线）"),
        (2, "#0f766e", "3,2", "P = 2（双机 405B）"),
    ]
    for p_stages, color, dash, _label in curves:
        xy_pts = [
            (_px(float(m)), _py(100.0 * (p_stages - 1) / (p_stages - 1 + m))) for m in range(1, 33)
        ]
        if p_stages == 4:
            lines.append(svg_theme.area_under_curve_path(xy_pts, y1, "ed-area-cobalt"))
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy_pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'  <polyline points="{pts_str}" fill="none" stroke="{color}" '
            f'stroke-width="2.4"{dash_attr}/>'
        )

    # Highlight exact simulated points on P=4
    sim_ms = (1, 2, 4, 8, 16)
    sim_rows: list[pdpp_sim.PPSimulationResult] = []
    m1_base = pdpp_sim.simulate_pp_schedule(num_stages=4, num_micro_batches=1)
    for m in sim_ms:
        res = pdpp_sim.simulate_pp_schedule(
            num_stages=4,
            num_micro_batches=m,
            baseline_m1_throughput=m1_base.throughput_micro_batches_per_s,
        )
        sim_rows.append(res)
        cx, cy = _px(float(m)), _py(res.simulated_bubble_ratio * 100.0)
        lines.append(
            f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.8" fill="#1d4ed8" '
            'stroke="#ffffff" stroke-width="1.2"/>'
        )

    # Backing pill label for 10% target line (placed after polylines in clear whitespace)
    lines.append(
        f'  <rect x="{x0 + 14:.1f}" y="{gy10 - 22:.1f}" width="146" height="19" rx="3" '
        'fill="#ffffff" stroke="#0f766e" stroke-width="0.9"/>'
    )
    lines.append(
        f'  <text x="{x0 + 87:.1f}" y="{gy10 - 9:.1f}" text-anchor="middle" '
        'class="label-muted" fill="#0f766e">目标线: 气泡 &lt;= 10%</text>'
    )

    # Right-hand legend & simulation table box
    lx, ly, lw, lh = 628, 84, 190, 302
    lines.append(
        f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    lines.append(f'  <text x="{lx + 12}" y="{ly + 24}" class="label-bold">曲线图例</text>')
    for idx, (_p, col, dash, lbl) in enumerate(curves):
        cy_l = ly + 46 + idx * 24
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'  <line x1="{lx + 12}" y1="{cy_l}" x2="{lx + 38}" y2="{cy_l}" '
            f'stroke="{col}" stroke-width="2.4"{dash_attr}/>'
        )
        lines.append(f'  <text x="{lx + 44}" y="{cy_l + 4}" class="label">{escape(lbl)}</text>')

    lines.append(
        f'  <line x1="{lx + 12}" y1="{ly + 118}" x2="{lx + lw - 12}" y2="{ly + 118}" '
        'stroke="#cbd5e1" stroke-width="1"/>'
    )
    lines.append(f'  <text x="{lx + 12}" y="{ly + 140}" class="label-bold">P=4 仿真实测点</text>')
    lines.append(
        f'  <text x="{lx + 12}" y="{ly + 160}" class="mono" fill="#475569">M   气泡    提速</text>'
    )
    for idx, r in enumerate(sim_rows):
        ry = ly + 182 + idx * 22
        lines.append(
            f'  <text x="{lx + 12}" y="{ry}" class="mono">'
            f"{r.num_micro_batches:<2d}  {r.simulated_bubble_ratio * 100:5.2f}%  "
            f"{r.speedup_vs_m1:.2f}x</text>"
        )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 16.1: PD Disaggregation 80-Layer Serial vs Layer-wise Overlap Timeline
# =============================================================================


def build_ch16_pd_overlap_svg() -> str:
    """Build 80-layer Llama-3-70B 10K-token KV migration serial vs overlap timeline."""
    width, height = 840, 480
    s400 = pdpp_sim.simulate_pd_kv_transfer(link_gbps=400.0, overlap=False)
    o400 = pdpp_sim.simulate_pd_kv_transfer(link_gbps=400.0, overlap=True)
    o100 = pdpp_sim.simulate_pd_kv_transfer(link_gbps=100.0, overlap=True)

    lines = _svg_header(width, height, "PD 解耦 80 层串行传输与逐层算传重叠时间线对比")
    lines.append(
        '  <text x="28" y="34" class="title">'
        "Llama-3-70B（10K 上下文，3.05 GiB KV）：80 层串行阻塞 vs 逐层算传重叠</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        "[离散仿真] 单层计算 2.00 ms（80 层 160 ms），"
        "单层 KV = 40.96 MB（400G 传 0.82 ms，100G 传 3.28 ms）</text>"
    )

    x0, x1 = 122.0, 796.0
    max_t = 280.0

    def _tx(ms: float) -> float:
        return x0 + (ms / max_t) * (x1 - x0)

    panels = [
        (
            74,
            "A. 400 Gbps 串行阻塞（算完 80 层再打包发送）",
            f"总耗时 {s400.total_time_ms:.2f} ms | 隐藏率 0.00%",
            "#be123c",
            "serial_400",
        ),
        (
            198,
            "B. 400 Gbps 逐层算传重叠（t_comm <= t_comp，仅露末层尾延迟）",
            f"总耗时 {o400.total_time_ms:.2f} ms | 隐藏率 {o400.comm_hiding_ratio * 100:.2f}%",
            "#0f766e",
            "overlap_400",
        ),
        (
            322,
            "C. 100 Gbps 逐层重叠（t_comm > t_comp，退化为带宽受限）",
            f"总耗时 {o100.total_time_ms:.2f} ms | 隐藏率 {o100.comm_hiding_ratio * 100:.2f}%",
            "#b45309",
            "overlap_100",
        ),
    ]

    for py, title_p, stat_p, accent, kind in panels:
        lines.append(
            f'  <rect x="26" y="{py}" width="788" height="110" rx="6" '
            'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="40" y="{py + 22}" class="label-bold" fill="{accent}">'
            f"{escape(title_p)}</text>"
        )
        lines.append(
            f'  <text x="800" y="{py + 22}" text-anchor="end" class="mono" fill="{accent}">'
            f"{escape(stat_p)}</text>"
        )

        cy_comp = py + 38
        cy_rdma = py + 72
        lines.append(
            f'  <text x="112" y="{cy_comp + 16}" text-anchor="end" class="mono">Compute</text>'
        )
        lines.append(
            f'  <text x="112" y="{cy_rdma + 16}" text-anchor="end" class="mono">RDMA NIC</text>'
        )

        # Compute bar is always 0 .. 160 ms
        comp_w = _tx(160.0) - x0
        lines.append(
            f'  <rect x="{x0:.1f}" y="{cy_comp}" width="{comp_w:.1f}" height="24" rx="3" '
            'fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{x0 + comp_w / 2:.1f}" y="{cy_comp + 16}" text-anchor="middle" '
            'class="mono">L1 .. L80 Prefill 计算 (160.00 ms)</text>'
        )

        if kind == "serial_400":
            # Idle wait during compute, then bulk transfer 160 .. 225.54 ms
            lines.append(
                f'  <rect x="{x0:.1f}" y="{cy_rdma}" width="{comp_w:.1f}" height="24" rx="3" '
                'fill="#ffffff" stroke="#cbd5e1" stroke-dasharray="3,2"/>'
            )
            lines.append(
                f'  <text x="{x0 + comp_w / 2:.1f}" y="{cy_rdma + 16}" text-anchor="middle" '
                'class="label-muted">NIC 空等 (160 ms)</text>'
            )
            rx_s = _tx(160.0)
            rw_s = _tx(s400.total_time_ms) - rx_s
            lines.append(
                f'  <rect x="{rx_s:.1f}" y="{cy_rdma}" width="{rw_s:.1f}" height="24" rx="3" '
                'fill="#fee2e2" stroke="#be123c" stroke-width="1.2"/>'
            )
            lines.append(
                f'  <text x="{rx_s + rw_s / 2:.1f}" y="{cy_rdma + 16}" text-anchor="middle" '
                'class="mono" fill="#9f1239">65.54 ms</text>'
            )
        elif kind == "overlap_400":
            # Overlapped RDMA from 2.0 ms to 160.82 ms (hidden L1..L79 + exposed tail 0.82 ms)
            rx_o = _tx(2.0)
            rw_o = _tx(o400.total_time_ms) - rx_o
            lines.append(
                f'  <rect x="{rx_o:.1f}" y="{cy_rdma}" width="{rw_o:.1f}" height="24" rx="3" '
                'fill="#dcfce7" stroke="#0f766e" stroke-width="1.2"/>'
            )
            lines.append(
                f'  <text x="{rx_o + rw_o / 2:.1f}" y="{cy_rdma + 16}" text-anchor="middle" '
                'class="mono" fill="#065f46">异步逐层发送 L1..L79 (隐藏 64.72 ms) + L80</text>'
            )
            # Callout badge to the right of end bar
            ex_x = _tx(o400.total_time_ms) + 12
            lines.append(
                f'  <rect x="{ex_x:.1f}" y="{cy_rdma}" width="176" height="24" rx="4" '
                'fill="#ecfdf5" stroke="#0f766e" stroke-width="1"/>'
            )
            lines.append(
                f'  <text x="{ex_x + 88:.1f}" y="{cy_rdma + 16}" text-anchor="middle" '
                'class="mono" fill="#065f46">仅暴露尾延迟 0.82 ms</text>'
            )
        else:
            # 100G overlap: hidden portion 2..160 ms, exposed backlog 160..264.14 ms
            rx_h = _tx(2.0)
            rw_h = _tx(160.0) - rx_h
            lines.append(
                f'  <rect x="{rx_h:.1f}" y="{cy_rdma}" width="{rw_h:.1f}" height="24" rx="3" '
                'fill="#fef3c7" stroke="#b45309" stroke-width="1.2"/>'
            )
            lines.append(
                f'  <text x="{rx_h + rw_h / 2:.1f}" y="{cy_rdma + 16}" text-anchor="middle" '
                'class="mono" fill="#92400e">与计算重叠段 (隐藏 158.00 ms)</text>'
            )
            rx_e = _tx(160.0)
            rw_e = _tx(o100.total_time_ms) - rx_e
            lines.append(
                f'  <rect x="{rx_e:.1f}" y="{cy_rdma}" width="{rw_e:.1f}" height="24" rx="3" '
                'fill="#fee2e2" stroke="#be123c" stroke-width="1.2"/>'
            )
            lines.append(
                f'  <text x="{rx_e + rw_e / 2:.1f}" y="{cy_rdma + 16}" text-anchor="middle" '
                'class="mono" fill="#9f1239">暴露排队 104.14 ms</text>'
            )

    # Bottom shared time axis
    ay = 448
    lines.append(
        f'  <line x1="{x0:.1f}" y1="{ay}" x2="{x1:.1f}" y2="{ay}" '
        'stroke="#334155" stroke-width="1.4"/>'
    )
    for t_tick in (0, 40, 80, 120, 160, 200, 240, 280):
        tx = _tx(float(t_tick))
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{ay - 4}" x2="{tx:.1f}" y2="{ay + 4}" '
            'stroke="#334155" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{ay + 18}" text-anchor="middle" class="tick">'
            f"{t_tick} ms</text>"
        )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 17.1: MoE EP Serial vs Two-Batch Overlap (TBO) Timeline
# =============================================================================


def build_ch17_ep_tbo_svg() -> str:
    """Build single-batch serial EP vs Two-Batch Overlap (TBO) dual-stream Gantt timeline."""
    width, height = 840, 450
    s1 = moe_sim.simulate_tbo_overlap(num_layers=1, num_micro_batches=1)
    t1 = moe_sim.simulate_tbo_overlap(
        num_layers=1, num_micro_batches=2, baseline_serial_ms=s1.total_time_ms
    )
    t10 = moe_sim.simulate_tbo_overlap(num_layers=10, num_micro_batches=2, baseline_serial_ms=140.0)

    lines = _svg_header(width, height, "MoE 专家并行单批串行与双微批算传重叠 TBO 时序图")
    lines.append(
        '  <text x="28" y="34" class="title">'
        "MoE 专家并行（EP）算传重叠：单批串行（14.0 ms）"
        "vs 双微批 TBO（9.5 ms / 稳态 8.0 ms）</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        f"[离散仿真] 单层基准 Attn=4, Dispatch=3, MoE=4, Combine=3 ms；10 层连跑隐藏率达 "
        f"{t10.comm_hiding_ratio * 100:.2f}%（{t10.speedup_vs_serial:.2f}x）</text>"
    )

    x0, x1 = 122.0, 796.0
    max_t = 15.0

    def _tx(ms: float) -> float:
        return x0 + (ms / max_t) * (x1 - x0)

    # Panel A: Serial 1-Batch (14.0 ms)
    py_a = 74
    lines.append(
        f'  <rect x="26" y="{py_a}" width="788" height="126" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    lines.append(
        f'  <text x="40" y="{py_a + 22}" class="label-bold" fill="#be123c">'
        "A. 单批次串行（Serial 1-Batch）：Compute 流与 RDMA NIC 流交替停等</text>"
    )
    lines.append(
        f'  <text x="800" y="{py_a + 22}" text-anchor="end" class="mono" fill="#be123c">'
        f"单层 {s1.total_time_ms:.2f} ms | 暴露通信 {s1.exposed_comm_ms:.2f} ms</text>"
    )

    cy_c1, cy_n1 = py_a + 40, py_a + 78
    lines.append(f'  <text x="112" y="{cy_c1 + 17}" text-anchor="end" class="mono">Compute</text>')
    lines.append(f'  <text x="112" y="{cy_n1 + 17}" text-anchor="end" class="mono">RDMA NIC</text>')

    serial_bars = [
        (cy_c1, 0.0, 4.0, "Attn (4.0)", "#dbeafe", "#1d4ed8"),
        (cy_n1, 4.0, 7.0, "Dispatch (3.0)", "#fee2e2", "#be123c"),
        (cy_c1, 7.0, 11.0, "MoE GEMM (4.0)", "#ede9fe", "#6d28d9"),
        (cy_n1, 11.0, 14.0, "Combine (3.0)", "#fef3c7", "#b45309"),
    ]
    for ry, t_s, t_e, lbl, bg, bd in serial_bars:
        bx, bw = _tx(t_s), _tx(t_e) - _tx(t_s)
        lines.append(
            f'  <rect x="{bx:.1f}" y="{ry}" width="{bw:.1f}" height="26" rx="3" '
            f'fill="{bg}" stroke="{bd}" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{bx + bw / 2:.1f}" y="{ry + 17}" text-anchor="middle" '
            f'class="mono">{escape(lbl)}</text>'
        )

    # Panel B: Two-Batch Overlap (9.5 ms single layer, seamless next-layer handoff at 8.0 ms)
    py_b = 216
    lines.append(
        f'  <rect x="26" y="{py_b}" width="788" height="176" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    lines.append(
        f'  <text x="40" y="{py_b + 22}" class="label-bold" fill="#0f766e">'
        "B. 双微批算传重叠（TBO 2-Batch）：MB0/MB1 错位咬合，8.0 ms 接下层</text>"
    )
    lines.append(
        f'  <text x="800" y="{py_b + 22}" text-anchor="end" class="mono" fill="#0f766e">'
        f"单层 {t1.total_time_ms:.2f} ms | 隐藏 {t1.comm_hiding_ratio * 100:.0f}%</text>"
    )

    cy_c2, cy_n2 = py_b + 42, py_b + 82
    lines.append(f'  <text x="112" y="{cy_c2 + 17}" text-anchor="end" class="mono">Compute</text>')
    lines.append(f'  <text x="112" y="{cy_n2 + 17}" text-anchor="end" class="mono">RDMA NIC</text>')

    tbo_bars = [
        (cy_c2, 0.0, 2.0, "MB0 Attn", "#dbeafe", "#1d4ed8"),
        (cy_c2, 2.0, 4.0, "MB1 Attn", "#bfdbfe", "#1e40af"),
        (cy_c2, 4.0, 6.0, "MB0 MoE", "#ede9fe", "#6d28d9"),
        (cy_c2, 6.0, 8.0, "MB1 MoE", "#ddd6fe", "#5b21b6"),
        (cy_n2, 2.0, 3.5, "MB0 Disp", "#dcfce7", "#0f766e"),
        (cy_n2, 4.0, 5.5, "MB1 Disp", "#d1fae5", "#047857"),
        (cy_n2, 6.0, 7.5, "MB0 Comb", "#fef3c7", "#b45309"),
        (cy_n2, 8.0, 9.5, "MB1 Comb", "#fee2e2", "#be123c"),
    ]
    for ry, t_s, t_e, lbl, bg, bd in tbo_bars:
        bx, bw = _tx(t_s), _tx(t_e) - _tx(t_s)
        lines.append(
            f'  <rect x="{bx:.1f}" y="{ry}" width="{bw:.1f}" height="26" rx="3" '
            f'fill="{bg}" stroke="{bd}" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{bx + bw / 2:.1f}" y="{ry + 17}" text-anchor="middle" '
            f'class="mono" font-size="10">{escape(lbl)}</text>'
        )

    # Next-layer ghost box showing seamless continuation at t=8.0 ms
    nx_s, nx_w = _tx(8.0), _tx(10.0) - _tx(8.0)
    lines.append(
        f'  <rect x="{nx_s:.1f}" y="{cy_c2}" width="{nx_w:.1f}" height="26" rx="3" '
        'fill="#ffffff" stroke="#0f766e" stroke-width="1.2" stroke-dasharray="4,2"/>'
    )
    lines.append(
        f'  <text x="{nx_s + nx_w / 2:.1f}" y="{cy_c2 + 17}" text-anchor="middle" '
        'class="mono" font-size="9.5" fill="#0f766e">L2 MB0</text>'
    )

    # Bottom insight note inside Panel B
    lines.append(
        f'  <rect x="122" y="{py_b + 124}" width="674" height="36" rx="5" '
        'fill="#ecfdf5" stroke="#0f766e" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="459" y="{py_b + 146}" text-anchor="middle" class="label" fill="#065f46">'
        "单层 Compute 满载 8.0 ms 无气泡，仅尾段 MB1 Comb (1.5 ms) 暴露；"
        "多层连跑后仅最终层暴露 1.5 ms</text>"
    )

    # Shared bottom time axis
    ay = 414
    lines.append(
        f'  <line x1="{x0:.1f}" y1="{ay}" x2="{x1:.1f}" y2="{ay}" '
        'stroke="#334155" stroke-width="1.4"/>'
    )
    for t_tick in (0, 2, 4, 6, 8, 10, 12, 14):
        tx = _tx(float(t_tick))
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{ay - 4}" x2="{tx:.1f}" y2="{ay + 4}" '
            'stroke="#334155" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{ay + 18}" text-anchor="middle" class="tick">'
            f"{t_tick} ms</text>"
        )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 18.1: MHA-128 vs GQA-8 vs Naive MLA vs Absorbed MLA Comparison
# =============================================================================


def build_ch18_mla_kv_comparison_svg() -> str:
    """Build dual-panel horizontal log-bar comparison of KV pool (GB) & Decode read (MB)."""
    width, height = 860, 440
    stats = mla_sim.analyze_deepseek_v3_kv_scaling()

    lines = _svg_header(width, height, "MHA、GQA 与 DeepSeek MLA 显存池及解码读流量对比")
    lines.append(
        '  <text x="28" y="34" class="title">'
        "DeepSeek-V3 尺度（L=61, FP16, B=128, S=32K）：四类注意力 KV 容量与解码带宽对照</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        "[数值验证] 仅当低秩缓存配合矩阵吸收（FlashMLA）时，"
        "容量与 Decode 访存才能同步暴降 56.9x</text>"
    )

    short_labels = [
        ("MHA-128 基线", "32,768 元素/层"),
        ("GQA-8 (Llama-3)", "2,048 元素/层"),
        ("MLA 朴素解压", "576 存 / 32K 读"),
        ("MLA 矩阵吸收", "576 存 / 576 读"),
    ]
    bar_styles = [
        ("#fee2e2", "#be123c"),
        ("#fef3c7", "#b45309"),
        ("#e0f2fe", "#0369a1"),
        ("#dcfce7", "#0f766e"),
    ]

    # Left panel: Total KV Pool (GB), log10 scale [100 .. 30000]
    # Right panel: Per-Request Decode Read (MB), log10 scale [1000 .. 300000]
    p_defs = [
        (
            26,
            400,
            "A. 全局 KV Cache 显存总池 (GB, 对数坐标)",
            100.0,
            40000.0,
            (100, 1000, 10000),
            640.0,
            "8xH100 640GB",
            "pool",
        ),
        (
            438,
            396,
            "B. 单请求 Decode 读取流量 (MB/步, 对数坐标)",
            1000.0,
            400000.0,
            (1000, 10000, 100000),
            None,
            "",
            "read",
        ),
    ]

    for px, pw, ptitle, vmin, vmax, ticks, ref_v, ref_lbl, metric in p_defs:
        py, ph = 74, 344
        lines.append(
            f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" '
            'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{px + 14}" y="{py + 24}" class="label-bold">{escape(ptitle)}</text>'
        )

        bx0 = px + 132.0
        bx1 = px + pw - 22.0
        by0 = py + 44.0
        by1 = py + ph - 48.0

        def _map_x(
            val: float, x_s: float = bx0, x_e: float = bx1, lo: float = vmin, hi: float = vmax
        ) -> float:
            return x_s + (math.log10(val) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (
                x_e - x_s
            )

        # Vertical grid ticks
        for tv in ticks:
            gx = _map_x(float(tv))
            lines.append(
                f'  <line x1="{gx:.1f}" y1="{by0:.1f}" x2="{gx:.1f}" y2="{by1:.1f}" '
                'stroke="#e2e8f0" stroke-width="1"/>'
            )
            t_lbl = f"{tv // 1000}K" if tv >= 1000 else f"{tv}"
            lines.append(
                f'  <text x="{gx:.1f}" y="{by1 + 18:.1f}" text-anchor="middle" class="tick">'
                f"{t_lbl}</text>"
            )

        # Reference line (8xH100 640GB) in Panel A
        if ref_v is not None:
            rx = _map_x(ref_v)
            lines.append(
                f'  <line x1="{rx:.1f}" y1="{by0:.1f}" x2="{rx:.1f}" y2="{by1:.1f}" '
                'stroke="#be123c" stroke-width="1.6" stroke-dasharray="5,3"/>'
            )
            lines.append(
                f'  <text x="{rx + 4:.1f}" y="{by1 + 36:.1f}" class="mono" fill="#be123c">'
                f"{escape(ref_lbl)}</text>"
            )

        row_step = (by1 - by0) / 4.0
        for idx, st in enumerate(stats):
            ry = by0 + idx * row_step + 12.0
            val = st.total_kv_gb_at_load if metric == "pool" else st.decode_kv_read_mb_per_req
            bg, bd = bar_styles[idx]
            if metric == "read" and idx == 2:
                # Naive decompression explodes read bandwidth back to red warning
                bg, bd = ("#fee2e2", "#be123c")
            l1, l2 = short_labels[idx]
            lines.append(
                f'  <text x="{bx0 - 8:.1f}" y="{ry + 14:.1f}" text-anchor="end" '
                f'class="label-bold">{escape(l1)}</text>'
            )
            lines.append(
                f'  <text x="{bx0 - 8:.1f}" y="{ry + 29:.1f}" text-anchor="end" '
                f'class="label-muted" font-size="9.5">{escape(l2)}</text>'
            )
            bw = max(8.0, _map_x(val) - bx0)
            lines.append(
                f'  <rect x="{bx0:.1f}" y="{ry:.1f}" width="{bw:.1f}" height="32" rx="4" '
                f'fill="{bg}" stroke="{bd}" stroke-width="1.3"/>'
            )
            v_str = (
                f"{val:,.1f} GB ({st.compression_vs_mha:.1f}x)"
                if metric == "pool"
                else f"{val:,.1f} MB"
            )
            # Place label inside bar if bar wide enough, else right outside bar
            if bw >= 132.0:
                lines.append(
                    f'  <text x="{bx0 + bw - 8:.1f}" y="{ry + 20:.1f}" text-anchor="end" '
                    f'class="mono" fill="#0f172a">{escape(v_str)}</text>'
                )
            else:
                pill_x = bx0 + bw + 4.0
                pill_w = min(bx1 - pill_x + 14.0, len(v_str) * 7.8 + 10.0)
                lines.append(
                    f'  <rect x="{pill_x:.1f}" y="{ry + 5:.1f}" width="{pill_w:.1f}" height="22" '
                    'rx="3" fill="#ffffff" stroke="none"/>'
                )
                lines.append(
                    f'  <text x="{pill_x + 4:.1f}" y="{ry + 20:.1f}" class="mono" '
                    f'fill="#0f172a">{escape(v_str)}</text>'
                )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 19.1: DeepSpeed-Ulysses vs Ring Attention Communication Architecture
# =============================================================================


def build_ch19_ulysses_vs_ring_svg() -> str:
    """Build side-by-side comparison of DeepSpeed-Ulysses and Ring Attention communication."""
    width, height = 860, 470
    lines = _svg_header(
        width, height, "DeepSpeed-Ulysses 与 Ring Attention 通信模式对比", defs=_arrow_defs()
    )
    lines.append(
        '  <text x="28" y="34" class="title">'
        "超长上下文并行（CP=4）：DeepSpeed-Ulysses 与 Ring Attention 通信范式对比</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        "Ulysses 借 All-to-All 换维为头切分（受限于头数）；"
        "Ring Attention 借环形 P2P 传递 KV 与计算异步重叠</text>"
    )

    # Left panel: DeepSpeed-Ulysses
    lx, ly, lw, lh = 26, 72, 396, 376
    lines.append(
        f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    lines.append(
        f'  <text x="{lx + 14}" y="{ly + 24}" class="label-bold" fill="#1d4ed8">'
        "A. DeepSpeed-Ulysses（头维重排 + All-to-All）</text>"
    )
    lines.append(
        f'  <text x="{lx + 14}" y="{ly + 42}" class="label-muted">'
        "要求 CP 整除 KV 头数（无复制下 Llama-3-70B 上限 CP=8）</text>"
    )

    stages_u = [
        (
            ly + 60,
            "Step 1: 序列切分 (各卡持 S/4, 全头 H)",
            "#dbeafe",
            "#1d4ed8",
            ["S0", "S1", "S2", "S3"],
        ),
        (
            ly + 146,
            "Step 2: All-to-All -> 头维切分 (全长 S, H/4)",
            "#dcfce7",
            "#0f766e",
            ["H0", "H1", "H2", "H3"],
        ),
        (
            ly + 232,
            "Step 3: 本地 FlashAttention + 逆 All-to-All",
            "#ede9fe",
            "#6d28d9",
            ["O(S0)", "O(S1)", "O(S2)", "O(S3)"],
        ),
    ]
    for sy, slbl, bg, bd, boxes in stages_u:
        lines.append(f'  <text x="{lx + 16}" y="{sy}" class="label-bold">{escape(slbl)}</text>')
        for i, btxt in enumerate(boxes):
            bx = lx + 16 + i * 92
            lines.append(
                f'  <rect x="{bx}" y="{sy + 8}" width="82" height="36" rx="4" '
                f'fill="{bg}" stroke="{bd}" stroke-width="1.2"/>'
            )
            lines.append(
                f'  <text x="{bx + 41}" y="{sy + 23}" text-anchor="middle" '
                f'class="mono" font-size="10">GPU {i}</text>'
            )
            lines.append(
                f'  <text x="{bx + 41}" y="{sy + 37}" text-anchor="middle" '
                f'class="mono" font-size="10">{escape(btxt)}</text>'
            )

    # All-to-All full-exchange mesh connectors between Ulysses steps
    # Draws cross-rank shuffle lines from every source GPU to every destination GPU
    # with a centered backing pill so All-to-All semantics are visually unmistakable.
    for ay_s, badge_txt in (
        (ly + 106, "All-to-All 全交换 (Q, K, V)"),
        (ly + 192, "逆 All-to-All 还原 (O)"),
    ):
        ay_e = ay_s + 22
        for src in range(4):
            sx = lx + 57 + src * 92
            for dst in range(4):
                dx = lx + 57 + dst * 92
                stroke_c = "#1d4ed8" if src != dst else "#64748b"
                stroke_w = "1.0" if src != dst else "1.2"
                lines.append(
                    f'  <line x1="{sx}" y1="{ay_s}" x2="{dx}" y2="{ay_e}" '
                    f'stroke="{stroke_c}" stroke-width="{stroke_w}" opacity="0.72"/>'
                )
        pill_w = 188
        pill_x = lx + (lw - pill_w) / 2
        lines.append(
            f'  <rect x="{pill_x:.1f}" y="{ay_s + 2}" width="{pill_w}" height="18" rx="4" '
            'fill="#ffffff" stroke="#1d4ed8" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{lx + lw / 2:.1f}" y="{ay_s + 14.5}" text-anchor="middle" '
            f'class="mono" font-size="9.5" fill="#1d4ed8">{escape(badge_txt)}</text>'
        )

    lines.append(
        f'  <rect x="{lx + 16}" y="{ly + 300}" width="{lw - 32}" height="62" rx="5" '
        'fill="#eff6ff" stroke="#1d4ed8" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="{lx + 26}" y="{ly + 322}" class="label-bold" fill="#1d4ed8">'
        "通信特点：每层 4 次 All-to-All (Q, K, V, O)</text>"
    )
    lines.append(
        f'  <text x="{lx + 26}" y="{ly + 342}" class="label-muted">'
        "总流量随 CP 增大而下降，极适合节点内高带宽 NVLink</text>"
    )

    # Right panel: Ring Attention
    rx, ry, rw, rh = 438, 72, 396, 376
    lines.append(
        f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    lines.append(
        f'  <text x="{rx + 14}" y="{ry + 24}" class="label-bold" fill="#0f766e">'
        "B. Ring Attention（环形 P2P + Online Softmax）</text>"
    )
    lines.append(
        f'  <text x="{rx + 14}" y="{ry + 42}" class="label-muted">'
        "无头数整除上限，天然适配跨节点百万级超长序列</text>"
    )

    # 4 nodes arranged in a clean 2x2 ring
    nodes = [
        (rx + 36, ry + 72, "GPU 0", "常驻 Q0", "接收 K3,V3"),
        (rx + 236, ry + 72, "GPU 1", "常驻 Q1", "接收 K0,V0"),
        (rx + 236, ry + 196, "GPU 2", "常驻 Q2", "接收 K1,V1"),
        (rx + 36, ry + 196, "GPU 3", "常驻 Q3", "接收 K2,V2"),
    ]
    nw, nh = 124, 68
    for nx, ny, gn, qtxt, kvtxt in nodes:
        lines.append(
            f'  <rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="6" '
            'fill="#ecfdf5" stroke="#0f766e" stroke-width="1.4"/>'
        )
        lines.append(
            f'  <text x="{nx + nw / 2:.1f}" y="{ny + 20}" text-anchor="middle" '
            f'class="label-bold" fill="#065f46">{escape(gn)}</text>'
        )
        lines.append(
            f'  <text x="{nx + nw / 2:.1f}" y="{ny + 39}" text-anchor="middle" '
            f'class="mono">{escape(qtxt)}</text>'
        )
        lines.append(
            f'  <text x="{nx + nw / 2:.1f}" y="{ny + 56}" text-anchor="middle" '
            f'class="mono" fill="#0f766e">{escape(kvtxt)}</text>'
        )

    # Clockwise ring P2P arrows between the 4 boxes
    # Top: G0 -> G1
    lines.append(
        f'  <line x1="{rx + 164}" y1="{ry + 106}" x2="{rx + 232}" y2="{ry + 106}" '
        'stroke="#1d4ed8" stroke-width="2" marker-end="url(#arrow-blue)"/>'
    )
    # Right: G1 -> G2
    lines.append(
        f'  <line x1="{rx + 298}" y1="{ry + 144}" x2="{rx + 298}" y2="{ry + 192}" '
        'stroke="#1d4ed8" stroke-width="2" marker-end="url(#arrow-blue)"/>'
    )
    # Bottom: G2 -> G3
    lines.append(
        f'  <line x1="{rx + 232}" y1="{ry + 230}" x2="{rx + 164}" y2="{ry + 230}" '
        'stroke="#1d4ed8" stroke-width="2" marker-end="url(#arrow-blue)"/>'
    )
    # Left: G3 -> G0
    lines.append(
        f'  <line x1="{rx + 98}" y1="{ry + 192}" x2="{rx + 98}" y2="{ry + 144}" '
        'stroke="#1d4ed8" stroke-width="2" marker-end="url(#arrow-blue)"/>'
    )
    # Center label inside the ring
    lines.append(
        f'  <rect x="{rx + 146}" y="{ry + 152}" width="104" height="32" rx="4" '
        'fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="{rx + 198}" y="{ry + 172}" text-anchor="middle" class="mono" '
        'fill="#1d4ed8">P-1 拍环形传递</text>'
    )

    lines.append(
        f'  <rect x="{rx + 16}" y="{ry + 300}" width="{rw - 32}" height="62" rx="5" '
        'fill="#f0fdfa" stroke="#0f766e" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="{rx + 26}" y="{ry + 322}" class="label-bold" fill="#0f766e">'
        "算传重叠：计算当前 KV 块 || 异步发下一 KV 块</text>"
    )
    lines.append(
        f'  <text x="{rx + 26}" y="{ry + 342}" class="label-muted">'
        f"{escape('满足 S/P >= 2,500（400G RDMA）即可 100% 隐藏通信')}</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 19.2: Contiguous vs Zig-Zag Causal Load Balance Matrix (P=4)
# =============================================================================


def build_ch19_zigzag_load_balance_svg() -> str:
    """Build geometric lower-triangular causal workload diagram for Contiguous vs Zig-Zag (P=4)."""
    width, height = 860, 496
    contig_4, zigzag_4 = m4_sim.analyze_causal_partition_balance(num_ranks=4)

    lines = _svg_header(width, height, "因果掩码下连续切分与 Zig-Zag 条带切分负载均衡对比")
    lines.append(
        '  <text x="28" y="34" class="title">'
        "因果掩码负载均衡（P=4，8 块切分）："
        "连续切分（失衡 1.75x）vs Zig-Zag 对称切分（1.00x）</text>"
    )
    zz_sub = (
        "[解析估算] 仅下三角（Key <= Query）有效计算；Zig-Zag 将头尾块配对 {r, 2P-1-r} 实现绝对均衡"  # noqa: E501
    )
    lines.append(f'  <text x="28" y="54" class="subtitle">{escape(zz_sub)}</text>')

    gpu_colors = [
        ("#dbeafe", "#1d4ed8"),  # GPU 0
        ("#dcfce7", "#15803d"),  # GPU 1
        ("#fef3c7", "#b45309"),  # GPU 2
        ("#ede9fe", "#6d28d9"),  # GPU 3
    ]

    # Map chunk c (0..7) -> owner GPU
    contig_owner = [c // 2 for c in range(8)]
    zigzag_owner = [0, 1, 2, 3, 3, 2, 1, 0]

    panels = [
        (
            26,
            "A. 朴素连续切分（Contiguous）",
            (
                f"Max/Mean = {contig_4.max_to_mean_ratio:.2f}x | "
                f"Max/Min = {contig_4.max_to_min_ratio:.1f}x"
            ),
            "#be123c",
            contig_owner,
            contig_4.per_rank_relative_units,
        ),
        (
            438,
            "B. Zig-Zag 条带对称切分（Striped）",
            (
                f"Max/Mean = {zigzag_4.max_to_mean_ratio:.2f}x | "
                f"Max/Min = {zigzag_4.max_to_min_ratio:.1f}x"
            ),
            "#0f766e",
            zigzag_owner,
            zigzag_4.per_rank_relative_units,
        ),
    ]

    cell = 26.0
    for px, title_p, stat_p, accent, owners, units in panels:
        py, pw, ph = 72, 396, 402
        lines.append(
            f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" '
            'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{px + 14}" y="{py + 22}" class="label-bold" fill="{accent}">'
            f"{escape(title_p)}</text>"
        )
        lines.append(
            f'  <text x="{px + 14}" y="{py + 40}" class="mono" '
            f'fill="{accent}">{escape(stat_p)}</text>'
        )

        gx0 = px + 68.0
        gy0 = py + 86.0
        lines.append(
            f'  <text x="{gx0 + 4 * cell:.1f}" y="{gy0 - 24:.1f}" text-anchor="middle" '
            'class="label-muted">Key 块编号 (0 .. 7)</text>'
        )
        for c in range(8):
            lines.append(
                f'  <text x="{gx0 + (c + 0.5) * cell:.1f}" y="{gy0 - 8:.1f}" '
                f'text-anchor="middle" class="mono" font-size="9.5" fill="#475569">K{c}</text>'
            )

        for r in range(8):
            owner = owners[r]
            bg, bd = gpu_colors[owner]
            ry = gy0 + r * cell
            lines.append(
                f'  <text x="{gx0 - 10:.1f}" y="{ry + 18:.1f}" text-anchor="end" '
                f'class="mono" font-size="10" fill="{bd}">Q{r}(G{owner})</text>'
            )
            for c in range(8):
                cx = gx0 + c * cell
                if c < r:
                    lines.append(
                        f'  <rect x="{cx + 1:.1f}" y="{ry + 1:.1f}" width="{cell - 2:.1f}" '
                        f'height="{cell - 2:.1f}" rx="2" fill="{bg}" stroke="{bd}" '
                        'stroke-width="1.0"/>'
                    )
                elif c == r:
                    # Diagonal block: half causal triangle
                    lines.append(
                        f'  <rect x="{cx + 1:.1f}" y="{ry + 1:.1f}" width="{cell - 2:.1f}" '
                        f'height="{cell - 2:.1f}" rx="2" fill="#ffffff" stroke="{bd}" '
                        'stroke-width="1.0"/>'
                    )
                    tri = (
                        f"{cx + 1:.1f},{ry + 1:.1f} {cx + 1:.1f},{ry + cell - 1:.1f} "
                        f"{cx + cell - 1:.1f},{ry + cell - 1:.1f}"
                    )
                    lines.append(f'  <polygon points="{tri}" fill="{bg}" stroke="none"/>')
                else:
                    lines.append(
                        f'  <rect x="{cx + 1:.1f}" y="{ry + 1:.1f}" width="{cell - 2:.1f}" '
                        f'height="{cell - 2:.1f}" rx="2" fill="#f1f5f9" stroke="#e2e8f0" '
                        'stroke-width="0.8"/>'
                    )

        # Bottom per-GPU workload summary bar
        by_sum = gy0 + 8 * cell + 22.0
        lines.append(
            f'  <text x="{px + 14}" y="{by_sum:.1f}" class="label-bold">各卡有效算子面积：</text>'
        )
        for g in range(4):
            bg, bd = gpu_colors[g]
            bx = px + 14 + g * 93
            lines.append(
                f'  <rect x="{bx}" y="{by_sum + 10:.1f}" width="86" height="40" rx="4" '
                f'fill="{bg}" stroke="{bd}" stroke-width="1.1"/>'
            )
            lines.append(
                f'  <text x="{bx + 43}" y="{by_sum + 26:.1f}" text-anchor="middle" '
                f'class="mono" font-size="10" fill="{bd}">GPU {g}</text>'
            )
            lines.append(
                f'  <text x="{bx + 43}" y="{by_sum + 42:.1f}" text-anchor="middle" '
                f'class="mono" font-size="10">{units[g]:.0f} 格</text>'
            )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def generate_all_m4_figures(output_dir: Path) -> list[Path]:
    """Generate all 9 M4 vector SVG figures into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "ch14-collective-primitives.svg": build_ch14_collective_primitives_svg,
        "ch14-nvlink-vs-pcie-latency.svg": build_ch14_nvlink_vs_pcie_svg,
        "ch15-pp-gantt-schedule.svg": build_ch15_pp_gantt_svg,
        "ch15-pp-bubble-convergence.svg": build_ch15_pp_bubble_convergence_svg,
        "ch16-pd-serial-vs-overlap.svg": build_ch16_pd_overlap_svg,
        "ch17-ep-tbo-timeline.svg": build_ch17_ep_tbo_svg,
        "ch18-mla-kv-comparison.svg": build_ch18_mla_kv_comparison_svg,
        "ch19-ulysses-vs-ring.svg": build_ch19_ulysses_vs_ring_svg,
        "ch19-zigzag-load-balance.svg": build_ch19_zigzag_load_balance_svg,
    }
    written: list[Path] = []
    for name in FIGURE_FILENAMES:
        path = output_dir / name
        path.write_text(svg_theme.polish_editorial_svg(builders[name]()), encoding="utf-8")
        written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate SVG figures for Chapters 14-19 (M4).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "book" / "assets" / "figures",
        help="Destination directory for generated SVG files.",
    )
    args = parser.parse_args()
    written = generate_all_m4_figures(args.output_dir)
    for path in written:
        print(f"Generated {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
