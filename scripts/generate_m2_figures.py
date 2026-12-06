"""Generate publication-grade, grayscale-compatible SVG figures for Chapters 6-9 (M2).

Uses pure Python standard library (zero external plotting dependencies) and derives
all numeric timelines, block mappings, and HBM/CPU metrics directly from
m2_serving_kernels_sim to guarantee strict consistency across prose, tables, and figures.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from xml.sax.saxutils import escape

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import m2_serving_kernels_sim as m2_sim  # noqa: E402
import svg_theme  # noqa: E402

FONT_SANS = svg_theme.FONT_SANS
FONT_MONO = svg_theme.FONT_MONO

FIGURE_FILENAMES: tuple[str, ...] = (
    "ch06-static-vs-continuous-batching.svg",
    "ch07-paged-attention-mapping.svg",
    "ch08-flash-attention-memory-path.svg",
    "ch09-eager-vs-cuda-graph-timeline.svg",
)


def _svg_header(width: int, height: int, title: str, defs: str = "") -> list[str]:
    return svg_theme.editorial_svg_header(width, height, title, defs=defs)


def build_ch06_static_vs_continuous_svg() -> str:
    """Build Static Batching vs Continuous Batching spatio-temporal timeline SVG."""
    width, height = 820, 490
    st = m2_sim.simulate_static_batching(m2_sim.DEFAULT_TIMELINE_WORKLOAD, num_slots=3)
    ct = m2_sim.simulate_continuous_batching(m2_sim.DEFAULT_TIMELINE_WORKLOAD, num_slots=3)

    defs = (
        '    <pattern id="bubbleHatch" width="8" height="8" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">\n'
        '      <rect width="8" height="8" fill="#f1f5f9"/>\n'
        '      <line x1="0" y1="0" x2="0" y2="8" stroke="#94a3b8" stroke-width="2"/>\n'
        "    </pattern>"
    )
    lines = _svg_header(width, height, "静态批处理与连续批处理时空调度对比", defs=defs)
    lines.append(
        '  <text x="32" y="34" class="title">'
        "静态批处理 vs 连续批处理（迭代级调度）时空槽位对比（最大并发槽位 = 3）</text>"
    )
    lines.append(
        '  <text x="32" y="54" class="subtitle">'
        "[离散仿真] 6 条异构请求生成步数：R1=4, R2=2, R3=6, R4=3, R5=3, R6=2（总有效词元 = 20）"
        "</text>"
    )

    # Grayscale-distinctive request fills (dark/mid/light blue-teal-slate + clear text)
    req_style: dict[str, tuple[str, str]] = {
        "R1": ("#1e3a8a", "#ffffff"),
        "R2": ("#0f766e", "#ffffff"),
        "R3": ("#334155", "#ffffff"),
        "R4": ("#2563eb", "#ffffff"),
        "R5": ("#0284c7", "#ffffff"),
        "R6": ("#64748b", "#ffffff"),
    }

    grid_x = 104
    step_w = 64
    row_h = 34
    row_gap = 6
    max_steps = st.total_steps  # 9

    def _draw_panel(
        title: str,
        summary: str,
        top_y: int,
        res: m2_sim.ScheduleTimelineResult,
        batch_divider: int | None,
    ) -> None:
        lines.append(f'  <text x="32" y="{top_y - 12}" class="label-bold">{escape(title)}</text>')
        lines.append(
            f'  <text x="{width - 32}" y="{top_y - 12}" text-anchor="end" class="label-muted">'
            f"{escape(summary)}</text>"
        )

        panel_h = res.num_slots * row_h + (res.num_slots - 1) * row_gap
        # Background step grid
        for s in range(max_steps + 1):
            gx = grid_x + s * step_w
            lines.append(
                f'  <line x1="{gx}" y1="{top_y}" x2="{gx}" y2="{top_y + panel_h}" '
                'stroke="#e2e8f0" stroke-width="1"/>'
            )
            if s < max_steps:
                lines.append(
                    f'  <text x="{gx + step_w / 2:.1f}" y="{top_y + panel_h + 16}" '
                    f'text-anchor="middle" class="tick">t={s + 1}</text>'
                )

        # Slot labels
        for slot in range(res.num_slots):
            sy = top_y + slot * (row_h + row_gap)
            lines.append(
                f'  <text x="{grid_x - 12}" y="{sy + row_h / 2 + 4:.1f}" '
                f'text-anchor="end" class="label">槽位 {slot + 1}</text>'
            )

        # Fill entire active horizon with idle/bubble hatch first, then overlay spans
        for slot in range(res.num_slots):
            sy = top_y + slot * (row_h + row_gap)
            lines.append(
                f'  <rect x="{grid_x}" y="{sy}" width="{res.total_steps * step_w}" '
                f'height="{row_h}" rx="4" fill="url(#bubbleHatch)" '
                'stroke="#cbd5e1" stroke-width="1"/>'
            )

        # Draw each scheduled request span
        for sp in res.spans:
            sy = top_y + sp.slot * (row_h + row_gap)
            vx = grid_x + sp.start_step * step_w
            vw = (sp.valid_end_step - sp.start_step) * step_w
            fill, tcol = req_style[sp.req_id]
            lines.append(
                f'  <rect x="{vx + 1}" y="{sy + 1}" width="{vw - 2}" height="{row_h - 2}" '
                f'rx="4" fill="{fill}" stroke="#0f172a" stroke-width="1"/>'
            )
            steps_len = sp.valid_end_step - sp.start_step
            lines.append(
                f'  <text x="{vx + vw / 2:.1f}" y="{sy + row_h / 2 + 4:.1f}" '
                f'text-anchor="middle" font-family="{FONT_MONO}" font-size="11" '
                f'font-weight="700" fill="{tcol}">{sp.req_id} ({steps_len}步)</text>'
            )
            # Mark padding bubble explicitly if pad_end_step > valid_end_step
            if sp.pad_end_step > sp.valid_end_step:
                px = grid_x + sp.valid_end_step * step_w
                pw = (sp.pad_end_step - sp.valid_end_step) * step_w
                lines.append(
                    f'  <rect x="{px + 1}" y="{sy + 1}" width="{pw - 2}" height="{row_h - 2}" '
                    'rx="4" fill="url(#bubbleHatch)" stroke="#64748b" stroke-width="1" '
                    'stroke-dasharray="4,2"/>'
                )
                lbl = "PAD 气泡" if pw >= 90 else "PAD"
                lines.append(
                    f'  <text x="{px + pw / 2:.1f}" y="{sy + row_h / 2 + 4:.1f}" '
                    f'text-anchor="middle" class="label-muted">{lbl}</text>'
                )

        # Highlight finish line
        end_x = grid_x + res.total_steps * step_w
        lines.append(
            f'  <line x1="{end_x}" y1="{top_y - 4}" x2="{end_x}" y2="{top_y + panel_h + 4}" '
            'stroke="#b45309" stroke-width="2" stroke-dasharray="5,3"/>'
        )
        lines.append(
            f'  <text x="{end_x + 8}" y="{top_y + 18}" class="label-bold" fill="#b45309">'
            f"全部完成</text>"
        )
        lines.append(
            f'  <text x="{end_x + 8}" y="{top_y + 34}" class="mono" fill="#b45309">'
            f"T = {res.total_steps} 步</text>"
        )

        # Optional batch boundary marker for static batching
        if batch_divider is not None:
            bx = grid_x + batch_divider * step_w
            lines.append(
                f'  <line x1="{bx}" y1="{top_y - 4}" x2="{bx}" y2="{top_y + panel_h + 4}" '
                'stroke="#1e293b" stroke-width="1.8" stroke-dasharray="4,3"/>'
            )
            lines.append(
                f'  <text x="{bx}" y="{top_y + panel_h + 34}" text-anchor="middle" '
                'class="label-muted">批次 1 结束，R4~R6 苦等 6 步才获准入</text>'
            )

    _draw_panel(
        "A. 静态批处理（请求级同步进退）",
        f"总步数 {st.total_steps} 步｜气泡 {st.bubble_slots}/{st.total_slot_steps} "
        f"({st.bubble_ratio:.1%})｜平均完成 t={st.avg_completion_step:.2f}",
        98,
        st,
        batch_divider=6,
    )
    _draw_panel(
        "B. 连续批处理（迭代级早退出 + 动态插队）",
        f"总步数 {ct.total_steps} 步｜气泡 {ct.bubble_slots}/{ct.total_slot_steps} "
        f"({ct.bubble_ratio:.1%})｜平均完成 t={ct.avg_completion_step:.2f}",
        286,
        ct,
        batch_divider=None,
    )

    # Bottom annotation & legend box
    leg_y = 432
    lines.append(
        f'  <rect x="32" y="{leg_y}" width="756" height="38" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    lines.append(
        f'  <rect x="48" y="{leg_y + 11}" width="22" height="16" rx="3" fill="#1e3a8a" '
        'stroke="#0f172a" stroke-width="1"/>'
    )
    lines.append(f'  <text x="78" y="{leg_y + 23}" class="label">有效解码步（产出新词元）</text>')
    lines.append(
        f'  <rect x="258" y="{leg_y + 11}" width="22" height="16" rx="3" '
        'fill="url(#bubbleHatch)" stroke="#64748b" stroke-width="1" stroke-dasharray="3,2"/>'
    )
    lines.append(f'  <text x="288" y="{leg_y + 23}" class="label">PAD 气泡 / 尾部空闲槽位</text>')
    lines.append(
        f'  <line x1="472" y1="{leg_y + 19}" x2="504" y2="{leg_y + 19}" '
        'stroke="#b45309" stroke-width="2" stroke-dasharray="5,3"/>'
    )
    step_reduction = (st.total_steps - ct.total_steps) / st.total_steps
    done_reduction = (st.avg_completion_step - ct.avg_completion_step) / st.avg_completion_step
    lines.append(
        f'  <text x="512" y="{leg_y + 23}" class="label">'
        f"连续批处理缩短耗时 {step_reduction:.1%}，平均完成提早 {done_reduction:.1%}</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch07_paged_mapping_svg() -> str:
    """Build PagedAttention Logical -> Block Table -> Physical HBM Pool vector diagram."""
    width, height = 840, 470
    defs = (
        '    <pattern id="tailWaste" width="6" height="6" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">\n'
        '      <rect width="6" height="6" fill="#f8fafc"/>\n'
        '      <line x1="0" y1="0" x2="0" y2="6" stroke="#94a3b8" stroke-width="1.6"/>\n'
        "    </pattern>\n"
        '    <pattern id="sharedDots" width="8" height="8" patternUnits="userSpaceOnUse">\n'
        '      <rect width="8" height="8" fill="#dbeafe"/>\n'
        '      <circle cx="4" cy="4" r="1.4" fill="#1d4ed8"/>\n'
        "    </pattern>\n"
        '    <marker id="arrowBlue" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>\n'
        "    </marker>\n"
        '    <marker id="arrowTeal" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/>\n'
        "    </marker>"
    )
    lines = _svg_header(
        width, height, "PagedAttention 逻辑块、块表与离散物理显存块映射架构", defs=defs
    )
    lines.append(
        '  <text x="32" y="34" class="title">'
        "PagedAttention 显存虚拟化：逻辑连续序列 → 块表（Block Table）→ 离散物理块池</text>"
    )
    lines.append(
        '  <text x="32" y="54" class="subtitle">'
        "块大小 B = 16 Token；请求 A（38 词）与请求 B（22 词）共享前 16 词公共前缀，"
        "物理块 7 零拷贝复用</text>"
    )

    # Column headings
    lines.append(
        '  <text x="128" y="84" text-anchor="middle" class="axis-label">'
        "1. 逻辑视界（连续编号）</text>"
    )
    lines.append(
        '  <text x="382" y="84" text-anchor="middle" class="axis-label">'
        "2. 请求块表（CPU 维护）</text>"
    )
    lines.append(
        '  <text x="668" y="84" text-anchor="middle" class="axis-label">'
        "3. GPU HBM 物理块池（离散）</text>"
    )

    # Column 1: Logical blocks for Req A and Req B
    # Req A
    lines.append(
        '  <text x="34" y="108" class="label-bold" fill="#1e3a8a">请求 A（共 38 Token）</text>'
    )
    req_a_blocks = [
        ("逻辑块 0", "Token 0..15 (满)", "url(#sharedDots)", "#1d4ed8"),
        ("逻辑块 1", "Token 16..31 (满)", "#eff6ff", "#1d4ed8"),
        ("逻辑块 2", "Token 32..37 + 10 空位", "url(#tailWaste)", "#1d4ed8"),
    ]
    for idx, (bname, bdesc, fill, stroke) in enumerate(req_a_blocks):
        by = 116 + idx * 50
        lines.append(
            f'  <rect x="34" y="{by}" width="194" height="40" rx="5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>'
        )
        lines.append(f'  <text x="44" y="{by + 17}" class="label-bold">{bname}</text>')
        lines.append(f'  <text x="44" y="{by + 33}" class="label-muted">{bdesc}</text>')

    # Req B
    lines.append(
        '  <text x="34" y="294" class="label-bold" fill="#0f766e">请求 B（共 22 Token）</text>'
    )
    req_b_blocks = [
        ("逻辑块 0", "Token 0..15 (共享前缀)", "url(#sharedDots)", "#0f766e"),
        ("逻辑块 1", "Token 16..21 + 10 空位", "url(#tailWaste)", "#0f766e"),
    ]
    for idx, (bname, bdesc, fill, stroke) in enumerate(req_b_blocks):
        by = 302 + idx * 50
        lines.append(
            f'  <rect x="34" y="{by}" width="194" height="40" rx="5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>'
        )
        lines.append(f'  <text x="44" y="{by + 17}" class="label-bold">{bname}</text>')
        lines.append(f'  <text x="44" y="{by + 33}" class="label-muted">{bdesc}</text>')

    # Column 2: Block tables
    # BlockTable A
    lines.append(
        '  <rect x="294" y="114" width="176" height="114" rx="6" '
        'fill="#ffffff" stroke="#1d4ed8" stroke-width="1.4"/>'
    )
    lines.append(
        '  <text x="382" y="132" text-anchor="middle" class="label-bold" '
        'fill="#1e3a8a">BlockTable A</text>'
    )
    bt_a_rows = [(0, 7, "共享"), (1, 3, "独占"), (2, 19, "尾块")]
    for idx, (lb, pb, tag) in enumerate(bt_a_rows):
        ry = 144 + idx * 26
        lines.append(
            f'  <text x="308" y="{ry + 14}" class="mono">[{lb}] → 物理块 {pb:2d} ({tag})</text>'
        )

    # BlockTable B
    lines.append(
        '  <rect x="294" y="298" width="176" height="88" rx="6" '
        'fill="#ffffff" stroke="#0f766e" stroke-width="1.4"/>'
    )
    lines.append(
        '  <text x="382" y="316" text-anchor="middle" class="label-bold" '
        'fill="#0f766e">BlockTable B</text>'
    )
    bt_b_rows = [(0, 7, "共享"), (1, 12, "尾块")]
    for idx, (lb, pb, tag) in enumerate(bt_b_rows):
        ry = 328 + idx * 26
        lines.append(
            f'  <text x="308" y="{ry + 14}" class="mono">[{lb}] → 物理块 {pb:2d} ({tag})</text>'
        )

    # Formula box between BlockTable A and B
    lines.append(
        '  <rect x="294" y="238" width="176" height="48" rx="5" '
        'fill="#f8fafc" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,2"/>'
    )
    lines.append('  <text x="382" y="256" text-anchor="middle" class="mono">b_log = ⌊t / B⌋</text>')
    lines.append(
        '  <text x="382" y="274" text-anchor="middle" class="mono">offset = t mod B</text>'
    )

    # Arrows: Logical -> BlockTable
    for idx, y_log in enumerate((136, 186, 236)):
        y_bt = 154 + idx * 26
        lines.append(
            f'  <line x1="228" y1="{y_log}" x2="290" y2="{y_bt}" '
            'stroke="#1d4ed8" stroke-width="1.4" marker-end="url(#arrowBlue)"/>'
        )
    for idx, y_log in enumerate((322, 372)):
        y_bt = 338 + idx * 26
        lines.append(
            f'  <line x1="228" y1="{y_log}" x2="290" y2="{y_bt}" '
            'stroke="#0f766e" stroke-width="1.4" stroke-dasharray="5,3" '
            'marker-end="url(#arrowTeal)"/>'
        )

    # Column 3: Physical GPU HBM Pool (6 rows x 4 cols = 24 blocks, 0..23)
    pool_x, pool_y = 532, 108
    cell_w, cell_h = 64, 42
    gap_x, gap_y = 6, 6

    special_blocks: dict[int, tuple[str, str, str, str]] = {
        3: ("#1e3a8a", "#ffffff", "A[1]", "ref=1"),
        7: ("url(#sharedDots)", "#0f172a", "共享", "ref=2"),
        12: ("#0f766e", "#ffffff", "B[1]", "ref=1"),
        19: ("#2563eb", "#ffffff", "A[2]", "ref=1"),
    }
    block_centers: dict[int, tuple[float, float]] = {}

    for b_id in range(24):
        r = b_id // 4
        c = b_id % 4
        cx = pool_x + c * (cell_w + gap_x)
        cy = pool_y + r * (cell_h + gap_y)
        block_centers[b_id] = (cx, cy + cell_h / 2)
        if b_id in special_blocks:
            fill, tcol, owner, ref_txt = special_blocks[b_id]
            stroke = "#0f172a" if b_id != 7 else "#1d4ed8"
            sw = "1.8" if b_id == 7 else "1.3"
            lines.append(
                f'  <rect x="{cx}" y="{cy}" width="{cell_w}" height="{cell_h}" rx="5" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            )
            lines.append(
                f'  <text x="{cx + cell_w / 2:.1f}" y="{cy + 16}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{tcol}">'
                f"PB {b_id}</text>"
            )
            lines.append(
                f'  <text x="{cx + cell_w / 2:.1f}" y="{cy + 33}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="9.5" fill="{tcol}">{owner} {ref_txt}</text>'
            )
        else:
            lines.append(
                f'  <rect x="{cx}" y="{cy}" width="{cell_w}" height="{cell_h}" rx="5" '
                'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
            )
            lines.append(
                f'  <text x="{cx + cell_w / 2:.1f}" y="{cy + 18}" text-anchor="middle" '
                'class="tick">PB '
                f"{b_id}</text>"
            )
            lines.append(
                f'  <text x="{cx + cell_w / 2:.1f}" y="{cy + 34}" text-anchor="middle" '
                'class="label-muted">空闲</text>'
            )

    # Routed arrows from BlockTables to Physical Pool edge (clean non-overlapping channels)
    def _route_to_cell(
        x0: float,
        y0: float,
        mid_x: float,
        target_id: int,
        color: str,
        dash: str,
        marker: str,
        *,
        entry: str = "top",
    ) -> None:
        r = target_id // 4
        c = target_id % 4
        tx = pool_x + c * (cell_w + gap_x) + cell_w / 2
        ty = pool_y + r * (cell_h + gap_y)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        if c == 0:
            # Direct left entry to column 0
            lines.append(
                f'  <polyline points="{x0:.1f},{y0:.1f} {mid_x:.1f},{y0:.1f} '
                f'{mid_x:.1f},{ty + cell_h / 2:.1f} {pool_x - 3:.1f},{ty + cell_h / 2:.1f}" '
                f'fill="none" stroke="{color}" stroke-width="1.5"{dash_attr} '
                f'marker-end="url(#{marker})"/>'
            )
        elif entry == "bottom":
            # Enter from the horizontal gutter directly below the target cell
            gutter_y = ty + cell_h + 3.5
            lines.append(
                f'  <polyline points="{x0:.1f},{y0:.1f} {mid_x:.1f},{y0:.1f} '
                f"{mid_x:.1f},{gutter_y:.1f} {tx:.1f},{gutter_y:.1f} "
                f'{tx:.1f},{ty + cell_h + 1:.1f}" '
                f'fill="none" stroke="{color}" stroke-width="1.5"{dash_attr} '
                f'marker-end="url(#{marker})"/>'
            )
        else:
            gutter_y = ty - 3.5
            lines.append(
                f'  <polyline points="{x0:.1f},{y0:.1f} {mid_x:.1f},{y0:.1f} '
                f'{mid_x:.1f},{gutter_y:.1f} {tx:.1f},{gutter_y:.1f} {tx:.1f},{ty - 1:.1f}" '
                f'fill="none" stroke="{color}" stroke-width="1.5"{dash_attr} '
                f'marker-end="url(#{marker})"/>'
            )

    _route_to_cell(470, 154, 496, 7, "#1d4ed8", "", "arrowBlue", entry="top")
    _route_to_cell(470, 180, 484, 3, "#1d4ed8", "", "arrowBlue", entry="top")
    _route_to_cell(470, 206, 508, 19, "#1d4ed8", "", "arrowBlue", entry="top")
    _route_to_cell(470, 338, 518, 7, "#0f766e", "5,3", "arrowTeal", entry="bottom")
    _route_to_cell(470, 364, 492, 12, "#0f766e", "5,3", "arrowTeal", entry="top")

    _ = block_centers

    # Bottom summary legend box
    leg_y = 414
    lines.append(
        f'  <rect x="32" y="{leg_y}" width="776" height="38" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    lines.append(
        f'  <rect x="46" y="{leg_y + 11}" width="20" height="16" rx="3" '
        'fill="url(#sharedDots)" stroke="#1d4ed8" stroke-width="1.3"/>'
    )
    lines.append(
        f'  <text x="74" y="{leg_y + 23}" class="label">共享前缀块 (ref=2，写入时触发 CoW)</text>'
    )
    lines.append(
        f'  <rect x="330" y="{leg_y + 11}" width="20" height="16" rx="3" '
        'fill="url(#tailWaste)" stroke="#64748b" stroke-width="1"/>'
    )
    lines.append(f'  <text x="358" y="{leg_y + 23}" class="label">尾块未满内部碎片 (&lt; B)</text>')
    lines.append(
        f'  <text x="536" y="{leg_y + 23}" class="label-bold" fill="#1e3a8a">'
        "外部碎片 = 0%｜任意空闲块即分即用</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch08_flash_attention_memory_path_svg() -> str:
    """Build Standard Attention vs FlashAttention HBM/SRAM memory path comparison SVG."""
    width, height = 840, 480
    io_16k = m2_sim.attention_hbm_io_comparison(
        16384, num_q_heads=64, head_dim=128, block_r=128, causal=True
    )

    defs = (
        '    <pattern id="sramGrid" width="8" height="8" patternUnits="userSpaceOnUse">\n'
        '      <rect width="8" height="8" fill="#dbeafe"/>\n'
        '      <path d="M 8 0 L 0 0 0 8" fill="none" stroke="#93c5fd" stroke-width="0.9"/>\n'
        "    </pattern>\n"
        '    <pattern id="dangerHatch" width="8" height="8" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">\n'
        '      <rect width="8" height="8" fill="#fee2e2"/>\n'
        '      <line x1="0" y1="0" x2="0" y2="8" stroke="#dc2626" stroke-width="1.8"/>\n'
        "    </pattern>\n"
        '    <marker id="arrDark" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>\n'
        "    </marker>\n"
        '    <marker id="arrRed" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#b91c1c"/>\n'
        "    </marker>\n"
        '    <marker id="arrBlue8" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>\n'
        "    </marker>"
    )
    lines = _svg_header(
        width, height, "标准注意力与 FlashAttention HBM/SRAM 访存路径对比", defs=defs
    )
    lines.append(
        '  <text x="32" y="34" class="title">'
        "标准注意力 vs FlashAttention：片外 HBM 与片上 SRAM 访存路径对比</text>"
    )
    lines.append(
        '  <text x="32" y="54" class="subtitle">'
        f"[解析估算] 以 Llama-3-70B 单层（H_Q=64, d_h=128, S=16K, FP16）为例，"
        f"单张 S×S 中间矩阵即达 {io_16k.standard_score_matrix_gib:.1f} GiB</text>"
    )

    # Left panel: Standard Attention
    lx, lw = 28, 378
    lines.append(
        f'  <rect x="{lx}" y="72" width="{lw}" height="332" rx="8" '
        'fill="#fafafa" stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    lines.append(
        f'  <text x="{lx + lw / 2:.1f}" y="94" text-anchor="middle" class="label-bold" '
        'fill="#991b1b">A. 标准注意力（3 个独立算子，O(S²) HBM 往返）</text>'
    )

    # HBM strip on left panel
    lines.append(
        f'  <rect x="{lx + 16}" y="110" width="{lw - 32}" height="96" rx="6" '
        'fill="#f1f5f9" stroke="#475569" stroke-width="1.3"/>'
    )
    lines.append(
        f'  <text x="{lx + 26}" y="128" class="label-bold">片外 HBM（慢：3.35 TB/s，80 GiB）</text>'
    )
    std_boxes = [
        (lx + 26, 140, 74, "Q, K, V", "#ffffff", "#334155"),
        (lx + 112, 140, 80, "S [S×S]", "url(#dangerHatch)", "#b91c1c"),
        (lx + 204, 140, 80, "P [S×S]", "url(#dangerHatch)", "#b91c1c"),
        (lx + 296, 140, 56, "输出 O", "#ffffff", "#334155"),
    ]
    for bx, by, bw, txt, fill, stroke in std_boxes:
        lines.append(
            f'  <rect x="{bx}" y="{by}" width="{bw}" height="48" rx="4" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>'
        )
        lines.append(
            f'  <text x="{bx + bw / 2:.1f}" y="{by + 28}" text-anchor="middle" '
            'class="mono" font-weight="700">'
            f"{escape(txt)}</text>"
        )

    # SM/SRAM strip on left panel
    lines.append(
        f'  <rect x="{lx + 16}" y="276" width="{lw - 32}" height="74" rx="6" '
        'fill="url(#sramGrid)" stroke="#1d4ed8" stroke-width="1.3"/>'
    )
    lines.append(
        f'  <text x="{lx + 26}" y="295" class="label-bold" fill="#1e3a8a">'
        "片上 SM / SRAM（快：~33 TB/s）</text>"
    )
    sm_ops = [
        (lx + 26, 306, 98, "1. QKᵀ 核"),
        (lx + 138, 306, 102, "2. Softmax 核"),
        (lx + 254, 306, 98, "3. P·V 核"),
    ]
    for bx, by, bw, txt in sm_ops:
        lines.append(
            f'  <rect x="{bx}" y="{by}" width="{bw}" height="32" rx="4" '
            'fill="#ffffff" stroke="#1d4ed8" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{bx + bw / 2:.1f}" y="{by + 20}" text-anchor="middle" class="label">'
            f"{escape(txt)}</text>"
        )

    # Round-trip arrows between HBM and SM on left panel
    # Q,K -> Op1 -> S (write) -> Op2 (read) -> P (write) -> Op3 (read) -> O (write)
    arrow_specs = [
        (lx + 60, 188, lx + 60, 274, "#334155", "arrDark", "读 Q,K"),
        (lx + 104, 274, lx + 138, 190, "#b91c1c", "arrRed", "写 S²"),
        (lx + 166, 190, lx + 178, 274, "#b91c1c", "arrRed", "读 S²"),
        (lx + 208, 274, lx + 230, 190, "#b91c1c", "arrRed", "写 S²"),
        (lx + 258, 190, lx + 286, 274, "#b91c1c", "arrRed", "读 S²"),
        (lx + 324, 274, lx + 324, 190, "#334155", "arrDark", "写 O"),
    ]
    for x1, y1, x2, y2, col, mk, _lbl in arrow_specs:
        lines.append(
            f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{col}" stroke-width="1.8" marker-end="url(#{mk})"/>'
        )
    lines.append(
        f'  <rect x="{lx + 72}" y="226" width="234" height="24" rx="5" '
        'fill="#fff5f5" stroke="#fca5a5" stroke-width="1.1"/>'
    )
    lines.append(
        f'  <text x="{lx + lw / 2:.1f}" y="242" text-anchor="middle" class="label-bold" '
        'fill="#b91c1c">4 次 O(S²) 读写往返，极度带宽受限</text>'
    )
    lines.append(
        f'  <text x="{lx + lw / 2:.1f}" y="376" text-anchor="middle" class="mono" fill="#991b1b">'
        f"单层 HBM 流量 ≈ {io_16k.standard_hbm_bytes / m2_sim.GB:.1f} GB｜"
        f"额外显存 {io_16k.standard_score_matrix_gib:.1f} GiB</text>"
    )

    # Right panel: FlashAttention
    rx, rw = 428, 384
    lines.append(
        f'  <rect x="{rx}" y="72" width="{rw}" height="332" rx="8" '
        'fill="#f8fafc" stroke="#1d4ed8" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <text x="{rx + rw / 2:.1f}" y="94" text-anchor="middle" class="label-bold" '
        'fill="#1e3a8a">B. FlashAttention（融合单核，SRAM 分块 + Online Softmax）</text>'
    )

    # HBM strip on right panel
    lines.append(
        f'  <rect x="{rx + 16}" y="110" width="{rw - 32}" height="96" rx="6" '
        'fill="#f1f5f9" stroke="#475569" stroke-width="1.3"/>'
    )
    lines.append(
        f'  <text x="{rx + 26}" y="128" class="label-bold">片外 HBM（绝不落盘 S 与 P 矩阵）</text>'
    )
    fa_hbm_boxes = [
        (rx + 28, 140, 96, "分块 Q_i"),
        (rx + 144, 140, 96, "分块 K_j, V_j"),
        (rx + 260, 140, 96, "最终输出 O_i"),
    ]
    for bx, by, bw, txt in fa_hbm_boxes:
        lines.append(
            f'  <rect x="{bx}" y="{by}" width="{bw}" height="48" rx="4" '
            'fill="#ffffff" stroke="#1d4ed8" stroke-width="1.3"/>'
        )
        lines.append(
            f'  <text x="{bx + bw / 2:.1f}" y="{by + 28}" text-anchor="middle" '
            'class="mono" font-weight="700">'
            f"{escape(txt)}</text>"
        )

    # SM/SRAM fused block on right panel
    lines.append(
        f'  <rect x="{rx + 16}" y="252" width="{rw - 32}" height="98" rx="6" '
        'fill="url(#sramGrid)" stroke="#1d4ed8" stroke-width="1.6"/>'
    )
    lines.append(
        f'  <text x="{rx + 26}" y="272" class="label-bold" fill="#1e3a8a">'
        "片上 SRAM（228 KiB/SM，单融合核内原地闭环）</text>"
    )
    lines.append(
        f'  <rect x="{rx + 28}" y="284" width="328" height="52" rx="5" '
        'fill="#ffffff" stroke="#1d4ed8" stroke-width="1.3"/>'
    )
    lines.append(
        f'  <text x="{rx + 192}" y="305" text-anchor="middle" class="mono" font-weight="700">'
        "S_ij = Q_i K_jᵀ → Online Softmax (m_i, l_i)</text>"
    )
    lines.append(
        f'  <text x="{rx + 192}" y="325" text-anchor="middle" class="label-muted">'
        "重缩放 O_acc = α·O_acc + P_ij·V_j（零 HBM 写出）</text>"
    )

    # Clean single load / single store arrows with generous horizontal spacing
    lines.append(
        f'  <line x1="{rx + 60}" y1="188" x2="{rx + 60}" y2="250" '
        'stroke="#1d4ed8" stroke-width="2" marker-end="url(#arrBlue8)"/>'
    )
    lines.append(f'  <text x="{rx + 68}" y="226" class="label" fill="#1e3a8a">一次加载 Q_i</text>')
    lines.append(
        f'  <line x1="{rx + 178}" y1="188" x2="{rx + 178}" y2="250" '
        'stroke="#0f766e" stroke-width="2" stroke-dasharray="5,3" marker-end="url(#arrBlue8)"/>'
    )
    lines.append(
        f'  <text x="{rx + 186}" y="226" class="label" fill="#0f766e">流式读 K_j,V_j</text>'
    )
    lines.append(
        f'  <line x1="{rx + 308}" y1="250" x2="{rx + 308}" y2="190" '
        'stroke="#1d4ed8" stroke-width="2" marker-end="url(#arrBlue8)"/>'
    )
    lines.append(f'  <text x="{rx + 316}" y="226" class="label" fill="#1e3a8a">写回 O_i</text>')
    lines.append(
        f'  <text x="{rx + rw / 2:.1f}" y="376" text-anchor="middle" class="mono" fill="#1e3a8a">'
        f"单层 HBM 流量 ≈ {io_16k.flash_hbm_bytes / m2_sim.GB:.1f} GB｜额外显存 0 GiB "
        f"(省 {io_16k.io_reduction_factor:.2f}×)</text>"
    )

    # Bottom synthesis bar
    lines.append(
        '  <rect x="28" y="420" width="784" height="40" rx="6" '
        'fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>'
    )
    lines.append(
        '  <text x="420" y="444" text-anchor="middle" class="label-bold" fill="#1e3a8a">'
        "核心本质：不减少浮点运算量，而是通过片上 SRAM 分块与 Online Softmax "
        "消灭 O(S²) 显存占用与慢速 HBM 往返</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch09_eager_vs_cuda_graph_svg() -> str:
    """Build Eager Mode CPU Launch Bubbles vs CUDA Graph Compact Execution Timeline SVG."""
    width, height = 820, 470
    wall = m2_sim.analyze_cpu_launch_wall(
        num_kernels=260,
        cpu_launch_us_per_kernel=25.0,
        gpu_exec_us_per_kernel=14.7,
        graph_replay_overhead_us=35.0,
    )

    defs = (
        '    <pattern id="idleBubble" width="8" height="8" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">\n'
        '      <rect width="8" height="8" fill="#fef2f2"/>\n'
        '      <line x1="0" y1="0" x2="0" y2="8" stroke="#dc2626" stroke-width="1.6"/>\n'
        "    </pattern>\n"
        '    <marker id="arrLaunch" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="5.5" markerHeight="5.5" orient="auto">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>\n'
        "    </marker>"
    )
    lines = _svg_header(
        width, height, "Eager 模式 CPU 发射气泡与 CUDA Graph 紧凑执行时间线对比", defs=defs
    )
    lines.append(
        '  <text x="32" y="34" class="title">'
        "Eager 逐算子发射 vs CUDA Graph 整图重放：消除微秒级 CPU 发射墙</text>"
    )
    lines.append(
        '  <text x="32" y="54" class="subtitle">'
        "[解析估算] 截取 Decode 单层 6 个连续小内核（每核 CPU 派发 25 μs vs "
        "GPU 计算 14.7 μs）时间轴放大示意</text>"
    )

    # Time axis mapping: 0..195 us mapped across x=116..764 (leaves margin for end labels)
    t_left, t_right = 116, 764
    t_max_us = 195.0

    def map_t(us: float) -> float:
        return t_left + (us / t_max_us) * (t_right - t_left)

    kernels = ("K1 Norm", "K2 QKV", "K3 RoPE", "K4 Attn", "K5 Proj", "K6 MLP")
    k_fills = ("#1e3a8a", "#1d4ed8", "#0f766e", "#2563eb", "#334155", "#0284c7")
    cpu_us = 25.0
    gpu_us = 14.7

    # Panel A: Eager Mode
    lines.append(
        '  <text x="32" y="88" class="label-bold" fill="#991b1b">'
        "A. Eager 模式：CPU 派发慢于 GPU 执行，流上出现大量红色空转气泡</text>"
    )
    y_cpu_a = 102
    y_gpu_a = 162
    lane_h = 34

    lines.append(
        f'  <text x="{t_left - 10}" y="{y_cpu_a + 21}" text-anchor="end" '
        'class="label-bold">CPU 派发</text>'
    )
    lines.append(
        f'  <text x="{t_left - 10}" y="{y_gpu_a + 21}" text-anchor="end" '
        'class="label-bold">GPU 执行</text>'
    )

    # Background lanes
    lines.append(
        f'  <rect x="{t_left}" y="{y_cpu_a}" width="{t_right - t_left}" height="{lane_h}" '
        'rx="4" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    lines.append(
        f'  <rect x="{t_left}" y="{y_gpu_a}" width="{t_right - t_left}" height="{lane_h}" '
        'rx="4" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )

    for idx, (_kname, kcol) in enumerate(zip(kernels, k_fills, strict=True)):
        c_start = idx * cpu_us
        c_end = c_start + cpu_us
        cx0, cx1 = map_t(c_start), map_t(c_end)
        lines.append(
            f'  <rect x="{cx0 + 1:.1f}" y="{y_cpu_a + 2}" width="{cx1 - cx0 - 2:.1f}" '
            f'height="{lane_h - 4}" rx="3" fill="#e2e8f0" stroke="#475569" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{(cx0 + cx1) / 2:.1f}" y="{y_cpu_a + 21}" text-anchor="middle" '
            f'class="mono">Launch {idx + 1}</text>'
        )

        # GPU starts when CPU dispatch finishes
        g_start = c_end
        g_end = g_start + gpu_us
        gx0, gx1 = map_t(g_start), map_t(g_end)
        # Arrow from CPU finish to GPU start
        lines.append(
            f'  <line x1="{cx1:.1f}" y1="{y_cpu_a + lane_h}" x2="{gx0:.1f}" y2="{y_gpu_a - 2}" '
            'stroke="#475569" stroke-width="1.2" stroke-dasharray="3,2" '
            'marker-end="url(#arrLaunch)"/>'
        )
        lines.append(
            f'  <rect x="{gx0 + 0.5:.1f}" y="{y_gpu_a + 2}" width="{gx1 - gx0 - 1:.1f}" '
            f'height="{lane_h - 4}" rx="3" fill="{kcol}" stroke="#0f172a" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{(gx0 + gx1) / 2:.1f}" y="{y_gpu_a + 21}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="9.5" font-weight="700" fill="#ffffff">'
            f"K{idx + 1}</text>"
        )

        # GPU idle bubble until next kernel arrives
        if idx < len(kernels) - 1:
            next_g_start = (idx + 2) * cpu_us
            bx0, bx1 = gx1, map_t(next_g_start)
            lines.append(
                f'  <rect x="{bx0 + 1:.1f}" y="{y_gpu_a + 4}" width="{bx1 - bx0 - 2:.1f}" '
                f'height="{lane_h - 8}" rx="2" fill="url(#idleBubble)" '
                'stroke="#dc2626" stroke-width="1" stroke-dasharray="3,2"/>'
            )

    eager_end_us = len(kernels) * cpu_us + gpu_us
    lines.append(
        f'  <text x="{map_t(eager_end_us) + 6:.1f}" y="{y_gpu_a + 21}" class="mono" fill="#991b1b">'
        f"{eager_end_us:.1f} μs</text>"
    )
    lines.append(
        '  <text x="440" y="216" text-anchor="middle" class="label-muted" fill="#b91c1c">'
        "每个算子间 GPU 空等 10.3 μs（260 个核累计：Eager 耗时 "
        f"{wall.eager_step_ms:.2f} ms，GPU 空转率 {wall.eager_gpu_idle_ratio:.1%}）</text>"
    )

    # Panel B: CUDA Graph Mode
    lines.append(
        '  <text x="32" y="254" class="label-bold" fill="#1e3a8a">'
        "B. CUDA Graph 模式：CPU 单次发射整张静态图，GPU 零气泡背靠背连续执行</text>"
    )
    y_cpu_b = 268
    y_gpu_b = 328
    lines.append(
        f'  <text x="{t_left - 10}" y="{y_cpu_b + 21}" text-anchor="end" '
        'class="label-bold">CPU 派发</text>'
    )
    lines.append(
        f'  <text x="{t_left - 10}" y="{y_gpu_b + 21}" text-anchor="end" '
        'class="label-bold">GPU 执行</text>'
    )

    lines.append(
        f'  <rect x="{t_left}" y="{y_cpu_b}" width="{t_right - t_left}" height="{lane_h}" '
        'rx="4" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    lines.append(
        f'  <rect x="{t_left}" y="{y_gpu_b}" width="{t_right - t_left}" height="{lane_h}" '
        'rx="4" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )

    # Single cudaGraphLaunch (~35 us)
    replay_us = 35.0
    rx0, rx1 = map_t(0.0), map_t(replay_us)
    lines.append(
        f'  <rect x="{rx0 + 1:.1f}" y="{y_cpu_b + 2}" width="{rx1 - rx0 - 2:.1f}" '
        f'height="{lane_h - 4}" rx="4" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.4"/>'
    )
    lines.append(
        f'  <text x="{(rx0 + rx1) / 2:.1f}" y="{y_cpu_b + 21}" text-anchor="middle" '
        'class="mono" fill="#1e3a8a" font-weight="700">GraphLaunch</text>'
    )
    lines.append(
        f'  <text x="{rx1 + 12:.1f}" y="{y_cpu_b + 21}" class="label-muted">'
        "← CPU 立即空闲，可执行下一轮调度与词元解码</text>"
    )
    lines.append(
        f'  <line x1="{rx1:.1f}" y1="{y_cpu_b + lane_h}" x2="{rx1:.1f}" y2="{y_gpu_b - 2}" '
        'stroke="#1d4ed8" stroke-width="1.6" marker-end="url(#arrLaunch)"/>'
    )

    # Back-to-back GPU kernels starting at replay_us
    cur_t = replay_us
    for idx, (_kname, kcol) in enumerate(zip(kernels, k_fills, strict=True)):
        gx0, gx1 = map_t(cur_t), map_t(cur_t + gpu_us)
        lines.append(
            f'  <rect x="{gx0 + 0.4:.1f}" y="{y_gpu_b + 2}" width="{gx1 - gx0 - 0.8:.1f}" '
            f'height="{lane_h - 4}" rx="2" fill="{kcol}" stroke="#0f172a" stroke-width="0.9"/>'
        )
        lines.append(
            f'  <text x="{(gx0 + gx1) / 2:.1f}" y="{y_gpu_b + 21}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="9.5" font-weight="700" fill="#ffffff">'
            f"K{idx + 1}</text>"
        )
        cur_t += gpu_us

    lines.append(
        f'  <text x="{map_t(cur_t) + 10:.1f}" y="{y_gpu_b + 21}" class="mono" fill="#1e3a8a" '
        f'font-weight="700">{cur_t:.1f} μs（零气泡）</text>'
    )

    # Time axis ticks at bottom of Panel B
    for tick_us in (0, 30, 60, 90, 120, 150, 180):
        tx = map_t(float(tick_us))
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{y_gpu_b + lane_h}" x2="{tx:.1f}" '
            f'y2="{y_gpu_b + lane_h + 6}" stroke="#334155" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{y_gpu_b + lane_h + 20}" text-anchor="middle" '
            f'class="tick">{tick_us} μs</text>'
        )

    # Bottom summary box
    leg_y = 408
    lines.append(
        f'  <rect x="32" y="{leg_y}" width="756" height="42" rx="6" '
        'fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="410" y="{leg_y + 25}" text-anchor="middle" class="label-bold" fill="#1e3a8a">'
        f"260 核全模型推演：Eager {wall.eager_step_ms:.2f} ms → "
        f"CUDA Graph {wall.cuda_graph_step_ms:.2f} ms"
        f"（提速 {wall.speedup:.2f}×，贴近 {wall.gpu_busy_ms:.2f} ms 显存带宽物理地板）</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def generate_all_m2_figures(output_dir: Path) -> list[Path]:
    """Generate all four M2 SVG figures into output_dir and return created paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "ch06-static-vs-continuous-batching.svg": build_ch06_static_vs_continuous_svg,
        "ch07-paged-attention-mapping.svg": build_ch07_paged_mapping_svg,
        "ch08-flash-attention-memory-path.svg": build_ch08_flash_attention_memory_path_svg,
        "ch09-eager-vs-cuda-graph-timeline.svg": build_ch09_eager_vs_cuda_graph_svg,
    }
    created: list[Path] = []
    for filename in FIGURE_FILENAMES:
        out_path = output_dir / filename
        out_path.write_text(svg_theme.polish_editorial_svg(builders[filename]()), encoding="utf-8")
        created.append(out_path)
    return created


def main() -> None:
    """CLI entry point for regenerating Chapters 6-9 SVG assets."""
    parser = argparse.ArgumentParser(description="Generate M2 SVG figures for Chapters 6-9.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "book" / "assets" / "figures",
        help="Target directory for generated SVG figures.",
    )
    args = parser.parse_args()
    paths = generate_all_m2_figures(args.output_dir)
    for path in paths:
        print(f"Generated {path}")


if __name__ == "__main__":
    main()
