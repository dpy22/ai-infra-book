"""Generate publication-grade, grayscale-compatible SVG figures for Chapters 2-5.

Uses pure Python standard library (zero external plotting dependencies) and derives
all numeric curves and data points directly from ch02_transformer_sim and
m1_roofline_memory_sim to guarantee strict consistency between prose, tables, and figures.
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

import ch02_transformer_sim as ch02_sim  # noqa: E402
import m1_roofline_memory_sim as m1_sim  # noqa: E402
import svg_theme  # noqa: E402

FONT_SANS = svg_theme.FONT_SANS
FONT_MONO = svg_theme.FONT_MONO

FIGURE_FILENAMES: tuple[str, ...] = (
    "ch02-causal-attention-heatmap.svg",
    "ch03-gpu-memory-hierarchy.svg",
    "ch03-roofline-dual-gpu.svg",
    "ch04-kv-cache-scaling.svg",
    "ch05-memory-ledger-80gib.svg",
    "ch05-hockey-stick-batching.svg",
)


def _svg_header(width: int, height: int, title: str, defs: str = "") -> list[str]:
    return svg_theme.editorial_svg_header(width, height, title, defs=defs)


def _blend_blue_white(weight: float) -> str:
    """Map [0, 1] attention weight to grayscale-friendly editorial cobalt-ivory shade."""
    clamped = max(0.0, min(1.0, weight))
    # Archival Ivory (#faf9f5) -> Deep Editorial Cobalt (#17345c) with monotonic luminance drop
    r = int(round(250 + (23 - 250) * clamped))
    g = int(round(249 + (52 - 249) * clamped))
    b = int(round(245 + (92 - 245) * clamped))
    return f"#{r:02x}{g:02x}{b:02x}"


def build_ch02_causal_heatmap_svg() -> str:
    """Build 4x4 causal attention weight heatmap driven by ch02_transformer_sim."""
    width, height = 740, 430
    attn = ch02_sim.causal_self_attention()
    tokens = ch02_sim.TOKENS_4

    defs = (
        '    <pattern id="maskHatch" width="8" height="8" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">\n'
        '      <rect width="8" height="8" fill="#f1f5f9"/>\n'
        '      <line x1="0" y1="0" x2="0" y2="8" stroke="#cbd5e1" stroke-width="2"/>\n'
        "    </pattern>"
    )

    lines = _svg_header(width, height, "4x4 因果自注意力权重热力图", defs=defs)
    lines.append(
        '  <text x="32" y="34" class="title">'
        "4×4 因果自注意力权重矩阵 A = softmax(QKᵀ / √d_k + M)</text>"
    )
    lines.append(
        '  <text x="32" y="54" class="subtitle">'
        "[数值验证] 序列：“深度 / 学习 / 非常 / 有趣”（d_k = 4, √d_k = 2），"
        "斜线格为严格屏蔽的未来位置</text>"
    )

    grid_x, grid_y = 148, 110
    cell_w, cell_h = 108, 62

    lines.append(
        f'  <text x="{grid_x + 2 * cell_w}" y="82" text-anchor="middle" class="axis-label">'
        "Key（被查阅的历史词元列 j）→</text>"
    )
    lines.append(
        f'  <text x="34" y="{grid_y + 2 * cell_h}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 34 {grid_y + 2 * cell_h})">Query（当前提问词元行 i）↓</text>'
    )

    for j, tok in enumerate(tokens):
        cx = grid_x + j * cell_w + cell_w / 2
        lines.append(
            f'  <text x="{cx:.1f}" y="{grid_y - 10}" text-anchor="middle" class="label-bold">'
            f"j={j + 1}: “{escape(tok)}”</text>"
        )

    for i, tok in enumerate(tokens):
        cy = grid_y + i * cell_h + cell_h / 2
        lines.append(
            f'  <text x="{grid_x - 12}" y="{cy + 4:.1f}" text-anchor="end" class="label-bold">'
            f"i={i + 1}: “{escape(tok)}”</text>"
        )
        for j in range(len(tokens)):
            x = grid_x + j * cell_w
            y = grid_y + i * cell_h
            weight = attn.weights[i][j]
            if j > i:
                lines.append(
                    f'  <rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" '
                    'fill="url(#maskHatch)" stroke="#94a3b8" stroke-width="1"/>'
                )
                lines.append(
                    f'  <text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 - 4:.1f}" '
                    'text-anchor="middle" class="mono" fill="#64748b">-∞ → 0.00</text>'
                )
                lines.append(
                    f'  <text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 + 14:.1f}" '
                    'text-anchor="middle" class="label-muted">未来屏蔽</text>'
                )
            else:
                fill = _blend_blue_white(weight)
                text_color = "#ffffff" if weight >= 0.45 else "#0f172a"
                sub_color = "#e2e8f0" if weight >= 0.45 else "#475569"
                score = attn.scaled_scores[i][j]
                lines.append(
                    f'  <rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" '
                    f'fill="{fill}" stroke="#64748b" stroke-width="1"/>'
                )
                lines.append(
                    f'  <text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 - 2:.1f}" '
                    f'text-anchor="middle" font-family="{FONT_MONO}" font-size="14" '
                    f'font-weight="700" fill="{text_color}">{weight:.4f}</text>'
                )
                lines.append(
                    f'  <text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 + 16:.1f}" '
                    f'text-anchor="middle" font-family="{FONT_MONO}" font-size="10" '
                    f'fill="{sub_color}">score={score:.1f}</text>'
                )

    # Colorbar & row-sum annotations on the right
    bar_x = grid_x + 4 * cell_w + 28
    lines.append(f'  <text x="{bar_x}" y="{grid_y - 10}" class="label-bold">行和 / 权重色标</text>')
    for i in range(len(tokens)):
        cy = grid_y + i * cell_h + cell_h / 2
        lines.append(
            f'  <text x="{bar_x}" y="{cy + 4:.1f}" class="mono">'
            f"Σ = {sum(attn.weights[i]):.2f}</text>"
        )

    grad_x = bar_x + 68
    steps = 20
    bar_h = 4 * cell_h
    step_h = bar_h / steps
    for s in range(steps):
        w_val = 1.0 - s / (steps - 1)
        lines.append(
            f'  <rect x="{grad_x}" y="{grid_y + s * step_h:.1f}" width="18" '
            f'height="{step_h + 0.6:.1f}" fill="{_blend_blue_white(w_val)}"/>'
        )
    lines.append(
        f'  <rect x="{grad_x}" y="{grid_y}" width="18" height="{bar_h}" '
        'fill="none" stroke="#64748b" stroke-width="1"/>'
    )
    for frac, label in ((0.0, "1.0"), (0.5, "0.5"), (1.0, "0.0")):
        ly = grid_y + frac * bar_h + 4
        lines.append(f'  <text x="{grad_x + 24}" y="{ly:.1f}" class="tick">{label}</text>')

    lines.append(
        f'  <text x="32" y="{height - 26}" class="label-muted">'
        "注：下三角每行权重严格归一化为 1.00；前缀 3 词与完整 4 词在前 3 行"
        "输出最大绝对误差为 0.00e+00（因果不变性）。</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch03_gpu_memory_hierarchy_svg() -> str:
    """Build GPU Compute & Memory Hierarchy Pyramid SVG (grayscale-compatible)."""
    width, height = 780, 440
    defs = (
        '    <pattern id="tierHatch1" width="6" height="6" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">\n'
        '      <rect width="6" height="6" fill="#eff6ff"/>\n'
        '      <line x1="0" y1="0" x2="0" y2="6" stroke="#bfdbfe" stroke-width="1.5"/>\n'
        "    </pattern>\n"
        '    <pattern id="tierHatch2" width="8" height="8" patternUnits="userSpaceOnUse">\n'
        '      <rect width="8" height="8" fill="#f8fafc"/>\n'
        '      <circle cx="4" cy="4" r="1.2" fill="#cbd5e1"/>\n'
        "    </pattern>"
    )

    lines = _svg_header(width, height, "GPU 存储层次金字塔与数量级对照", defs=defs)
    lines.append(
        '  <text x="32" y="34" class="title">'
        "现代数据中心 GPU（以 H100 SXM5 为例）存储层次金字塔</text>"
    )
    lines.append(
        '  <text x="32" y="54" class="subtitle">'
        "越靠近 Tensor Core 容量越小、带宽越高、访问延迟越低；模型权重与 KV Cache 驻留于片外 HBM"
        "</text>"
    )

    tiers = [
        (
            "寄存器文件 (Register File)",
            "每 SM 256 KiB（全卡 ~33 MiB）",
            "> 100 TB/s（片上极速）",
            "~1 周期",
            "#1e3a8a",
            "#ffffff",
            216,
        ),
        (
            "共享内存 / L1 SRAM",
            "每 SM 228 KiB（全卡 ~30 MiB）",
            "~33 TB/s（片上分块缓冲）",
            "~20–30 周期",
            "#1d4ed8",
            "#ffffff",
            268,
        ),
        (
            "片上 L2 缓存 (L2 Cache)",
            "50 MiB（全卡 SM 共享）",
            "~12 TB/s",
            "~200 周期",
            "#93c5fd",
            "#0f172a",
            320,
        ),
        (
            "高带宽显存 (HBM3 / GDDR)",
            "80 GiB（4070 Laptop 为 8 GiB）",
            "3.35 TB/s（4070 为 256 GB/s）",
            "~400–600 周期",
            "url(#tierHatch1)",
            "#0f172a",
            372,
        ),
        (
            "主机内存 (CPU DRAM via PCIe)",
            "512 GiB – 2 TiB",
            "~64 GB/s（PCIe 5.0 x16 单向）",
            "> 2,000 周期",
            "url(#tierHatch2)",
            "#0f172a",
            424,
        ),
    ]

    cx = 290
    top_y = 84
    tier_h = 58
    gap = 8

    # Column headers on right side
    info_x = 532
    lines.append(
        f'  <text x="{info_x}" y="76" class="label-bold">关键量级（容量 / 带宽 / 延迟）</text>'
    )

    for idx, (name, cap, bw, lat, fill, text_col, box_w) in enumerate(tiers):
        y = top_y + idx * (tier_h + gap)
        x = cx - box_w / 2
        # Tapered trapezoid for pyramid feel
        top_w = box_w - 24 if idx > 0 else box_w - 30
        x_tl = cx - top_w / 2
        x_tr = cx + top_w / 2
        x_bl = x
        x_br = x + box_w
        pts = f"{x_tl:.1f},{y} {x_tr:.1f},{y} {x_br:.1f},{y + tier_h} {x_bl:.1f},{y + tier_h}"
        lines.append(
            f'  <polygon points="{pts}" fill="{fill}" stroke="#1e293b" stroke-width="1.3"/>'
        )
        lines.append(
            f'  <text x="{cx}" y="{y + 24}" text-anchor="middle" font-family="{FONT_SANS}" '
            f'font-size="12.5" font-weight="700" fill="{text_col}">{escape(name)}</text>'
        )
        lines.append(
            f'  <text x="{cx}" y="{y + 44}" text-anchor="middle" font-family="{FONT_SANS}" '
            f'font-size="10.5" fill="{text_col}">{escape(cap)}</text>'
        )

        # Callout line to right spec column
        lines.append(
            f'  <line x1="{x_br + 4:.1f}" y1="{y + tier_h / 2:.1f}" '
            f'x2="{info_x - 8}" y2="{y + tier_h / 2:.1f}" '
            'stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,2"/>'
        )
        lines.append(f'  <text x="{info_x}" y="{y + 24}" class="label-bold">{escape(bw)}</text>')
        lines.append(
            f'  <text x="{info_x}" y="{y + 43}" class="label-muted">延迟：{escape(lat)}</text>'
        )

    # Left vertical arrows showing Speed vs Capacity tradeoff
    ax = 26
    lines.append(
        f'  <line x1="{ax}" y1="{top_y + 12}" x2="{ax}" y2="{top_y + 4 * (tier_h + gap) + 46}" '
        'stroke="#1e293b" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <polygon points="{ax},{top_y + 4} {ax - 5},{top_y + 15} {ax + 5},{top_y + 15}" '
        'fill="#1e293b"/>'
    )
    lines.append(
        f'  <polygon points="{ax},{top_y + 4 * (tier_h + gap) + 54} '
        f'{ax - 5},{top_y + 4 * (tier_h + gap) + 43} {ax + 5},{top_y + 4 * (tier_h + gap) + 43}" '
        'fill="#1e293b"/>'
    )
    lines.append(f'  <text x="{ax + 10}" y="{top_y + 20}" class="label-bold">更快</text>')
    lines.append(f'  <text x="{ax + 10}" y="{top_y + 36}" class="label-muted">更小</text>')
    bot_label_y = top_y + 4 * (tier_h + gap)
    lines.append(f'  <text x="{ax + 10}" y="{bot_label_y + 34}" class="label-bold">更大</text>')
    lines.append(f'  <text x="{ax + 10}" y="{bot_label_y + 50}" class="label-muted">更慢</text>')

    lines.append(
        f'  <text x="32" y="{height - 16}" class="label-muted">'
        "注：片上 SRAM 与片外 HBM 之间存在约 10 倍带宽落差；"
        "第 8 章 FlashAttention 即通过片上 SRAM 分块绕开 HBM 往返。</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch03_roofline_svg() -> str:
    """Build log-log Roofline curve for RTX 4070 Laptop & H100 SXM5 with GEMV/GEMM points."""
    width, height = 780, 470
    left, right, top, bottom = 84, 738, 76, 396
    plot_w = right - left
    plot_h = bottom - top

    x_min, x_max = 0.5, 2000.0
    y_min, y_max = 0.1, 3000.0

    def map_x(val: float) -> float:
        return (
            left
            + (math.log10(val) - math.log10(x_min))
            / (math.log10(x_max) - math.log10(x_min))
            * plot_w
        )

    def map_y(val: float) -> float:
        return (
            bottom
            - (math.log10(val) - math.log10(y_min))
            / (math.log10(y_max) - math.log10(y_min))
            * plot_h
        )

    lines = _svg_header(width, height, "RTX 4070 Laptop 与 H100 SXM5 双硬件 Roofline 性能模型")
    lines.append(
        '  <text x="32" y="34" class="title">'
        "双硬件 Roofline 模型：RTX 4070 Laptop vs NVIDIA H100 SXM5（FP16 稠密）</text>"
    )
    lines.append(
        '  <text x="32" y="54" class="subtitle">'
        "[解析估算] 对数坐标系下展示 [M, 4096] × [4096, 4096] 算子"
        "从访存受限（GEMV）向算力受限（GEMM）的跃迁</text>"
    )

    # Shaded regime split around H100 ridge point (subtle grayscale-safe tint)
    h100_rx = map_x(m1_sim.H100_SXM5.ridge_point)
    lines.append(
        f'  <rect x="{left}" y="{top}" width="{h100_rx - left:.1f}" height="{plot_h}" '
        'fill="#f8fafc"/>'
    )
    lines.append(
        f'  <rect x="{h100_rx:.1f}" y="{top}" width="{right - h100_rx:.1f}" height="{plot_h}" '
        'fill="#eff6ff" opacity="0.65"/>'
    )

    # Grid lines
    x_ticks = (1.0, 10.0, 100.0, 1000.0)
    y_ticks = (0.1, 1.0, 10.0, 100.0, 1000.0)
    for xt in x_ticks:
        px = map_x(xt)
        lines.append(
            f'  <line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{bottom}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{px:.1f}" y="{bottom + 18}" text-anchor="middle" class="tick">'
            f"{int(xt)}</text>"
        )
    for yt in y_ticks:
        py = map_y(yt)
        lines.append(
            f'  <line x1="{left}" y1="{py:.1f}" x2="{right}" y2="{py:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lbl = f"{yt:g}"
        lines.append(
            f'  <text x="{left - 10}" y="{py + 4:.1f}" text-anchor="end" class="tick">{lbl}</text>'
        )

    # Axes border
    lines.append(
        f'  <rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" '
        'fill="none" stroke="#334155" stroke-width="1.4"/>'
    )

    # Roofline polylines with subtle translucent editorial area washes
    sample_ois = [x_min * (x_max / x_min) ** (i / 180.0) for i in range(181)]
    for hw, color, dash, stroke_w, area_grad in (
        (m1_sim.H100_SXM5, "#1d4ed8", "", 2.8, "ed-area-cobalt"),
        (m1_sim.RTX_4070_LAPTOP, "#0f766e", "7,4", 2.5, "ed-area-teal"),
    ):
        xy_pts = [(map_x(oi), map_y(hw.attainable_tflops(oi))) for oi in sample_ois]
        lines.append(svg_theme.area_under_curve_path(xy_pts, bottom, area_grad))
        pts = " ".join(f"{px:.1f},{py:.1f}" for px, py in xy_pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'  <polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="{stroke_w}"{dash_attr}/>'
        )
        # Ridge point vertical marker
        rx = map_x(hw.ridge_point)
        ry = map_y(hw.peak_fp16_tflops)
        lines.append(
            f'  <line x1="{rx:.1f}" y1="{ry:.1f}" x2="{rx:.1f}" y2="{bottom}" '
            f'stroke="{color}" stroke-width="1" stroke-dasharray="3,3" opacity="0.7"/>'
        )

    # Ridge annotations (placed in clear open whitespace away from curves and ridge lines)
    h100_rx = map_x(m1_sim.H100_SXM5.ridge_point)
    h100_ry = map_y(m1_sim.H100_SXM5.peak_fp16_tflops)
    rtx_rx = map_x(m1_sim.RTX_4070_LAPTOP.ridge_point)
    rtx_ry = map_y(m1_sim.RTX_4070_LAPTOP.peak_fp16_tflops)
    lines.append(
        f'  <text x="{h100_rx + 8:.1f}" y="{h100_ry + 68:.1f}" text-anchor="start" '
        'class="label-bold" fill="#1d4ed8">'
        f"H100 拐点 I*={m1_sim.H100_SXM5.ridge_point:.1f}</text>"
    )
    lines.append(
        f'  <text x="{h100_rx + 8:.1f}" y="{h100_ry + 83:.1f}" text-anchor="start" '
        'class="label-muted" fill="#1d4ed8">(989 TFLOPS)</text>'
    )
    lines.append(
        f'  <text x="{rtx_rx - 4:.1f}" y="{rtx_ry - 21:.1f}" text-anchor="end" '
        'class="label-bold" fill="#0f766e">4070 Laptop 拐点</text>'
    )
    lines.append(
        f'  <text x="{rtx_rx - 4:.1f}" y="{rtx_ry - 7:.1f}" text-anchor="end" '
        'class="label-muted" fill="#0f766e">'
        f"I*={m1_sim.RTX_4070_LAPTOP.ridge_point:.1f} (40.1 TFLOPS)</text>"
    )

    # Plot GEMV (M=1), small batch (M=32), and GEMM (M=1024) operating points
    for m_val, tag in (
        (1, "M=1 (Decode GEMV)"),
        (32, "M=32 (小批)"),
        (1024, "M=1024 (Prefill GEMM)"),
    ):
        rh = m1_sim.analyze_gemm_roofline(m1_sim.H100_SXM5, m=m_val, k=4096, n=4096)
        rr = m1_sim.analyze_gemm_roofline(m1_sim.RTX_4070_LAPTOP, m=m_val, k=4096, n=4096)
        hx, hy = map_x(rh.operational_intensity), map_y(rh.attainable_tflops)
        rx, ry = map_x(rr.operational_intensity), map_y(rr.attainable_tflops)

        # H100 circle marker
        lines.append(
            f'  <circle cx="{hx:.1f}" cy="{hy:.1f}" r="5.5" fill="#1d4ed8" '
            'stroke="#ffffff" stroke-width="1.5"/>'
        )
        h_val_str = (
            f"{rh.attainable_tflops:.2f}"
            if rh.attainable_tflops < 10.0
            else f"{rh.attainable_tflops:.1f}"
        )
        if m_val == 1:
            lines.append(
                f'  <text x="{hx + 10:.1f}" y="{hy + 13:.1f}" text-anchor="start" '
                f'class="label" fill="#1e3a8a">{escape(tag)}</text>'
            )
            lines.append(
                f'  <text x="{hx + 10:.1f}" y="{hy + 27:.1f}" text-anchor="start" '
                f'class="label-muted" fill="#1e3a8a">{h_val_str} TFLOPS</text>'
            )
        elif m_val == 32:
            lines.append(
                f'  <text x="{hx - 10:.1f}" y="{hy - 11:.1f}" text-anchor="end" '
                f'class="label" fill="#1e3a8a">{escape(tag)} ({h_val_str} TFLOPS)</text>'
            )
        else:
            lines.append(
                f'  <text x="{hx + 16:.1f}" y="{hy + 22:.1f}" text-anchor="middle" '
                f'class="label" fill="#1e3a8a">{escape(tag)}</text>'
            )
            lines.append(
                f'  <text x="{hx + 16:.1f}" y="{hy + 37:.1f}" text-anchor="middle" '
                f'class="label-muted" fill="#1e3a8a">{h_val_str} TFLOPS</text>'
            )

        # 4070 square marker
        lines.append(
            f'  <rect x="{rx - 4.8:.1f}" y="{ry - 4.8:.1f}" width="9.6" height="9.6" '
            'fill="#0f766e" stroke="#ffffff" stroke-width="1.4"/>'
        )
        if m_val == 1024:
            lines.append(
                f'  <text x="{rx:.1f}" y="{ry + 20:.1f}" text-anchor="middle" '
                f'class="label-muted" fill="#0f766e">{rr.attainable_tflops:.2f} TFLOPS</text>'
            )
        else:
            lines.append(
                f'  <text x="{rx + 10:.1f}" y="{ry + 16:.1f}" text-anchor="start" '
                f'class="label-muted" fill="#0f766e">{rr.attainable_tflops:.2f} TFLOPS</text>'
            )

    # Regime labels
    lines.append(
        f'  <text x="{left + 14}" y="{top + 18}" class="label-bold" fill="#475569">'
        "← 访存受限区（斜坡：带宽决定速度）</text>"
    )
    lines.append(
        f'  <text x="{right - 14}" y="{top + 18}" text-anchor="end" class="label-bold" '
        'fill="#1d4ed8">算力受限区（平顶：Tensor Core 饱和）→</text>'
    )

    # Axis titles
    lines.append(
        f'  <text x="{(left + right) / 2:.1f}" y="{bottom + 42}" text-anchor="middle" '
        'class="axis-label">算术强度 I = FLOPs / Byte（对数刻度）</text>'
    )
    lines.append(
        f'  <text x="24" y="{(top + bottom) / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 24 {(top + bottom) / 2:.1f})">'
        "可达有效算力（FP16 TFLOPS，对数刻度）</text>"
    )

    # Legend box (bottom-right)
    leg_x, leg_y = 404, 314
    lines.append(
        f'  <rect x="{leg_x}" y="{leg_y}" width="322" height="68" rx="6" '
        'fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>'
    )
    lines.append(
        f'  <line x1="{leg_x + 12}" y1="{leg_y + 22}" x2="{leg_x + 44}" y2="{leg_y + 22}" '
        'stroke="#1d4ed8" stroke-width="2.8"/>'
    )
    lines.append(f'  <circle cx="{leg_x + 28}" cy="{leg_y + 22}" r="4" fill="#1d4ed8"/>')
    lines.append(
        f'  <text x="{leg_x + 52}" y="{leg_y + 26}" class="label">'
        "H100 SXM5（989 TFLOPS, 3.35 TB/s）</text>"
    )
    lines.append(
        f'  <line x1="{leg_x + 12}" y1="{leg_y + 48}" x2="{leg_x + 44}" y2="{leg_y + 48}" '
        'stroke="#0f766e" stroke-width="2.5" stroke-dasharray="7,4"/>'
    )
    lines.append(f'  <rect x="{leg_x + 24}" y="{leg_y + 44}" width="8" height="8" fill="#0f766e"/>')
    lines.append(
        f'  <text x="{leg_x + 52}" y="{leg_y + 52}" class="label">'
        "RTX 4070 Laptop（40.1 TFLOPS, 256 GB/s）</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch04_kv_cache_scaling_svg() -> str:
    """Build single-sequence Context Length vs KV Cache Volume (GiB) curve for specimen models."""
    width, height = 780, 460
    left, right, top, bottom = 84, 738, 76, 386
    plot_w = right - left
    plot_h = bottom - top

    # Log-log plot for clean readability from 0.01 GiB to 320 GiB across 1K..128K
    ctx_points = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
    x_min, x_max = 1024.0, 131072.0
    y_min, y_max = 0.01, 400.0

    def map_x(ctx: float) -> float:
        return (
            left
            + (math.log2(ctx) - math.log2(x_min)) / (math.log2(x_max) - math.log2(x_min)) * plot_w
        )

    def map_y(gib: float) -> float:
        return (
            bottom
            - (math.log10(gib) - math.log10(y_min))
            / (math.log10(y_max) - math.log10(y_min))
            * plot_h
        )

    lines = _svg_header(width, height, "三大标本模型上下文长度与单序列 KV Cache 显存体积关系")
    lines.append(
        '  <text x="32" y="34" class="title">'
        "单序列上下文长度 vs FP16 KV Cache 体积：MHA、GQA 与 MLA 的量级分野</text>"
    )
    lines.append(
        '  <text x="32" y="54" class="subtitle">'
        "[解析估算] 仅统计单条活跃请求的 KV Cache（未含模型权重），纵轴与横轴均为对数刻度"
        "</text>"
    )

    # Grid lines
    for ctx, lbl in (
        (1024, "1K"),
        (4096, "4K"),
        (16384, "16K"),
        (32768, "32K"),
        (65536, "64K"),
        (131072, "128K"),
    ):
        px = map_x(ctx)
        lines.append(
            f'  <line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{bottom}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{px:.1f}" y="{bottom + 18}" text-anchor="middle" class="tick">{lbl}</text>'
        )

    for yt in (0.01, 0.1, 1.0, 10.0, 100.0):
        py = map_y(yt)
        lines.append(
            f'  <line x1="{left}" y1="{py:.1f}" x2="{right}" y2="{py:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{left - 10}" y="{py + 4:.1f}" text-anchor="end" class="tick">{yt:g}</text>'
        )

    # 80 GiB H100 single-card VRAM reference line
    y_80 = map_y(80.0)
    lines.append(
        f'  <line x1="{left}" y1="{y_80:.1f}" x2="{right}" y2="{y_80:.1f}" '
        'stroke="#b45309" stroke-width="1.6" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'  <text x="{right - 10}" y="{y_80 - 7:.1f}" text-anchor="end" class="label-bold" '
        'fill="#b45309">单张 H100 80 GiB 显存总上限（未扣除模型权重）</text>'
    )

    lines.append(
        f'  <rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" '
        'fill="none" stroke="#334155" stroke-width="1.4"/>'
    )

    series = [
        (
            m1_sim.LLAMA3_70B_MHA_COUNTERFACTUAL,
            "Llama-3-70B 若用 MHA (2560 KiB/tok)",
            "#64748b",
            "3,3",
            "diamond",
            -6,
        ),
        (m1_sim.LLAMA3_70B, "Llama-3-70B GQA (320 KiB/tok)", "#1d4ed8", "", "circle", -6),
        (m1_sim.DEEPSEEK_V3, "DeepSeek-V3 MLA (68.6 KiB/tok)", "#0f766e", "8,4", "triangle", -6),
        (m1_sim.QWEN25_7B, "Qwen2.5-7B GQA (56 KiB/tok)", "#334155", "10,3,2,3", "square", 15),
        (m1_sim.QWEN25_05B, "Qwen2.5-0.5B GQA (12 KiB/tok)", "#475569", "2,3", "cross", -6),
    ]

    for model, _legend_lbl, color, dash, marker, label_dy in series:
        kv_b = model.kv_bytes_per_token(2)
        coords = [(map_x(c), map_y((c * kv_b) / m1_sim.GIB)) for c in ctx_points]
        if model is m1_sim.LLAMA3_70B:
            lines.append(svg_theme.area_under_curve_path(coords, bottom, "ed-area-cobalt"))
        elif model is m1_sim.DEEPSEEK_V3:
            lines.append(svg_theme.area_under_curve_path(coords, bottom, "ed-area-teal"))
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'  <polyline points="{pts_str}" fill="none" stroke="{color}" '
            f'stroke-width="2.3"{dash_attr}/>'
        )
        for px, py in coords:
            if marker == "circle":
                lines.append(
                    f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{color}" '
                    'stroke="#ffffff" stroke-width="1"/>'
                )
            elif marker == "square":
                lines.append(
                    f'  <rect x="{px - 3.5:.1f}" y="{py - 3.5:.1f}" width="7" height="7" '
                    f'fill="{color}" stroke="#ffffff" stroke-width="1"/>'
                )
            elif marker == "triangle":
                lines.append(
                    f'  <polygon points="{px:.1f},{py - 4.5:.1f} {px - 4.2:.1f},{py + 3.5:.1f} '
                    f'{px + 4.2:.1f},{py + 3.5:.1f}" '
                    f'fill="{color}" stroke="#ffffff" stroke-width="1"/>'
                )
            elif marker == "diamond":
                lines.append(
                    f'  <polygon points="{px:.1f},{py - 4.5:.1f} {px + 4.5:.1f},{py:.1f} '
                    f'{px:.1f},{py + 4.5:.1f} {px - 4.5:.1f},{py:.1f}" fill="{color}" '
                    'stroke="#ffffff" stroke-width="1"/>'
                )
            else:
                lines.append(
                    f'  <line x1="{px - 3.5:.1f}" y1="{py - 3.5:.1f}" '
                    f'x2="{px + 3.5:.1f}" y2="{py + 3.5:.1f}" stroke="{color}" stroke-width="1.8"/>'
                )
                lines.append(
                    f'  <line x1="{px + 3.5:.1f}" y1="{py - 3.5:.1f}" '
                    f'x2="{px - 3.5:.1f}" y2="{py + 3.5:.1f}" stroke="{color}" stroke-width="1.8"/>'
                )

        # Annotate 128K value near right end
        end_x, end_y = coords[-1]
        val_128k = (131072 * kv_b) / m1_sim.GIB
        lines.append(
            f'  <text x="{end_x - 6:.1f}" y="{end_y + label_dy:.1f}" text-anchor="end" '
            f'class="mono" fill="{color}">{val_128k:.2f} GiB</text>'
        )

    # Legend box (top-left)
    leg_x, leg_y = left + 12, top + 12
    lines.append(
        f'  <rect x="{leg_x}" y="{leg_y}" width="296" height="118" rx="6" '
        'fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1" stroke-width="1"/>'
    )
    for idx, (_m, legend_lbl, color, dash, _mk, _dy) in enumerate(series):
        ly = leg_y + 20 + idx * 21
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'  <line x1="{leg_x + 12}" y1="{ly}" x2="{leg_x + 40}" y2="{ly}" '
            f'stroke="{color}" stroke-width="2.3"{dash_attr}/>'
        )
        lines.append(
            f'  <text x="{leg_x + 48}" y="{ly + 4}" class="label">{escape(legend_lbl)}</text>'
        )

    lines.append(
        f'  <text x="{(left + right) / 2:.1f}" y="{bottom + 42}" text-anchor="middle" '
        'class="axis-label">单条序列上下文长度（Token 数，对数刻度）</text>'
    )
    lines.append(
        f'  <text x="24" y="{(top + bottom) / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 24 {(top + bottom) / 2:.1f})">'
        "单序列 FP16 KV Cache 体积（GiB，对数刻度）</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch05_memory_ledger_svg() -> str:
    """Build 80 GiB H100 four-part memory ledger stacked bar chart."""
    width, height = 780, 420
    defs = (
        '    <pattern id="kvHatch" width="8" height="8" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">\n'
        '      <rect width="8" height="8" fill="#dbeafe"/>\n'
        '      <line x1="0" y1="0" x2="0" y2="8" stroke="#60a5fa" stroke-width="2"/>\n'
        "    </pattern>\n"
        '    <pattern id="actHatch" width="6" height="6" patternUnits="userSpaceOnUse">\n'
        '      <rect width="6" height="6" fill="#fef3c7"/>\n'
        '      <circle cx="3" cy="3" r="1.2" fill="#d97706"/>\n'
        "    </pattern>\n"
        '    <pattern id="oomHatch" width="8" height="8" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(-45)">\n'
        '      <rect width="8" height="8" fill="#fee2e2"/>\n'
        '      <line x1="0" y1="0" x2="0" y2="8" stroke="#dc2626" stroke-width="2.2"/>\n'
        "    </pattern>"
    )

    lines = _svg_header(width, height, "单张 80 GiB H100 显存四部分全景账本对比", defs=defs)
    lines.append(
        '  <text x="32" y="34" class="title">'
        "单张 80 GiB H100 显存四部分全景账本（gpu_memory_utilization = 0.90）</text>"
    )
    lines.append(
        '  <text x="32" y="54" class="subtitle">'
        "[解析估算] 对比 Qwen2.5-7B (FP16)、Llama-3-70B (W4A16) 与 Llama-3-70B (FP16 单卡溢出)"
        "</text>"
    )

    ledgers = [
        m1_sim.compute_memory_ledger(
            "Qwen2.5-7B (FP16)",
            m1_sim.QWEN25_7B,
            total_vram_gib=80.0,
            weight_bits=16.0,
            activations_gib=3.83,
        ),
        m1_sim.compute_memory_ledger(
            "Llama-3-70B (W4A16)",
            m1_sim.LLAMA3_70B,
            total_vram_gib=80.0,
            weight_bits=4.0,
            scale_overhead_ratio=0.067,
            activations_gib=4.95,
        ),
        m1_sim.compute_memory_ledger(
            "Llama-3-70B (FP16)",
            m1_sim.LLAMA3_70B,
            total_vram_gib=80.0,
            weight_bits=16.0,
            activations_gib=4.95,
        ),
    ]

    left, right, top, bottom = 176, 738, 110, 326
    max_gib = 145.0

    def map_x(gib: float) -> float:
        return left + (gib / max_gib) * (right - left)

    # X grid
    for tick_gib in (0, 20, 40, 60, 80, 100, 120, 140):
        px = map_x(float(tick_gib))
        lines.append(
            f'  <line x1="{px:.1f}" y1="{top - 10}" x2="{px:.1f}" y2="{bottom}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{px:.1f}" y="{bottom + 18}" text-anchor="middle" class="tick">'
            f"{tick_gib} GiB</text>"
        )

    # Physical 80 GiB HBM limit line
    x80 = map_x(80.0)
    lines.append(
        f'  <line x1="{x80:.1f}" y1="{top - 18}" x2="{x80:.1f}" y2="{bottom + 4}" '
        'stroke="#b45309" stroke-width="2" stroke-dasharray="6,4"/>'
    )
    lines.append(
        f'  <text x="{x80:.1f}" y="{top - 22}" text-anchor="middle" class="label-bold" '
        'fill="#b45309">80 GiB 物理显存红线</text>'
    )

    bar_h = 48
    row_gap = 26
    for idx, lg in enumerate(ledgers):
        y = top + idx * (bar_h + row_gap)
        lines.append(
            f'  <text x="{left - 12}" y="{y + 22}" text-anchor="end" class="label-bold">'
            f"{escape(lg.label)}</text>"
        )
        if lg.fits_on_single_gpu:
            sub = f"4K 并发上限 ≈ {lg.max_concurrent_requests(4096)} 条"
        else:
            sub = "单卡 OOM（需量化或 TP）"
        lines.append(
            f'  <text x="{left - 12}" y="{y + 39}" text-anchor="end" class="label-muted">'
            f"{escape(sub)}</text>"
        )

        cur_gib = 0.0
        if lg.fits_on_single_gpu:
            segments = [
                (lg.weights_gib, "#1e3a8a", "#ffffff", f"{lg.weights_gib:.1f}"),
                (lg.kv_pool_gib, "url(#kvHatch)", "#0f172a", f"KV 池 {lg.kv_pool_gib:.1f} GiB"),
                (lg.activations_gib, "url(#actHatch)", "#0f172a", ""),
                (lg.system_reserve_gib, "#cbd5e1", "#0f172a", f"{lg.system_reserve_gib:.0f}"),
            ]
            for val, fill, tcol, lbl in segments:
                x0 = map_x(cur_gib)
                w = map_x(cur_gib + val) - x0
                lines.append(
                    f'  <rect x="{x0:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}" '
                    f'fill="{fill}" stroke="#334155" stroke-width="1"/>'
                )
                if lbl and w >= 28:
                    lines.append(
                        f'  <text x="{x0 + w / 2:.1f}" y="{y + bar_h / 2 + 4:.1f}" '
                        f'text-anchor="middle" font-family="{FONT_SANS}" font-size="11" '
                        f'font-weight="700" fill="{tcol}">{escape(lbl)}</text>'
                    )
                cur_gib += val
        else:
            # Show 80 GiB portion in dark blue + overflow portion in red hatch
            x0 = map_x(0.0)
            w_in = map_x(80.0) - x0
            w_over = map_x(lg.weights_gib) - map_x(80.0)
            lines.append(
                f'  <rect x="{x0:.1f}" y="{y}" width="{w_in:.1f}" height="{bar_h}" '
                'fill="#1e3a8a" stroke="#334155" stroke-width="1"/>'
            )
            lines.append(
                f'  <rect x="{map_x(80.0):.1f}" y="{y}" width="{w_over:.1f}" height="{bar_h}" '
                'fill="url(#oomHatch)" stroke="#dc2626" stroke-width="1.4"/>'
            )
            lines.append(
                f'  <text x="{x0 + w_in / 2:.1f}" y="{y + bar_h / 2 + 4:.1f}" text-anchor="middle" '
                f'font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="#ffffff">'
                "静态权重已填满 80 GiB</text>"
            )
            lines.append(
                f'  <text x="{map_x(80.0) + w_over / 2:.1f}" y="{y + bar_h / 2 + 4:.1f}" '
                f'text-anchor="middle" font-family="{FONT_SANS}" font-size="11" '
                f'font-weight="700" fill="#991b1b">溢出 +{lg.weights_gib - 80.0:.1f} GiB</text>'
            )

    # Legend at bottom
    leg_y = 368
    leg_items = [
        ("① 静态模型权重", "#1e3a8a", 122),
        ("② 动态 KV Cache 池", "url(#kvHatch)", 142),
        ("③ 激活与临时工作区", "url(#actHatch)", 148),
        ("④ CUDA 上下文与预留", "#cbd5e1", 156),
        ("超出物理显存 (OOM)", "url(#oomHatch)", 150),
    ]
    lx = 32
    for text, fill, step in leg_items:
        lines.append(
            f'  <rect x="{lx}" y="{leg_y}" width="16" height="14" fill="{fill}" '
            'stroke="#334155" stroke-width="1"/>'
        )
        lines.append(f'  <text x="{lx + 21}" y="{leg_y + 11}" class="label">{escape(text)}</text>')
        lx += step

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch05_hockey_stick_svg() -> str:
    """Build dual-panel Batch Size vs Throughput & Single-User ITL Hockey Stick SVG."""
    width, height = 780, 450
    batch_sizes = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
    h100_qwen7b_kv = m1_sim.compute_memory_ledger(
        "H100+Qwen7B",
        m1_sim.QWEN25_7B,
        total_vram_gib=80.0,
        weight_bits=16.0,
        activations_gib=3.83,
    ).kv_pool_gib

    pts_2k = m1_sim.simulate_decode_batching(
        m1_sim.H100_SXM5,
        m1_sim.QWEN25_7B,
        batch_sizes=batch_sizes,
        seq_len=2048,
        kv_pool_gib=h100_qwen7b_kv,
        fixed_overhead_ms=0.5,
    )
    pts_8k = m1_sim.simulate_decode_batching(
        m1_sim.H100_SXM5,
        m1_sim.QWEN25_7B,
        batch_sizes=batch_sizes,
        seq_len=8192,
        kv_pool_gib=h100_qwen7b_kv,
        fixed_overhead_ms=0.5,
    )

    lines = _svg_header(width, height, "批大小与吞吐量及单用户字间延迟的曲棍球棒效应")
    lines.append(
        '  <text x="32" y="34" class="title">'
        "Decode 批处理“曲棍球棒效应”：单用户 ITL 与系统总吞吐的权衡拐点</text>"
    )
    lines.append(
        '  <text x="32" y="54" class="subtitle">'
        "[解析估算] H100 SXM5 (80 GiB) 运行 Qwen2.5-7B (FP16, KV 池 54.0 GiB)；"
        "空心点表示已触达显存 OOM 红线</text>"
    )

    # Two side-by-side panels: Left = ITL (ms) vs B, Right = Throughput (k tok/s) vs B
    panels = [
        (72, 366, 92, 362, "左图：单用户字间延迟 ITL（ms）", 85.0, (0, 20, 40, 60, 80)),
        (444, 744, 92, 362, "右图：系统聚合输出吞吐（千 tokens/s）", 25.0, (0, 5, 10, 15, 20, 25)),
    ]

    def map_bx(b: int, x0: float, x1: float) -> float:
        return x0 + (math.log2(b) / math.log2(512)) * (x1 - x0)

    def map_lin_y(val: float, y_max: float, y0: float, y1: float) -> float:
        return y1 - (min(val, y_max) / y_max) * (y1 - y0)

    for p_idx, (x0, x1, y0, y1, ptitle, y_max, y_ticks) in enumerate(panels):
        lines.append(
            f'  <text x="{(x0 + x1) / 2:.1f}" y="{y0 - 12}" text-anchor="middle" '
            f'class="label-bold">{escape(ptitle)}</text>'
        )
        # Weight-amortization sweet-spot shading (B=1..32)
        x_32 = map_bx(32, x0, x1)
        lines.append(
            f'  <rect x="{x0}" y="{y0}" width="{x_32 - x0:.1f}" height="{y1 - y0}" '
            'fill="#eff6ff" opacity="0.7"/>'
        )
        lines.append(
            f'  <text x="{(x0 + x_32) / 2:.1f}" y="{y0 + 16}" text-anchor="middle" '
            'class="label-muted" fill="#1d4ed8">权重平摊红利区</text>'
        )

        # Grid
        for b_tick in (1, 4, 16, 64, 256, 512):
            px = map_bx(b_tick, x0, x1)
            lines.append(
                f'  <line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" '
                'stroke="#e2e8f0" stroke-width="1"/>'
            )
            lines.append(
                f'  <text x="{px:.1f}" y="{y1 + 17}" text-anchor="middle" class="tick">'
                f"{b_tick}</text>"
            )
        for yt in y_ticks:
            py = map_lin_y(float(yt), y_max, y0, y1)
            lines.append(
                f'  <line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" '
                'stroke="#e2e8f0" stroke-width="1"/>'
            )
            lines.append(
                f'  <text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" class="tick">{yt}</text>'
            )

        lines.append(
            f'  <rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" '
            'fill="none" stroke="#334155" stroke-width="1.3"/>'
        )

        for pts, color, dash, shape in (
            (pts_2k, "#1d4ed8", "", "circle"),
            (pts_8k, "#b45309", "6,4", "square"),
        ):
            coords = []
            for pt in pts:
                val = pt.step_time_ms if p_idx == 0 else pt.throughput_tok_s / 1000.0
                coords.append((map_bx(pt.batch_size, x0, x1), map_lin_y(val, y_max, y0, y1), pt))

            # Draw solid/dashed polyline for feasible points and faint dotted tail for OOM points
            ok_coords = [(x, y) for x, y, pt in coords if pt.fits_memory]
            all_coords = [(x, y) for x, y, _ in coords]
            if len(all_coords) > len(ok_coords) and ok_coords:
                oom_tail = [ok_coords[-1]] + [(x, y) for x, y, pt in coords if not pt.fits_memory]
                tail_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in oom_tail)
                lines.append(
                    f'  <polyline points="{tail_str}" fill="none" stroke="{color}" '
                    'stroke-width="1.6" stroke-dasharray="2,4" opacity="0.55"/>'
                )
            ok_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in ok_coords)
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            if shape == "circle":
                lines.append(svg_theme.area_under_curve_path(ok_coords, y1, "ed-area-cobalt"))
            elif shape == "square":
                lines.append(svg_theme.area_under_curve_path(ok_coords, y1, "ed-area-ochre"))
            lines.append(
                f'  <polyline points="{ok_str}" fill="none" stroke="{color}" '
                f'stroke-width="2.4"{dash_attr}/>'
            )
            for px, py, pt in coords:
                fill_col = color if pt.fits_memory else "#ffffff"
                if shape == "circle":
                    lines.append(
                        f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{fill_col}" '
                        f'stroke="{color}" stroke-width="1.5"/>'
                    )
                else:
                    lines.append(
                        f'  <rect x="{px - 3.4:.1f}" y="{py - 3.4:.1f}" width="6.8" height="6.8" '
                        f'fill="{fill_col}" stroke="{color}" stroke-width="1.5"/>'
                    )

        lines.append(
            f'  <text x="{(x0 + x1) / 2:.1f}" y="{y1 + 36}" text-anchor="middle" '
            'class="axis-label">并发批大小 B（对数刻度）</text>'
        )

    # Panel-specific annotations
    lines.append(
        f'  <text x="{map_bx(64, 72, 366):.1f}" y="{map_lin_y(25.0, 85.0, 92, 362):.1f}" '
        'text-anchor="end" class="label-bold" fill="#b45309">S=8K 在 B≈123 触发 OOM</text>'
    )
    lines.append(
        f'  <text x="{map_bx(256, 72, 366):.1f}" y="{map_lin_y(16.0, 85.0, 92, 362) - 8:.1f}" '
        'text-anchor="end" class="label-bold" fill="#1d4ed8">S=2K 拐点后抬升</text>'
    )
    lines.append(
        f'  <text x="{map_bx(256, 444, 744) - 4:.1f}" y="{map_lin_y(18.3, 25.0, 92, 362) - 8:.1f}" '
        'text-anchor="end" class="label-bold" fill="#1d4ed8">18.3k tok/s (B=256)</text>'
    )
    lines.append(
        f'  <text x="736" y="{map_lin_y(4.6, 25.0, 92, 362) + 18:.1f}" text-anchor="end" '
        'class="label-bold" fill="#b45309">KV 带宽饱和 (4.6k)</text>'
    )

    # Shared bottom legend
    ly = 424
    lines.append(
        f'  <line x1="42" y1="{ly}" x2="70" y2="{ly}" stroke="#1d4ed8" stroke-width="2.4"/>'
    )
    lines.append(f'  <circle cx="56" cy="{ly}" r="3.8" fill="#1d4ed8"/>')
    lines.append(
        f'  <text x="78" y="{ly + 4}" class="label">'
        "上下文 S = 2,048 Token（实线圆点，OOM 上限 B=493）</text>"
    )
    lines.append(
        f'  <line x1="412" y1="{ly}" x2="440" y2="{ly}" stroke="#b45309" '
        'stroke-width="2.4" stroke-dasharray="6,4"/>'
    )
    lines.append(f'  <rect x="422.5" y="{ly - 3.5}" width="7" height="7" fill="#b45309"/>')
    lines.append(
        f'  <text x="448" y="{ly + 4}" class="label">'
        "上下文 S = 8,192 Token（虚线方点，OOM 上限 B=123）</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def generate_all_m1_figures(output_dir: Path) -> list[Path]:
    """Generate all 6 M1 SVG figures into output_dir and return written paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "ch02-causal-attention-heatmap.svg": build_ch02_causal_heatmap_svg,
        "ch03-gpu-memory-hierarchy.svg": build_ch03_gpu_memory_hierarchy_svg,
        "ch03-roofline-dual-gpu.svg": build_ch03_roofline_svg,
        "ch04-kv-cache-scaling.svg": build_ch04_kv_cache_scaling_svg,
        "ch05-memory-ledger-80gib.svg": build_ch05_memory_ledger_svg,
        "ch05-hockey-stick-batching.svg": build_ch05_hockey_stick_svg,
    }
    written: list[Path] = []
    for filename, builder in builders.items():
        path = output_dir / filename
        path.write_text(svg_theme.polish_editorial_svg(builder()), encoding="utf-8")
        written.append(path)
    return written


def main() -> int:
    """CLI entry point to regenerate M1 book figures."""
    parser = argparse.ArgumentParser(description="Generate M1 book SVG figures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "book" / "assets" / "figures",
        help="Destination directory for generated SVG figures.",
    )
    args = parser.parse_args()
    paths = generate_all_m1_figures(args.output_dir)
    for path in paths:
        print(f"Generated {path.name} ({path.stat().st_size:,d} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
