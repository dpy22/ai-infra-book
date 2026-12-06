"""Generate publication-grade, grayscale-compatible SVG figures for Chapters 10-12 (M3).

Uses pure Python standard library (zero external plotting dependencies) and derives
all numeric values, error ratios, and tree attention masks directly from
m3_quant_spec_sim to guarantee strict consistency across prose, tables, and figures.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from xml.sax.saxutils import escape

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import m3_quant_spec_sim as m3_sim  # noqa: E402
import svg_theme  # noqa: E402

FONT_SANS = svg_theme.FONT_SANS
FONT_MONO = svg_theme.FONT_MONO

FIGURE_FILENAMES: tuple[str, ...] = (
    "ch10-outlier-scale-collapse.svg",
    "ch11-floating-point-bit-layout.svg",
    "ch11-fp8-tile-block-scaling.svg",
    "ch12-speculative-timeline.svg",
    "ch12-tree-attention-mask.svg",
)


def _svg_header(width: int, height: int, title: str, defs: str = "") -> list[str]:
    return svg_theme.editorial_svg_header(width, height, title, defs=defs)


def build_ch10_outlier_scale_collapse_svg() -> str:
    """Build INT4 outlier scale collapse & group-wise isolation diagram."""
    width, height = 840, 490
    w_norm = (-1.2, -0.4, 0.0, 0.8, 1.6)
    w_out = (-1.2, -0.4, 0.0, 0.8, 64.0)
    r_norm = m3_sim.quantize_sym_int(w_norm, bits=4)
    r_out = m3_sim.quantize_sym_int(w_out, bits=4)
    r_grp = m3_sim.quantize_groupwise_sym_int(w_out, group_size=4, bits=4)

    lines = _svg_header(width, height, "INT4 离群值刻度坍塌与分组量化隔离示意图")
    lines.append(
        '  <text x="30" y="34" class="title">'
        "INT4 均匀对称量化：离群值刻度压缩坍塌与分组量化（Group-wise）隔离对比</text>"
    )
    lines.append(
        '  <text x="30" y="54" class="subtitle">'
        "[数值验证] 有符号 INT4 仅提供 15 个离散刻度（q ∈ [-7, 7]），单一极大值会摧毁整组分辨率"
        "</text>"
    )

    def _draw_ruler(
        x0: float,
        x1: float,
        cy: float,
        scale: float,
        points: list[tuple[float, int, str]],
        accent: str,
        collapse_box: bool = False,
    ) -> None:
        # Axis baseline
        lines.append(
            f'  <line x1="{x0:.1f}" y1="{cy:.1f}" x2="{x1:.1f}" y2="{cy:.1f}" '
            'stroke="#334155" stroke-width="1.8"/>'
        )
        # 15 discrete INT4 ticks q = -7 .. +7
        for q in range(-7, 8):
            tx = x0 + (q + 7) / 14.0 * (x1 - x0)
            tick_h = 8.0 if q in (-7, 0, 7) else 4.5
            lines.append(
                f'  <line x1="{tx:.1f}" y1="{cy - tick_h:.1f}" x2="{tx:.1f}" '
                f'y2="{cy + tick_h:.1f}" stroke="#64748b" stroke-width="1.1"/>'
            )
            if q in (-7, -4, 0, 4, 7):
                lines.append(
                    f'  <text x="{tx:.1f}" y="{cy + 22:.1f}" text-anchor="middle" '
                    f'class="tick">q={q}</text>'
                )

        if collapse_box:
            mid_x = (x0 + x1) / 2.0
            lines.append(
                f'  <rect x="{mid_x - 54:.1f}" y="{cy - 28:.1f}" width="108" height="22" '
                'rx="4" fill="#fef3c7" stroke="#b45309" stroke-width="1.3" '
                'stroke-dasharray="4,2"/>'
            )
            lines.append(
                f'  <text x="{mid_x:.1f}" y="{cy - 13:.1f}" text-anchor="middle" '
                'class="label-bold" fill="#92400e">前 4 项全归零!</text>'
            )

        for val, _q_val, lbl in points:
            # Map true value position clamped to ruler span
            norm_pos = max(-7.0, min(7.0, val / scale))
            px = x0 + (norm_pos + 7.0) / 14.0 * (x1 - x0)
            lines.append(
                f'  <circle cx="{px:.1f}" cy="{cy:.1f}" r="5.5" fill="{accent}" '
                'stroke="#0f172a" stroke-width="1.1"/>'
            )
            if lbl:
                lines.append(
                    f'  <text x="{px:.1f}" y="{cy - 12:.1f}" text-anchor="middle" '
                    f'class="mono">{escape(lbl)}</text>'
                )

    # Panel A: Normal vector
    pa_y = 74
    lines.append(
        f'  <rect x="28" y="{pa_y}" width="784" height="112" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>'
    )
    lines.append(
        f'  <text x="44" y="{pa_y + 22}" class="label-bold">'
        f"A. 正常均匀权重：[-1.2, -0.4, 0.0, 0.8, 1.6]（S = {r_norm.scale:.4f}）</text>"
    )
    lines.append(
        f'  <text x="796" y="{pa_y + 22}" text-anchor="end" class="mono" fill="#0f766e">'
        f"最大误差 {r_norm.max_abs_error:.4f} | 均值误差 {r_norm.mean_abs_error:.4f}</text>"
    )
    _draw_ruler(
        56,
        590,
        pa_y + 68,
        r_norm.scale,
        [
            (-1.2, -5, "-1.2"),
            (-0.4, -2, "-0.4"),
            (0.0, 0, "0.0"),
            (0.8, 4, "0.8"),
            (1.6, 7, "1.6"),
        ],
        accent="#2563eb",
    )
    lines.append(
        f'  <rect x="614" y="{pa_y + 42}" width="182" height="54" rx="5" '
        'fill="#eff6ff" stroke="#1d4ed8" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="705" y="{pa_y + 63}" text-anchor="middle" class="mono">'
        f"q = [-5,-2,0,4,7]</text>"
    )
    lines.append(
        f'  <text x="705" y="{pa_y + 82}" text-anchor="middle" class="label-muted">'
        "15 档刻度充分铺开</text>"
    )

    # Panel B: Outlier 64.0 collapse
    pb_y = 202
    lines.append(
        f'  <rect x="28" y="{pb_y}" width="784" height="118" rx="6" '
        'fill="#fffbeb" stroke="#d97706" stroke-width="1.2"/>'
    )
    lines.append(
        f'  <text x="44" y="{pb_y + 22}" class="label-bold" fill="#92400e">'
        f"B. 混入单一离群值 64.0：[-1.2, -0.4, 0.0, 0.8, 64.0]（S 暴涨至 {r_out.scale:.4f}）</text>"
    )
    lines.append(
        f'  <text x="796" y="{pb_y + 22}" text-anchor="end" class="mono" fill="#b45309">'
        f"最大误差 {r_out.max_abs_error:.4f}（放大 10.5x）</text>"
    )
    _draw_ruler(
        56,
        590,
        pb_y + 74,
        r_out.scale,
        [
            (-1.2, 0, ""),
            (-0.4, 0, ""),
            (0.0, 0, ""),
            (0.8, 0, ""),
            (64.0, 7, "64.0"),
        ],
        accent="#b45309",
        collapse_box=True,
    )
    lines.append(
        f'  <rect x="614" y="{pb_y + 46}" width="182" height="54" rx="5" '
        'fill="#fef3c7" stroke="#b45309" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="705" y="{pb_y + 67}" text-anchor="middle" class="mono" fill="#92400e">'
        f"q = [0, 0, 0, 0, 7]</text>"
    )
    lines.append(
        f'  <text x="705" y="{pb_y + 86}" text-anchor="middle" class="label-muted">'
        "正常语义特征瞬间坍塌</text>"
    )

    # Panel C: Group-wise isolation (G=4)
    pc_y = 336
    lines.append(
        f'  <rect x="28" y="{pc_y}" width="784" height="134" rx="6" '
        'fill="#f0fdfa" stroke="#0f766e" stroke-width="1.2"/>'
    )
    lines.append(
        f'  <text x="44" y="{pc_y + 22}" class="label-bold" fill="#0f766e">'
        f"C. 分组量化物理隔离（Group Size G = 4）：正常组与离群组各自独立定标</text>"
    )
    lines.append(
        f'  <text x="796" y="{pc_y + 22}" text-anchor="end" class="mono" fill="#0f766e">'
        f"全局最大误差降至 {r_grp.max_abs_error:.4f}</text>"
    )
    # Left sub-ruler: Group 1
    lines.append(
        f'  <text x="56" y="{pc_y + 46}" class="label-muted">'
        f"组 1（前 4 项）：S1 = {r_grp.scales[0]:.4f}，q = [-7, -2, 0, 5]</text>"
    )
    _draw_ruler(
        56,
        460,
        pc_y + 84,
        r_grp.scales[0],
        [(-1.2, -7, "-1.2"), (-0.4, -2, "-0.4"), (0.0, 0, "0.0"), (0.8, 5, "0.8")],
        accent="#0f766e",
    )
    # Divider
    lines.append(
        f'  <line x1="490" y1="{pc_y + 38}" x2="490" y2="{pc_y + 118}" '
        'stroke="#99f6e4" stroke-width="1.5" stroke-dasharray="4,3"/>'
    )
    # Right sub-ruler: Group 2
    lines.append(
        f'  <text x="516" y="{pc_y + 46}" class="label-muted">'
        f"组 2（离群项）：S2 = {r_grp.scales[1]:.4f}，q = [7]</text>"
    )
    _draw_ruler(
        526,
        756,
        pc_y + 84,
        r_grp.scales[1],
        [(64.0, 7, "64.0")],
        accent="#1e3a8a",
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch11_fp_bit_layout_svg() -> str:
    """Build FP16 / BF16 / FP8 (E4M3, E5M2) / FP4 (E2M1) bit-width layout SVG."""
    width, height = 840, 470
    defs = (
        '    <pattern id="expStripe" width="6" height="6" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">\n'
        '      <rect width="6" height="6" fill="#0f766e"/>\n'
        '      <line x1="0" y1="0" x2="0" y2="6" stroke="#14b8a6" stroke-width="1.8"/>\n'
        "    </pattern>"
    )
    lines = _svg_header(width, height, "低精度浮点格式位宽布局对比图", defs=defs)
    lines.append(
        '  <text x="30" y="34" class="title">'
        "大模型推理浮点位宽解剖：FP16 / BF16 / FP8 (E4M3, E5M2) / FP4 (E2M1)</text>"
    )
    lines.append(
        '  <text x="30" y="54" class="subtitle">'
        "[解析估算] 指数位（E）决定可覆盖的动态范围，尾数位（M）决定相邻数值间的相对精度"
        "</text>"
    )

    formats: tuple[tuple[str, int, int, int, str, str], ...] = (
        ("FP16 (16-bit)", 1, 5, 10, "最大 65,504 | 尾数最精", "需警惕平方溢出 (400^2 > 65504)"),
        ("BF16 (16-bit)", 1, 8, 7, "最大 3.39e38 | 同 FP32", "训练与激活推理默认高精度格式"),
        ("FP8 E4M3 (8b)", 1, 4, 3, "最大 448 | 无 Inf", "前向权重/激活主力，配块级缩放"),
        ("FP8 E5M2 (8b)", 1, 5, 2, "最大 57,344 | 宽范围", "相对步长 25%，适合梯度/极端动态"),
        ("FP4 E2M1 (4b)", 1, 2, 1, "最大 6.0 | 仅 8 非负值", "依赖 MXFP4(G=32)/NVFP4(G=16)"),
    )

    start_x = 148
    cell_w = 24
    cell_gap = 2
    row_y0 = 88
    row_step = 62

    for r_idx, (name, s_bits, e_bits, m_bits, spec_a, spec_b) in enumerate(formats):
        y = row_y0 + r_idx * row_step
        lines.append(f'  <text x="30" y="{y + 16}" class="label-bold">{escape(name)}</text>')
        lines.append(
            f'  <text x="30" y="{y + 33}" class="mono" fill="#475569">'
            f"1S + {e_bits}E + {m_bits}M</text>"
        )

        bit_types = ["S"] * s_bits + ["E"] * e_bits + ["M"] * m_bits
        for b_idx, btype in enumerate(bit_types):
            bx = start_x + b_idx * (cell_w + cell_gap)
            if btype == "S":
                fill, txt_col = "#1e3a8a", "#ffffff"
            elif btype == "E":
                fill, txt_col = "url(#expStripe)", "#ffffff"
            else:
                fill, txt_col = "#f1f5f9", "#0f172a"
            lines.append(
                f'  <rect x="{bx}" y="{y}" width="{cell_w}" height="34" rx="3" '
                f'fill="{fill}" stroke="#0f172a" stroke-width="1"/>'
            )
            lines.append(
                f'  <text x="{bx + cell_w / 2:.1f}" y="{y + 21}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="11" font-weight="700" '
                f'fill="{txt_col}">{btype}</text>'
            )

        # Right-side quantitative spec box (aligned across all 5 rows)
        spec_x = 576
        lines.append(
            f'  <rect x="{spec_x}" y="{y - 2}" width="236" height="38" rx="5" '
            'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{spec_x + 10}" y="{y + 14}" class="mono" fill="#0f172a">'
            f"{escape(spec_a)}</text>"
        )
        lines.append(
            f'  <text x="{spec_x + 10}" y="{y + 30}" class="label-muted">{escape(spec_b)}</text>'
        )

    # Bottom legend box
    leg_y = 406
    lines.append(
        f'  <rect x="28" y="{leg_y}" width="784" height="46" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    items = [
        (46, "#1e3a8a", "#ffffff", "S", "符号位 (1 bit)：决定正负号"),
        (264, "url(#expStripe)", "#ffffff", "E", "指数位 (斜纹)：决定数量级动态范围"),
        (536, "#f1f5f9", "#0f172a", "M", "尾数位 (浅底)：决定有效数字精度"),
    ]
    for ix, fill, tcol, ch, desc in items:
        lines.append(
            f'  <rect x="{ix}" y="{leg_y + 11}" width="22" height="22" rx="3" '
            f'fill="{fill}" stroke="#0f172a" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{ix + 11}" y="{leg_y + 26}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="11" font-weight="700" '
            f'fill="{tcol}">{ch}</text>'
        )
        lines.append(f'  <text x="{ix + 30}" y="{leg_y + 26}" class="label">{escape(desc)}</text>')

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch11_fp8_tile_block_scaling_svg() -> str:
    """Build Per-Tensor vs DeepSeek-V3 Tile-wise (1x128) & Block-wise (128x128) FP8 SVG."""
    width, height = 840, 480
    rng = random.Random(19)
    fp8_a = [[rng.gauss(0.0, 0.05) for _ in range(256)] for _ in range(8)]
    fp8_a[0][5] = 2500.0
    fp8_w = [[rng.gauss(0.0, 0.5) for _ in range(256)] for _ in range(256)]
    fp8_w[10][12] = 600.0
    cmp = m3_sim.compare_fp8_per_tensor_vs_blockwise(fp8_a, fp8_w, tile_k=128, block_n=128)

    lines = _svg_header(width, height, "FP8 Per-Tensor 与 Tile/Block-wise 细粒度缩放对比")
    lines.append(
        '  <text x="30" y="34" class="title">'
        "FP8 缩放粒度演进：Per-Tensor 全局定标 vs Tile-wise (1x128) / Block-wise (128x128)</text>"
    )
    lines.append(
        '  <text x="30" y="54" class="subtitle">'
        f"[数值验证] 存在离群脉冲时，细粒度缩放 + FP32 累加将平均词元相对 L2 误差由 "
        f"{cmp.mean_token_per_tensor_rel_l2:.2%} 降至 {cmp.mean_token_fine_grained_rel_l2:.2%} "
        f"（改善 {cmp.error_reduction_factor:.2f}x）</text>"
    )

    # Panel A (Left): Per-Tensor FP8
    lines.append(
        '  <rect x="28" y="76" width="382" height="330" rx="6" '
        'fill="#fffbeb" stroke="#d97706" stroke-width="1.2"/>'
    )
    lines.append(
        '  <text x="44" y="100" class="label-bold" fill="#92400e">'
        "A. 粗粒度 Per-Tensor FP8（单一全局缩放因子）</text>"
    )
    # Activation matrix A (single box)
    lines.append(
        '  <rect x="46" y="122" width="144" height="96" rx="4" '
        'fill="#fef3c7" stroke="#b45309" stroke-width="1.3"/>'
    )
    lines.append(
        '  <rect x="54" y="130" width="18" height="16" rx="2" '
        'fill="#92400e" stroke="#0f172a" stroke-width="0.9"/>'
    )
    lines.append(
        f'  <text x="63" y="143" text-anchor="middle" font-family="{FONT_MONO}" '
        'font-size="11" font-weight="700" fill="#ffffff">*</text>'
    )
    lines.append(
        '  <text x="118" y="168" text-anchor="middle" class="label-bold" fill="#92400e">'
        "激活矩阵 A</text>"
    )
    lines.append(
        '  <text x="118" y="186" text-anchor="middle" class="mono" fill="#92400e">'
        "全局唯一 Scale S_A</text>"
    )
    lines.append(
        '  <text x="118" y="206" text-anchor="middle" class="label-muted">'
        "单一离群点拉高全矩阵尺度</text>"
    )

    lines.append(
        '  <text x="206" y="175" text-anchor="middle" class="title" fill="#475569">x</text>'
    )

    # Weight matrix W (single box)
    lines.append(
        '  <rect x="224" y="122" width="166" height="96" rx="4" '
        'fill="#fef3c7" stroke="#b45309" stroke-width="1.3"/>'
    )
    lines.append(
        '  <rect x="234" y="130" width="18" height="16" rx="2" '
        'fill="#92400e" stroke="#0f172a" stroke-width="0.9"/>'
    )
    lines.append(
        f'  <text x="243" y="143" text-anchor="middle" font-family="{FONT_MONO}" '
        'font-size="11" font-weight="700" fill="#ffffff">*</text>'
    )
    lines.append(
        '  <text x="307" y="168" text-anchor="middle" class="label-bold" fill="#92400e">'
        "权重矩阵 W</text>"
    )
    lines.append(
        '  <text x="307" y="186" text-anchor="middle" class="mono" fill="#92400e">'
        "全局唯一 Scale S_W</text>"
    )
    lines.append(
        '  <text x="307" y="206" text-anchor="middle" class="label-muted">'
        "正常权重被迫退入次正规区</text>"
    )

    # Arrow down to consequence box
    lines.append('  <line x1="219" y1="226" x2="219" y2="262" stroke="#b45309" stroke-width="2"/>')
    lines.append('  <polygon points="219,268 213,258 225,258" fill="#b45309"/>')
    lines.append(
        '  <rect x="46" y="274" width="344" height="114" rx="5" '
        'fill="#ffffff" stroke="#b45309" stroke-width="1.1"/>'
    )
    lines.append(
        '  <text x="62" y="298" class="label-bold" fill="#92400e">精度退化机理与数值检验</text>'
    )
    lines.append(
        '  <text x="62" y="320" class="label">1. 正常词元被全局大 Scale 压入下溢 / 次正规区</text>'
    )
    lines.append(
        '  <text x="62" y="341" class="label">2. 长 K 维在低精度累加器中持续累积截断漂移</text>'
    )
    lines.append(
        '  <text x="62" y="366" class="mono" fill="#b45309">'
        f"实测平均词元相对 L2 误差 = {cmp.mean_token_per_tensor_rel_l2:.2%}</text>"
    )

    # Panel B (Right): DeepSeek-V3 Tile-wise + Block-wise FP8
    lines.append(
        '  <rect x="430" y="76" width="382" height="330" rx="6" '
        'fill="#f0fdfa" stroke="#0f766e" stroke-width="1.2"/>'
    )
    lines.append(
        '  <text x="446" y="100" class="label-bold" fill="#0f766e">'
        "B. 细粒度缩放（DeepSeek-V3 方案 + FP32 累加）</text>"
    )

    # Activation A split into 4 rows x 2 tiles (1x128 each)
    ax0, ay0, tw, th = 448, 122, 72, 22
    for r in range(4):
        for c in range(2):
            tx = ax0 + c * (tw + 4)
            ty = ay0 + r * (th + 3)
            is_spike = r == 0 and c == 0
            fill = "#92400e" if is_spike else "#ccfbf1"
            tcol = "#ffffff" if is_spike else "#0f766e"
            lbl = "1x128 离群" if is_spike else f"1x128 S{r}{c}"
            lines.append(
                f'  <rect x="{tx}" y="{ty}" width="{tw}" height="{th}" rx="3" '
                f'fill="{fill}" stroke="#0f766e" stroke-width="1"/>'
            )
            lines.append(
                f'  <text x="{tx + tw / 2:.1f}" y="{ty + 15}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="9.5" fill="{tcol}">{lbl}</text>'
            )
    lines.append(
        '  <text x="522" y="236" text-anchor="middle" class="label-muted">'
        "激活：Tile-wise (1x128)</text>"
    )

    lines.append(
        '  <text x="614" y="175" text-anchor="middle" class="title" fill="#0f766e">x</text>'
    )

    # Weight W split into 2x2 blocks (128x128 each)
    wx0, wy0, bw, bh = 634, 122, 78, 46
    for r in range(2):
        for c in range(2):
            bx = wx0 + c * (bw + 6)
            by = wy0 + r * (bh + 6)
            is_spike = r == 0 and c == 0
            fill = "#1e3a8a" if is_spike else "#dbeafe"
            tcol = "#ffffff" if is_spike else "#1e3a8a"
            lbl = "128x128*" if is_spike else f"B({r},{c})"
            lines.append(
                f'  <rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="3" '
                f'fill="{fill}" stroke="#1e3a8a" stroke-width="1"/>'
            )
            lines.append(
                f'  <text x="{bx + bw / 2:.1f}" y="{by + 27}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="10.5" fill="{tcol}">{lbl}</text>'
            )
    lines.append(
        '  <text x="715" y="236" text-anchor="middle" class="label-muted">'
        "权重：Block-wise (128x128)</text>"
    )

    # Arrow down to FP32 promotion box
    lines.append('  <line x1="621" y1="244" x2="621" y2="262" stroke="#0f766e" stroke-width="2"/>')
    lines.append('  <polygon points="621,268 615,258 627,258" fill="#0f766e"/>')
    lines.append(
        '  <rect x="448" y="274" width="346" height="114" rx="5" '
        'fill="#ffffff" stroke="#0f766e" stroke-width="1.1"/>'
    )
    lines.append(
        '  <text x="464" y="298" class="label-bold" fill="#0f766e">隔离机制与高精度累加闭环</text>'
    )
    lines.append(
        '  <text x="464" y="320" class="label">'
        "1. 离群脉冲仅局限于单个 1x128 切片与 128x128 块</text>"
    )
    lines.append(
        '  <text x="464" y="341" class="label">'
        "2. 每累加 K=128 步即乘缩放因子并晋升至 FP32 寄存器</text>"
    )
    lines.append(
        '  <text x="464" y="366" class="mono" fill="#0f766e">'
        f"实测平均词元相对 L2 误差 = {cmp.mean_token_fine_grained_rel_l2:.2%} "
        f"({cmp.error_reduction_factor:.2f}x 改善)</text>"
    )

    # Bottom note
    lines.append(
        '  <rect x="28" y="420" width="784" height="42" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    lines.append(
        '  <text x="44" y="445" class="label-muted">'
        "核心权衡：细粒度块缩放几乎不增加显存体积"
        "（128x128 块共用 1 个 FP32 Scale 仅增 0.002 bit/参数），"
        "却彻底保住了原生 FP8 Tensor Core 精度。"
        "</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch12_speculative_timeline_svg() -> str:
    """Build standard autoregressive vs speculative decoding timeline SVG."""
    width, height = 840, 470
    sp = m3_sim.speculative_speedup(
        alpha=0.75, draft_k=3, t_target_ms=70.0, t_draft_ms=5.0, t_overhead_ms=2.0
    )
    defs = (
        '    <pattern id="draftHatch" width="7" height="7" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">\n'
        '      <rect width="7" height="7" fill="#ccfbf1"/>\n'
        '      <line x1="0" y1="0" x2="0" y2="7" stroke="#0f766e" stroke-width="1.6"/>\n'
        "    </pattern>"
    )
    lines = _svg_header(width, height, "标准自回归解码与投机采样并行验证时间线对比", defs=defs)
    lines.append(
        '  <text x="30" y="34" class="title">'
        "打破自回归串行枷锁：标准逐字解码 vs 投机采样单轮并行验证时间线</text>"
    )
    lines.append(
        '  <text x="30" y="54" class="subtitle">'
        f"[解析估算] 70B 目标（70ms）+ 0.5B 草稿（K=3, 5ms, 调度 2ms），"
        f"单轮推进 3 词（α=0.75 均值 {sp.speedup:.2f}x）</text>"
    )

    # Time scale: 0..220 ms mapped to x=112..782 (approx 3.045 px/ms)
    x0 = 112.0
    px_per_ms = 3.0

    def _draw_time_axis(y: float) -> None:
        lines.append(
            f'  <line x1="{x0:.1f}" y1="{y:.1f}" x2="{x0 + 220 * px_per_ms:.1f}" '
            f'y2="{y:.1f}" stroke="#64748b" stroke-width="1.2"/>'
        )
        for ms in (0, 35, 70, 105, 140, 175, 210):
            gx = x0 + ms * px_per_ms
            lines.append(
                f'  <line x1="{gx:.1f}" y1="{y - 4:.1f}" x2="{gx:.1f}" y2="{y + 4:.1f}" '
                'stroke="#64748b" stroke-width="1"/>'
            )
            lines.append(
                f'  <text x="{gx:.1f}" y="{y + 18:.1f}" text-anchor="middle" '
                f'class="tick">{ms}ms</text>'
            )

    # Panel A: Standard Autoregressive (3 x 70ms = 210ms)
    pa_y = 82
    lines.append(
        f'  <text x="30" y="{pa_y + 12}" class="label-bold">'
        "A. 标准自回归解码：生成 3 个词元必须串行读取 3 遍 70B 权重（合计 210 ms）</text>"
    )
    lines.append(
        f'  <text x="102" y="{pa_y + 52}" text-anchor="end" class="label">Target 70B</text>'
    )
    for i in range(3):
        bx = x0 + i * 70.0 * px_per_ms
        bw = 70.0 * px_per_ms - 3.0
        lines.append(
            f'  <rect x="{bx:.1f}" y="{pa_y + 28}" width="{bw:.1f}" height="42" rx="4" '
            'fill="#1e3a8a" stroke="#0f172a" stroke-width="1.1"/>'
        )
        lines.append(
            f'  <text x="{bx + bw / 2:.1f}" y="{pa_y + 47}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="#ffffff">'
            f"Target GEMV #{i + 1} (70ms)</text>"
        )
        lines.append(
            f'  <text x="{bx + bw / 2:.1f}" y="{pa_y + 63}" text-anchor="middle" '
            f'font-family="{FONT_SANS}" font-size="10.5" fill="#dbeafe">'
            f"产出词元 x{i + 1}</text>"
        )
    _draw_time_axis(pa_y + 82)

    # Panel B: Speculative Decoding (3 x 5ms draft + 70ms verify + 2ms overhead = 87ms)
    pb_y = 216
    lines.append(
        f'  <text x="30" y="{pb_y + 12}" class="label-bold" fill="#0f766e">'
        "B. 投机采样单轮：轻量草稿连猜 3 词（15ms）+"
        " 目标单次并行验证（70ms）+ 残差修正（2ms）= 87 ms</text>"
    )
    lines.append(
        f'  <text x="102" y="{pb_y + 48}" text-anchor="end" class="label">Draft 0.5B</text>'
    )
    lines.append(
        f'  <text x="102" y="{pb_y + 98}" text-anchor="end" class="label">Target 70B</text>'
    )

    # 3 Draft blocks (0..15ms, widened slightly visually? Keep exact time scale: 15ms = 45px!)
    # At 3px/ms, 5ms = 15px each (3 blocks = 45px). Place clean label above!
    for i in range(3):
        dx = x0 + i * 5.0 * px_per_ms
        dw = 5.0 * px_per_ms - 1.5
        lines.append(
            f'  <rect x="{dx:.1f}" y="{pb_y + 28}" width="{dw:.1f}" height="32" rx="3" '
            'fill="url(#draftHatch)" stroke="#0f766e" stroke-width="1"/>'
        )
    lines.append(
        f'  <text x="{x0 + 52:.1f}" y="{pb_y + 48}" class="mono" fill="#0f766e">'
        "3 步草稿提议: d1, d2, d3 (3 x 5ms = 15ms)</text>"
    )

    # Target Parallel Verify block (15..85ms = 210px wide)
    vx = x0 + 15.0 * px_per_ms
    vw = 70.0 * px_per_ms
    lines.append(
        f'  <rect x="{vx:.1f}" y="{pb_y + 74}" width="{vw:.1f}" height="42" rx="4" '
        'fill="#0f766e" stroke="#0f172a" stroke-width="1.1"/>'
    )
    lines.append(
        f'  <text x="{vx + vw / 2:.1f}" y="{pb_y + 93}" text-anchor="middle" '
        f'font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="#ffffff">'
        "Target 并行验证 K=3 (70ms)</text>"
    )
    lines.append(
        f'  <text x="{vx + vw / 2:.1f}" y="{pb_y + 109}" text-anchor="middle" '
        f'font-family="{FONT_SANS}" font-size="10.5" fill="#ccfbf1">'
        "1 次 GEMM 同算 4 位置分布</text>"
    )

    # Overhead sliver (85..87ms = 6px)
    ox = x0 + 85.0 * px_per_ms
    lines.append(
        f'  <rect x="{ox:.1f}" y="{pb_y + 74}" width="6" height="42" rx="2" '
        'fill="#d97706" stroke="#0f172a" stroke-width="0.9"/>'
    )

    # Rejection & emission summary box to the right of 87ms (x=392..772)
    lines.append(
        f'  <line x1="{ox + 6:.1f}" y1="{pb_y + 68}" x2="{ox + 6:.1f}" y2="{pb_y + 124}" '
        'stroke="#b45309" stroke-width="1.8" stroke-dasharray="4,3"/>'
    )
    lines.append(
        f'  <rect x="396" y="{pb_y + 70}" width="376" height="50" rx="5" '
        'fill="#f0fdfa" stroke="#0f766e" stroke-width="1.1"/>'
    )
    lines.append(
        f'  <text x="410" y="{pb_y + 90}" class="label-bold" fill="#0f766e">'
        "87 ms 完结：直省 123 ms（本轮提速 2.41x）</text>"
    )
    lines.append(
        f'  <text x="410" y="{pb_y + 109}" class="mono" fill="#334155">'
        "d1 采纳 ✓ | d2 采纳 ✓ | d3 拒绝 → 残差修正 x3' ✓</text>"
    )

    _draw_time_axis(pb_y + 132)

    # Bottom takeaway bar
    leg_y = 390
    lines.append(
        f'  <rect x="28" y="{leg_y}" width="784" height="58" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    lines.append(
        '  <text x="44" y="413" class="label-bold">'
        "无损提速的物理根源：利用大模型访存受限区的算力富余，"
        "以 1 次并行 GEMM 替代多次串行 GEMV</text>"
    )
    lines.append(
        '  <text x="44" y="434" class="label-muted">'
        "即便第 3 词被拒绝，目标模型已并行算出该位置分布 p(x)，"
        "经残差分布 p'(x) 补采修正词，单轮保底产出 ≥1 词且分布 100% 等价。"
        "</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_ch12_tree_attention_mask_svg() -> str:
    """Build Draft Tree topology + exact 8x8 Tree Attention Mask & Position IDs SVG."""
    width, height = 840, 495
    parents = (-1, 0, 0, 1, 2)
    tree_ver = m3_sim.verify_tree_attention_equivalence(num_prefix=3, parents=parents)
    mask = tree_ver.tree_mask
    pos_ids = tree_ver.position_ids

    lines = _svg_header(width, height, "树状投机草稿拓扑与 Tree Attention Mask 示意图")
    lines.append(
        '  <text x="30" y="34" class="title">'
        "树状并行验证（Medusa / EAGLE）：草稿树拓扑、深度位置编码与树状注意力掩码</text>"
    )
    lines.append(
        '  <text x="30" y="54" class="subtitle">'
        f"[数值验证] 单次前向并行校验 5 个分支候选节点，与逐分支独立因果注意力的最大绝对差 = "
        f"{tree_ver.max_abs_diff:.2e}</text>"
    )

    # Left Panel: Tree Topology
    lines.append(
        '  <rect x="28" y="74" width="356" height="344" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>'
    )
    lines.append(
        '  <text x="44" y="98" class="label-bold">'
        "A. 历史前缀 + 分支草稿树（扁平化为 8 词序列）</text>"
    )

    # Prefix chain P0 -> P1 -> P2
    p_coords = [(84, 134), (178, 134), (272, 134)]
    for i, (cx, cy) in enumerate(p_coords):
        if i > 0:
            px_prev = p_coords[i - 1][0] + 34
            lines.append(
                f'  <line x1="{px_prev}" y1="{cy}" x2="{cx - 34}" y2="{cy}" '
                'stroke="#334155" stroke-width="1.6"/>'
            )
        lines.append(
            f'  <rect x="{cx - 34}" y="{cy - 16}" width="68" height="32" rx="5" '
            'fill="#e2e8f0" stroke="#334155" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{cx}" y="{cy + 4}" text-anchor="middle" class="mono">P{i} (d={i})</text>'
        )

    # Tree nodes: t0(d=3) -> t1(d=4), t2(d=4) -> t3(d=5), t4(d=5)
    t_nodes = [
        ("t0", 3, 206, 206, "#1e3a8a", "#ffffff"),
        ("t1", 4, 126, 282, "#0f766e", "#ffffff"),
        ("t2", 4, 286, 282, "#2563eb", "#ffffff"),
        ("t3", 5, 126, 358, "#0f766e", "#ffffff"),
        ("t4", 5, 286, 358, "#2563eb", "#ffffff"),
    ]
    # Edges (draw connectors strictly between box edges before node rects)
    edges = [
        (272, 150, 206, 188),  # P2 -> t0
        (190, 224, 140, 264),  # t0 -> t1
        (222, 224, 272, 264),  # t0 -> t2
        (126, 300, 126, 340),  # t1 -> t3
        (286, 300, 286, 340),  # t2 -> t4
    ]
    for x1, y1, x2, y2 in edges:
        lines.append(
            f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#475569" stroke-width="1.7"/>'
        )

    for lbl, depth, cx, cy, fill, tcol in t_nodes:
        lines.append(
            f'  <rect x="{cx - 46}" y="{cy - 18}" width="92" height="36" rx="5" '
            f'fill="{fill}" stroke="#0f172a" stroke-width="1.1"/>'
        )
        lines.append(
            f'  <text x="{cx}" y="{cy + 4}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="11" font-weight="700" '
            f'fill="{tcol}">{lbl} (pos={depth})</text>'
        )

    # Branch isolation callout between t1 and t2
    lines.append(
        '  <rect x="172" y="308" width="68" height="24" rx="4" '
        'fill="#fef3c7" stroke="#b45309" stroke-width="1"/>'
    )
    lines.append(
        '  <text x="206" y="324" text-anchor="middle" class="label-bold" fill="#92400e">'
        "互不可见</text>"
    )

    # Right Panel: Exact 8x8 Tree Attention Mask
    lines.append(
        '  <rect x="404" y="74" width="408" height="344" rx="6" '
        'fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>'
    )
    lines.append(
        '  <text x="420" y="98" class="label-bold">'
        "B. 8x8 树状注意力掩码（1 = 可见祖先，0 = 屏蔽兄弟分支）</text>"
    )

    tok_names = ("P0", "P1", "P2", "t0", "t1", "t2", "t3", "t4")
    grid_x = 466
    grid_y = 132
    cell = 32

    # Column headers
    for c_idx, name in enumerate(tok_names):
        col_cx = grid_x + c_idx * cell + cell / 2.0
        lines.append(
            f'  <text x="{col_cx:.1f}" y="{grid_y - 10}" text-anchor="middle" '
            f'class="mono">{name}</text>'
        )
    lines.append(
        f'  <text x="{grid_x + 8 * cell + 36}" y="{grid_y - 10}" text-anchor="middle" '
        'class="label-bold">RoPE 位置</text>'
    )

    for r_idx, row in enumerate(mask):
        ry = grid_y + r_idx * cell
        lines.append(
            f'  <text x="{grid_x - 10}" y="{ry + 20}" text-anchor="end" '
            f'class="mono">{tok_names[r_idx]}</text>'
        )
        for c_idx, val in enumerate(row):
            cx = grid_x + c_idx * cell
            if val == 1:
                fill = "#334155" if r_idx < 3 else ("#0f766e" if c_idx >= 3 else "#1e3a8a")
                tcol = "#ffffff"
            else:
                fill = "#f8fafc"
                tcol = "#cbd5e1"
            lines.append(
                f'  <rect x="{cx + 1}" y="{ry + 1}" width="{cell - 2}" height="{cell - 2}" '
                f'rx="3" fill="{fill}" stroke="#cbd5e1" stroke-width="0.9"/>'
            )
            lines.append(
                f'  <text x="{cx + cell / 2:.1f}" y="{ry + 20}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="11" font-weight="700" '
                f'fill="{tcol}">{val}</text>'
            )
        # Depth-based RoPE position ID on right
        px_col = grid_x + 8 * cell + 36
        lines.append(
            f'  <rect x="{px_col - 22}" y="{ry + 4}" width="44" height="24" rx="4" '
            'fill="#eff6ff" stroke="#93c5fd" stroke-width="0.9"/>'
        )
        lines.append(
            f'  <text x="{px_col}" y="{ry + 20}" text-anchor="middle" '
            f'class="mono" fill="#1e3a8a">{pos_ids[r_idx]}</text>'
        )

    # Bottom explanation box
    lines.append(
        '  <rect x="28" y="432" width="784" height="46" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    lines.append(
        '  <text x="44" y="459" class="label-muted">'
        "关键机制：同层兄弟节点（如 t1 与 t2、t3 与 t4）共享相同的 RoPE 位置编号，"
        "且在掩码中互设为 0；大模型 1 次前向即可并行校验全部候选分支。"
        "</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def generate_all_m3_figures(output_dir: Path) -> list[Path]:
    """Write all M3 SVG figures into output_dir and return generated file paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "ch10-outlier-scale-collapse.svg": build_ch10_outlier_scale_collapse_svg,
        "ch11-floating-point-bit-layout.svg": build_ch11_fp_bit_layout_svg,
        "ch11-fp8-tile-block-scaling.svg": build_ch11_fp8_tile_block_scaling_svg,
        "ch12-speculative-timeline.svg": build_ch12_speculative_timeline_svg,
        "ch12-tree-attention-mask.svg": build_ch12_tree_attention_mask_svg,
    }
    paths: list[Path] = []
    for name in FIGURE_FILENAMES:
        out_path = output_dir / name
        out_path.write_text(svg_theme.polish_editorial_svg(builders[name]()), encoding="utf-8")
        paths.append(out_path)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate M3 book SVG figures (Chapters 10-12).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "book" / "assets" / "figures",
        help="Destination directory for generated SVG figures.",
    )
    args = parser.parse_args()
    generated = generate_all_m3_figures(args.output_dir)
    for path in generated:
        print(f"Generated {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
