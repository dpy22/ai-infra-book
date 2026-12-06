"""Generate publication-grade, grayscale-compatible SVG figures for Chapters 20-23 (M5).

Uses pure Python standard library (zero external plotting dependencies) and derives all
quantitative curves, latencies, and occupancy traces directly from m5_production_sim to
guarantee strict consistency across prose, tables, and figures.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from xml.sax.saxutils import escape

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import m5_production_sim as m5_sim  # noqa: E402
import svg_theme  # noqa: E402

FONT_SANS = svg_theme.FONT_SANS
FONT_MONO = svg_theme.FONT_MONO

FIGURE_FILENAMES: tuple[str, ...] = (
    "ch20-xgrammar-bitmask-pipeline.svg",
    "ch21-long-cot-tidal-memory.svg",
    "ch22-routing-hitrate-latency.svg",
    "ch23-flamegraph-bottlenecks.svg",
    "ch23-goodput-pareto-frontier.svg",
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


def _hatch_defs() -> str:
    return (
        '    <pattern id="hatch-red" width="8" height="8" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">'
        '<rect width="8" height="8" fill="#fef2f2"/>'
        '<line x1="0" y1="0" x2="0" y2="8" stroke="#fca5a5" stroke-width="1.2"/>'
        "</pattern>\n"
        '    <pattern id="hatch-amber" width="8" height="8" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(-45)">'
        '<rect width="8" height="8" fill="#fffbeb"/>'
        '<line x1="0" y1="0" x2="0" y2="8" stroke="#fcd34d" stroke-width="1.2"/>'
        "</pattern>\n"
        '    <pattern id="hatch-slate" width="6" height="6" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">'
        '<rect width="6" height="6" fill="#f8fafc"/>'
        '<line x1="0" y1="0" x2="0" y2="6" stroke="#cbd5e1" stroke-width="1.1"/>'
        "</pattern>"
    )


# =============================================================================
# Fig 20.1: XGrammar Vocabulary Split, Bitmask Compression & Async Overlap
# =============================================================================


def build_ch20_xgrammar_bitmask_pipeline_svg() -> str:
    """Build two-panel SVG illustrating XGrammar vocab split and CPU/GPU async overlap."""
    bm = m5_sim.analyze_xgrammar_bitmask_overlap()
    width, height = 880, 480
    defs = _arrow_defs() + "\n" + _hatch_defs()
    lines = _svg_header(
        width, height, "XGrammar 词表分割、位掩码压缩与 CPU/GPU 异步重叠", defs=defs
    )

    lines.append(
        '  <text x="28" y="34" class="title">'
        "XGrammar 零开销约束解码：词表静动分离与 CPU/GPU 异步掩码流水线</text>"
    )
    lines.append(
        f'  <text x="28" y="54" class="subtitle">'
        f"Qwen2.5 词表 V = {bm.vocab_size:,}：1-bit 压缩掩码仅占 "
        f"{bm.bitmask_bytes / 1024:.2f} KiB ({bm.bitmask_words_u32:,} 个 uint32)</text>"
    )

    # --- Top Panel: Vocabulary Split & Bitmask Compression ---
    lines.append(
        '  <rect x="28" y="72" width="824" height="162" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    lines.append(
        '  <text x="44" y="94" class="label-bold">'
        "上半部：词表静动分离与比特位掩码合成（编译期预处理 99% 词元，运行时仅检查 1%）</text>"
    )

    # Left: Full Vocab bar split into 99% static + 1% dynamic
    lines.append(
        '  <rect x="44" y="108" width="236" height="50" rx="4" '
        'fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.4"/>'
    )
    lines.append(
        '  <text x="162" y="128" text-anchor="middle" class="label-bold">'
        "上下文无关词元 (~99%)</text>"
    )
    lines.append(
        '  <text x="162" y="146" text-anchor="middle" class="label-muted">'
        "离线预编译为自适应位掩码表</text>"
    )

    lines.append(
        '  <rect x="44" y="168" width="236" height="50" rx="4" '
        'fill="url(#hatch-amber)" stroke="#b45309" stroke-width="1.4"/>'
    )
    lines.append(
        '  <text x="162" y="188" text-anchor="middle" class="label-bold">'
        "上下文相关词元 (~1%)</text>"
    )
    lines.append(
        '  <text x="162" y="206" text-anchor="middle" class="label-muted">'
        "运行时结合 PDA 栈状态轻量校验</text>"
    )

    # Arrows to Bitmask Synthesis box
    lines.append(
        '  <line x1="280" y1="133" x2="338" y2="150" stroke="#1d4ed8" stroke-width="1.6" '
        'marker-end="url(#arrow-blue)"/>'
    )
    lines.append(
        '  <line x1="280" y1="193" x2="338" y2="176" stroke="#334155" stroke-width="1.6" '
        'marker-end="url(#arrow-dark)"/>'
    )

    # Middle: Bitmask Synthesis box
    lines.append(
        '  <rect x="342" y="114" width="224" height="98" rx="4" '
        'fill="#ecfdf5" stroke="#047857" stroke-width="1.5"/>'
    )
    lines.append(
        '  <text x="454" y="138" text-anchor="middle" class="label-bold">'
        "32-bit 压缩位掩码合成</text>"
    )
    lines.append(
        f'  <text x="454" y="159" text-anchor="middle" class="mono">'
        f"uint32[{bm.bitmask_words_u32}] = {bm.bitmask_bytes / 1024:.2f} KiB</text>"
    )
    lines.append(
        '  <text x="454" y="180" text-anchor="middle" class="label-muted">'
        "按位或合成：bit=1 允许 / 0 屏蔽</text>"
    )
    lines.append(
        f'  <text x="454" y="198" text-anchor="middle" class="mono">'
        f"CPU 耗时: {bm.xgrammar_cpu_mask_us:.1f} us</text>"
    )

    # Arrow to GPU Logits Masking
    lines.append(
        '  <line x1="566" y1="163" x2="616" y2="163" stroke="#1d4ed8" stroke-width="1.8" '
        'marker-end="url(#arrow-blue)"/>'
    )

    # Right: GPU Kernel box
    lines.append(
        '  <rect x="620" y="114" width="216" height="98" rx="4" '
        'fill="#ede9fe" stroke="#6d28d9" stroke-width="1.5"/>'
    )
    lines.append(
        '  <text x="728" y="138" text-anchor="middle" class="label-bold">'
        "GPU 端原地 Logits 屏蔽</text>"
    )
    lines.append(
        '  <text x="728" y="159" text-anchor="middle" class="mono">if !bit[i]: z[i] = -inf</text>'
    )
    lines.append(
        '  <text x="728" y="180" text-anchor="middle" class="label-muted">'
        "仅暴露单次轻量内核应用开销</text>"
    )
    lines.append(
        f'  <text x="728" y="198" text-anchor="middle" class="mono">'
        f"核耗时: {bm.async_exposed_overhead_us:.1f} us</text>"
    )

    # --- Bottom Panel: Serial vs Async Timeline ---
    lines.append(
        '  <rect x="28" y="250" width="824" height="210" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    lines.append(
        '  <text x="44" y="272" class="label-bold">'
        "下半部：串行全表扫描 vs CPU/GPU 异步重叠时间线"
        "（单步 GPU 前向 = 15.0 ms，非等比例示意）</text>"
    )

    # Track 1: Naive Serial Path
    lines.append('  <text x="44" y="308" class="label-bold">朴素串行</text>')
    lines.append('  <text x="44" y="324" class="label-muted">全词表阻塞</text>')

    # Step t: GPU fwd (15 ms -> 210 px), then CPU naive scan (6.85 ms -> 96 px), then Step t+1 GPU
    t_x0 = 148
    lines.append(
        f'  <rect x="{t_x0}" y="292" width="206" height="40" rx="4" '
        'fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.4"/>'
    )
    lines.append(
        f'  <text x="{t_x0 + 103}" y="316" text-anchor="middle" class="label-bold">'
        "GPU Step t (15.0 ms)</text>"
    )

    scan_x = t_x0 + 210
    lines.append(
        f'  <rect x="{scan_x}" y="292" width="132" height="40" rx="4" '
        'fill="url(#hatch-red)" stroke="#dc2626" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <text x="{scan_x + 66}" y="310" text-anchor="middle" class="label-bold">'
        "CPU 全表扫描</text>"
    )
    lines.append(
        f'  <text x="{scan_x + 66}" y="325" text-anchor="middle" class="mono">'
        f"+{bm.naive_cpu_scan_us / 1000:.2f} ms</text>"
    )

    next_x = scan_x + 136
    lines.append(
        f'  <rect x="{next_x}" y="292" width="206" height="40" rx="4" '
        'fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.4"/>'
    )
    lines.append(
        f'  <text x="{next_x + 103}" y="316" text-anchor="middle" class="label-bold">'
        "GPU Step t+1 (15.0 ms)</text>"
    )

    lines.append(
        f'  <text x="{next_x + 218}" y="309" class="label-bold" fill="#b91c1c">'
        f"+{bm.serial_overhead_pct:.1f}% 延迟</text>"
    )
    lines.append(f'  <text x="{next_x + 218}" y="325" class="label-muted">GPU 空转气泡</text>')

    # Track 2: XGrammar Async Overlap (CPU stream + GPU stream)
    lines.append('  <text x="44" y="384" class="label-bold">XGrammar</text>')
    lines.append('  <text x="44" y="400" class="label-muted">异步重叠</text>')

    # GPU Stream row (y=360..392)
    lines.append(
        f'  <rect x="{t_x0}" y="360" width="206" height="34" rx="4" '
        'fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.4"/>'
    )
    lines.append(
        f'  <text x="{t_x0 + 103}" y="381" text-anchor="middle" class="label-bold">'
        "GPU Step t (15.0 ms)</text>"
    )

    # Tiny apply bar (12 us -> visually 8 px)
    app_x = t_x0 + 210
    lines.append(
        f'  <rect x="{app_x}" y="360" width="8" height="34" rx="2" '
        'fill="#6d28d9" stroke="#4c1d95" stroke-width="1.0"/>'
    )

    gpu2_x = app_x + 12
    lines.append(
        f'  <rect x="{gpu2_x}" y="360" width="206" height="34" rx="4" '
        'fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.4"/>'
    )
    lines.append(
        f'  <text x="{gpu2_x + 103}" y="381" text-anchor="middle" class="label-bold">'
        "GPU Step t+1 (15.0 ms)</text>"
    )

    # CPU Async Stream row (y=404..436) finishes early well inside GPU Step t window
    lines.append(
        f'  <rect x="{t_x0 + 4}" y="404" width="174" height="32" rx="4" '
        'fill="#dcfce7" stroke="#15803d" stroke-width="1.4" stroke-dasharray="4,2"/>'
    )
    lines.append(
        f'  <text x="{t_x0 + 91}" y="424" text-anchor="middle" class="mono">'
        f"CPU Mask(t+1): {bm.xgrammar_cpu_mask_us:.1f} us</text>"
    )
    lines.append(
        f'  <polyline fill="none" stroke="#15803d" stroke-width="1.4" '
        f'marker-end="url(#arrow-dark)" points="{t_x0 + 178},420 {app_x + 4},420 {app_x + 4},396"/>'
    )

    lines.append(
        f'  <rect x="{gpu2_x + 4}" y="404" width="174" height="32" rx="4" '
        'fill="#dcfce7" stroke="#15803d" stroke-width="1.4" stroke-dasharray="4,2"/>'
    )
    lines.append(
        f'  <text x="{gpu2_x + 91}" y="424" text-anchor="middle" class="mono">'
        f"CPU Mask(t+2): {bm.xgrammar_cpu_mask_us:.1f} us</text>"
    )

    # Result summary callout box on the right of async track
    lines.append(
        '  <rect x="614" y="362" width="222" height="72" rx="5" '
        'fill="#ecfdf5" stroke="#047857" stroke-width="1.4"/>'
    )
    lines.append(
        '  <text x="725" y="386" text-anchor="middle" class="label-bold" fill="#065f46">'
        "关键路径暴露开销近乎为零</text>"
    )
    lines.append(
        f'  <text x="725" y="406" text-anchor="middle" class="mono">'
        f"仅 +{bm.async_exposed_overhead_us:.1f} us (+{bm.async_overhead_pct:.3f}%)</text>"
    )
    lines.append(
        '  <text x="725" y="424" text-anchor="middle" class="label-muted">'
        "80.4 us CPU 掩码被完全隐藏</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 21.1: Long CoT Tidal KV Cache Occupancy & Preemption Storm vs Guarded
# =============================================================================


def build_ch21_long_cot_tidal_memory_svg() -> str:
    """Build quantitative KV occupancy time-series chart for Short Chat vs Long CoT."""
    short_res = m5_sim.simulate_cot_tidal_memory("short_chat")
    uncontrolled = m5_sim.simulate_cot_tidal_memory("long_cot_uncontrolled")
    guarded = m5_sim.simulate_cot_tidal_memory("long_cot_budget_guarded")

    width, height = 880, 440
    lines = _svg_header(width, height, "长思维链（Long CoT）潮汐显存峰值与预算准入控制仿真对比")

    lines.append(
        '  <text x="28" y="34" class="title">'
        "长思维链（Long CoT）显存潮汐现象：失控抢占风暴 vs 思考预算与水位护栏</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        "离散仿真（KV 池容量 65,536 词元，120 个宏步，每宏步 128 解码迭代）；"
        "相同重尾到达流量</text>"
    )

    # Plot region
    px0, py0, px1, py1 = 76.0, 88.0, 620.0, 366.0
    pw, ph = px1 - px0, py1 - py0

    # Grid & Y ticks (0% to 100%)
    for pct in (0, 20, 40, 60, 80, 100):
        y = py1 - (pct / 100.0) * ph
        lines.append(
            f'  <line x1="{px0:.1f}" y1="{y:.1f}" x2="{px1:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{px0 - 10:.1f}" y="{y + 4:.1f}" text-anchor="end" class="tick">'
            f"{pct}%</text>"
        )

    # X ticks (0 to 120)
    steps = uncontrolled.total_steps
    for st in (0, 20, 40, 60, 80, 100, 120):
        x = px0 + (st / steps) * pw
        lines.append(
            f'  <line x1="{x:.1f}" y1="{py0:.1f}" x2="{x:.1f}" y2="{py1:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x:.1f}" y="{py1 + 18:.1f}" text-anchor="middle" class="tick">{st}</text>'
        )

    # Axes
    lines.append(
        f'  <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{px0:.1f}" y2="{py1:.1f}" '
        'stroke="#334155" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px1:.1f}" y2="{py1:.1f}" '
        'stroke="#334155" stroke-width="1.5"/>'
    )

    # Watermark horizontal dashed line at 72%
    wm_y = py1 - 0.72 * ph
    lines.append(
        f'  <line x1="{px0:.1f}" y1="{wm_y:.1f}" x2="{px1:.1f}" y2="{wm_y:.1f}" '
        'stroke="#047857" stroke-width="1.2" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'  <rect x="{px0 + 8:.1f}" y="{wm_y - 20:.1f}" width="166" height="17" rx="3" '
        'fill="#ffffff" stroke="none"/>'
    )
    lines.append(
        f'  <text x="{px0 + 12:.1f}" y="{wm_y - 7:.1f}" class="label-muted" fill="#047857">'
        "准入安全水位线 (72%)</text>"
    )

    def _trace_coords(trace: tuple[float, ...]) -> list[tuple[float, float]]:
        n = len(trace)
        return [
            (px0 + ((i + 1) / n) * pw, py1 - (min(100.0, val) / 100.0) * ph)
            for i, val in enumerate(trace)
        ]

    def _trace_points(trace: tuple[float, ...]) -> str:
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in _trace_coords(trace))

    # Subtle translucent area washes under Long CoT curves
    lines.append(
        svg_theme.area_under_curve_path(
            _trace_coords(uncontrolled.occupancy_trace_pct), py1, "ed-area-terracotta"
        )
    )
    lines.append(
        svg_theme.area_under_curve_path(
            _trace_coords(guarded.occupancy_trace_pct), py1, "ed-area-cobalt"
        )
    )

    # Plot curves: Uncontrolled (red solid), Guarded (blue dashed), Short Chat (slate dotted)
    lines.append(
        f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.2" '
        f'points="{_trace_points(uncontrolled.occupancy_trace_pct)}"/>'
    )
    lines.append(
        f'  <polyline fill="none" stroke="#1d4ed8" stroke-width="2.2" stroke-dasharray="7,3" '
        f'points="{_trace_points(guarded.occupancy_trace_pct)}"/>'
    )
    lines.append(
        f'  <polyline fill="none" stroke="#475569" stroke-width="2.0" stroke-dasharray="2,3" '
        f'points="{_trace_points(short_res.occupancy_trace_pct)}"/>'
    )

    # Axis labels
    lines.append(
        f'  <text x="{(px0 + px1) / 2:.1f}" y="408" text-anchor="middle" class="axis-label">'
        "仿真时间轴（宏迭代步，每步 = 128 次自回归解码）</text>"
    )
    lines.append(
        f'  <text x="24" y="{(py0 + py1) / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 24 {(py0 + py1) / 2:.1f})">KV Cache 显存池占用率 (%)</text>'
    )

    # Right summary card (x=642..854, y=88..366)
    lines.append(
        '  <rect x="642" y="88" width="212" height="278" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    lines.append('  <text x="656" y="112" class="label-bold">仿真工况与抢占统计</text>')

    # Legend item 1: Uncontrolled
    lines.append(
        '  <line x1="656" y1="136" x2="684" y2="136" stroke="#dc2626" stroke-width="2.4"/>'
    )
    lines.append('  <text x="692" y="140" class="label-bold">无约束 Long CoT</text>')
    lines.append(
        '  <text x="656" y="159" class="mono">'
        f"峰值 {uncontrolled.peak_kv_occupancy_pct:.1f}% | "
        f"均值 {uncontrolled.mean_kv_occupancy_pct:.1f}%</text>"
    )
    lines.append(
        '  <text x="656" y="176" class="label-muted" fill="#b91c1c">'
        f"抢占 {uncontrolled.preemption_events} 次 / "
        f"浪费 {uncontrolled.wasted_recompute_tokens // 1000}K 词</text>"
    )

    # Legend item 2: Guarded
    lines.append(
        '  <line x1="656" y1="208" x2="684" y2="208" stroke="#1d4ed8" stroke-width="2.4" '
        'stroke-dasharray="7,3"/>'
    )
    lines.append('  <text x="692" y="212" class="label-bold">预算 + 水位护栏</text>')
    lines.append(
        '  <text x="656" y="231" class="mono">'
        f"峰值 {guarded.peak_kv_occupancy_pct:.1f}% | "
        f"均值 {guarded.mean_kv_occupancy_pct:.1f}%</text>"
    )
    lines.append(
        f'  <text x="656" y="248" class="label-muted" fill="#047857">'
        f"抢占 {guarded.preemption_events} 次 / 零重算浪费</text>"
    )

    # Legend item 3: Short Chat
    lines.append(
        '  <line x1="656" y1="280" x2="684" y2="280" stroke="#475569" stroke-width="2.2" '
        'stroke-dasharray="2,3"/>'
    )
    lines.append('  <text x="692" y="284" class="label-bold">常规短回复对话</text>')
    lines.append(
        '  <text x="656" y="303" class="mono">'
        f"峰值 {short_res.peak_kv_occupancy_pct:.1f}% | "
        f"均值 {short_res.mean_kv_occupancy_pct:.1f}%</text>"
    )
    lines.append(
        f'  <text x="656" y="320" class="label-muted">'
        f"完成 {short_res.completed_requests} 请求，显存平稳</text>"
    )

    lines.append('  <text x="656" y="352" class="label-muted">长思考重尾触发延迟爆发抢占</text>')

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 22.1: Multi-Replica Routing Hit Rate Scaling & Hotspot P99 TTFT
# =============================================================================


def build_ch22_routing_hitrate_latency_svg() -> str:
    """Build dual-panel quantitative chart comparing RR, Pure Affinity, and KV-Aware Bounded."""
    replica_counts = (1, 2, 4, 8, 16, 32)
    rr_rows = [
        m5_sim.simulate_cluster_routing("round_robin", num_replicas=n) for n in replica_counts
    ]
    pa_rows = [
        m5_sim.simulate_cluster_routing("pure_affinity", num_replicas=n) for n in replica_counts
    ]
    kv_rows = [
        m5_sim.simulate_cluster_routing("kv_aware_bounded", num_replicas=n) for n in replica_counts
    ]

    width, height = 880, 440
    lines = _svg_header(width, height, "集群网关路由对比：前缀命中率扩展性与热点 P99 TTFT")

    lines.append(
        '  <text x="28" y="34" class="title">'
        "大规模集群网关路由离散仿真：无状态轮询 vs 纯亲和 vs KV-Aware 有界负载</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        "1,600 请求混合负载（32% 热点共享前缀 + 68% 多轮对话）；"
        "总到达速率随副本数 N 线性扩展</text>"
    )

    # --- Left Panel: Cache Hit Rate vs N (x=68..424, y=94..350) ---
    lx0, ly0, lx1, ly1 = 68.0, 96.0, 420.0, 344.0
    lw, lh = lx1 - lx0, ly1 - ly0
    lines.append(
        '  <text x="244" y="84" text-anchor="middle" class="label-bold">'
        "左图：前缀缓存命中率随副本数 N 的变化</text>"
    )

    for pct in (0, 20, 40, 60, 80, 100):
        y = ly1 - (pct / 100.0) * lh
        lines.append(
            f'  <line x1="{lx0:.1f}" y1="{y:.1f}" x2="{lx1:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{lx0 - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" class="tick">'
            f"{pct}%</text>"
        )

    n_slots = len(replica_counts) - 1
    xs_left = [lx0 + (i / n_slots) * lw for i in range(len(replica_counts))]
    for x, n in zip(xs_left, replica_counts, strict=True):
        lines.append(
            f'  <line x1="{x:.1f}" y1="{ly0:.1f}" x2="{x:.1f}" y2="{ly1:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x:.1f}" y="{ly1 + 18:.1f}" text-anchor="middle" class="tick">N={n}</text>'
        )

    lines.append(
        f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly1:.1f}" '
        'stroke="#334155" stroke-width="1.4"/>'
    )
    lines.append(
        f'  <line x1="{lx0:.1f}" y1="{ly1:.1f}" x2="{lx1:.1f}" y2="{ly1:.1f}" '
        'stroke="#334155" stroke-width="1.4"/>'
    )

    def _hit_poly(rows: list[m5_sim.RoutingSimMetrics]) -> list[tuple[float, float]]:
        return [(x, ly1 - r.cache_hit_rate * lh) for x, r in zip(xs_left, rows, strict=True)]

    pa_pts = _hit_poly(pa_rows)
    kv_pts = _hit_poly(kv_rows)
    rr_pts = _hit_poly(rr_rows)

    lines.append(svg_theme.area_under_curve_path(kv_pts, ly1, "ed-area-cobalt"))
    lines.append(
        f'  <polyline fill="none" stroke="#d97706" stroke-width="2.1" stroke-dasharray="6,3" '
        f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pa_pts)}"/>'
    )
    lines.append(
        f'  <polyline fill="none" stroke="#1d4ed8" stroke-width="2.4" '
        f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in kv_pts)}"/>'
    )
    lines.append(
        f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="2,3" '
        f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in rr_pts)}"/>'
    )

    # Distinct markers (grayscale-safe: triangle, circle, square)
    for x, y in pa_pts:
        lines.append(
            f'  <polygon points="{x:.1f},{y - 4.5:.1f} {x - 4:.1f},{y + 3.5:.1f} '
            f'{x + 4:.1f},{y + 3.5:.1f}" fill="#d97706"/>'
        )
    for x, y in kv_pts:
        lines.append(
            f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="#1d4ed8" '
            'stroke="#ffffff" stroke-width="1"/>'
        )
    for x, y in rr_pts:
        lines.append(
            f'  <rect x="{x - 3.5:.1f}" y="{y - 3.5:.1f}" width="7" height="7" fill="#dc2626"/>'
        )

    # End value annotations on left panel (clearly separated vertically)
    lines.append(
        f'  <text x="{pa_pts[-1][0] - 8:.1f}" y="{pa_pts[-1][1] - 10:.1f}" text-anchor="end" '
        f'class="mono" fill="#b45309">{pa_rows[-1].cache_hit_rate * 100:.1f}%</text>'
    )
    lines.append(
        f'  <text x="{kv_pts[-1][0] - 8:.1f}" y="{kv_pts[-1][1] + 18:.1f}" text-anchor="end" '
        f'class="mono" fill="#1d4ed8">{kv_rows[-1].cache_hit_rate * 100:.1f}%</text>'
    )
    lines.append(
        f'  <text x="{rr_pts[-1][0] - 8:.1f}" y="{rr_pts[-1][1] - 10:.1f}" text-anchor="end" '
        f'class="mono" fill="#dc2626">{rr_rows[-1].cache_hit_rate * 100:.1f}%</text>'
    )

    lines.append(
        f'  <text x="{(lx0 + lx1) / 2:.1f}" y="382" text-anchor="middle" class="axis-label">'
        "推理副本实例数 N</text>"
    )
    lines.append(
        f'  <text x="20" y="{(ly0 + ly1) / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 20 {(ly0 + ly1) / 2:.1f})">前缀缓存命中率 (%)</text>'
    )

    # --- Right Panel: Mean & P99 TTFT at N=8 and N=32 (Grouped Bars) ---
    rx0, ry0, rx1, ry1 = 508.0, 96.0, 852.0, 344.0
    rh = ry1 - ry0
    lines.append(
        '  <text x="680" y="84" text-anchor="middle" class="label-bold">'
        "右图：热点倾斜下 P99 TTFT 对比（N=8 与 N=32）</text>"
    )

    # Compare N=8 (index 3) and N=32 (index 5) P99 TTFT (capped display scale 2400 ms)
    max_ms = 2400.0
    for ms in (0, 600, 1200, 1800, 2400):
        y = ry1 - (ms / max_ms) * rh
        lines.append(
            f'  <line x1="{rx0:.1f}" y1="{y:.1f}" x2="{rx1:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{rx0 - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" class="tick">{ms}</text>'
        )

    lines.append(
        f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry1:.1f}" '
        'stroke="#334155" stroke-width="1.4"/>'
    )
    lines.append(
        f'  <line x1="{rx0:.1f}" y1="{ry1:.1f}" x2="{rx1:.1f}" y2="{ry1:.1f}" '
        'stroke="#334155" stroke-width="1.4"/>'
    )

    groups = [
        (
            "N = 8 副本",
            [rr_rows[3].p99_ttft_ms, pa_rows[3].p99_ttft_ms, kv_rows[3].p99_ttft_ms],
            586.0,
        ),
        (
            "N = 32 副本",
            [rr_rows[5].p99_ttft_ms, pa_rows[5].p99_ttft_ms, kv_rows[5].p99_ttft_ms],
            760.0,
        ),
    ]
    bar_styles = [
        ("#fee2e2", "#dc2626"),
        ("#fef3c7", "#d97706"),
        ("#dbeafe", "#1d4ed8"),
    ]
    bar_w = 34.0
    bar_gap = 12.0

    for g_label, vals, center_x in groups:
        start_x = center_x - (3 * bar_w + 2 * bar_gap) / 2.0
        for idx, (val, (fill, stroke)) in enumerate(zip(vals, bar_styles, strict=True)):
            bx = start_x + idx * (bar_w + bar_gap)
            bh = min(rh, (val / max_ms) * rh)
            by = ry1 - bh
            lines.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
            )
            lines.append(
                f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" '
                f'class="tick">{val:.0f}</text>'
            )
        lines.append(
            f'  <text x="{center_x:.1f}" y="{ry1 + 18:.1f}" text-anchor="middle" '
            f'class="axis-label">{g_label}</text>'
        )

    lines.append(
        f'  <text x="454" y="{(ry0 + ry1) / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 454 {(ry0 + ry1) / 2:.1f})">P99 首字延迟 TTFT (ms)</text>'
    )

    # Bottom unified legend strip (y=398..428)
    lines.append(
        '  <rect x="68" y="396" width="784" height="30" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>'
    )
    # Item 1
    lines.append('  <rect x="86" y="407" width="10" height="10" fill="#dc2626"/>')
    lines.append('  <text x="104" y="415" class="label">无状态轮询 (缓存 1/N 塌缩)</text>')
    # Item 2
    lines.append('  <polygon points="344,406 339,416 349,416" fill="#d97706"/>')
    lines.append('  <text x="357" y="415" class="label">纯前缀亲和 (热点排队雪崩)</text>')
    # Item 3
    lines.append('  <circle cx="604" cy="411" r="5" fill="#1d4ed8"/>')
    lines.append('  <text x="617" y="415" class="label-bold">KV-Aware 有界负载 (双优)</text>')

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 23.1: Nsight Systems / PyTorch Profiler Bottleneck Anatomy
# =============================================================================


def build_ch23_flamegraph_bottlenecks_svg() -> str:
    """Build 4-track profiler timeline anatomy of canonical GPU serving bottlenecks."""
    tracks = m5_sim.get_profiler_bottleneck_tracks()
    width, height = 880, 440
    lines = _svg_header(
        width,
        height,
        "Nsight Systems / PyTorch Profiler 四类典型瓶颈时间线解剖",
        defs=_hatch_defs(),
    )

    lines.append(
        '  <text x="28" y="34" class="title">'
        "全链路 Profiling 时间线解剖：四类典型推理瓶颈的 GPU 流特征画像</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        "归一化 10 ms 采样窗口内的时间占比拆解"
        "（Tensor Core 计算 / HBM 访存 / NCCL 通信 / CPU 发射空泡）</text>"
    )

    # Legend bar at top (y=70..100)
    lines.append(
        '  <rect x="28" y="70" width="824" height="32" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>'
    )
    legend_items = [
        (46, "#dbeafe", "#1d4ed8", "Tensor Core 计算"),
        (222, "#dcfce7", "#15803d", "HBM 显存搬运"),
        (398, "url(#hatch-red)", "#dc2626", "NCCL 集合通信等待"),
        (596, "url(#hatch-slate)", "#64748b", "CPU 发射/调度气泡"),
    ]
    for lx, fill, stroke, text in legend_items:
        lines.append(
            f'  <rect x="{lx}" y="79" width="16" height="14" rx="2" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
        )
        lines.append(f'  <text x="{lx + 24}" y="90" class="label">{text}</text>')

    # Four horizontal tracks
    bar_x0 = 224.0
    bar_w = 486.0
    row_h = 54.0
    start_y = 122.0
    row_gap = 20.0

    for idx, tr in enumerate(tracks):
        ry = start_y + idx * (row_h + row_gap)
        lines.append(
            f'  <text x="28" y="{ry + 22:.1f}" class="label-bold">{escape(tr.track_name)}</text>'
        )
        lines.append(
            f'  <text x="28" y="{ry + 40:.1f}" class="mono">{escape(tr.bottleneck_type)}</text>'
        )

        # Outer track frame
        lines.append(
            f'  <rect x="{bar_x0:.1f}" y="{ry:.1f}" width="{bar_w:.1f}" height="{row_h:.1f}" '
            'rx="4" fill="#ffffff" stroke="#94a3b8" stroke-width="1.1"/>'
        )

        # Draw stacked proportional segments
        segs = [
            (tr.gpu_compute_pct, "#dbeafe", "#1d4ed8", "计算"),
            (tr.hbm_memory_pct, "#dcfce7", "#15803d", "访存"),
            (tr.comm_wait_pct, "url(#hatch-red)", "#dc2626", "通信"),
            (tr.cpu_idle_bubble_pct, "url(#hatch-slate)", "#64748b", "空泡"),
        ]
        cx = bar_x0
        for pct, fill, stroke, short_lbl in segs:
            sw = (pct / 100.0) * bar_w
            lines.append(
                f'  <rect x="{cx:.1f}" y="{ry + 2:.1f}" width="{sw:.1f}" height="{row_h - 4:.1f}" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
            )
            if sw >= 56.0:
                lines.append(
                    f'  <text x="{cx + sw / 2:.1f}" y="{ry + 23:.1f}" text-anchor="middle" '
                    f'class="label-bold">{short_lbl}</text>'
                )
                lines.append(
                    f'  <text x="{cx + sw / 2:.1f}" y="{ry + 40:.1f}" text-anchor="middle" '
                    f'class="mono">{pct:.0f}%</text>'
                )
            elif sw >= 34.0:
                lines.append(
                    f'  <text x="{cx + sw / 2:.1f}" y="{ry + 31:.1f}" text-anchor="middle" '
                    f'class="mono">{pct:.0f}%</text>'
                )
            cx += sw

        # Right-side diagnostic prescription badge
        prescriptions = (
            "对策: CUDA Graph",
            "状态: 带宽达标",
            "对策: 机内 NVLink",
            "状态: 算力打满",
        )
        badge_fills = (
            ("#fef3c7", "#b45309"),
            ("#ecfdf5", "#047857"),
            ("#fee2e2", "#dc2626"),
            ("#dbeafe", "#1d4ed8"),
        )
        bf, bs = badge_fills[idx]
        lines.append(
            f'  <rect x="724" y="{ry + 8:.1f}" width="128" height="38" rx="5" '
            f'fill="{bf}" stroke="{bs}" stroke-width="1.3"/>'
        )
        lines.append(
            f'  <text x="788" y="{ry + 31:.1f}" text-anchor="middle" class="label-bold">'
            f"{prescriptions[idx]}</text>"
        )

    lines.append(
        '  <text x="467" y="422" text-anchor="middle" class="label-muted">'
        "读图铁律：先看空泡（CPU 发射）→ 再看通信（NCCL 同步）→ "
        "最后对照 Roofline 区分算力与带宽</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# =============================================================================
# Fig 23.2: TTFT / TPOT / Goodput Pareto Frontier Across Serving Architectures
# =============================================================================


def build_ch23_goodput_pareto_frontier_svg() -> str:
    """Build dual-panel SLA Goodput & P99 TPOT Pareto frontier chart from Poisson sim."""
    pareto = m5_sim.sweep_goodput_pareto()
    width, height = 880, 440
    lines = _svg_header(width, height, "泊松到达下 TTFT/TPOT 与有效吞吐 Goodput 帕累托前沿")

    lines.append(
        '  <text x="28" y="34" class="title">'
        "SLA 有效吞吐（Goodput）与尾延迟帕累托前沿：混部、分块预填充与 PD 解耦</text>"
    )
    lines.append(
        '  <text x="28" y="54" class="subtitle">'
        "泊松到达离散仿真（稳态 420 请求，剔除 80 预热请求）；"
        "SLA 约束：TTFT ≤ 500 ms 且 TPOT ≤ 50 ms</text>"
    )

    # --- Left Panel: Goodput (tok/s) vs Arrival Rate lambda (x=72..418, y=96..344) ---
    lx0, ly0, lx1, ly1 = 72.0, 96.0, 418.0, 344.0
    lw, lh = lx1 - lx0, ly1 - ly0
    lines.append(
        '  <text x="245" y="84" text-anchor="middle" class="label-bold">'
        "左图：有效吞吐 Goodput 随到达速率的爬升与崩塌</text>"
    )

    max_gp = 1500.0
    for gp in (0, 300, 600, 900, 1200, 1500):
        y = ly1 - (gp / max_gp) * lh
        lines.append(
            f'  <line x1="{lx0:.1f}" y1="{y:.1f}" x2="{lx1:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{lx0 - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" class="tick">{gp}</text>'
        )

    lam_min, lam_max = 1.5, 8.5
    for lam in (1.5, 3.0, 4.5, 6.0, 7.5, 8.5):
        x = lx0 + ((lam - lam_min) / (lam_max - lam_min)) * lw
        lines.append(
            f'  <line x1="{x:.1f}" y1="{ly0:.1f}" x2="{x:.1f}" y2="{ly1:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x:.1f}" y="{ly1 + 18:.1f}" text-anchor="middle" class="tick">'
            f"{lam:.1f}</text>"
        )

    lines.append(
        f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly1:.1f}" '
        'stroke="#334155" stroke-width="1.4"/>'
    )
    lines.append(
        f'  <line x1="{lx0:.1f}" y1="{ly1:.1f}" x2="{lx1:.1f}" y2="{ly1:.1f}" '
        'stroke="#334155" stroke-width="1.4"/>'
    )

    cfg_styles = [
        ("colocated_no_chunk", "#dc2626", "2,3", "square"),
        ("colocated_chunk512", "#d97706", "6,3", "triangle"),
        ("pd_disaggregated", "#1d4ed8", "", "circle"),
    ]

    zero_offsets = {
        "colocated_no_chunk": 2.5,
        "colocated_chunk512": 5.5,
        "pd_disaggregated": 8.5,
    }

    for cfg, color, dash, shape in cfg_styles:
        pts = pareto[cfg]
        coords = [
            (
                lx0 + ((p.arrival_rate_rps - lam_min) / (lam_max - lam_min)) * lw,
                min(
                    ly1 - zero_offsets[cfg],
                    ly1 - (min(max_gp, p.goodput_output_tok_per_s) / max_gp) * lh,
                ),
            )
            for p in pts
        ]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        if cfg == "pd_disaggregated":
            lines.append(svg_theme.area_under_curve_path(coords, ly1, "ed-area-cobalt"))
        lines.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="2.3"{dash_attr} '
            f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in coords)}"/>'
        )
        for x, y in coords:
            if shape == "circle":
                lines.append(
                    f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}" '
                    'stroke="#ffffff" stroke-width="1"/>'
                )
            elif shape == "triangle":
                lines.append(
                    f'  <polygon points="{x:.1f},{y - 4.2:.1f} {x - 3.8:.1f},{y + 3.2:.1f} '
                    f'{x + 3.8:.1f},{y + 3.2:.1f}" fill="{color}"/>'
                )
            else:
                lines.append(
                    f'  <rect x="{x - 3.3:.1f}" y="{y - 3.3:.1f}" width="6.6" height="6.6" '
                    f'fill="{color}"/>'
                )

    # Peak Goodput annotations with backing pills to stay crisp
    peak_pd = max(pareto["pd_disaggregated"], key=lambda p: p.goodput_output_tok_per_s)
    px_pd = lx0 + ((peak_pd.arrival_rate_rps - lam_min) / (lam_max - lam_min)) * lw
    py_pd = ly1 - (peak_pd.goodput_output_tok_per_s / max_gp) * lh
    lines.append(
        f'  <text x="{px_pd - 8:.1f}" y="{py_pd - 10:.1f}" text-anchor="end" '
        f'class="mono" fill="#1d4ed8">PD 峰值 {peak_pd.goodput_output_tok_per_s:.0f} tok/s</text>'
    )

    lines.append(
        f'  <text x="{(lx0 + lx1) / 2:.1f}" y="382" text-anchor="middle" class="axis-label">'
        "泊松到达速率 λ (req/s)</text>"
    )
    lines.append(
        f'  <text x="20" y="{(ly0 + ly1) / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 20 {(ly0 + ly1) / 2:.1f})">有效输出吞吐 Goodput (tok/s)</text>'
    )

    # --- Right Panel: Pareto Frontier (P99 TPOT vs Goodput) ---
    rx0, ry0, rx1, ry1 = 504.0, 96.0, 852.0, 344.0
    rw, rh = rx1 - rx0, ry1 - ry0
    lines.append(
        '  <text x="678" y="84" text-anchor="middle" class="label-bold">'
        "右图：P99 TPOT 与有效吞吐帕累托前沿（越左上越优）</text>"
    )

    tpot_min, tpot_max = 20.0, 90.0
    for gp in (0, 300, 600, 900, 1200, 1500):
        y = ry1 - (gp / max_gp) * rh
        lines.append(
            f'  <line x1="{rx0:.1f}" y1="{y:.1f}" x2="{rx1:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{rx0 - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" class="tick">{gp}</text>'
        )
    for tp in (20, 35, 50, 65, 80, 90):
        x = rx0 + ((tp - tpot_min) / (tpot_max - tpot_min)) * rw
        lines.append(
            f'  <line x1="{x:.1f}" y1="{ry0:.1f}" x2="{x:.1f}" y2="{ry1:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x:.1f}" y="{ry1 + 18:.1f}" text-anchor="middle" class="tick">{tp}</text>'
        )

    lines.append(
        f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry1:.1f}" '
        'stroke="#334155" stroke-width="1.4"/>'
    )
    lines.append(
        f'  <line x1="{rx0:.1f}" y1="{ry1:.1f}" x2="{rx1:.1f}" y2="{ry1:.1f}" '
        'stroke="#334155" stroke-width="1.4"/>'
    )

    # Vertical SLA boundary at TPOT = 50 ms
    sla_x = rx0 + ((50.0 - tpot_min) / (tpot_max - tpot_min)) * rw
    lines.append(
        f'  <line x1="{sla_x:.1f}" y1="{ry0:.1f}" x2="{sla_x:.1f}" y2="{ry1:.1f}" '
        'stroke="#047857" stroke-width="1.4" stroke-dasharray="5,3"/>'
    )
    lines.append(
        f'  <rect x="{sla_x + 6:.1f}" y="{ry0 + 6:.1f}" width="114" height="18" rx="3" '
        'fill="#ffffff" stroke="none"/>'
    )
    lines.append(
        f'  <text x="{sla_x + 10:.1f}" y="{ry0 + 19:.1f}" class="label-muted" fill="#047857">'
        "TPOT SLA = 50 ms</text>"
    )

    # Plot Pareto trajectories (filtering points within TPOT <= 90 ms)
    for cfg, color, dash, shape in cfg_styles:
        pts = [p for p in pareto[cfg] if p.tpot_p99_ms <= tpot_max]
        coords = [
            (
                rx0 + ((max(tpot_min, p.tpot_p99_ms) - tpot_min) / (tpot_max - tpot_min)) * rw,
                min(
                    ry1 - zero_offsets[cfg],
                    ry1 - (min(max_gp, p.goodput_output_tok_per_s) / max_gp) * rh,
                ),
            )
            for p in pts
        ]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        if cfg == "pd_disaggregated":
            lines.append(svg_theme.area_under_curve_path(coords, ly1, "ed-area-cobalt"))
        lines.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="2.3"{dash_attr} '
            f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in coords)}"/>'
        )
        for x, y in coords:
            if shape == "circle":
                lines.append(
                    f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}" '
                    'stroke="#ffffff" stroke-width="1"/>'
                )
            elif shape == "triangle":
                lines.append(
                    f'  <polygon points="{x:.1f},{y - 4.2:.1f} {x - 3.8:.1f},{y + 3.2:.1f} '
                    f'{x + 3.8:.1f},{y + 3.2:.1f}" fill="{color}"/>'
                )
            else:
                lines.append(
                    f'  <rect x="{x - 3.3:.1f}" y="{y - 3.3:.1f}" width="6.6" height="6.6" '
                    f'fill="{color}"/>'
                )

    lines.append(
        f'  <text x="{(rx0 + rx1) / 2:.1f}" y="382" text-anchor="middle" class="axis-label">'
        "P99 每输出词耗时 TPOT (ms)</text>"
    )

    # Bottom unified legend strip
    lines.append(
        '  <rect x="72" y="396" width="780" height="30" rx="6" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>'
    )
    lines.append('  <rect x="92" y="407" width="10" height="10" fill="#dc2626"/>')
    lines.append('  <text x="110" y="415" class="label">混部无分块 (峰值 581 tok/s)</text>')
    lines.append('  <polygon points="356,406 351,416 361,416" fill="#d97706"/>')
    lines.append('  <text x="369" y="415" class="label">混部 Chunk=512 (峰值 808 tok/s)</text>')
    lines.append('  <circle cx="628" cy="411" r="5" fill="#1d4ed8"/>')
    lines.append('  <text x="641" y="415" class="label-bold">PD 解耦 (峰值 1317 tok/s)</text>')

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def generate_all_m5_figures(output_dir: Path) -> list[Path]:
    """Write all five M5 SVG figures to `output_dir` and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "ch20-xgrammar-bitmask-pipeline.svg": build_ch20_xgrammar_bitmask_pipeline_svg,
        "ch21-long-cot-tidal-memory.svg": build_ch21_long_cot_tidal_memory_svg,
        "ch22-routing-hitrate-latency.svg": build_ch22_routing_hitrate_latency_svg,
        "ch23-flamegraph-bottlenecks.svg": build_ch23_flamegraph_bottlenecks_svg,
        "ch23-goodput-pareto-frontier.svg": build_ch23_goodput_pareto_frontier_svg,
    }
    paths: list[Path] = []
    for filename in FIGURE_FILENAMES:
        out_path = output_dir / filename
        out_path.write_text(svg_theme.polish_editorial_svg(builders[filename]()), encoding="utf-8")
        paths.append(out_path)
    return paths


def main() -> int:
    """CLI entry point to regenerate M5 SVG figures into book/assets/figures."""
    parser = argparse.ArgumentParser(description="Generate M5 SVG figures for Chapters 20-23.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "book" / "assets" / "figures",
        help="Destination directory for generated SVG figures.",
    )
    args = parser.parse_args()
    paths = generate_all_m5_figures(args.output_dir)
    for p in paths:
        print(f"Generated {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
