#!/usr/bin/env python3
"""Generate all 18 deterministic static editorial SVG architecture diagrams for the book.

Replaces Mermaid runtime diagrams with unified publication-grade vector SVGs in
``book/assets/figures/`` so both the VitePress web book and the XeLaTeX PDF
render crisp, grayscale-compatible diagrams without client-side JavaScript.
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import svg_theme  # noqa: E402

ARCH_FIGURE_FILENAMES: tuple[str, ...] = (
    "ch01-request-lifecycle.svg",
    "ch02-layer-flow.svg",
    "ch04-kv-flow.svg",
    "ch06-state-machine.svg",
    "ch07-cow-radix.svg",
    "ch08-flash-decoding.svg",
    "ch09-fusion-hbm.svg",
    "ch10-awq-fusion.svg",
    "ch13-architecture.svg",
    "ch13-step-dataflow.svg",
    "ch14-megatron-cancel.svg",
    "ch16-pd-topology.svg",
    "ch17-moe-routing.svg",
    "ch18-mla-absorption.svg",
    "ch20-xgrammar-arch.svg",
    "ch21-epd-arch.svg",
    "ch22-gateway-tiered-arch.svg",
    "ch24-panorama.svg",
)

_ARROW_DEFS = """    <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5"
      markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#3d4756"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5"
      markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#234e85"/>
    </marker>
    <marker id="arr-warm" viewBox="0 0 10 10" refX="8.5" refY="5"
      markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#b83b2a"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5"
      markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d6f63"/>
    </marker>"""


def _svg_start(width: int, height: int, title: str, subtitle: str) -> list[str]:
    lines = svg_theme.editorial_svg_header(width, height, title, defs=_ARROW_DEFS)
    lines.append(f'  <text x="30" y="33" class="title">{escape(title)}</text>')
    lines.append(f'  <text x="30" y="53" class="subtitle">{escape(subtitle)}</text>')
    return lines


def _finish(lines: list[str]) -> str:
    lines.append("</svg>")
    return svg_theme.polish_editorial_svg("\n".join(lines) + "\n")


def _est_text_w(text: str, font_size: float) -> float:
    w = 0.0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef":
            w += font_size * 1.0
        elif ch in " ilI1.,:;!|'\"()[]":
            w += font_size * 0.42
        elif ch in "MWmw@%":
            w += font_size * 0.82
        else:
            w += font_size * 0.6
    return w


def _card(
    lines: list[str],
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    details: tuple[str, ...] = (),
    *,
    fill: str = "#ffffff",
    stroke: str = "#3d4756",
    stroke_w: float = 1.2,
    dash: str = "",
    rx: float = 6.0,
    title_color: str = "#181c24",
    detail_color: str = "#525e70",
    title_fs: float = 11.5,
    detail_fs: float = 10.0,
) -> None:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    lines.append(
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_w:.1f}"{dash_attr}/>'
    )
    total_lines = 1 + len(details)
    line_step = max(detail_fs + 4.0, 14.5)
    block_h = title_fs + (total_lines - 1) * line_step
    start_y = y + (h - block_h) / 2.0 + title_fs * 0.84
    cx = x + w / 2.0
    lines.append(
        f'  <text x="{cx:.1f}" y="{start_y:.1f}" text-anchor="middle" '
        f'font-family="{svg_theme.FONT_SANS}" font-size="{title_fs:.1f}" '
        f'font-weight="700" fill="{title_color}">{escape(title)}</text>'
    )
    for idx, det in enumerate(details, start=1):
        dy = start_y + idx * line_step
        lines.append(
            f'  <text x="{cx:.1f}" y="{dy:.1f}" text-anchor="middle" '
            f'font-family="{svg_theme.FONT_SANS}" font-size="{detail_fs:.1f}" '
            f'fill="{detail_color}">{escape(det)}</text>'
        )


def _group(
    lines: list[str],
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    fill: str = "#f7f6f2",
    stroke: str = "#b5c9e0",
    label_color: str = "#17345c",
    dash: str = "",
) -> None:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    lines.append(
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"{dash_attr}/>'
    )
    lines.append(
        f'  <text x="{x + 12:.1f}" y="{y + 19:.1f}" text-anchor="start" '
        f'class="label-bold" fill="{label_color}">{escape(label)}</text>'
    )


def _diamond(
    lines: list[str],
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    text_lines: tuple[str, ...],
    *,
    fill: str = "#fdf8ec",
    stroke: str = "#945c12",
) -> None:
    pts = (
        f"{cx:.1f},{cy - ry:.1f} {cx + rx:.1f},{cy:.1f} "
        f"{cx:.1f},{cy + ry:.1f} {cx - rx:.1f},{cy:.1f}"
    )
    lines.append(f'  <polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
    fs = 10.5
    step = 13.5
    start_y = cy - (len(text_lines) - 1) * step / 2.0 + 3.8
    for idx, ln in enumerate(text_lines):
        lines.append(
            f'  <text x="{cx:.1f}" y="{start_y + idx * step:.1f}" text-anchor="middle" '
            f'font-family="{svg_theme.FONT_SANS}" font-size="{fs:.1f}" '
            f'font-weight="700" fill="#181c24">{escape(ln)}</text>'
        )


def _arrow(
    lines: list[str],
    pts: list[tuple[float, float]],
    *,
    stroke: str = "#3d4756",
    stroke_w: float = 1.5,
    dash: str = "",
    marker: str = "arr",
    both: bool = False,
) -> None:
    d = " ".join(f"{'M' if i == 0 else 'L'} {x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    start_attr = f' marker-start="url(#{marker})"' if both else ""
    lines.append(
        f'  <path d="{d}" fill="none" stroke="{stroke}" stroke-width="{stroke_w:.1f}"'
        f'{dash_attr}{start_attr} marker-end="url(#{marker})" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )


def _pill_label(
    lines: list[str],
    cx: float,
    cy: float,
    text: str,
    *,
    color: str = "#3d4756",
    bg: str = "#ffffff",
    border: str = "#d8d4ca",
    fs: float = 10.0,
) -> None:
    w = max(36.0, _est_text_w(text, fs) + 12.0)
    h = fs + 7.0
    lines.append(
        f'  <rect x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="4" fill="{bg}" fill-opacity="0.96" stroke="{border}" stroke-width="0.8"/>'
    )
    lines.append(
        f'  <text x="{cx:.1f}" y="{cy + fs * 0.34:.1f}" text-anchor="middle" '
        f'font-family="{svg_theme.FONT_SANS}" font-size="{fs:.1f}" '
        f'font-weight="600" fill="{color}">{escape(text)}</text>'
    )


def build_ch01_request_lifecycle_svg() -> str:
    w, h = 900, 320
    lines = _svg_start(
        w,
        h,
        "一个大语言模型推理请求在服务端的完整生命周期",
        "从文本分词、队列调度、Prefill 首字生成到串行 Decode 流式输出与资源回收",
    )
    _group(
        lines,
        24,
        82,
        274,
        196,
        "CPU 前端与引擎调度",
        fill="#f7f6f2",
        stroke="#d4d0c7",
        label_color="#3d4756",
    )
    _group(
        lines,
        308,
        82,
        416,
        196,
        "GPU 核心计算阶段（Prefill 算力受限 → Decode 访存受限）",
        fill="#eef4fa",
        stroke="#8fb2d9",
        label_color="#17345c",
    )
    _group(
        lines,
        734,
        82,
        142,
        196,
        "收尾回收",
        fill="#f7f6f2",
        stroke="#d4d0c7",
        label_color="#3d4756",
    )

    _card(lines, 36, 126, 116, 68, "1. 文本输入", ("Prompt 字符串",), fill="#ffffff")
    _card(
        lines,
        168,
        126,
        118,
        68,
        "2. 分词器",
        ("Tokenizer", "切分为 Token ID"),
        fill="#ffffff",
    )
    _card(
        lines,
        96,
        214,
        190,
        48,
        "3. 调度与引擎队列",
        ("等待分配 KV 块与批次槽位",),
        fill="#ffffff",
    )
    _card(
        lines,
        320,
        126,
        182,
        72,
        "4. GPU 预填充 (Prefill)",
        ("并行处理全量输入", "写出 KV 并生成第 1 词"),
        fill="#dde8f5",
        stroke="#234e85",
        stroke_w=1.4,
    )
    _card(
        lines,
        522,
        126,
        190,
        72,
        "5. GPU 逐字解码 (Decode)",
        ("每步读全量 KV 生成 1 词", "流式推回客户端"),
        fill="#dfefe7",
        stroke="#1d6f63",
        stroke_w=1.4,
    )
    _card(
        lines,
        744,
        126,
        122,
        68,
        "6. 逆分词与释放",
        ("回收 KV 块", "请求结束"),
        fill="#ffffff",
    )

    _arrow(lines, [(152, 160), (168, 160)])
    _arrow(lines, [(227, 194), (227, 214)])
    _arrow(lines, [(286, 238), (411, 238), (411, 198)], stroke="#234e85", marker="arr-blue")
    _arrow(lines, [(502, 162), (522, 162)], stroke="#234e85", marker="arr-blue")
    # Self-loop on Decode
    _arrow(
        lines,
        [(638, 198), (638, 236), (596, 236), (596, 198)],
        stroke="#1d6f63",
        marker="arr-teal",
    )
    _pill_label(lines, 617, 250, "未遇到终止符，循环解码", color="#1d6f63", border="#a8d9d0")
    _arrow(lines, [(712, 160), (744, 160)])
    _pill_label(lines, 728, 114, "EOS / 上限", color="#3d4756", fs=9.5)
    lines.append(
        '  <text x="30" y="302" class="label-muted">'
        "注：Prefill 阶段决定首字延迟 TTFT，Decode 阶段决定字间延迟 ITL 与流式生成节奏。</text>"
    )
    return _finish(lines)


def build_ch02_layer_flow_svg() -> str:
    w, h = 840, 520
    lines = _svg_start(
        w,
        h,
        "单个现代 Decoder-only Transformer 层的完整张量形状流",
        "Prefill 时 S = Prompt 长度；Decode 时 S = 1 且历史上下文长度为 S_ctx",
    )

    # Attention block container & FFN block container
    _group(
        lines,
        120,
        82,
        692,
        214,
        "注意力子层（RMSNorm + RoPE + 分组查询因果注意力 GQA）",
        fill="#f7f6f2",
        stroke="#d4d0c7",
    )
    _group(
        lines,
        120,
        310,
        692,
        178,
        "前馈子层（RMSNorm + SwiGLU 门控双投影）",
        fill="#f7f6f2",
        stroke="#d4d0c7",
    )

    # Left input / residual nodes
    _card(lines, 24, 152, 84, 52, "层输入 X", ("[S, d]",), fill="#dde8f5", stroke="#234e85")
    _card(lines, 132, 154, 84, 48, "RMSNorm", (), fill="#ffffff")

    _card(lines, 240, 112, 132, 42, "Q 投影 + RoPE", ("[S, H_Q, d_h]",), fill="#ffffff")
    _card(lines, 240, 166, 132, 42, "K 投影 + RoPE", ("[S, H_KV, d_h]",), fill="#ffffff")
    _card(lines, 240, 220, 132, 42, "V 投影 W_V", ("[S, H_KV, d_h]",), fill="#ffffff")

    _card(
        lines,
        396,
        186,
        156,
        68,
        "读写 KV Cache",
        ("追加 k,v 并读历史", "[S_ctx, H_KV, d_h]"),
        fill="#eef4fa",
        stroke="#234e85",
        stroke_w=1.4,
    )
    _card(
        lines,
        396,
        112,
        156,
        54,
        "因果 GQA 注意力",
        ("分数 [H_Q, S, S_ctx]", "输出 [S, d]"),
        fill="#ffffff",
        stroke="#234e85",
    )
    _card(lines, 574, 112, 106, 54, "输出投影 W_O", ("[S, d]",), fill="#ffffff")
    _card(lines, 702, 152, 98, 52, "残差相加 X₁", ("[S, d]",), fill="#dfefe7", stroke="#1d6f63")

    # Attention arrows
    _arrow(lines, [(108, 178), (132, 178)])
    _arrow(lines, [(216, 178), (228, 178), (228, 133), (240, 133)])
    _arrow(lines, [(216, 178), (240, 178)])
    _arrow(lines, [(216, 178), (228, 178), (228, 241), (240, 241)])
    _arrow(lines, [(372, 133), (396, 133)])
    _arrow(lines, [(372, 187), (384, 187), (384, 210), (396, 210)])
    _arrow(lines, [(372, 241), (384, 241), (384, 232), (396, 232)])
    _arrow(lines, [(474, 186), (474, 166)], stroke="#234e85", marker="arr-blue")
    _arrow(lines, [(552, 139), (574, 139)])
    _arrow(lines, [(680, 139), (751, 139), (751, 152)])
    # Residual bypass 1
    _arrow(
        lines,
        [(66, 204), (66, 282), (751, 282), (751, 204)],
        stroke="#525e70",
        dash="5,3",
    )
    _pill_label(lines, 410, 282, "残差捷径 +", color="#3d4756", fs=9.5)

    # Link X1 to FFN RMSNorm
    _card(lines, 132, 368, 84, 48, "RMSNorm", (), fill="#ffffff")
    _arrow(lines, [(780, 204), (780, 302), (104, 302), (104, 392), (132, 392)])

    _card(
        lines,
        240,
        344,
        146,
        46,
        "Gate 投影 + SiLU",
        ("[S, d_ffn]",),
        fill="#ffffff",
    )
    _card(lines, 240, 404, 146, 46, "Up 投影 W_up", ("[S, d_ffn]",), fill="#ffffff")
    _card(lines, 408, 372, 102, 52, "逐元素乘 ⊙", ("[S, d_ffn]",), fill="#ffffff")
    _card(lines, 532, 372, 146, 52, "Down 投影 W_down", ("[S, d]",), fill="#ffffff")
    _card(
        lines,
        700,
        368,
        102,
        58,
        "层输出 X₂",
        ("送往下一层", "[S, d]"),
        fill="#dde8f5",
        stroke="#234e85",
    )

    _arrow(lines, [(216, 392), (228, 392), (228, 367), (240, 367)])
    _arrow(lines, [(216, 392), (228, 392), (228, 427), (240, 427)])
    _arrow(lines, [(386, 367), (397, 367), (397, 390), (408, 390)])
    _arrow(lines, [(386, 427), (397, 427), (397, 408), (408, 408)])
    _arrow(lines, [(510, 398), (532, 398)])
    _arrow(lines, [(678, 398), (700, 398)])
    # Residual bypass 2
    _arrow(
        lines,
        [(104, 392), (104, 472), (755, 472), (755, 426)],
        stroke="#525e70",
        dash="5,3",
    )
    _pill_label(lines, 430, 472, "残差捷径 +", color="#3d4756", fs=9.5)

    lines.append(
        '  <text x="30" y="505" class="label-muted">'
        "注：每个 Transformer 层包含 4 个注意力投影与 3 个 SwiGLU 线性投影，"
        "KV Cache 仅保存压缩后的 K、V 状态。</text>"
    )
    return _finish(lines)


def build_ch04_kv_flow_svg() -> str:
    w, h = 840, 420
    lines = _svg_start(
        w,
        h,
        "Prefill 并行写入与 Decode 增量追加读取 KV Cache 数据流对比",
        "Prefill 一次性写入整段 Prompt 历史，Decode 每步仅追加 1 行新 (k_t, v_t) 并全量读取历史 KV",
    )

    _group(
        lines,
        24,
        84,
        792,
        104,
        "Prefill 阶段（并行处理 S 个 Prompt 词元）",
        fill="#eef4fa",
        stroke="#8fb2d9",
        label_color="#17345c",
    )
    _card(lines, 42, 118, 148, 54, "输入矩阵 X", ("[S, d]",), fill="#ffffff")
    _card(
        lines,
        266,
        116,
        228,
        58,
        "并行 QKV 投影 + RoPE",
        ("Q:[S, H_Q, d_h], K,V:[S, H_KV, d_h]",),
        fill="#ffffff",
        stroke="#234e85",
    )
    _card(
        lines,
        578,
        116,
        216,
        58,
        "因果矩阵自注意力",
        ("(GEMM 算力受限)",),
        fill="#ffffff",
        stroke="#234e85",
    )
    _arrow(lines, [(190, 145), (266, 145)])
    _arrow(lines, [(494, 145), (578, 145)])

    # Central KV Cache Pool
    _card(
        lines,
        230,
        218,
        380,
        56,
        "显存 KV Cache 池（每层持久化存储）",
        ("存储历史 K, V 张量：[S_ctx, H_KV, d_h]",),
        fill="#fdf8ec",
        stroke="#945c12",
        stroke_w=1.5,
    )

    _group(
        lines,
        24,
        304,
        792,
        100,
        "Decode 阶段第 t 步（仅处理 1 个最新生成词元）",
        fill="#edf7f5",
        stroke="#a8d9d0",
        label_color="#185240",
    )
    _card(lines, 42, 336, 148, 52, "最新词元 x_t", ("[1, d]",), fill="#ffffff")
    _card(
        lines,
        266,
        334,
        228,
        56,
        "单步 QKV 投影 + RoPE",
        ("q_t, k_t, v_t (各 1 行)",),
        fill="#ffffff",
        stroke="#1d6f63",
    )
    _card(
        lines,
        552,
        330,
        244,
        62,
        "单步解码注意力",
        ("q_t · K₁:tᵀ → 加权 V₁:t", "(GEMV 访存受限)"),
        fill="#ffffff",
        stroke="#1d6f63",
    )
    _arrow(lines, [(190, 362), (266, 362)])
    _arrow(lines, [(494, 362), (552, 362)])

    # Connectors to KV Cache
    _arrow(lines, [(380, 174), (380, 218)], stroke="#234e85", stroke_w=2.0, marker="arr-blue")
    _pill_label(lines, 380, 196, "一次性写入初始历史", color="#234e85", border="#8fb2d9", fs=9.5)

    _arrow(lines, [(380, 334), (380, 274)], stroke="#1d6f63", stroke_w=2.0, marker="arr-teal")
    _pill_label(lines, 356, 304, "追加写入 (k_t, v_t)", color="#1d6f63", border="#a8d9d0", fs=9.5)

    _arrow(
        lines,
        [(560, 274), (560, 304), (668, 304), (668, 330)],
        stroke="#b83b2a",
        stroke_w=2.0,
        marker="arr-warm",
    )
    _pill_label(
        lines, 616, 294, "全量读取历史 K₁:t, V₁:t", color="#b83b2a", border="#e3a79d", fs=9.5
    )
    return _finish(lines)


def build_ch06_state_machine_svg() -> str:
    w, h = 820, 340
    lines = _svg_start(
        w,
        h,
        "连续批处理引擎中请求的四态生命周期状态机",
        "迭代级调度在每步前向间隙完成早退出、显存抢占与动态插队准入",
    )

    # Start & end terminal circles
    lines.append('  <circle cx="52" cy="176" r="10" fill="#181c24"/>')
    lines.append(
        '  <circle cx="766" cy="176" r="12" fill="none" stroke="#181c24" stroke-width="2"/>'
    )
    lines.append('  <circle cx="766" cy="176" r="7" fill="#181c24"/>')

    _card(
        lines,
        130,
        142,
        136,
        68,
        "WAITING",
        ("等待队列", "已分词待准入"),
        fill="#ffffff",
        stroke="#3d4756",
        stroke_w=1.4,
    )
    _card(
        lines,
        366,
        142,
        152,
        68,
        "RUNNING",
        ("正在活跃迭代", "占用 KV 块与槽位"),
        fill="#dde8f5",
        stroke="#234e85",
        stroke_w=1.6,
    )
    _card(
        lines,
        366,
        248,
        152,
        64,
        "PREEMPTED",
        ("被抢占暂停", "等待显存释放恢复"),
        fill="#f8e5e1",
        stroke="#b83b2a",
        stroke_w=1.4,
        dash="5,3",
    )
    _card(
        lines,
        594,
        142,
        128,
        68,
        "FINISHED",
        ("生成结束", "等待回收资源"),
        fill="#dfefe7",
        stroke="#1d6f63",
        stroke_w=1.4,
    )

    _arrow(lines, [(62, 176), (130, 176)])
    _pill_label(lines, 96, 152, "新请求分词", fs=9.5)

    _arrow(lines, [(266, 176), (366, 176)], stroke="#234e85", marker="arr-blue")
    _pill_label(lines, 316, 152, "槽位与显存充裕", color="#234e85", border="#8fb2d9", fs=9.5)

    # Self-loop on RUNNING
    _arrow(
        lines,
        [(412, 142), (412, 102), (472, 102), (472, 142)],
        stroke="#234e85",
        marker="arr-blue",
    )
    _pill_label(
        lines, 442, 92, "迭代一步，未命中终止条件", color="#234e85", border="#8fb2d9", fs=9.5
    )

    # RUNNING -> PREEMPTED & PREEMPTED -> RUNNING
    _arrow(lines, [(482, 210), (482, 248)], stroke="#b83b2a", marker="arr-warm")
    _pill_label(
        lines,
        578,
        229,
        "活跃序列增长耗尽显存，按策略抢占",
        color="#b83b2a",
        border="#e3a79d",
        fs=9.5,
    )

    _arrow(lines, [(402, 248), (402, 210)], stroke="#1d6f63", marker="arr-teal")
    _pill_label(
        lines,
        294,
        229,
        "显存释放后唤醒（Swap-in 或重算）",
        color="#1d6f63",
        border="#a8d9d0",
        fs=9.5,
    )

    # RUNNING -> FINISHED -> [*]
    _arrow(lines, [(518, 176), (594, 176)], stroke="#1d6f63", marker="arr-teal")
    _pill_label(lines, 556, 150, "EOS / 上限 / 取消", color="#1d6f63", border="#a8d9d0", fs=9.5)

    _arrow(lines, [(722, 176), (754, 176)])
    _pill_label(lines, 738, 148, "释放块", fs=9.0)
    return _finish(lines)


def build_ch07_cow_radix_svg() -> str:
    w, h = 860, 410
    lines = _svg_start(
        w,
        h,
        "Radix Tree 前缀缓存共享、CoW 分叉与叶节点优先 LRU 淘汰",
        "活跃引用计数 ref > 0 受保护；仅对 ref = 0 的最久未访问叶节点优先执行缓存回收",
    )

    _card(
        lines,
        290,
        84,
        280,
        58,
        "根节点：共享系统提示词",
        ("块 [PB 7, PB 9] ｜ ref=2（活跃受保护）",),
        fill="#dde8f5",
        stroke="#234e85",
        stroke_w=1.6,
    )
    _card(
        lines,
        74,
        192,
        280,
        58,
        "用户 1 多轮历史",
        ("块 [PB 12] ｜ ref=2（分支 A/B 共享）",),
        fill="#eef4fa",
        stroke="#234e85",
        stroke_w=1.3,
    )
    _card(
        lines,
        506,
        192,
        280,
        58,
        "用户 2 历史会话（已结束）",
        ("块 [PB 15] ｜ ref=0（内部缓存节点）",),
        fill="#f7f6f2",
        stroke="#647084",
    )

    _card(
        lines,
        24,
        312,
        184,
        58,
        "用户 1 并行采样分支 A",
        ("块 [PB 19] ｜ ref=1（CoW 私有）",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )
    _card(
        lines,
        226,
        312,
        184,
        58,
        "用户 1 并行采样分支 B",
        ("块 [PB 21] ｜ ref=1（CoW 私有）",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )

    _card(
        lines,
        442,
        312,
        196,
        58,
        "用户 2 第 2 轮尾块（最旧）",
        ("块 [PB 23] ｜ ref=0（优先淘汰叶）",),
        fill="#f8e5e1",
        stroke="#b83b2a",
        stroke_w=1.6,
        dash="5,3",
    )
    _card(
        lines,
        650,
        312,
        198,
        58,
        "用户 2 追问分支（近期命中）",
        ("块 [PB 25] ｜ ref=0（保留叶）",),
        fill="#ffffff",
        stroke="#647084",
    )

    _arrow(lines, [(370, 142), (214, 192)])
    _arrow(lines, [(490, 142), (646, 192)])

    _arrow(lines, [(174, 250), (116, 312)], stroke="#1d6f63", marker="arr-teal")
    _arrow(lines, [(254, 250), (318, 312)], stroke="#1d6f63", marker="arr-teal")
    _pill_label(lines, 214, 280, "CoW 写时分叉", color="#1d6f63", border="#a8d9d0", fs=9.5)

    _arrow(lines, [(606, 250), (540, 312)], stroke="#b83b2a", dash="4,3", marker="arr-warm")
    _arrow(lines, [(686, 250), (749, 312)])
    _pill_label(lines, 550, 280, "LRU 优先淘汰", color="#b83b2a", border="#e3a79d", fs=9.5)

    lines.append(
        '  <text x="30" y="394" class="label-muted">'
        "注：系统优先回收虚线标记的 ref=0 最久未访问叶节点 [PB 23]，"
        "从而保留内部节点 [PB 15] 与活跃共享前缀。</text>"
    )
    return _finish(lines)


def build_ch08_flash_decoding_svg() -> str:
    w, h = 860, 340
    lines = _svg_start(
        w,
        h,
        "FlashDecoding Split-K 并行注意力与 Log-Sum-Exp 归约流程",
        "沿历史 KV 序列维切分为 P 份喂饱全卡 SM，再通过轻量归约核精确合并局部输出",
    )

    _card(
        lines,
        22,
        158,
        156,
        66,
        "单步 Query 向量 q_t",
        ("[1, d_h]",),
        fill="#dde8f5",
        stroke="#234e85",
        stroke_w=1.4,
    )

    _group(
        lines,
        214,
        84,
        384,
        226,
        "阶段 1：KV 序列切分 P 份并行（喂饱 132 个 SM）",
        fill="#f7f6f2",
        stroke="#8fb2d9",
        label_color="#17345c",
    )
    _card(
        lines,
        232,
        114,
        348,
        52,
        "Split 1 (SM 组 A)：处理 K₁, V₁",
        ("输出局部状态 (ô[1], LSE[1])",),
        fill="#ffffff",
        stroke="#234e85",
    )
    _card(
        lines,
        232,
        178,
        348,
        52,
        "Split 2 (SM 组 B)：处理 K₂, V₂",
        ("输出局部状态 (ô[2], LSE[2])",),
        fill="#ffffff",
        stroke="#234e85",
    )
    _card(
        lines,
        232,
        242,
        348,
        52,
        "Split P (SM 组 Z)：处理 K_P, V_P",
        ("输出局部状态 (ô[P], LSE[P])",),
        fill="#ffffff",
        stroke="#234e85",
    )

    _card(
        lines,
        640,
        146,
        196,
        90,
        "阶段 2：轻量归约核",
        ("Reduction Kernel", "按 LSE[p] = m[p] + ln(l[p])", "精确加权合并 → 输出 o_t"),
        fill="#dfefe7",
        stroke="#1d6f63",
        stroke_w=1.5,
    )

    for y_mid in (140, 204, 268):
        _arrow(lines, [(178, 191), (198, 191), (198, y_mid), (232, y_mid)])
        _arrow(
            lines,
            [(580, y_mid), (612, y_mid), (612, 191), (640, 191)],
            stroke="#1d6f63",
            marker="arr-teal",
        )
    return _finish(lines)


def build_ch09_fusion_hbm_svg() -> str:
    w, h = 880, 420
    lines = _svg_start(
        w,
        h,
        "Add + RMSNorm 与 SwiGLU 算子融合前后的片外 HBM 读写路径对比",
        "算子融合把中间张量锁在片上寄存器/SRAM 中，彻底消除冗余的 HBM 往返流量",
    )

    # Band 1: Unfused
    _group(
        lines,
        24,
        82,
        832,
        96,
        "融合前：独立内核（中间张量 Y 反复落地片外 HBM）",
        fill="#fcf3f1",
        stroke="#e3a79d",
        label_color="#9c3022",
    )
    _card(lines, 38, 114, 128, 50, "HBM 读 X, R", ("(2Md)",), fill="#ffffff")
    _card(lines, 204, 114, 110, 50, "核 1：Add", ("Y = X + R",), fill="#ffffff", stroke="#b83b2a")
    _card(
        lines,
        366,
        114,
        136,
        50,
        "HBM 中间张量 Y",
        ("写 1Md + 读 1Md",),
        fill="#f8e5e1",
        stroke="#b83b2a",
        dash="4,3",
    )
    _card(
        lines,
        554,
        114,
        126,
        50,
        "核 2：RMSNorm",
        ("Z = RMSNorm(Y)·γ",),
        fill="#ffffff",
        stroke="#b83b2a",
    )
    _card(lines, 718, 114, 124, 50, "输出 Z", ("总访存 5Md + d",), fill="#ffffff")
    _arrow(lines, [(166, 139), (204, 139)])
    _arrow(lines, [(314, 139), (366, 139)], stroke="#b83b2a", marker="arr-warm")
    _arrow(lines, [(502, 139), (554, 139)], stroke="#b83b2a", marker="arr-warm")
    _arrow(lines, [(680, 139), (718, 139)])

    # Band 2: Fused Add + RMSNorm
    _group(
        lines,
        24,
        192,
        832,
        98,
        "融合后：单核原地流式闭环（零中间落盘）",
        fill="#edf7f5",
        stroke="#a8d9d0",
        label_color="#185240",
    )
    _card(lines, 38, 224, 146, 52, "HBM 读 X, R, γ", ("(2Md + d)",), fill="#ffffff")
    _card(
        lines,
        244,
        222,
        290,
        56,
        "融合核：Fused Add + RMSNorm",
        ("寄存器内算 Y = X + R 并原地规约均值与 Z",),
        fill="#dfefe7",
        stroke="#1d6f63",
        stroke_w=1.5,
    )
    _card(
        lines,
        594,
        222,
        248,
        56,
        "一次写出 Y 与 Z (2Md)",
        ("总访存 4Md + d（若不留 Y 仅 3Md + d）",),
        fill="#ffffff",
        stroke="#1d6f63",
    )
    _arrow(lines, [(184, 250), (244, 250)], stroke="#1d6f63", marker="arr-teal")
    _arrow(lines, [(534, 250), (594, 250)], stroke="#1d6f63", marker="arr-teal")

    # Band 3: SwiGLU
    _group(
        lines,
        24,
        304,
        832,
        98,
        "SwiGLU 激活融合对比（作用于超宽 d_ffn 维）",
        fill="#f7f6f2",
        stroke="#d4d0c7",
        label_color="#17345c",
    )
    _card(
        lines,
        38,
        336,
        312,
        52,
        "独立 2 核：SiLU(2Md_ffn) + Mul(3Md_ffn)",
        ("合计 5 M d_ffn b 字节",),
        fill="#ffffff",
    )
    _card(
        lines,
        528,
        336,
        314,
        52,
        "融合 1 核 FusedSiLUMul：仅 3 M d_ffn b",
        ("直省 40.0% HBM 带宽（理论 1.67× 提速）",),
        fill="#dde8f5",
        stroke="#234e85",
        stroke_w=1.4,
    )
    _arrow(lines, [(350, 362), (528, 362)], stroke="#234e85", dash="5,3", marker="arr-blue")
    _pill_label(lines, 439, 344, "寄存器内算 SiLU(G)·U", color="#234e85", border="#8fb2d9", fs=9.5)
    return _finish(lines)


def build_ch10_awq_fusion_svg() -> str:
    w, h = 880, 420
    lines = _svg_start(
        w,
        h,
        "AWQ 激活感知等价缩放与前置 RMSNorm 权重静态融合",
        "通过 (X·S⁻¹)(S·W) 保护显著权重通道并把 S⁻¹ 离线吸收进前置 γ，实现零线上开销",
    )

    # Row 1: Before
    _group(
        lines,
        24,
        80,
        832,
        94,
        "离线变换前：原始计算图（关键通道权重被截断放大）",
        fill="#fcf3f1",
        stroke="#e3a79d",
        label_color="#9c3022",
    )
    _card(lines, 38, 112, 114, 48, "输入隐状态 h", (), fill="#ffffff")
    _card(lines, 182, 112, 128, 48, "RMSNorm", ("乘以权重 γ",), fill="#ffffff")
    _card(
        lines,
        396,
        112,
        232,
        48,
        "线性层 INT4 量化 W",
        ("小权重 W_j 截断误差被放大 50×",),
        fill="#f8e5e1",
        stroke="#b83b2a",
    )
    _card(lines, 676, 112, 166, 48, "输出 Y", ("误差 0.7214",), fill="#ffffff", stroke="#b83b2a")
    _arrow(lines, [(152, 136), (182, 136)])
    _arrow(lines, [(310, 136), (396, 136)], stroke="#b83b2a", marker="arr-warm")
    _pill_label(lines, 353, 114, "大激活 X_j=50", color="#b83b2a", border="#e3a79d", fs=9.0)
    _arrow(lines, [(628, 136), (676, 136)])

    # Row 2: Equivalent S
    _group(
        lines,
        24,
        190,
        832,
        96,
        "数学等价变换：插入对角缩放矩阵 S（精确恒等）",
        fill="#eef4fa",
        stroke="#8fb2d9",
        label_color="#17345c",
    )
    _card(lines, 38, 222, 114, 48, "输入隐状态 h", (), fill="#ffffff")
    _card(lines, 178, 222, 114, 48, "RMSNorm (γ)", (), fill="#ffffff")
    _card(
        lines, 318, 222, 140, 48, "激活缩放 S⁻¹", ("X̃ = X / s",), fill="#ffffff", stroke="#234e85"
    )
    _card(
        lines,
        484,
        222,
        168,
        48,
        "权重量化 S·W",
        ("W̃ = s·W 获更高精度",),
        fill="#dde8f5",
        stroke="#234e85",
    )
    _card(
        lines, 676, 222, 166, 48, "输出 Y", ("误差锐降至 0.1040",), fill="#ffffff", stroke="#234e85"
    )
    _arrow(lines, [(152, 246), (178, 246)])
    _arrow(lines, [(292, 246), (318, 246)])
    _arrow(lines, [(458, 246), (484, 246)])
    _arrow(lines, [(652, 246), (676, 246)])

    # Row 3: Fused
    _group(
        lines,
        24,
        302,
        832,
        98,
        "离线静态融合后：线上推理零运行时开销",
        fill="#edf7f5",
        stroke="#a8d9d0",
        label_color="#185240",
    )
    _card(lines, 38, 336, 114, 48, "输入隐状态 h", (), fill="#ffffff")
    _card(
        lines,
        182,
        334,
        204,
        52,
        "融合后 RMSNorm",
        ("新权重 γ̃ = γ / s（离线算毕）",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )
    _card(
        lines,
        464,
        334,
        182,
        52,
        "W4A16 量化线性层",
        ("直接存储 Q(s · W)",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )
    _card(
        lines,
        676,
        334,
        166,
        52,
        "输出 Y",
        ("零额外算子，精度提升 6.93×",),
        fill="#ffffff",
        stroke="#1d6f63",
    )
    _arrow(lines, [(152, 360), (182, 360)])
    _arrow(lines, [(386, 360), (464, 360)], stroke="#1d6f63", marker="arr-teal")
    _pill_label(lines, 425, 336, "平滑 X̃", color="#1d6f63", border="#a8d9d0", fs=9.0)
    _arrow(lines, [(646, 360), (676, 360)])
    return _finish(lines)


def build_ch13_architecture_svg() -> str:
    w, h = 840, 440
    lines = _svg_start(
        w,
        h,
        "Mini-vLLM 单卡推理引擎四层模块依赖与核心状态边界",
        "控制循环、迭代调度、分页块池与打包执行层职责严格解耦，不跨越边界直接操作底层数组",
    )

    layers = [
        (
            84,
            "1. 顶层引擎控制循环（MiniLLMEngine）",
            "add_request() / step() / run_to_completion()",
            "维护 SequenceGroup 生命周期、驱动迭代与回收已完工请求",
            "#dde8f5",
            "#234e85",
        ),
        (
            174,
            "2. 迭代级调度器（ContinuousScheduler）",
            "waiting 队列 + running 列表",
            "Chunked Prefill Token Budget 控制 ｜ 早退出 ｜ 动态插队 ｜ 显存抢占",
            "#eef4fa",
            "#234e85",
        ),
        (
            264,
            "3. 分页显存虚拟化层（BlockManager）",
            "PhysicalBlock 固定块池 + LRU free_blocks 双向队列",
            "逻辑-物理 BlockTable ｜ ref_count ｜ Copy-on-Write ｜ 链式哈希前缀缓存",
            "#fdf8ec",
            "#945c12",
        ),
        (
            354,
            "4. 打包执行与采样层（ModelRunner + ToyCausalAttentionModel）",
            "消费 ScheduledBatch（input_ids / positions / cu_seqlens_q / slot_mapping）",
            "按物理页读写 K/V ｜ 精确分页因果注意力 ｜ Greedy / Temperature 采样",
            "#dfefe7",
            "#1d6f63",
        ),
    ]

    for y, title, sub1, sub2, fill, stroke in layers:
        _card(
            lines,
            34,
            y,
            516,
            66,
            title,
            (sub1, sub2),
            fill=fill,
            stroke=stroke,
            stroke_w=1.4,
        )

    # Right side interaction bus lines (clean, non-overlapping)
    _arrow(lines, [(292, 150), (292, 174)], stroke="#234e85", marker="arr-blue")
    _pill_label(lines, 292, 162, "排程计划", color="#234e85", border="#8fb2d9", fs=9.5)

    _arrow(lines, [(292, 240), (292, 264)], stroke="#945c12")
    _pill_label(lines, 292, 252, "前缀查询 / 申请与抢占释放", color="#945c12", fs=9.5)

    _arrow(
        lines, [(550, 117), (664, 117), (664, 387), (550, 387)], stroke="#1d6f63", marker="arr-teal"
    )
    _pill_label(
        lines,
        664,
        246,
        "派发 ScheduledBatch 并取回 Logits",
        color="#1d6f63",
        border="#a8d9d0",
        fs=9.5,
    )

    _arrow(
        lines,
        [(550, 134), (620, 134), (620, 292), (550, 292)],
        stroke="#234e85",
        dash="4,3",
        marker="arr-blue",
    )
    _pill_label(
        lines, 620, 206, "完工注册满块与释放块表", color="#234e85", border="#8fb2d9", fs=9.5
    )

    _arrow(lines, [(292, 354), (292, 330)], stroke="#1d6f63", marker="arr-teal")
    _pill_label(
        lines,
        292,
        342,
        "按 slot_mapping 写 / block_table 读 KV",
        color="#1d6f63",
        border="#a8d9d0",
        fs=9.5,
    )
    return _finish(lines)


def build_ch13_step_dataflow_svg() -> str:
    w, h = 900, 350
    lines = _svg_start(
        w,
        h,
        "Mini-vLLM 单步迭代（Engine.step）数据流与抢占闭环",
        "先保障运行中请求并在显存告急时 LIFO 抢占，再准入等待队列并扁平打包执行",
    )

    _card(
        lines,
        20,
        104,
        152,
        68,
        "1. 调度 running 队列",
        ("优先保障 Decode", "与续跑切片"),
        fill="#dde8f5",
        stroke="#234e85",
    )
    _diamond(lines, 250, 138, 58, 42, ("空闲物理块", "够用吗？"))
    _card(
        lines,
        158,
        228,
        184,
        74,
        "抢占队尾最晚入队序列",
        ("释放块 + computed=0", "压回 waiting 队头"),
        fill="#f8e5e1",
        stroke="#b83b2a",
        dash="4,3",
    )
    _card(
        lines,
        348,
        104,
        154,
        68,
        "2. 准入 waiting 队列",
        ("预算/槽位有余时", "先查前缀缓存再分配"),
        fill="#eef4fa",
        stroke="#234e85",
    )
    _card(
        lines,
        518,
        104,
        176,
        68,
        "3. 构造 ScheduledBatch",
        ("input_ids / positions", "cu_seqlens_q / slot_map"),
        fill="#ffffff",
    )
    _card(
        lines,
        712,
        104,
        164,
        68,
        "4. ModelRunner 执行",
        ("写物理 KV 页", "算分页因果注意力"),
        fill="#dfefe7",
        stroke="#1d6f63",
    )
    _card(
        lines,
        634,
        228,
        242,
        74,
        "5. 推进状态与采样",
        ("register_full_blocks 注册前缀", "computed == total 时采样新词"),
        fill="#ffffff",
    )
    _card(
        lines,
        376,
        228,
        222,
        74,
        "6. 早退出回收",
        ("命中 EOS 或达 max_tokens 即移除", "物理块退回 LRU free 池"),
        fill="#dfefe7",
        stroke="#1d6f63",
    )

    _arrow(lines, [(172, 138), (192, 138)])
    _arrow(lines, [(272, 164.1), (272, 228)], stroke="#b83b2a", marker="arr-warm")
    _pill_label(lines, 302, 198, "不足", color="#b83b2a", border="#e3a79d", fs=9.5)
    _arrow(lines, [(228, 228), (228, 164.1)], stroke="#b83b2a", marker="arr-warm")

    _arrow(lines, [(308, 138), (348, 138)], stroke="#1d6f63", marker="arr-teal")
    _pill_label(lines, 328, 114, "充足", color="#1d6f63", border="#a8d9d0", fs=9.0)

    _arrow(lines, [(502, 138), (518, 138)])
    _arrow(lines, [(694, 138), (712, 138)])
    _arrow(lines, [(794, 172), (794, 228)])
    _arrow(lines, [(634, 265), (598, 265)])
    return _finish(lines)


def build_ch14_megatron_cancel_svg() -> str:
    w, h = 880, 320
    lines = _svg_start(
        w,
        h,
        "Megatron-LM 列切分与行切分对消数据流（TP = 2）",
        "第一层列切分产出天然分片结果，第二层行切分紧接其后，整块仅在出口发生 1 次 All-Reduce",
    )

    _card(
        lines,
        20,
        148,
        116,
        66,
        "输入隐藏状态 X",
        ("各卡持有完整副本",),
        fill="#ffffff",
    )
    _card(
        lines,
        160,
        96,
        148,
        62,
        "GPU 0 列切分",
        ("W_gate0, W_up0 / QKV0",),
        fill="#dde8f5",
        stroke="#234e85",
    )
    _card(
        lines,
        160,
        204,
        148,
        62,
        "GPU 1 列切分",
        ("W_gate1, W_up1 / QKV1",),
        fill="#dde8f5",
        stroke="#234e85",
    )
    _card(
        lines,
        330,
        96,
        156,
        62,
        "GPU 0 本地激活/Attn",
        ("(跨卡通信 = 0)",),
        fill="#f7f6f2",
    )
    _card(
        lines,
        330,
        204,
        156,
        62,
        "GPU 1 本地激活/Attn",
        ("(跨卡通信 = 0)",),
        fill="#f7f6f2",
    )
    _card(
        lines,
        508,
        96,
        140,
        62,
        "GPU 0 行切分",
        ("W_down0 / W_O0 → O₀",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )
    _card(
        lines,
        508,
        204,
        140,
        62,
        "GPU 1 行切分",
        ("W_down1 / W_O1 → O₁",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )
    _card(
        lines,
        670,
        146,
        98,
        70,
        "All-Reduce",
        ("(Sum)", "O₀ + O₁"),
        fill="#f8e5e1",
        stroke="#b83b2a",
        stroke_w=1.5,
    )
    _card(
        lines,
        790,
        146,
        70,
        70,
        "输出 Y",
        ("各卡同步",),
        fill="#ffffff",
    )

    _arrow(lines, [(136, 181), (148, 181), (148, 127), (160, 127)])
    _arrow(lines, [(136, 181), (148, 181), (148, 235), (160, 235)])
    _arrow(lines, [(308, 127), (330, 127)])
    _arrow(lines, [(308, 235), (330, 235)])
    _arrow(lines, [(486, 127), (508, 127)])
    _arrow(lines, [(486, 235), (508, 235)])
    _arrow(
        lines, [(648, 127), (659, 127), (659, 168), (670, 168)], stroke="#b83b2a", marker="arr-warm"
    )
    _arrow(
        lines, [(648, 235), (659, 235), (659, 194), (670, 194)], stroke="#b83b2a", marker="arr-warm"
    )
    _arrow(lines, [(768, 181), (790, 181)])
    lines.append(
        '  <text x="30" y="298" class="label-muted">'
        "注：残差相加与 RMSNorm 均在各卡本地完成；SP 序列并行则将出口 All-Reduce "
        "拆为 Reduce-Scatter + All-Gather。</text>"
    )
    return _finish(lines)


def build_ch16_pd_topology_svg() -> str:
    w, h = 880, 390
    lines = _svg_start(
        w,
        h,
        "传统混部架构（Colocation）与现代 PD 物理解耦集群拓扑对比",
        "PD 解耦将算力受限的 Prefill 与带宽受限的 Decode 物理隔离，"
        "彻底消除长输入对全批 TTFT/ITL 干扰",
    )

    # Top: Colocation
    _group(
        lines,
        24,
        82,
        832,
        90,
        "传统混部架构（Colocation）",
        fill="#fcf3f1",
        stroke="#e3a79d",
        label_color="#9c3022",
    )
    _card(lines, 44, 112, 180, 48, "长/短混合请求流", (), fill="#ffffff")
    _card(
        lines,
        304,
        108,
        526,
        54,
        "统一 GPU 实例池（Prefill 与 Decode 争抢算力与 HBM 带宽）",
        ("被迫共享同一 TP 并行度与硬件型号，长输入尖刺直接撞击在线 Decode 尾延迟",),
        fill="#f8e5e1",
        stroke="#b83b2a",
    )
    _arrow(lines, [(224, 136), (304, 136)], stroke="#b83b2a", marker="arr-warm")

    # Bottom: Disaggregation
    _group(
        lines,
        24,
        186,
        832,
        186,
        "现代 PD 物理解耦架构（DistServe / Mooncake）",
        fill="#eef4fa",
        stroke="#8fb2d9",
        label_color="#17345c",
    )
    _card(lines, 38, 224, 108, 52, "用户请求入口", (), fill="#ffffff")
    _card(
        lines,
        172,
        220,
        152,
        60,
        "全局调度网关",
        ("前缀感知路由",),
        fill="#ffffff",
        stroke="#234e85",
    )
    _card(
        lines,
        384,
        214,
        200,
        68,
        "Prefill 节点池 (P Pool)",
        ("高算力 GPU + 低 TP/高 DP", "算完首字立即释放显存"),
        fill="#dde8f5",
        stroke="#234e85",
        stroke_w=1.4,
    )
    _card(
        lines,
        646,
        214,
        196,
        68,
        "Decode 节点池 (D Pool)",
        ("高带宽大显存 + 高并发", "零抢占、ITL P99 极平稳"),
        fill="#dfefe7",
        stroke="#1d6f63",
        stroke_w=1.4,
    )
    _card(
        lines,
        384,
        302,
        458,
        56,
        "全局池化 KV 缓存池（Mooncake）",
        ("聚合集群富余 CPU DRAM / NVMe SSD，支持冷热分层暂存与跨机前缀共享",),
        fill="#fdf8ec",
        stroke="#945c12",
    )

    _arrow(lines, [(146, 250), (172, 250)])
    _arrow(lines, [(324, 248), (384, 248)], stroke="#234e85", marker="arr-blue")
    _pill_label(lines, 354, 224, "未命中后缀", color="#234e85", border="#8fb2d9", fs=9.0)
    _arrow(lines, [(584, 248), (646, 248)], stroke="#1d6f63", dash="5,3", marker="arr-teal")
    _pill_label(lines, 615, 224, "RDMA 迁移", color="#1d6f63", border="#a8d9d0", fs=9.0)
    _arrow(lines, [(484, 282), (484, 302)], both=True)
    _arrow(lines, [(744, 302), (744, 282)], stroke="#945c12", dash="4,3")
    _pill_label(lines, 616, 294, "前缀命中直通拉取 KV", color="#945c12", fs=9.0)
    return _finish(lines)


def build_ch17_moe_routing_svg() -> str:
    w, h = 880, 350
    lines = _svg_start(
        w,
        h,
        "细粒度 MoE 架构数据流：共享专家旁路与 EP 双次 All-to-All",
        "共享专家常驻承接通用知识，路由器按 Top-K 将词元经 Dispatch / Combine 跨卡洗牌",
    )

    _card(
        lines,
        24,
        152,
        122,
        66,
        "隐层特征 x",
        ("(来自 Attention)",),
        fill="#ffffff",
    )
    _card(
        lines,
        204,
        92,
        214,
        54,
        "共享专家 Shared Expert(s)",
        ("常驻激活，承接通用知识",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )
    _card(
        lines,
        172,
        166,
        152,
        56,
        "轻量路由器 Router",
        ("z = x W_router → Top-K",),
        fill="#eef4fa",
        stroke="#234e85",
    )
    _card(
        lines,
        344,
        166,
        128,
        56,
        "Dispatch",
        ("All-to-All 送往目标卡",),
        fill="#fdf8ec",
        stroke="#945c12",
    )
    _card(
        lines,
        498,
        136,
        138,
        52,
        "GPU 0 本地专家组",
        ("Grouped GEMM",),
        fill="#dde8f5",
        stroke="#234e85",
    )
    _card(
        lines,
        498,
        204,
        138,
        52,
        "GPU 1 本地专家组",
        ("Grouped GEMM",),
        fill="#dde8f5",
        stroke="#234e85",
    )
    _card(
        lines,
        660,
        166,
        118,
        56,
        "Combine",
        ("All-to-All 加权归位",),
        fill="#fdf8ec",
        stroke="#945c12",
    )
    _card(
        lines,
        798,
        152,
        64,
        66,
        "输出 y",
        ("残差+",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )

    _arrow(lines, [(146, 170), (160, 170), (160, 119), (204, 119)])
    _arrow(lines, [(146, 194), (172, 194)])
    _arrow(lines, [(324, 194), (344, 194)])
    _arrow(lines, [(472, 194), (484, 194), (484, 162), (498, 162)])
    _arrow(lines, [(472, 194), (484, 194), (484, 230), (498, 230)])
    _arrow(lines, [(636, 162), (648, 162), (648, 184), (660, 184)])
    _arrow(lines, [(636, 230), (648, 230), (648, 204), (660, 204)])
    _arrow(lines, [(778, 194), (798, 194)])
    _arrow(lines, [(418, 119), (830, 119), (830, 152)], stroke="#1d6f63", marker="arr-teal")
    _arrow(lines, [(85, 218), (85, 286), (830, 286), (830, 218)], stroke="#525e70", dash="5,3")
    _pill_label(lines, 460, 286, "残差捷径 +", color="#3d4756", fs=9.5)
    return _finish(lines)


def build_ch18_mla_absorption_svg() -> str:
    w, h = 900, 380
    lines = _svg_start(
        w,
        h,
        "DeepSeek MLA 矩阵吸收与解耦 RoPE 双分支解码数据流",
        "将 512 维低秩内容向量与 64 维共享 RoPE 位置键分离缓存，推理期零解压直接内积与合并输出",
    )

    _card(lines, 20, 118, 118, 56, "历史隐状态 h_m", ("(KV 压缩生成)",), fill="#f7f6f2")
    _card(
        lines,
        162,
        88,
        196,
        54,
        "共享降维 W_DKV",
        ("→ 压缩缓存 c_m^KV (512 维)",),
        fill="#dde8f5",
        stroke="#234e85",
    )
    _card(
        lines,
        162,
        154,
        196,
        54,
        "共享位置键 W_KR + RoPE",
        ("→ 位置缓存 k_m^R (64 维)",),
        fill="#eef4fa",
        stroke="#234e85",
    )

    _card(
        lines,
        20,
        266,
        118,
        56,
        "当前词元 h_t",
        ("(Decode 阶段)",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )
    _card(
        lines,
        162,
        234,
        196,
        56,
        "内容分支 q_nope (128 维)",
        ("矩阵吸收 W_UK^T → q̃ (512 维)",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )
    _card(
        lines,
        162,
        302,
        196,
        52,
        "位置分支 q_rope + RoPE(t)",
        ("(64 维 / 头)",),
        fill="#edf7f5",
        stroke="#1d6f63",
    )

    _card(
        lines,
        412,
        166,
        186,
        88,
        "总注意力打分",
        ("(q̃·c_m^KV + q_rope·k_m^R)", "/ √192 （零解压直接内积）"),
        fill="#fdf8ec",
        stroke="#945c12",
        stroke_w=1.5,
    )
    _card(
        lines,
        636,
        104,
        236,
        64,
        "压缩空间加权求和",
        ("u_h = a_h C_KV （单行 512 维）",),
        fill="#dde8f5",
        stroke="#234e85",
    )
    _card(
        lines,
        636,
        204,
        236,
        64,
        "单行升维与融合输出",
        ("u_h (W_UV W_O) → 输出 y",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )

    _arrow(lines, [(138, 146), (150, 146), (150, 115), (162, 115)])
    _arrow(lines, [(138, 146), (150, 146), (150, 181), (162, 181)])
    _arrow(lines, [(138, 294), (150, 294), (150, 262), (162, 262)])
    _arrow(lines, [(138, 294), (150, 294), (150, 328), (162, 328)])

    _arrow(
        lines, [(358, 115), (385, 115), (385, 186), (412, 186)], stroke="#234e85", marker="arr-blue"
    )
    _arrow(
        lines, [(358, 181), (385, 181), (385, 200), (412, 200)], stroke="#234e85", marker="arr-blue"
    )
    _arrow(
        lines, [(358, 262), (385, 262), (385, 222), (412, 222)], stroke="#1d6f63", marker="arr-teal"
    )
    _arrow(
        lines, [(358, 328), (385, 328), (385, 238), (412, 238)], stroke="#1d6f63", marker="arr-teal"
    )

    # c_m^KV directly feeds AGG too
    _arrow(
        lines,
        [(260, 88), (260, 74), (754, 74), (754, 104)],
        stroke="#234e85",
        dash="4,3",
        marker="arr-blue",
    )
    _arrow(lines, [(598, 210), (618, 210), (618, 136), (636, 136)])
    _pill_label(lines, 620, 174, "权重 a_h", fs=9.0)
    _arrow(lines, [(754, 168), (754, 204)], stroke="#1d6f63", marker="arr-teal")
    return _finish(lines)


def build_ch20_xgrammar_arch_svg() -> str:
    w, h = 900, 410
    lines = _svg_start(
        w,
        h,
        "XGrammar 结构化解码双轨架构：离线编译与运行时异步位掩码",
        "离线把约 99% 上下文无关词元编译进自适应位掩码，"
        "运行时仅校验约 1% 动态词元并与 GPU 步异步重叠",
    )

    _group(
        lines,
        24,
        82,
        402,
        304,
        "离线文法编译与词表静动划分",
        fill="#f7f6f2",
        stroke="#d4d0c7",
    )
    _card(lines, 42, 114, 152, 52, "JSON Schema / CFG", (), fill="#ffffff")
    _card(lines, 234, 114, 174, 52, "离线文法编译器", ("规则内联 + PDA 构建",), fill="#ffffff")
    _card(lines, 42, 198, 152, 52, "全量词表", ("V = 151,936",), fill="#ffffff")
    _diamond(lines, 320, 224, 86, 36, ("词表静动划分", "(按 PDA 规则位)"))
    _card(
        lines,
        42,
        294,
        174,
        68,
        "~99% 上下文无关词元",
        ("预计算自适应位掩码表", "(紧凑 Bitmask 缓存)"),
        fill="#dde8f5",
        stroke="#234e85",
    )
    _card(
        lines,
        236,
        294,
        174,
        68,
        "~1% 上下文相关词元",
        ("极短动态候选列表", "(含栈边界符号)"),
        fill="#fdf8ec",
        stroke="#945c12",
    )

    _arrow(lines, [(194, 140), (234, 140)])
    _arrow(lines, [(320, 166), (320, 188)])
    _arrow(lines, [(194, 224), (234, 224)])
    _arrow(lines, [(280, 243.2), (129, 294)])
    _arrow(lines, [(348, 248.3), (323, 294)])

    _group(
        lines,
        444,
        82,
        432,
        304,
        "运行时 CPU/GPU 异步流水线（与 GPU Step t 重叠）",
        fill="#eef4fa",
        stroke="#8fb2d9",
        label_color="#17345c",
    )
    _card(
        lines,
        466,
        118,
        174,
        56,
        "持久化 PDA 栈",
        ("O(1) 拷贝与回退",),
        fill="#ffffff",
    )
    _card(
        lines,
        676,
        118,
        180,
        56,
        "仅校验 ~1% 动态词元",
        ("CPU 耗时仅 ~80.4 μs",),
        fill="#ffffff",
        stroke="#945c12",
    )
    _card(
        lines,
        564,
        204,
        214,
        56,
        "按位或合成 18.55 KiB 位掩码",
        ("4,748 个 uint32 字",),
        fill="#dde8f5",
        stroke="#234e85",
    )
    _card(
        lines,
        466,
        298,
        186,
        64,
        "GPU 原地 Logits Mask",
        ("DMA 拷贝 18.55 KiB", "bit=0 → -inf"),
        fill="#dfefe7",
        stroke="#1d6f63",
    )
    _card(
        lines,
        678,
        298,
        180,
        64,
        "Softmax + Top-k/p",
        ("回传 4B Token ID 给 PDA",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )

    _arrow(lines, [(640, 146), (676, 146)])
    _arrow(lines, [(766, 174), (766, 190), (671, 190), (671, 204)])
    _arrow(lines, [(410, 328), (434, 328), (434, 196), (710, 196), (710, 174)], dash="4,3")
    _arrow(
        lines,
        [(129, 362), (129, 376), (434, 376), (434, 232), (564, 232)],
        stroke="#234e85",
        marker="arr-blue",
    )
    _arrow(
        lines, [(671, 260), (671, 278), (559, 278), (559, 298)], stroke="#1d6f63", marker="arr-teal"
    )
    _arrow(lines, [(652, 330), (678, 330)])
    _arrow(
        lines,
        [(858, 330), (868, 330), (868, 376), (454, 376), (454, 146), (466, 146)],
        stroke="#525e70",
        dash="5,3",
    )
    return _finish(lines)


def build_ch21_epd_arch_svg() -> str:
    w, h = 900, 350
    lines = _svg_start(
        w,
        h,
        "多模态推理 Encode-Prefill-Decode（EPD）三段解耦与图像哈希缓存",
        "将 ViT 视觉编码独立于 Prefill/Decode，避免长图突刺撞击 Decode 延迟并支持图像内容哈希复用",
    )

    _card(lines, 20, 152, 126, 62, "多模态请求", ("文本 + 高清图像",), fill="#ffffff")
    _card(
        lines,
        166,
        152,
        134,
        62,
        "多模态网关",
        ("计算图像 SHA-256",),
        fill="#ffffff",
        stroke="#234e85",
    )
    _diamond(lines, 376, 183, 60, 44, ("图像哈希", "缓存命中？"))

    _card(
        lines,
        472,
        96,
        188,
        66,
        "Encode 节点池 (E)",
        ("CPU 解码 + 轻量单卡 ViT", "仅传输 ~35 MiB Embedding"),
        fill="#f8e5e1",
        stroke="#b83b2a",
    )
    _card(
        lines,
        472,
        228,
        188,
        66,
        "视觉特征缓存池",
        ("Embedding / KV 哈希索引", "命中时零 ViT 重算直传"),
        fill="#fdf8ec",
        stroke="#945c12",
    )
    _card(
        lines,
        692,
        118,
        190,
        66,
        "Prefill 节点池 (P)",
        ("拼接文本+视觉向量", "计算初始 KV Cache"),
        fill="#dde8f5",
        stroke="#234e85",
    )
    _card(
        lines,
        692,
        228,
        190,
        66,
        "Decode 节点池 (D)",
        ("高并发纯净逐字生成", "零 ViT ITL 毛刺 → 客户端"),
        fill="#dfefe7",
        stroke="#1d6f63",
    )

    _arrow(lines, [(146, 183), (166, 183)])
    _arrow(lines, [(300, 183), (316, 183)])
    _arrow(lines, [(376, 139), (376, 129), (472, 129)], stroke="#b83b2a", marker="arr-warm")
    _pill_label(lines, 424, 114, "未命中", color="#b83b2a", border="#e3a79d", fs=9.0)
    _arrow(lines, [(376, 227), (376, 261), (472, 261)], stroke="#1d6f63", marker="arr-teal")
    _pill_label(lines, 424, 276, "命中复用", color="#1d6f63", border="#a8d9d0", fs=9.0)

    _arrow(lines, [(566, 162), (566, 228)], stroke="#945c12", dash="4,3")
    _arrow(lines, [(660, 129), (692, 145)], stroke="#234e85", marker="arr-blue")
    _arrow(
        lines, [(660, 246), (676, 246), (676, 162), (692, 162)], stroke="#234e85", marker="arr-blue"
    )
    _arrow(lines, [(787, 184), (787, 228)], stroke="#1d6f63", marker="arr-teal")
    _pill_label(lines, 787, 206, "RDMA 逐层迁移 KV", color="#1d6f63", border="#a8d9d0", fs=9.0)
    return _finish(lines)


def build_ch22_gateway_tiered_arch_svg() -> str:
    w, h = 880, 440
    lines = _svg_start(
        w,
        h,
        "KV-Aware 智能网关与 HBM / DRAM / NVMe 三级全局 KV 缓存池",
        "网关联合缓存亲和与有界负载路由；底层按带宽-容量梯度构建三级异步预取与卸载存储金字塔",
    )

    _card(lines, 34, 90, 210, 56, "海量多租户 / Agent 流量", (), fill="#ffffff")
    _card(
        lines,
        320,
        86,
        526,
        64,
        "KV-Aware 智能网关",
        ("前缀哈希树索引 + 有界负载联合代价路由（防单点热点排队雪崩）",),
        fill="#dde8f5",
        stroke="#234e85",
        stroke_w=1.5,
    )
    _arrow(lines, [(244, 118), (320, 118)])

    _group(
        lines,
        34,
        180,
        812,
        84,
        "L1：本地 GPU HBM3 (~3.35 TB/s)",
        fill="#eef4fa",
        stroke="#8fb2d9",
        label_color="#17345c",
    )
    _card(lines, 56, 210, 216, 42, "推理节点 1 (P/D)", ("高命中 + 低排队首选",), fill="#ffffff")
    _card(lines, 332, 210, 216, 42, "推理节点 2 (P/D)", ("热点溢出次选备节点",), fill="#ffffff")
    _card(lines, 608, 210, 216, 42, "推理节点 N (P/D)", ("潮汐弹性角色重配",), fill="#ffffff")

    _arrow(
        lines,
        [(430, 150), (430, 166), (294, 166), (294, 231), (272, 231)],
        stroke="#234e85",
        marker="arr-blue",
    )
    _arrow(
        lines, [(580, 150), (580, 166), (440, 166), (440, 210)], stroke="#234e85", marker="arr-blue"
    )
    _arrow(lines, [(720, 150), (720, 210)], stroke="#1d6f63", dash="4,3", marker="arr-teal")

    _card(
        lines,
        34,
        292,
        812,
        56,
        "L2 容量层：宿主机 DRAM + 远端集群 RDMA 内存池",
        ("Mooncake / LMCache 分布式内存对象存储（数十 TiB 级，~45–50 GB/s）",),
        fill="#dfefe7",
        stroke="#1d6f63",
    )
    _card(
        lines,
        34,
        374,
        812,
        54,
        "L3 持久层：本地 NVMe SSD / 高速并行文件系统",
        ("数十至数百 TiB 级超长会话与 RAG 文档冷缓存（~7 GB/s，需满足 T_load < T_recomp）",),
        fill="#f7f6f2",
        stroke="#647084",
    )

    _arrow(lines, [(440, 264), (440, 292)], both=True, stroke="#1d6f63", marker="arr-teal")
    _pill_label(
        lines,
        588,
        278,
        "PCIe 5.0 / RDMA 逐层异步换出与预取",
        color="#1d6f63",
        border="#a8d9d0",
        fs=9.0,
    )
    _arrow(lines, [(440, 348), (440, 374)], both=True)
    _pill_label(lines, 560, 361, "NVMe 异步落盘 / 冷加载", fs=9.0)
    return _finish(lines)


def build_ch24_panorama_svg() -> str:
    w, h = 900, 440
    lines = _svg_start(
        w,
        h,
        "现代工业级大模型推理引擎三层共性架构与四大系统重心映射",
        "统一剖析 NVIDIA Dynamo、vLLM、SGLang 与 TensorRT-LLM 在编排面、调度面与执行面的分工",
    )

    planes = [
        (
            82,
            "第一层：集群控制与编排面（Control & Orchestration Plane）",
            "#eef4fa",
            "#8fb2d9",
            "#17345c",
            (
                ("KV-Aware 智能路由", ("前缀树索引 + 有界负载",)),
                ("PD / EPD 异构编排", ("动态角色切换 + 弹性扩缩",)),
                ("全局分级 KV 池协调", ("HBM / DRAM / NVMe 元数据",)),
            ),
        ),
        (
            184,
            "第二层：实例调度与内存面（Scheduling & Memory Plane）",
            "#edf7f5",
            "#a8d9d0",
            "#185240",
            (
                ("零开销异步调度循环", ("连续批 + Chunked Prefill",)),
                ("显存虚拟化与前缀复用", ("Paged / Radix / CoW",)),
                ("结构化与投机协同", ("XGrammar 掩码 + 树验证",)),
            ),
        ),
        (
            286,
            "第三层：算子执行与通信面（Execution & Communication Plane）",
            "#fdf8ec",
            "#e6c26b",
            "#75470d",
            (
                ("图捕获与自定义融合核", ("CUDA Graph / FlashAttention / MLA",)),
                ("低精度计算后端", ("W4A16 Marlin / FP8 / FP4",)),
                ("多维分布式通信拓扑", ("NVLink TP / EP TBO / RDMA",)),
            ),
        ),
    ]

    for py, ptitle, pfill, pstroke, plabel, cards in planes:
        _group(lines, 24, py, 852, 86, ptitle, fill=pfill, stroke=pstroke, label_color=plabel)
        for idx, (ctitle, cdet) in enumerate(cards):
            cx = 38 + idx * 278
            _card(lines, cx, py + 28, 266, 48, ctitle, cdet, fill="#ffffff", stroke=pstroke)

    _arrow(lines, [(450, 168), (450, 184)], stroke="#234e85", marker="arr-blue")
    _pill_label(
        lines, 560, 176, "派发请求与跨机 KV 句柄", color="#234e85", border="#8fb2d9", fs=9.0
    )
    _arrow(lines, [(450, 270), (450, 286)], stroke="#1d6f63", marker="arr-teal")
    _pill_label(
        lines, 560, 278, "下发批次计划与物理块表", color="#1d6f63", border="#a8d9d0", fs=9.0
    )

    _card(
        lines,
        24,
        384,
        852,
        44,
        "四大代表系统重心映射",
        (
            "NVIDIA Dynamo 主攻第一层全局编排 ｜ "
            "vLLM 与 SGLang 深耕第二层并双向打通一、三层 ｜ "
            "TensorRT-LLM 专注第三层极致硬件编译",
        ),
        fill="#f7f6f2",
        stroke="#3d4756",
        stroke_w=1.2,
    )
    return _finish(lines)


ARCH_BUILDERS = {
    "ch01-request-lifecycle.svg": build_ch01_request_lifecycle_svg,
    "ch02-layer-flow.svg": build_ch02_layer_flow_svg,
    "ch04-kv-flow.svg": build_ch04_kv_flow_svg,
    "ch06-state-machine.svg": build_ch06_state_machine_svg,
    "ch07-cow-radix.svg": build_ch07_cow_radix_svg,
    "ch08-flash-decoding.svg": build_ch08_flash_decoding_svg,
    "ch09-fusion-hbm.svg": build_ch09_fusion_hbm_svg,
    "ch10-awq-fusion.svg": build_ch10_awq_fusion_svg,
    "ch13-architecture.svg": build_ch13_architecture_svg,
    "ch13-step-dataflow.svg": build_ch13_step_dataflow_svg,
    "ch14-megatron-cancel.svg": build_ch14_megatron_cancel_svg,
    "ch16-pd-topology.svg": build_ch16_pd_topology_svg,
    "ch17-moe-routing.svg": build_ch17_moe_routing_svg,
    "ch18-mla-absorption.svg": build_ch18_mla_absorption_svg,
    "ch20-xgrammar-arch.svg": build_ch20_xgrammar_arch_svg,
    "ch21-epd-arch.svg": build_ch21_epd_arch_svg,
    "ch22-gateway-tiered-arch.svg": build_ch22_gateway_tiered_arch_svg,
    "ch24-panorama.svg": build_ch24_panorama_svg,
}


def generate_all_arch_figures(output_dir: Path) -> list[Path]:
    """Generate all 18 editorial architecture SVGs into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for filename in ARCH_FIGURE_FILENAMES:
        builder = ARCH_BUILDERS[filename]
        svg_text = builder()
        out_path = output_dir / filename
        out_path.write_text(svg_text, encoding="utf-8")
        generated.append(out_path)
    return generated


def main() -> int:
    """CLI entrypoint to regenerate all 18 architecture SVGs under ``book/assets/figures``."""
    fig_dir = Path(__file__).resolve().parent.parent / "book" / "assets" / "figures"
    paths = generate_all_arch_figures(fig_dir)
    for p in paths:
        print(f"Generated {p.name} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
