"""Tests for M4 distributed simulation models (Chapters 14 & 19) and SVG figure geometry."""

from __future__ import annotations

import importlib.util
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"


def _load_script(module_name: str, filename: str) -> Any:
    path = _SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


m4_sim = _load_script("m4_distributed_sim", "m4_distributed_sim.py")
fig_gen = _load_script("generate_m4_figures", "generate_m4_figures.py")


# =============================================================================
# Chapter 14: Collective Primitives, Alpha-Beta Cost, and TP / SP Tests
# =============================================================================


def test_collective_alpha_beta_ring_and_tree_identities() -> None:
    payload = 64 * 1024 * 1024  # 64 MiB
    ag = m4_sim.collective_alpha_beta_cost("all_gather", num_ranks=8, payload_bytes=payload)
    rs = m4_sim.collective_alpha_beta_cost("reduce_scatter", num_ranks=8, payload_bytes=payload)
    ar = m4_sim.collective_alpha_beta_cost("all_reduce", num_ranks=8, payload_bytes=payload)
    a2a = m4_sim.collective_alpha_beta_cost("all_to_all", num_ranks=8, payload_bytes=payload)
    bcast = m4_sim.collective_alpha_beta_cost("broadcast", num_ranks=8, payload_bytes=payload)

    # Ring All-Reduce == Reduce-Scatter + All-Gather in steps, bytes, and alpha-beta time
    assert ag.steps == rs.steps == 7
    assert ar.steps == ag.steps + rs.steps == 14
    assert math.isclose(ar.per_rank_tx_bytes, ag.per_rank_tx_bytes + rs.per_rank_tx_bytes)
    assert math.isclose(ar.total_us, ag.total_us + rs.total_us, rel_tol=1e-12)
    assert math.isclose(ag.per_rank_tx_bytes, (7 / 8) * payload)
    assert math.isclose(a2a.per_rank_tx_bytes, (7 / 8) * payload)
    assert bcast.steps == 3
    assert math.isclose(bcast.per_rank_tx_bytes, 3.0 * payload)
    for op_name in m4_sim.VALID_COLLECTIVES:
        c = m4_sim.collective_alpha_beta_cost(op_name, num_ranks=8, payload_bytes=payload)
        assert math.isclose(c.bandwidth_us, c.per_rank_tx_bytes / (450.0 * 1e3), rel_tol=1e-12)

    # Single-rank collective incurs zero communication
    solo = m4_sim.collective_alpha_beta_cost("all_reduce", num_ranks=1, payload_bytes=payload)
    assert solo.total_us == 0.0
    assert solo.steps == 0

    with pytest.raises(ValueError):
        m4_sim.collective_alpha_beta_cost("invalid_op", num_ranks=8, payload_bytes=1024)
    with pytest.raises(ValueError):
        m4_sim.collective_alpha_beta_cost("all_reduce", num_ranks=0, payload_bytes=1024)
    with pytest.raises(ValueError):
        m4_sim.collective_alpha_beta_cost("all_reduce", num_ranks=8, payload_bytes=0)
    with pytest.raises(ValueError):
        m4_sim.collective_alpha_beta_cost(
            "all_reduce", num_ranks=8, payload_bytes=1024, step_alpha_us=-1.0
        )


def test_tp_swiglu_and_attention_exact_equivalence() -> None:
    for tp in (1, 2, 4):
        rep = m4_sim.verify_tp_swiglu_and_attention(
            tp_size=tp, batch_tokens=6, d_model=16, d_ffn=32, num_heads=4, seed=42
        )
        assert rep.swiglu_max_abs_diff < 1e-13
        assert rep.attention_max_abs_diff < 1e-13

    with pytest.raises(ValueError):
        m4_sim.verify_tp_swiglu_and_attention(tp_size=3, d_ffn=32, num_heads=4)
    with pytest.raises(ValueError):
        m4_sim.verify_tp_swiglu_and_attention(tp_size=4, d_ffn=32, num_heads=2)


def test_tp_interconnect_sweep_and_sp_activation_savings() -> None:
    sweep = m4_sim.analyze_tp_interconnect_sweep(token_counts=(1, 128, 4096))
    by_key = {(p.interconnect, p.tokens): p for p in sweep}

    # NVLink 4.0 strictly outperforms PCIe 5.0 which strictly outperforms PCIe 4.0
    for tok in (1, 128, 4096):
        nv = by_key[("NVLink 4.0", tok)]
        p5 = by_key[("PCIe 5.0", tok)]
        p4 = by_key[("PCIe 4.0", tok)]
        assert nv.total_80_layer_ms < p5.total_80_layer_ms < p4.total_80_layer_ms

    # Decode (1 token) is >95% latency-bound; Prefill (4096 tokens) is >95% bandwidth-bound
    assert by_key[("NVLink 4.0", 1)].latency_share > 0.95
    assert by_key[("NVLink 4.0", 4096)].latency_share < 0.02

    # Crossover payload M* equals alpha * B / (2*(N-1)/N)
    m_star = m4_sim.tp_crossover_payload_bytes(m4_sim.NVLINK4_SPEC, tp_size=8)
    assert math.isclose(m_star, 1.5 * 450e3 / 1.75, rel_tol=1e-12)
    assert m4_sim.tp_crossover_payload_bytes(m4_sim.NVLINK4_SPEC, tp_size=1) == 0.0

    sp = m4_sim.analyze_sp_activation_savings(seq_len=32_768, d_model=8192, tp_size=8)
    assert math.isclose(sp.tp_only_mb_per_gpu, 2048.0)
    assert math.isclose(sp.tp_sp_mb_per_gpu, 256.0)
    assert math.isclose(sp.reduction_ratio, 0.875)


# =============================================================================
# Chapter 19: Long-Context Memory, Ulysses, Ring Attention, and Zig-Zag Tests
# =============================================================================


def test_long_context_memory_and_zigzag_balance_invariants() -> None:
    mem = m4_sim.analyze_long_context_memory(seq_len=1_048_576)
    # 1M * 320 KiB = 320 GiB exact
    assert math.isclose(mem.kv_total_gib, 320.0, rel_tol=1e-12)
    assert math.isclose(mem.kv_per_gpu_tp8_gib, 40.0, rel_tol=1e-12)
    assert math.isclose(mem.single_ffn_intermediate_gib, 56.0, rel_tol=1e-12)
    assert math.isclose(mem.swiglu_dual_activation_gib, 112.0, rel_tol=1e-12)

    for p in (2, 4, 8, 16):
        contig, zigzag = m4_sim.analyze_causal_partition_balance(num_ranks=p)
        # Contiguous Max/Mean == (2P - 1) / P and Max/Min == 2P - 1
        assert math.isclose(contig.max_to_mean_ratio, (2 * p - 1) / p, rel_tol=1e-12)
        assert math.isclose(contig.max_to_min_ratio, 2 * p - 1, rel_tol=1e-12)
        # Zig-Zag is strictly balanced across all ranks
        assert math.isclose(zigzag.max_to_mean_ratio, 1.0, rel_tol=1e-12)
        assert math.isclose(zigzag.max_to_min_ratio, 1.0, rel_tol=1e-12)
        assert len(set(zigzag.per_rank_relative_units)) == 1


def test_cp_ulysses_and_ring_attention_exact_equivalence() -> None:
    for ranks in (2, 4):
        rep = m4_sim.verify_cp_ulysses_and_ring_equivalence(
            seq_len=16, num_ranks=ranks, num_heads=4, head_dim=8, seed=123
        )
        assert rep.ulysses_max_abs_diff < 1e-14
        assert rep.ring_contiguous_max_abs_diff < 1e-14
        assert rep.ring_zigzag_max_abs_diff < 1e-14

    with pytest.raises(ValueError):
        m4_sim.verify_cp_ulysses_and_ring_equivalence(seq_len=12, num_ranks=4, num_heads=4)
    with pytest.raises(ValueError):
        m4_sim.verify_cp_ulysses_and_ring_equivalence(seq_len=16, num_ranks=4, num_heads=6)


def test_ulysses_vs_ring_scaling_boundaries() -> None:
    rows = m4_sim.analyze_ulysses_vs_ring_scaling(cp_sizes=(2, 8, 16, 64), seq_len=1_048_576)
    by_cp = {r.cp_size: r for r in rows}

    # Llama-3-70B has H_KV=8, H_Q=64
    assert by_cp[8].ulysses_supported_no_kv_dup is True
    assert by_cp[16].ulysses_supported_no_kv_dup is False
    assert by_cp[64].ulysses_supported_with_kv_dup is True

    # At 1M context on 400Gbps RDMA, all CP <= 64 exceed S_min so Ring achieves 100% hiding
    for r in rows:
        assert r.ring_comm_hidden_ratio == 1.0
        assert r.ring_critical_seq_len == r.cp_size * 2500

    # At short sequence length (S=32768, CP=64 -> S/P=512 < 2500), Ring cannot fully hide comm
    short_rows = m4_sim.analyze_ulysses_vs_ring_scaling(cp_sizes=(64,), seq_len=32_768)
    assert short_rows[0].ring_comm_hidden_ratio < 0.25

    # Boundary CP degrees: CP=1 incurs zero comm; CP=128 > H_Q=64 unsupported even with KV dup
    edge_rows = m4_sim.analyze_ulysses_vs_ring_scaling(cp_sizes=(1, 128), seq_len=1_048_576)
    assert edge_rows[0].ulysses_comm_mb_per_rank == 0.0
    assert edge_rows[0].ring_kv_comm_mb_per_rank == 0.0
    assert edge_rows[0].ring_comm_hidden_ratio == 1.0
    assert edge_rows[1].ulysses_supported_no_kv_dup is False
    assert edge_rows[1].ulysses_supported_with_kv_dup is False


# =============================================================================
# SVG Generation & Strict Geometry Regression Tests for Chapters 14-19
# =============================================================================


def test_generate_m4_svg_figures_valid_xml_and_synced_with_repo(tmp_path: Path) -> None:
    generated = fig_gen.generate_all_m4_figures(tmp_path)
    assert len(generated) == len(fig_gen.FIGURE_FILENAMES)

    repo_fig_dir = Path(__file__).resolve().parent.parent / "book" / "assets" / "figures"
    for gen_path in generated:
        svg_text = gen_path.read_text(encoding="utf-8")
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")
        assert "viewBox" in root.attrib
        assert len(list(root)) > 3

        committed = repo_fig_dir / gen_path.name
        assert committed.is_file(), f"Missing committed figure: {committed}"
        assert committed.read_text(encoding="utf-8") == svg_text, (
            f"Committed figure {committed.name} is out of sync with generate_m4_figures.py"
        )


def _estimate_svg_text_width(
    text: str, font_size: float, *, is_mono: bool = False, is_bold: bool = False
) -> float:
    bold_mul = 1.06 if is_bold else 1.0
    width = 0.0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef":
            width += font_size * 1.05 * bold_mul
        elif is_mono:
            width += font_size * 0.64 * bold_mul
        elif ch in " ilI1.,:;!|'\"":
            width += font_size * 0.36 * bold_mul
        elif ch in "MWmw@%×":
            width += font_size * 0.90 * bold_mul
        elif ch in "→✓∈≥≤":
            width += font_size * 0.95 * bold_mul
        else:
            width += font_size * 0.65 * bold_mul
    return width


def _segment_hits_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
) -> bool:
    for k in range(21):
        t = k / 20.0
        px = x1 + t * (x2 - x1)
        py = y1 + t * (y2 - y1)
        if bx0 <= px <= bx1 and by0 <= py <= by1:
            return True
    return False


def test_m4_svg_figures_have_no_text_overlap_or_box_overflow() -> None:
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
    repo_fig_dir = Path(__file__).resolve().parent.parent / "book" / "assets" / "figures"

    for filename in fig_gen.FIGURE_FILENAMES:
        svg_path = repo_fig_dir / filename
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        vb = [float(v) for v in root.attrib["viewBox"].split()]
        vw, vh = vb[2], vb[3]

        texts: list[tuple[int, str, float, float, float, float]] = []
        legend_boxes: list[tuple[float, float, float, float]] = []
        inner_rects: list[tuple[int, float, float, float, float, float, bool]] = []
        connectors: list[tuple[int, float, float, float, float]] = []

        for order_idx, elem in enumerate(list(root)):
            tag = elem.tag.split("}")[-1]
            if tag == "rect" and "x" in elem.attrib:
                rx = float(elem.attrib["x"])
                ry = float(elem.attrib["y"])
                rw = float(elem.attrib["width"])
                rh = float(elem.attrib["height"])
                has_stroke = elem.attrib.get("stroke", "none") != "none"
                if elem.attrib.get("rx") == "6":
                    legend_boxes.append((rx, ry, rx + rw, ry + rh))
                if rw < vw - 10.0:
                    inner_rects.append((order_idx, rx, ry, rx + rw, ry + rh, rw * rh, has_stroke))
            elif tag == "line" and elem.attrib.get("stroke") != "#e2e8f0":
                connectors.append(
                    (
                        order_idx,
                        float(elem.attrib["x1"]),
                        float(elem.attrib["y1"]),
                        float(elem.attrib["x2"]),
                        float(elem.attrib["y2"]),
                    )
                )
            elif tag == "polyline":
                pts = [
                    tuple(float(v) for v in pair.split(","))
                    for pair in elem.attrib["points"].split()
                ]
                for p0, p1 in zip(pts, pts[1:], strict=False):
                    connectors.append((order_idx, p0[0], p0[1], p1[0], p1[1]))
            elif tag == "text":
                txt = "".join(elem.itertext())
                assert not any(0x0300 <= ord(ch) <= 0x036F for ch in txt), (
                    f"Combining diacritical mark in {filename}: '{txt}'"
                )
                x = float(elem.attrib["x"])
                y = float(elem.attrib["y"])
                cls = elem.attrib.get("class", "")
                ff = elem.attrib.get("font-family", "")
                is_mono = cls in ("mono", "tick") or "Mono" in ff
                is_bold = cls in ("title", "axis-label", "label-bold") or (
                    elem.attrib.get("font-weight") == "700"
                )
                fs = float(elem.attrib.get("font-size", class_fs.get(cls, 11.5)))
                anchor = elem.attrib.get("text-anchor", "start")
                rot = elem.attrib.get("transform", "")
                w = _estimate_svg_text_width(txt, fs, is_mono=is_mono, is_bold=is_bold)
                if "rotate(-90" in rot:
                    bx0, bx1 = x - fs, x + fs * 0.25
                    by0, by1 = y - w / 2, y + w / 2
                else:
                    if anchor == "middle":
                        bx0, bx1 = x - w / 2, x + w / 2
                    elif anchor == "end":
                        bx0, bx1 = x - w, x
                    else:
                        bx0, bx1 = x, x + w
                    by0, by1 = y - fs * 0.85, y + fs * 0.25
                assert bx0 >= 2.0 and bx1 <= vw - 2.0 and by0 >= 2.0 and by1 <= vh - 2.0, (
                    f"Out-of-bounds text '{txt}' in {filename}: {(bx0, by0, bx1, by1)}"
                )
                texts.append((order_idx, txt, bx0, by0, bx1, by1))

        # No text-to-text collisions
        for i, (_, t1, x0, y0, x1, y1) in enumerate(texts):
            for _, t2, a0, b0, a1, b1 in texts[i + 1 :]:
                ox = min(x1, a1) - max(x0, a0)
                oy = min(y1, b1) - max(y0, b0)
                assert not (ox > 0.5 and oy > 0.5), (
                    f"Overlapping texts in {filename}: '{t1}' vs '{t2}'"
                )

        # No text overflowing rounded legend/container boxes
        for rx0, ry0, rx1, ry1 in legend_boxes:
            for _, txt, bx0, by0, bx1, by1 in texts:
                if ry0 <= (by0 + by1) / 2 <= ry1 and rx0 - 5 <= bx0 < rx1:
                    assert bx1 <= rx1 - 4.0, (
                        f"Box overflow in {filename}: '{txt}' ends at {bx1:.1f} > {rx1:.1f}"
                    )

        # No text overflowing its smallest enclosing rect (both X and Y) or straddling any border
        for _, txt, bx0, by0, bx1, by1 in texts:
            cx = (bx0 + bx1) / 2.0
            cy = (by0 + by1) / 2.0
            containing = [r for r in inner_rects if r[1] <= cx <= r[3] and r[2] <= cy <= r[4]]
            if containing:
                smallest = min(containing, key=lambda r: r[5])
                assert bx0 >= smallest[1] + 1.0 and bx1 <= smallest[3] - 1.0, (
                    f"Inner rect X overflow in {filename}: '{txt}' ({bx0:.1f}..{bx1:.1f}) "
                    f"exceeds rect ({smallest[1]:.1f}..{smallest[3]:.1f})"
                )
                assert by0 >= smallest[2] + 1.0 and by1 <= smallest[4] - 1.0, (
                    f"Inner rect Y overflow in {filename}: '{txt}' ({by0:.1f}..{by1:.1f}) "
                    f"exceeds rect ({smallest[2]:.1f}..{smallest[4]:.1f})"
                )
            for _, rx0, ry0, rx1, ry1, _, has_stroke in inner_rects:
                if ry0 <= cy <= ry1:
                    assert not (bx0 < rx0 < bx1 or bx0 < rx1 < bx1), (
                        f"Text '{txt}' ({bx0:.1f}..{bx1:.1f}) crosses rect X border "
                        f"({rx0:.1f}..{rx1:.1f}) in {filename}"
                    )
                if has_stroke and rx0 <= cx <= rx1:
                    assert not (by0 < ry0 < by1 or by0 < ry1 < by1), (
                        f"Text '{txt}' ({by0:.1f}..{by1:.1f}) crosses rect Y border "
                        f"({ry0:.1f}..{ry1:.1f}) in {filename}"
                    )

        # No collinear overlapping segments between distinct connector lines/polylines
        for i, (o1, x1, y1, x2, y2) in enumerate(connectors):
            for o2, x3, y3, x4, y4 in connectors[i + 1 :]:
                if o1 == o2:
                    continue
                if abs(y1 - y2) < 0.1 and abs(y3 - y4) < 0.1 and abs(y1 - y3) < 0.5:
                    ov = min(max(x1, x2), max(x3, x4)) - max(min(x1, x2), min(x3, x4))
                    assert ov <= 5.0, f"Overlapping horizontal connectors in {filename} at y={y1}"
                if abs(x1 - x2) < 0.1 and abs(x3 - x4) < 0.1 and abs(x1 - x3) < 0.5:
                    ov = min(max(y1, y2), max(y3, y4)) - max(min(y1, y2), min(y3, y4))
                    assert ov <= 5.0, f"Overlapping vertical connectors in {filename} at x={x1}"

        # No connector slicing directly through an unbacked text label
        for t_ord, txt, bx0, by0, bx1, by1 in texts:
            for c_ord, x1, y1, x2, y2 in connectors:
                if _segment_hits_box(x1, y1, x2, y2, bx0, by0, bx1, by1):
                    has_backing_pill = any(
                        c_ord < r_ord < t_ord
                        and rx0 <= bx0
                        and rx1 >= bx1
                        and ry0 <= by0
                        and ry1 >= by1
                        for r_ord, rx0, ry0, rx1, ry1, _, _ in inner_rects
                    )
                    assert has_backing_pill, (
                        f"Unbacked connector-text collision in {filename}: '{txt}'"
                    )
