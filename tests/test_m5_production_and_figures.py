"""Tests for M5 production simulation models (Chapters 20-23) and SVG figure geometry."""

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


m5_sim = _load_script("m5_production_sim", "m5_production_sim.py")
fig_gen = _load_script("generate_m5_figures", "generate_m5_figures.py")


# =============================================================================
# Chapter 20: FSM Logits Masking, XGrammar Split & Jump-Forward Tests
# =============================================================================


def test_fsm_xgrammar_exact_equivalence_and_jump_forward() -> None:
    res = m5_sim.verify_fsm_xgrammar_and_jump_forward(num_trials=200, seed=20)
    assert res.exact_mask_match_all_states is True
    assert res.context_independent_tokens + res.context_dependent_tokens == res.vocab_size
    assert res.constrained_valid_rate == 1.0
    assert res.unconstrained_valid_rate < 0.5
    assert res.jump_forward_steps < res.standard_decode_steps
    assert res.standard_decode_steps == 14
    assert res.jump_forward_steps == 4
    assert math.isclose(res.step_reduction_ratio, 10 / 14, rel_tol=1e-12)
    assert res.generated_json.startswith('{"tool":"') and res.generated_json.endswith("}")

    # Masked softmax zero-mass invariant & error paths
    probs = m5_sim.masked_softmax([10.0, 2.0, 1.0], 0b110)
    assert probs[0] == 0.0
    assert math.isclose(sum(probs), 1.0, rel_tol=1e-12)
    assert probs[1] > probs[2] > 0.0

    with pytest.raises(ValueError):
        m5_sim.masked_softmax([], 0b1)
    with pytest.raises(ValueError):
        m5_sim.masked_softmax([1.0, 2.0], 0)
    with pytest.raises(ValueError):
        m5_sim.compute_fsm_naive_bitmask(999)
    with pytest.raises(ValueError):
        m5_sim.verify_fsm_xgrammar_and_jump_forward(num_trials=0)


def test_xgrammar_bitmask_size_and_async_overlap() -> None:
    bm = m5_sim.analyze_xgrammar_bitmask_overlap(vocab_size=151_936)
    assert bm.bitmask_words_u32 == 4_748
    assert bm.bitmask_bytes == 4_748 * 4
    assert bm.xgrammar_cpu_mask_us < bm.naive_cpu_scan_us / 50.0
    assert bm.async_exposed_overhead_us == 12.0
    assert bm.async_overhead_pct < 0.1
    assert bm.serial_overhead_pct > 40.0

    with pytest.raises(ValueError):
        m5_sim.analyze_xgrammar_bitmask_overlap(vocab_size=0)
    with pytest.raises(ValueError):
        m5_sim.analyze_xgrammar_bitmask_overlap(context_dependent_ratio=0.0)


# =============================================================================
# Chapter 21: VLM EPD, Long CoT Tidal Memory & MCTS CoW Sharing Tests
# =============================================================================


def test_vlm_epd_pipeline_accounting() -> None:
    vlm = m5_sim.analyze_vlm_epd_pipeline()
    assert vlm.tokens_per_tile == 256
    assert vlm.total_visual_tokens == 5_120
    assert math.isclose(vlm.vit_encode_ms, 48.0, rel_tol=1e-12)
    assert math.isclose(vlm.colocated_spike_itl_ms, 70.0, rel_tol=1e-12)
    assert math.isclose(vlm.epd_isolated_itl_ms, 22.0, rel_tol=1e-12)
    assert math.isclose(vlm.multiturn_vit_saved_ratio, 0.8, rel_tol=1e-12)

    with pytest.raises(ValueError):
        m5_sim.analyze_vlm_epd_pipeline(patch_grid=31, spatial_merge=2)
    with pytest.raises(ValueError):
        m5_sim.analyze_vlm_epd_pipeline(num_images=0)


def test_long_cot_tidal_memory_and_mcts_cow_sharing() -> None:
    short = m5_sim.simulate_cot_tidal_memory("short_chat")
    uncontrolled = m5_sim.simulate_cot_tidal_memory("long_cot_uncontrolled")
    guarded = m5_sim.simulate_cot_tidal_memory("long_cot_budget_guarded")

    assert len(short.occupancy_trace_pct) == 120
    assert short.preemption_events == 0
    assert uncontrolled.preemption_events > 10
    assert uncontrolled.wasted_recompute_tokens > 20_000
    assert uncontrolled.peak_kv_occupancy_pct > 95.0
    assert guarded.preemption_events == 0
    assert guarded.wasted_recompute_tokens == 0
    assert guarded.peak_kv_occupancy_pct < 75.0

    with pytest.raises(ValueError):
        m5_sim.simulate_cot_tidal_memory("unknown_mode")

    rows = m5_sim.analyze_mcts_cow_sharing(branch_counts=(1, 4, 8, 16, 32))
    by_n = {r.num_branches: r for r in rows}
    assert math.isclose(by_n[1].memory_saved_pct, 0.0, abs_tol=1e-12)
    assert math.isclose(by_n[32].naive_kv_gib, 50.0, rel_tol=1e-12)
    assert math.isclose(by_n[32].cow_shared_kv_gib, 11.25, rel_tol=1e-12)
    assert math.isclose(by_n[32].memory_saved_pct, 77.5, rel_tol=1e-12)

    with pytest.raises(ValueError):
        m5_sim.analyze_mcts_cow_sharing(branch_counts=(0,))


# =============================================================================
# Chapter 22: Cluster KV-Aware Routing, Tiered Pool & PD Elasticity Tests
# =============================================================================


def test_stateless_rr_law_and_cluster_routing_simulation() -> None:
    assert math.isclose(m5_sim.stateless_rr_hit_probability(8, 1), 1.0 / 8.0, rel_tol=1e-12)
    assert math.isclose(m5_sim.stateless_rr_hit_probability(32, 1), 1.0 / 32.0, rel_tol=1e-12)
    assert m5_sim.stateless_rr_hit_probability(8, 0) == 0.0

    rr8 = m5_sim.simulate_cluster_routing("round_robin", num_replicas=8)
    pa8 = m5_sim.simulate_cluster_routing("pure_affinity", num_replicas=8)
    kv8 = m5_sim.simulate_cluster_routing("kv_aware_bounded", num_replicas=8)

    # KV-Aware achieves much higher cache hit rate than Round-Robin AND lower P99 than both
    assert kv8.cache_hit_rate > rr8.cache_hit_rate + 0.25
    assert kv8.p99_ttft_ms < pa8.p99_ttft_ms
    assert kv8.p99_ttft_ms < rr8.p99_ttft_ms

    # At N=32, Pure Affinity suffers severe hotspot queueing while KV-Aware keeps P99 low
    pa32 = m5_sim.simulate_cluster_routing("pure_affinity", num_replicas=32)
    kv32 = m5_sim.simulate_cluster_routing("kv_aware_bounded", num_replicas=32)
    assert pa32.p99_ttft_ms > 1_000.0
    assert kv32.p99_ttft_ms < 250.0
    assert pa32.max_replica_load_ratio > kv32.max_replica_load_ratio

    with pytest.raises(ValueError):
        m5_sim.simulate_cluster_routing("random_bad")
    with pytest.raises(ValueError):
        m5_sim.stateless_rr_hit_probability(0, 1)


def test_tiered_kv_pool_and_pd_elasticity() -> None:
    tiers = m5_sim.analyze_tiered_kv_pool(seq_len=4_096)
    assert len(tiers) == 4
    # HBM < PCIe DRAM < RDMA DRAM < NVMe restore latency
    assert (
        tiers[0].restore_4k_llama70b_ms
        < tiers[1].restore_4k_llama70b_ms
        < tiers[2].restore_4k_llama70b_ms
        < tiers[3].restore_4k_llama70b_ms
    )
    # L1/L2a/L2b beat 70B 4K recompute; L3 NVMe is slower than 70B recompute
    # but still beats DeepSeek-V3's own 37B active-param recompute floor
    assert tiers[0].faster_than_recompute_llama70b is True
    assert tiers[1].faster_than_recompute_llama70b is True
    assert tiers[2].faster_than_recompute_llama70b is True
    assert tiers[3].faster_than_recompute_llama70b is False
    assert tiers[3].prefill_recompute_4k_deepseekv3_ms < tiers[3].prefill_recompute_4k_ms
    assert tiers[3].faster_than_recompute_deepseekv3 is True
    assert tiers[3].restore_4k_deepseekv3_ms < tiers[3].prefill_recompute_4k_deepseekv3_ms

    elastic = m5_sim.analyze_pd_elastic_role_switching(total_nodes=16)
    assert len(elastic) == 3
    for row in elastic:
        assert row.elastic_p_nodes + row.elastic_d_nodes == 16
        assert row.elastic_req_per_s >= row.static_req_per_s
        assert row.throughput_gain_pct > 20.0
    # Daytime long CoT needs more D nodes; nighttime summarization needs more P nodes
    assert elastic[0].elastic_d_nodes > elastic[0].elastic_p_nodes
    assert elastic[2].elastic_p_nodes > elastic[2].elastic_d_nodes


# =============================================================================
# Chapter 23: Profiler Anatomy, Poisson SLA/Goodput & Unit Economics Tests
# =============================================================================


def test_profiler_tracks_goodput_pareto_and_unit_economics() -> None:
    tracks = m5_sim.get_profiler_bottleneck_tracks()
    assert len(tracks) == 4
    for tr in tracks:
        total = tr.gpu_compute_pct + tr.hbm_memory_pct + tr.comm_wait_pct + tr.cpu_idle_bubble_pct
        assert math.isclose(total, 100.0, abs_tol=1e-9)

    pareto = m5_sim.sweep_goodput_pareto()
    peak_no_chunk = max(pareto["colocated_no_chunk"], key=lambda p: p.goodput_output_tok_per_s)
    peak_chunk = max(pareto["colocated_chunk512"], key=lambda p: p.goodput_output_tok_per_s)
    peak_pd = max(pareto["pd_disaggregated"], key=lambda p: p.goodput_output_tok_per_s)

    # Strict architectural Goodput hierarchy under SLA: PD > Chunked > Unchunked Colocated
    assert (
        peak_no_chunk.goodput_output_tok_per_s
        < peak_chunk.goodput_output_tok_per_s
        < peak_pd.goodput_output_tok_per_s
    )
    assert peak_no_chunk.steady_requests == 420

    econ_low = m5_sim.calculate_inference_token_economics(effective_utilization=0.30)
    econ_mid = m5_sim.calculate_inference_token_economics(effective_utilization=0.55)
    econ_high = m5_sim.calculate_inference_token_economics(effective_utilization=0.80)
    assert (
        econ_low.cost_per_1m_output_usd
        > econ_mid.cost_per_1m_output_usd
        > econ_high.cost_per_1m_output_usd
    )
    assert 3.0 < econ_mid.output_to_input_cost_ratio < 5.0

    with pytest.raises(ValueError):
        m5_sim.simulate_poisson_sla_goodput("bad_cfg", 2.0)
    with pytest.raises(ValueError):
        m5_sim.calculate_inference_token_economics(effective_utilization=0.0)
    with pytest.raises(ValueError):
        m5_sim.calculate_inference_token_economics(node_capex_usd=-1.0)


# =============================================================================
# SVG Generation & Strict Geometry Regression Tests for Chapters 20-23
# =============================================================================


def test_generate_m5_svg_figures_valid_xml_and_synced_with_repo(tmp_path: Path) -> None:
    generated = fig_gen.generate_all_m5_figures(tmp_path)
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
            f"Committed figure {committed.name} is out of sync with generate_m5_figures.py"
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


def test_m5_svg_figures_have_no_text_overlap_or_box_overflow() -> None:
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
