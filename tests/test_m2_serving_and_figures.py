"""Tests for Chapters 6-9 simulation, Online Softmax / FlashAttention / Fusion, and M2 SVGs."""

from __future__ import annotations

import importlib.util
import math
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


m1_sim = _load_script("m1_roofline_memory_sim")
m2_sim = _load_script("m2_serving_kernels_sim")
fig_gen = _load_script("generate_m2_figures")


# =============================================================================
# Chapter 6 Tests: Static vs Continuous Batching, Preemption & Chunked Prefill
# =============================================================================


def test_static_batch_bubble_exact_formulas() -> None:
    extreme = m2_sim.static_batch_bubble((16, 32, 64, 1024))
    assert extreme.max_len == 1024
    assert extreme.valid_tokens == 1136
    assert extreme.total_slots == 4096
    assert extreme.bubble_slots == 2960
    assert extreme.bubble_ratio == pytest.approx(2960 / 4096)

    moderate = m2_sim.static_batch_bubble((64, 128, 256, 512))
    assert moderate.bubble_ratio == pytest.approx(1088 / 2048)

    uniform = m2_sim.static_batch_bubble((512, 512, 512, 512))
    assert uniform.bubble_slots == 0
    assert uniform.bubble_ratio == 0.0


def test_static_vs_continuous_timeline_dominance() -> None:
    st = m2_sim.simulate_static_batching(m2_sim.DEFAULT_TIMELINE_WORKLOAD, num_slots=3)
    ct = m2_sim.simulate_continuous_batching(m2_sim.DEFAULT_TIMELINE_WORKLOAD, num_slots=3)

    assert st.valid_slots == ct.valid_slots == 20
    assert st.total_steps == 9
    assert ct.total_steps == 7
    assert ct.bubble_slots < st.bubble_slots
    assert ct.bubble_ratio < st.bubble_ratio
    assert ct.avg_completion_step < st.avg_completion_step
    assert st.bubble_slots == 7
    assert ct.bubble_slots == 1


def test_preemption_swap_vs_recompute_crossover() -> None:
    # Fast PCIe 5.0 (40 GB/s) on GQA 7B strongly favors Swap over Recomputation
    fast_pcie = m2_sim.compare_preemption_swap_vs_recompute(
        m1_sim.QWEN25_7B, m1_sim.H100_SXM5, seq_len=4096, pcie_eff_gbs=40.0
    )
    assert fast_pcie.faster_strategy == "swap"
    assert fast_pcie.swap_roundtrip_ms < fast_pcie.recompute_ms

    # Slow fragmented PCIe (2.0 GB/s + 20us/block DMA) flips Qwen2.5-7B to Recomputation
    slow_pcie = m2_sim.compare_preemption_swap_vs_recompute(
        m1_sim.QWEN25_7B,
        m1_sim.H100_SXM5,
        seq_len=4096,
        pcie_eff_gbs=2.0,
        dma_launch_us_per_block=20.0,
    )
    assert slow_pcie.faster_strategy == "recompute"
    assert slow_pcie.swap_roundtrip_ms == pytest.approx(245.12, abs=0.01)
    assert slow_pcie.recompute_ms < slow_pcie.swap_roundtrip_ms

    # Counterfactual 70B MHA with high KV/token on congested PCIe 12 GB/s favors Recompute
    mha_slow = m2_sim.compare_preemption_swap_vs_recompute(
        m1_sim.LLAMA3_70B_MHA_COUNTERFACTUAL,
        m1_sim.H100_SXM5,
        seq_len=2048,
        pcie_eff_gbs=12.0,
    )
    assert mha_slow.faster_strategy == "recompute"


def test_chunked_prefill_smooths_itl_at_ttft_cost() -> None:
    cp = m2_sim.analyze_chunked_prefill(
        m1_sim.QWEN25_7B,
        m1_sim.H100_SXM5,
        prompt_len=4096,
        chunk_size=512,
        num_decode_reqs=16,
        decode_ctx_len=2048,
    )
    assert cp.num_chunks == 8
    assert cp.chunked_step_itl_ms < cp.monolithic_prefill_stall_ms / 5.0
    assert cp.chunked_ttft_ms > cp.monolithic_ttft_ms
    assert cp.kv_reread_amplification == pytest.approx(4.5)

    # Non-divisible prompt_len=500, chunk_size=400 -> chunks (400, 100) => KV traffic (400+500)/500
    cp_uneven = m2_sim.analyze_chunked_prefill(
        m1_sim.QWEN25_7B,
        m1_sim.H100_SXM5,
        prompt_len=500,
        chunk_size=400,
        num_decode_reqs=4,
        decode_ctx_len=512,
    )
    assert cp_uneven.num_chunks == 2
    assert cp_uneven.kv_reread_amplification == pytest.approx(1.8)


# =============================================================================
# Chapter 7 Tests: PagedAttention, CoW & Prefix Cache Alignment
# =============================================================================


def test_paged_address_translation_and_bounds() -> None:
    block_table = (7, 3, 19)
    tr = m2_sim.translate_token_address(
        token_pos=35, block_size=16, block_table=block_table, token_bytes=320 * 1024
    )
    assert tr.logical_block == 2
    assert tr.block_offset == 3
    assert tr.physical_block == 19
    assert tr.byte_offset_in_block == 3 * 320 * 1024

    with pytest.raises(IndexError):
        m2_sim.translate_token_address(
            token_pos=48, block_size=16, block_table=block_table, token_bytes=1024
        )


def test_paged_fragmentation_cow_and_prefix_alignment() -> None:
    sample_lens = (180, 240, 310, 520)
    f16 = m2_sim.analyze_paged_fragmentation(sample_lens, max_seq_len=4096, block_size=16)
    f512 = m2_sim.analyze_paged_fragmentation(sample_lens, max_seq_len=4096, block_size=512)
    assert f16.static_waste_ratio > 0.90
    assert f16.paged_waste_ratio < 0.04
    assert f512.paged_waste_ratio > 0.45

    # Copy-on-Write with aligned prompt (2048 % 16 == 0)
    cow = m2_sim.analyze_cow_parallel_sampling(prompt_len=2048, gen_len=256, num_samples=4)
    assert cow.naive_blocks == 576
    assert cow.cow_blocks == 192
    assert cow.memory_reduction_ratio == pytest.approx(2.0 / 3.0)

    # Copy-on-Write with unaligned prompt triggers boundary block duplication
    cow_unaligned = m2_sim.analyze_cow_parallel_sampling(
        prompt_len=2050, gen_len=10, num_samples=4, block_size=16
    )
    # 128 full shared blocks + 4 * ceil((2 + 10) / 16) = 128 + 4 = 132 blocks vs 4 * 129 = 516
    assert cow_unaligned.cow_blocks == 132
    assert cow_unaligned.naive_blocks == 516

    # Exact 192 = 3 x 64 real-GPU prefix cache block alignment rule
    assert m2_sim.prefix_cache_aligned_hit_tokens(210, block_size=64) == 192
    assert m2_sim.prefix_cache_aligned_hit_tokens(192, block_size=64) == 192
    assert m2_sim.prefix_cache_aligned_hit_tokens(63, block_size=64) == 0


# =============================================================================
# Chapter 8 Tests: Online Softmax, FlashAttention & FlashDecoding Equivalence
# =============================================================================


def test_online_softmax_1d_matches_naive_softmax() -> None:
    scores = (1.0, 3.0, 2.0, 4.0)
    probs, trace = m2_sim.online_softmax_1d_trace(scores, block_size=2)
    assert len(trace) == 2
    assert trace[0].new_max == pytest.approx(3.0)
    assert trace[1].new_max == pytest.approx(4.0)
    assert trace[1].rescale_factor == pytest.approx(math.exp(-1.0))

    exps = [math.exp(v - 4.0) for v in scores]
    naive_probs = [e / sum(exps) for e in exps]
    assert sum(probs) == pytest.approx(1.0)
    for p_online, p_naive in zip(probs, naive_probs, strict=True):
        assert p_online == pytest.approx(p_naive, abs=1e-12)


@pytest.mark.parametrize(
    ("seq_len", "head_dim", "block_r", "block_c", "num_splits"),
    [
        (1, 4, 1, 1, 1),
        (7, 8, 3, 2, 3),  # Non-divisible tile & split sizes
        (16, 12, 4, 8, 4),
        (32, 16, 8, 8, 8),
        (19, 6, 5, 4, 10),  # More splits than necessary / uneven last split
    ],
)
def test_flash_attention_and_flash_decoding_exact_equivalence(
    seq_len: int,
    head_dim: int,
    block_r: int,
    block_c: int,
    num_splits: int,
) -> None:
    err_full, err_causal, err_fd = m2_sim.verify_flash_attention_equivalence(
        seq_len=seq_len,
        head_dim=head_dim,
        block_r=block_r,
        block_c=block_c,
        num_splits=num_splits,
        seed=100 + seq_len,
    )
    assert err_full < 1e-12
    assert err_causal < 1e-12
    assert err_fd < 1e-12


def test_flash_attention_extreme_logits_numerical_stability() -> None:
    # Large magnitude scores that would overflow naive exp(x) without max subtraction
    q = [[100.0, 0.0], [100.0, 100.0]]
    k = [[100.0, 0.0], [0.0, 100.0]]
    v = [[1.0, 2.0], [3.0, 4.0]]
    ref, _ = m2_sim.standard_attention(q, k, v, causal=False)
    fa = m2_sim.flash_attention_tiled(q, k, v, block_r=1, block_c=1, causal=False)
    for r_row, f_row in zip(ref, fa, strict=True):
        for a, b in zip(r_row, f_row, strict=True):
            assert math.isfinite(b)
            assert a == pytest.approx(b, abs=1e-12)


def test_attention_hbm_io_and_flash_decoding_sm_utilization() -> None:
    io16k = m2_sim.attention_hbm_io_comparison(16384, num_q_heads=64, head_dim=128, block_r=128)
    assert io16k.standard_score_matrix_gib == pytest.approx(32.0)
    assert io16k.io_reduction_factor > 3.9

    # Non-divisible causal seq_len=130, block_r=128 -> Q-blocks read 128 + 130 = 258 KV tokens
    io_uneven = m2_sim.attention_hbm_io_comparison(
        130, num_q_heads=1, head_dim=16, block_r=128, bytes_per_elem=2, causal=True
    )
    expected_elems = 2 * 130 * 16 + 2 * (128 + 130) * 16
    assert io_uneven.flash_hbm_bytes == expected_elems * 2

    fd = m2_sim.analyze_flash_decoding_parallelism(
        batch_size=1, num_heads_parallel=8, num_sms=132, num_splits=32
    )
    assert fd.fa_sm_utilization == pytest.approx(8 / 132)
    assert fd.fd_sm_utilization == pytest.approx(1.0)


# =============================================================================
# Chapter 9 Tests: CPU Launch Wall, Kernel Fusion & Triton Block Model
# =============================================================================


def test_cpu_launch_wall_and_bucketing() -> None:
    wall = m2_sim.analyze_cpu_launch_wall(
        num_kernels=260,
        cpu_launch_us_per_kernel=25.0,
        gpu_exec_us_per_kernel=14.7,
        graph_replay_overhead_us=35.0,
    )
    assert wall.eager_step_ms > wall.cuda_graph_step_ms
    assert wall.speedup > 1.65
    assert wall.eager_gpu_idle_ratio > 0.40

    # When GPU kernels are heavy (large batch / prefill), CPU launch is hidden
    heavy = m2_sim.analyze_cpu_launch_wall(
        num_kernels=260,
        cpu_launch_us_per_kernel=25.0,
        gpu_exec_us_per_kernel=200.0,
        graph_replay_overhead_us=35.0,
    )
    assert heavy.speedup == pytest.approx(1.0, abs=0.01)

    bucket, pad = m2_sim.select_cuda_graph_bucket(13, (1, 2, 4, 8, 16, 24, 32))
    assert bucket == 16
    assert pad == pytest.approx(3 / 16)


def test_kernel_fusion_bandwidth_and_triton_rmsnorm_equivalence() -> None:
    rms = m2_sim.analyze_add_rmsnorm_fusion(num_tokens=64, hidden_dim=8192, save_residual_out=True)
    assert rms.saving_vs_unfused_ratio == pytest.approx(0.20, abs=2e-3)
    assert rms.saving_vs_naive_ratio == pytest.approx(0.60, abs=2e-3)

    rms_final = m2_sim.analyze_add_rmsnorm_fusion(
        num_tokens=64, hidden_dim=8192, save_residual_out=False
    )
    assert rms_final.saving_vs_unfused_ratio == pytest.approx(0.40, abs=2e-3)

    silu = m2_sim.analyze_silu_gate_fusion(num_tokens=64, d_ffn=28672)
    assert silu.saving_vs_unfused_ratio == pytest.approx(0.40)
    assert silu.speedup_vs_unfused == pytest.approx(5.0 / 3.0)

    # 80-layer Llama-3-70B (2x Add+RMSNorm + 1x SiLU*Gate per layer) exact savings
    save_2k_mib = (
        80
        * (
            2 * (rms.unfused_two_kernel_bytes - rms.fused_bytes)
            + (silu.unfused_two_kernel_bytes - silu.fused_bytes)
        )
        / m2_sim.MIB
    )
    save_naive_gib = (
        80
        * (
            2 * (rms.naive_eager_bytes - rms.fused_bytes)
            + (silu.naive_eager_bytes - silu.fused_bytes)
        )
        / m2_sim.GIB
    )
    assert save_2k_mib == pytest.approx(720.0)
    assert save_naive_gib == pytest.approx(2360.0 / 1024.0)

    rng = random.Random(42)
    x = [[rng.gauss(0.0, 1.5) for _ in range(37)] for _ in range(4)]
    r = [[rng.gauss(0.0, 1.0) for _ in range(37)] for _ in range(4)]
    gamma = [rng.uniform(0.5, 1.5) for _ in range(37)]

    y_ref, z_ref = m2_sim.fused_add_rmsnorm_reference(x, r, gamma)
    y_tri, z_tri = m2_sim.fused_add_rmsnorm_triton_model(x, r, gamma, block_size=8)
    for row_a, row_b in zip(y_ref, y_tri, strict=True):
        for a, b in zip(row_a, row_b, strict=True):
            assert a == pytest.approx(b, abs=1e-12)
    for row_a, row_b in zip(z_ref, z_tri, strict=True):
        for a, b in zip(row_a, row_b, strict=True):
            assert a == pytest.approx(b, abs=1e-12)


def test_m2_sim_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        m2_sim.static_batch_bubble(())
    with pytest.raises(ValueError):
        m2_sim.static_batch_bubble((0, 10))
    with pytest.raises(ValueError):
        m2_sim.simulate_continuous_batching(m2_sim.DEFAULT_TIMELINE_WORKLOAD, num_slots=0)
    with pytest.raises(ValueError):
        m2_sim.analyze_paged_fragmentation((5000,), max_seq_len=4096, block_size=16)
    with pytest.raises(ValueError):
        m2_sim.online_softmax_1d_trace((1.0, 2.0), block_size=0)
    with pytest.raises(ValueError):
        m2_sim.select_cuda_graph_bucket(64, (1, 2, 4, 8, 16, 32))
    with pytest.raises(ValueError):
        m2_sim.select_cuda_graph_bucket(1, (1, True, 4))
    with pytest.raises(ValueError):
        m2_sim.analyze_chunked_prefill(m1_sim.QWEN25_7B, m1_sim.H100_SXM5, compute_mfu=1.5)
    with pytest.raises(ValueError):
        m2_sim.analyze_chunked_prefill(m1_sim.QWEN25_7B, m1_sim.H100_SXM5, fixed_overhead_ms=-0.1)
    with pytest.raises(ValueError):
        m2_sim.flash_attention_tiled([[]], [[]], [[]], block_r=1, block_c=1)
    with pytest.raises(ValueError):
        m2_sim.flash_attention_tiled([[1.0, 2.0]], [[1.0]], [[1.0]], block_r=1, block_c=1)
    with pytest.raises(ValueError):
        m2_sim.flash_decoding_split_k([1.0, 2.0], [[1.0]], [[1.0]], num_splits=1)


# =============================================================================
# SVG Generation & Geometry Regression Tests for Chapters 6-9
# =============================================================================


def test_generate_m2_svg_figures_valid_xml_and_synced_with_repo(tmp_path: Path) -> None:
    generated = fig_gen.generate_all_m2_figures(tmp_path)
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
            f"Committed figure {committed.name} is out of sync with generate_m2_figures.py"
        )


def _estimate_svg_text_width(text: str, font_size: float, *, is_mono: bool = False) -> float:
    width = 0.0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef":
            width += font_size * 1.02
        elif is_mono:
            width += font_size * 0.62
        elif ch in " ilI1.,:;!|'\"":
            width += font_size * 0.38
        elif ch in "MWmw@%":
            width += font_size * 0.85
        else:
            width += font_size * 0.62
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


def test_m2_svg_figures_have_no_text_overlap_or_box_overflow() -> None:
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
        inner_rects: list[tuple[int, float, float, float, float, float]] = []
        connectors: list[tuple[int, float, float, float, float]] = []

        for order_idx, elem in enumerate(list(root)):
            tag = elem.tag.split("}")[-1]
            if tag == "rect" and "x" in elem.attrib:
                rx = float(elem.attrib["x"])
                ry = float(elem.attrib["y"])
                rw = float(elem.attrib["width"])
                rh = float(elem.attrib["height"])
                if elem.attrib.get("rx") == "6":
                    legend_boxes.append((rx, ry, rx + rw, ry + rh))
                if rw < vw - 10.0:
                    inner_rects.append((order_idx, rx, ry, rx + rw, ry + rh, rw))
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
                fs = float(elem.attrib.get("font-size", class_fs.get(cls, 11.5)))
                anchor = elem.attrib.get("text-anchor", "start")
                rot = elem.attrib.get("transform", "")
                w = _estimate_svg_text_width(txt, fs, is_mono=is_mono)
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

        # No text overflowing its smallest enclosing rect or straddling any rect border
        for _, txt, bx0, by0, bx1, by1 in texts:
            cx = (bx0 + bx1) / 2.0
            cy = (by0 + by1) / 2.0
            containing = [r for r in inner_rects if r[1] <= cx <= r[3] and r[2] <= cy <= r[4]]
            if containing:
                smallest = min(containing, key=lambda r: r[5])
                assert bx0 >= smallest[1] + 1.0 and bx1 <= smallest[3] - 1.0, (
                    f"Inner rect overflow in {filename}: '{txt}' ({bx0:.1f}..{bx1:.1f}) "
                    f"exceeds rect ({smallest[1]:.1f}..{smallest[3]:.1f})"
                )
            for _, rx0, ry0, rx1, ry1, _ in inner_rects:
                if ry0 <= cy <= ry1:
                    assert not (bx0 < rx0 < bx1 or bx0 < rx1 < bx1), (
                        f"Text '{txt}' ({bx0:.1f}..{bx1:.1f}) crosses rect border "
                        f"({rx0:.1f}..{rx1:.1f}) in {filename}"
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
                        for r_ord, rx0, ry0, rx1, ry1, _ in inner_rects
                    )
                    assert has_backing_pill, (
                        f"Unbacked connector-text collision in {filename}: '{txt}'"
                    )
