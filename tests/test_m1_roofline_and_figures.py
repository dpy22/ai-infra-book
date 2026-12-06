"""Tests for Chapters 3-5 Roofline, KV Cache, memory ledger, batching, and SVG generation."""

from __future__ import annotations

import importlib.util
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
fig_gen = _load_script("generate_m1_figures")


def test_hardware_ridge_points_and_gemm_gemv_roofline() -> None:
    assert m1_sim.RTX_4070_LAPTOP.ridge_point == pytest.approx(40_100.0 / 256.0)
    assert m1_sim.H100_SXM5.ridge_point == pytest.approx(989_000.0 / 3_350.0)

    # GEMV M=1 is memory-bound on both GPUs with OI ~= 1.0
    gemv_h100 = m1_sim.analyze_gemm_roofline(m1_sim.H100_SXM5, m=1, k=4096, n=4096)
    assert gemv_h100.operational_intensity == pytest.approx(1.0, abs=1e-3)
    assert gemv_h100.bottleneck == "memory-bound"
    assert gemv_h100.compute_utilization < 0.005
    assert gemv_h100.roofline_time_us == pytest.approx(gemv_h100.memory_time_us)

    # M=256 splits regime: compute-bound on RTX 4070 Laptop, still memory-bound on H100
    m256_4070 = m1_sim.analyze_gemm_roofline(m1_sim.RTX_4070_LAPTOP, m=256, k=4096, n=4096)
    m256_h100 = m1_sim.analyze_gemm_roofline(m1_sim.H100_SXM5, m=256, k=4096, n=4096)
    assert m256_4070.bottleneck == "compute-bound"
    assert m256_h100.bottleneck == "memory-bound"

    # GEMM M=1024 saturates compute roof on both GPUs
    gemm_h100 = m1_sim.analyze_gemm_roofline(m1_sim.H100_SXM5, m=1024, k=4096, n=4096)
    assert gemm_h100.bottleneck == "compute-bound"
    assert gemm_h100.attainable_tflops == pytest.approx(m1_sim.H100_SXM5.peak_fp16_tflops)
    assert gemm_h100.compute_utilization == pytest.approx(1.0)


def test_specimen_kv_cache_bytes_and_bandwidth_floors() -> None:
    assert m1_sim.QWEN25_05B.kv_bytes_per_token(2) == 12 * 1024
    assert m1_sim.QWEN25_7B.kv_bytes_per_token(2) == 56 * 1024
    assert m1_sim.LLAMA3_70B.kv_bytes_per_token(2) == 320 * 1024
    assert m1_sim.LLAMA3_70B_MHA_COUNTERFACTUAL.kv_bytes_per_token(2) == 2560 * 1024
    assert m1_sim.DEEPSEEK_V3.kv_bytes_per_token(2) == 61 * 576 * 2

    # 32K tokens of Llama-3-70B GQA == exactly 10.0 GiB; MHA == 80.0 GiB
    assert (32768 * m1_sim.LLAMA3_70B.kv_bytes_per_token(2)) / m1_sim.GIB == pytest.approx(10.0)
    assert (
        32768 * m1_sim.LLAMA3_70B_MHA_COUNTERFACTUAL.kv_bytes_per_token(2)
    ) / m1_sim.GIB == pytest.approx(80.0)

    t_2tb, tps_2tb = m1_sim.single_seq_weight_bandwidth_floor_ms(m1_sim.LLAMA3_70B, 2000.0)
    assert t_2tb == pytest.approx(70.55)
    assert tps_2tb == pytest.approx(1000.0 / 70.55)


def test_four_part_memory_ledger_and_oom_detection() -> None:
    rtx4090_7b = m1_sim.compute_memory_ledger(
        "4090+7B", m1_sim.QWEN25_7B, total_vram_gib=24.0, weight_bits=16.0, activations_gib=1.5
    )
    assert rtx4090_7b.fits_on_single_gpu
    assert (
        rtx4090_7b.weights_gib
        + rtx4090_7b.kv_pool_gib
        + rtx4090_7b.activations_gib
        + rtx4090_7b.system_reserve_gib
    ) == pytest.approx(24.0)
    assert rtx4090_7b.max_concurrent_requests(4096) == 27

    h100_70b_fp16 = m1_sim.compute_memory_ledger(
        "H100+70B-FP16", m1_sim.LLAMA3_70B, total_vram_gib=80.0, weight_bits=16.0
    )
    assert not h100_70b_fp16.fits_on_single_gpu
    assert h100_70b_fp16.kv_pool_gib == 0.0
    assert h100_70b_fp16.max_kv_tokens() == 0
    assert h100_70b_fp16.max_concurrent_requests(4096) == 0


def test_decode_batching_hockey_stick_and_fp8_kv_gain() -> None:
    batches = (1, 4, 16, 64, 128, 256, 512)
    pts_fp16 = m1_sim.simulate_decode_batching(
        m1_sim.H100_SXM5,
        m1_sim.QWEN25_7B,
        batch_sizes=batches,
        seq_len=8192,
        kv_pool_gib=54.0,
        kv_bytes_per_elem=2,
        fixed_overhead_ms=0.5,
    )
    # Monotonic ITL and throughput; OOM triggers between B=64 and B=128 at S=8192
    for prev, curr in zip(pts_fp16, pts_fp16[1:], strict=False):
        assert curr.step_time_ms >= prev.step_time_ms
        assert curr.throughput_tok_s > prev.throughput_tok_s
    by_b = {pt.batch_size: pt for pt in pts_fp16}
    assert by_b[64].fits_memory
    assert not by_b[128].fits_memory

    # FP8 KV Cache makes B=128 fit and reduces B=64 ITL
    pts_fp8 = m1_sim.simulate_decode_batching(
        m1_sim.H100_SXM5,
        m1_sim.QWEN25_7B,
        batch_sizes=batches,
        seq_len=8192,
        kv_pool_gib=54.0,
        kv_bytes_per_elem=1,
        fixed_overhead_ms=0.5,
    )
    by_b_fp8 = {pt.batch_size: pt for pt in pts_fp8}
    assert by_b_fp8[128].fits_memory
    assert not by_b_fp8[256].fits_memory
    assert by_b_fp8[64].step_time_ms < by_b[64].step_time_ms


def test_m1_sim_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        m1_sim.analyze_gemm_roofline(m1_sim.H100_SXM5, m=0, k=4096, n=4096)
    with pytest.raises(ValueError):
        m1_sim.analyze_gemm_roofline(m1_sim.H100_SXM5, m=1, k=4096, n=4096, bytes_per_elem=0)
    with pytest.raises(ValueError):
        m1_sim.single_seq_weight_bandwidth_floor_ms(m1_sim.QWEN25_7B, mem_bw_gbs=0.0)
    with pytest.raises(ValueError):
        m1_sim.compute_memory_ledger(
            "bad", m1_sim.QWEN25_7B, total_vram_gib=80.0, gpu_memory_utilization=1.5
        )
    with pytest.raises(ValueError):
        m1_sim.simulate_decode_batching(
            m1_sim.H100_SXM5, m1_sim.QWEN25_7B, (1,), seq_len=0, kv_pool_gib=54.0
        )
    with pytest.raises(ValueError):
        m1_sim.simulate_decode_batching(
            m1_sim.H100_SXM5, m1_sim.QWEN25_7B, (1,), seq_len=1024, kv_pool_gib=-1.0
        )


def test_generate_m1_svg_figures_valid_xml_and_synced_with_repo(tmp_path: Path) -> None:
    generated = fig_gen.generate_all_m1_figures(tmp_path)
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
            f"Committed figure {committed.name} is out of sync with generate_m1_figures.py"
        )


def _estimate_svg_text_width(text: str, font_size: float) -> float:
    width = 0.0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef":
            width += font_size * 1.02
        elif ch in " ilI1.,:;!|'\"":
            width += font_size * 0.38
        elif ch in "MWmw@%":
            width += font_size * 0.85
        else:
            width += font_size * 0.62
    return width


def test_m1_svg_figures_have_no_text_overlap_or_box_overflow() -> None:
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

        texts: list[tuple[str, float, float, float, float]] = []
        legend_boxes: list[tuple[float, float, float, float]] = []
        large_polygons: list[tuple[float, float, float, float]] = []

        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "rect" and elem.attrib.get("rx") == "6":
                rx = float(elem.attrib["x"])
                ry = float(elem.attrib["y"])
                legend_boxes.append(
                    (rx, ry, rx + float(elem.attrib["width"]), ry + float(elem.attrib["height"]))
                )
            elif tag == "polygon":
                pts = [tuple(float(v) for v in p.split(",")) for p in elem.attrib["points"].split()]
                px0 = min(p[0] for p in pts)
                px1 = max(p[0] for p in pts)
                py0 = min(p[1] for p in pts)
                py1 = max(p[1] for p in pts)
                if px1 - px0 >= 30.0:
                    large_polygons.append((px0, py0, px1, py1))
            elif tag == "text":
                txt = "".join(elem.itertext())
                x = float(elem.attrib["x"])
                y = float(elem.attrib["y"])
                cls = elem.attrib.get("class", "")
                fs = float(elem.attrib.get("font-size", class_fs.get(cls, 11.5)))
                anchor = elem.attrib.get("text-anchor", "start")
                rot = elem.attrib.get("transform", "")
                w = _estimate_svg_text_width(txt, fs)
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
                texts.append((txt, bx0, by0, bx1, by1))

        # No text-to-text collisions
        for i, (t1, x0, y0, x1, y1) in enumerate(texts):
            for t2, a0, b0, a1, b1 in texts[i + 1 :]:
                ox = min(x1, a1) - max(x0, a0)
                oy = min(y1, b1) - max(y0, b0)
                assert not (ox > 0.5 and oy > 0.5), (
                    f"Overlapping texts in {filename}: '{t1}' vs '{t2}'"
                )

        # No text overflowing rounded legend boxes
        for rx0, ry0, rx1, ry1 in legend_boxes:
            for txt, bx0, by0, bx1, by1 in texts:
                if ry0 <= (by0 + by1) / 2 <= ry1 and rx0 - 5 <= bx0 < rx1:
                    assert bx1 <= rx1 - 4.0, (
                        f"Legend overflow in {filename}: '{txt}' ends at {bx1:.1f} > {rx1:.1f}"
                    )

        # No external text colliding with large polygons (e.g., memory hierarchy pyramid)
        for px0, py0, px1, py1 in large_polygons:
            for txt, bx0, by0, bx1, by1 in texts:
                if bx0 >= px0 + 4.0 and bx1 <= px1 - 4.0 and by0 >= py0 and by1 <= py1:
                    continue
                ox = min(bx1, px1) - max(bx0, px0)
                oy = min(by1, py1) - max(by0, py0)
                assert not (ox > 0.5 and oy > 0.5), (
                    f"Polygon collision in {filename}: '{txt}' collides with {(px0, py0, px1, py1)}"
                )
