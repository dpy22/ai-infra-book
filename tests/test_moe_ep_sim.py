"""Tests for the MoE and Expert Parallelism (EP) simulator and verifier."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

_SIM_PATH = Path(__file__).resolve().parent.parent / "scripts" / "moe_ep_sim.py"
_SPEC = importlib.util.spec_from_file_location("moe_ep_sim", _SIM_PATH)
assert _SPEC is not None and _SPEC.loader is not None
moe_ep_sim: Any = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = moe_ep_sim
_SPEC.loader.exec_module(moe_ep_sim)


def test_ep_equivalence_matches_single_device_reference() -> None:
    res = moe_ep_sim.verify_ep_equivalence(
        num_tokens=100, d_model=16, d_ffn=32, num_experts=4, top_k=2, seed=42
    )
    assert res.gpu0_initial_tokens == 50
    assert res.gpu1_initial_tokens == 50
    assert res.gpu0_computed_dispatches + res.gpu1_computed_dispatches == 200
    assert res.max_abs_diff < 1e-12


def test_reduce_scatter_all_gather_collective_identity() -> None:
    res = moe_ep_sim.verify_reduce_scatter_identity()
    assert res.reduce_scatter_gpu0 == [[11.0, 22.0], [33.0, 44.0]]
    assert res.reduce_scatter_gpu1 == [[55.0, 66.0], [77.0, 88.0]]
    assert res.all_gather_gpu0 == res.all_reduce_gpu0
    assert res.all_gather_gpu1 == res.all_reduce_gpu1
    assert res.max_abs_diff == pytest.approx(0.0)


def test_expert_hit_rate_approaches_saturation_and_matches_theory() -> None:
    stats = moe_ep_sim.simulate_expert_hit_rates(
        batch_sizes=[1, 128, 1024], num_experts=256, top_k=8, trials=300, seed=7
    )
    assert stats[0].theo_hit_ratio == pytest.approx(8 / 256)
    assert stats[0].sim_tokens_per_active_expert == pytest.approx(1.0)
    # At B=128 with N=256, K=8, over 98% experts are hit
    assert stats[1].theo_hit_ratio > 0.98
    assert abs(stats[1].sim_hit_ratio - stats[1].theo_hit_ratio) < 0.015
    assert stats[1].sim_tokens_per_active_expert < 5.0
    # At B=1024, saturation reaches ~100% and tokens/expert recovers to ~32
    assert stats[2].sim_hit_ratio == pytest.approx(1.0)
    assert stats[2].sim_tokens_per_active_expert == pytest.approx(32.0)


def test_tbo_overlap_hides_communication_and_scales_across_layers() -> None:
    s1 = moe_ep_sim.simulate_tbo_overlap(num_layers=1, num_micro_batches=1)
    tbo1 = moe_ep_sim.simulate_tbo_overlap(
        num_layers=1, num_micro_batches=2, baseline_serial_ms=s1.total_time_ms
    )
    assert s1.total_time_ms == pytest.approx(14.0)
    assert tbo1.total_time_ms == pytest.approx(9.5)
    assert tbo1.exposed_comm_ms == pytest.approx(1.5)
    assert tbo1.comm_hiding_ratio == pytest.approx(0.75)

    s10 = moe_ep_sim.simulate_tbo_overlap(num_layers=10, num_micro_batches=1)
    tbo10 = moe_ep_sim.simulate_tbo_overlap(
        num_layers=10, num_micro_batches=2, baseline_serial_ms=s10.total_time_ms
    )
    assert s10.total_time_ms == pytest.approx(140.0)
    assert tbo10.total_time_ms == pytest.approx(81.5)
    assert tbo10.exposed_comm_ms == pytest.approx(1.5)
    assert tbo10.comm_hiding_ratio == pytest.approx(0.975)


def test_straggler_balancing_reduces_max_load_without_dropping_tokens() -> None:
    naive, eplb = moe_ep_sim.simulate_straggler_balancing(
        num_gpus=64,
        num_experts=256,
        total_tokens=512,
        top_k=8,
        hot_experts_count=4,
        hot_traffic_share=0.45,
        replicas_per_hot_expert=4,
    )
    assert naive.total_dispatches == 512 * 8
    assert eplb.total_dispatches == naive.total_dispatches
    assert eplb.mean_gpu_load == pytest.approx(naive.mean_gpu_load)
    assert eplb.max_gpu_load < naive.max_gpu_load * 0.5
    assert eplb.max_to_mean_ratio < naive.max_to_mean_ratio
    assert eplb.max_step_latency_ms < naive.max_step_latency_ms


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        moe_ep_sim.verify_ep_equivalence(num_tokens=99)
    with pytest.raises(ValueError):
        moe_ep_sim.verify_ep_equivalence(num_experts=4, top_k=5)
    with pytest.raises(ValueError):
        moe_ep_sim.simulate_expert_hit_rates(batch_sizes=[0])
    with pytest.raises(ValueError):
        moe_ep_sim.simulate_tbo_overlap(layer_attn_ms=float("nan"))
    with pytest.raises(ValueError):
        moe_ep_sim.simulate_straggler_balancing(hot_traffic_share=1.5)
