"""Tests for the PP and PD Disaggregation discrete-event simulator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

_SIM_PATH = Path(__file__).resolve().parent.parent / "scripts" / "pd_pp_sim.py"
_SPEC = importlib.util.spec_from_file_location("pd_pp_sim", _SIM_PATH)
assert _SPEC is not None and _SPEC.loader is not None
pd_pp_sim: Any = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = pd_pp_sim
_SPEC.loader.exec_module(pd_pp_sim)


@pytest.mark.parametrize("num_micro_batches", [1, 2, 4, 8, 16])
def test_pp_schedule_matches_closed_form_bubble_and_throughput(num_micro_batches: int) -> None:
    res = pd_pp_sim.simulate_pp_schedule(
        num_stages=4,
        num_micro_batches=num_micro_batches,
        stage_compute_ms=10.0,
        p2p_transfer_ms=0.0,
        tokens_per_micro_batch=100,
    )
    assert res.total_time_ms == pytest.approx(res.theoretical_time_ms)
    assert res.simulated_bubble_ratio == pytest.approx(res.theoretical_bubble_ratio)
    assert res.utilization_ratio == pytest.approx(1.0 - res.theoretical_bubble_ratio)
    assert res.throughput_tokens_per_s == pytest.approx(res.theoretical_throughput_tokens_per_s)


def test_pp_schedule_with_p2p_transfer_and_single_stage() -> None:
    single = pd_pp_sim.simulate_pp_schedule(num_stages=1, num_micro_batches=1, stage_compute_ms=5.0)
    assert single.simulated_bubble_ratio == pytest.approx(0.0)
    assert single.total_time_ms == pytest.approx(5.0)

    with_p2p = pd_pp_sim.simulate_pp_schedule(
        num_stages=4, num_micro_batches=4, stage_compute_ms=10.0, p2p_transfer_ms=2.0
    )
    assert with_p2p.total_time_ms == pytest.approx((4 - 1 + 4) * 10.0 + 3 * 2.0)
    assert with_p2p.simulated_bubble_ratio > with_p2p.theoretical_bubble_ratio


def test_pd_kv_transfer_compute_bound_vs_comm_bound() -> None:
    serial_400 = pd_pp_sim.simulate_pd_kv_transfer(link_gbps=400.0, overlap=False)
    overlap_400 = pd_pp_sim.simulate_pd_kv_transfer(link_gbps=400.0, overlap=True)
    assert serial_400.exposed_comm_ms == pytest.approx(65.536)
    assert overlap_400.exposed_comm_ms == pytest.approx(0.8192)
    assert overlap_400.comm_hiding_ratio == pytest.approx(79.0 / 80.0)

    overlap_100 = pd_pp_sim.simulate_pd_kv_transfer(link_gbps=100.0, overlap=True)
    # Bandwidth-bound regime: T = t_comp + L * t_comm
    expected_100_total = 2.0 + 80 * 3.2768
    assert overlap_100.total_time_ms == pytest.approx(expected_100_total)
    assert overlap_100.exposed_comm_ms == pytest.approx(expected_100_total - 160.0)

    # Boundary where t_comp == t_comm (40.96 MB / t_comp=2.0 ms => 163.84 Gbps)
    equal_res = pd_pp_sim.simulate_pd_kv_transfer(link_gbps=163.84, overlap=True)
    assert equal_res.layer_transfer_ms == pytest.approx(2.0)
    assert equal_res.exposed_comm_ms == pytest.approx(2.0)
    assert equal_res.comm_hiding_ratio == pytest.approx(79.0 / 80.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_stages": 0, "num_micro_batches": 1},
        {"num_stages": 4, "num_micro_batches": 0},
        {"num_stages": 4, "num_micro_batches": 1, "stage_compute_ms": 0.0},
        {"num_stages": 4, "num_micro_batches": 1, "stage_compute_ms": float("nan")},
        {"num_stages": 4, "num_micro_batches": 1, "p2p_transfer_ms": -1.0},
        {"num_stages": 4, "num_micro_batches": 1, "tokens_per_micro_batch": 0},
        {"num_stages": 4, "num_micro_batches": 1, "baseline_m1_throughput": 0.0},
    ],
)
def test_pp_schedule_rejects_invalid_inputs(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        pd_pp_sim.simulate_pp_schedule(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_layers": 0},
        {"num_kv_heads": 0},
        {"head_dim": 0},
        {"bytes_per_elem": 0},
        {"prompt_tokens": 0},
        {"layer_compute_ms": 0.0},
        {"link_gbps": -10.0},
        {"link_gbps": float("inf")},
    ],
)
def test_pd_kv_transfer_rejects_invalid_inputs(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        pd_pp_sim.simulate_pd_kv_transfer(**kwargs)
