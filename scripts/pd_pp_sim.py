"""Quantitative discrete-event simulator for Pipeline Parallelism (PP) and PD Disaggregation.

Simulates and prints:
1. Pipeline Parallelism micro-batching bubble ratio and theoretical vs. simulated throughput
   evolution for M in {1, 2, 4, 8, 16} across P = 4 stages.
2. Prefill-Decode (PD) Disaggregation 80-layer KV Cache transfer (Llama-3-70B FP16,
   10,000-token prompt) comparing serial transfer vs. layer-wise computation-communication
   overlap across 400 Gbps and 100 Gbps RDMA fabrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PPSimulationResult:
    """Result of a single pipeline-parallelism micro-batch schedule run."""

    num_stages: int
    num_micro_batches: int
    stage_compute_ms: float
    p2p_transfer_ms: float
    total_time_ms: float
    theoretical_time_ms: float
    simulated_bubble_ratio: float
    theoretical_bubble_ratio: float
    utilization_ratio: float
    throughput_micro_batches_per_s: float
    theoretical_throughput_tokens_per_s: float
    throughput_tokens_per_s: float
    speedup_vs_m1: float


@dataclass(frozen=True)
class PDOverlapResult:
    """Result of an 80-layer PD KV transfer simulation."""

    mode: str
    link_gbps: float
    layer_compute_ms: float
    layer_transfer_ms: float
    compute_only_ms: float
    total_comm_volume_ms: float
    total_time_ms: float
    exposed_comm_ms: float
    hidden_comm_ms: float
    comm_hiding_ratio: float


def _require_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value}")


def _require_positive_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")


def _require_non_negative_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value}")


def simulate_pp_schedule(
    num_stages: int,
    num_micro_batches: int,
    stage_compute_ms: float = 10.0,
    p2p_transfer_ms: float = 0.0,
    tokens_per_micro_batch: int = 100,
    baseline_m1_throughput: float | None = None,
) -> PPSimulationResult:
    """Simulate a unidirectional inference pipeline using discrete events."""
    _require_positive_int(num_stages, "num_stages")
    _require_positive_int(num_micro_batches, "num_micro_batches")
    _require_positive_finite(stage_compute_ms, "stage_compute_ms")
    _require_non_negative_finite(p2p_transfer_ms, "p2p_transfer_ms")
    _require_positive_int(tokens_per_micro_batch, "tokens_per_micro_batch")
    if baseline_m1_throughput is not None:
        _require_positive_finite(baseline_m1_throughput, "baseline_m1_throughput")

    stage_free_time = [0.0] * num_stages
    micro_batch_finish: list[list[float]] = [[0.0] * num_micro_batches for _ in range(num_stages)]

    for m in range(num_micro_batches):
        for p in range(num_stages):
            if p == 0:
                start_time = stage_free_time[p]
            else:
                upstream_ready = micro_batch_finish[p - 1][m] + p2p_transfer_ms
                start_time = max(stage_free_time[p], upstream_ready)
            finish_time = start_time + stage_compute_ms
            stage_free_time[p] = finish_time
            micro_batch_finish[p][m] = finish_time

    total_time_ms = max(stage_free_time)
    theoretical_time_ms = (num_stages - 1 + num_micro_batches) * stage_compute_ms + (
        num_stages - 1
    ) * p2p_transfer_ms

    total_capacity_ms = num_stages * total_time_ms
    active_compute_ms = num_stages * num_micro_batches * stage_compute_ms
    simulated_bubble_ratio = 1.0 - (active_compute_ms / total_capacity_ms)
    theoretical_bubble_ratio = (num_stages - 1) / (num_stages - 1 + num_micro_batches)
    utilization_ratio = 1.0 - simulated_bubble_ratio

    total_tokens = num_micro_batches * tokens_per_micro_batch
    throughput_mb_s = num_micro_batches / (total_time_ms / 1000.0)
    throughput_tok_s = total_tokens / (total_time_ms / 1000.0)
    theoretical_tok_s = total_tokens / (theoretical_time_ms / 1000.0)
    base_tp = baseline_m1_throughput if baseline_m1_throughput is not None else throughput_mb_s
    speedup = throughput_mb_s / base_tp

    return PPSimulationResult(
        num_stages=num_stages,
        num_micro_batches=num_micro_batches,
        stage_compute_ms=stage_compute_ms,
        p2p_transfer_ms=p2p_transfer_ms,
        total_time_ms=total_time_ms,
        theoretical_time_ms=theoretical_time_ms,
        simulated_bubble_ratio=simulated_bubble_ratio,
        theoretical_bubble_ratio=theoretical_bubble_ratio,
        utilization_ratio=utilization_ratio,
        throughput_micro_batches_per_s=throughput_mb_s,
        theoretical_throughput_tokens_per_s=theoretical_tok_s,
        throughput_tokens_per_s=throughput_tok_s,
        speedup_vs_m1=speedup,
    )


def simulate_pd_kv_transfer(
    num_layers: int = 80,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    bytes_per_elem: int = 2,
    prompt_tokens: int = 10_000,
    layer_compute_ms: float = 2.0,
    link_gbps: float = 400.0,
    overlap: bool = True,
) -> PDOverlapResult:
    """Simulate 80-layer KV Cache transfer in PD Disaggregation (serial vs. layer-wise overlap)."""
    _require_positive_int(num_layers, "num_layers")
    _require_positive_int(num_kv_heads, "num_kv_heads")
    _require_positive_int(head_dim, "head_dim")
    _require_positive_int(bytes_per_elem, "bytes_per_elem")
    _require_positive_int(prompt_tokens, "prompt_tokens")
    _require_positive_finite(layer_compute_ms, "layer_compute_ms")
    _require_positive_finite(link_gbps, "link_gbps")

    per_token_per_layer_bytes = 2 * num_kv_heads * head_dim * bytes_per_elem
    per_layer_bytes = prompt_tokens * per_token_per_layer_bytes
    bandwidth_bytes_per_s = link_gbps * 1e9 / 8.0
    layer_transfer_ms = (per_layer_bytes / bandwidth_bytes_per_s) * 1000.0

    compute_only_ms = num_layers * layer_compute_ms
    total_comm_volume_ms = num_layers * layer_transfer_ms

    if not overlap:
        total_time_ms = compute_only_ms + total_comm_volume_ms
        mode = "Serial (Compute -> Bulk Send)"
    else:
        compute_free = 0.0
        rdma_free = 0.0
        for _ in range(num_layers):
            comp_start = compute_free
            comp_end = comp_start + layer_compute_ms
            compute_free = comp_end

            comm_start = max(comp_end, rdma_free)
            comm_end = comm_start + layer_transfer_ms
            rdma_free = comm_end
        total_time_ms = max(compute_free, rdma_free)
        mode = "Layer-wise Overlap (Compute || RDMA)"

    exposed_comm_ms = total_time_ms - compute_only_ms
    hidden_comm_ms = max(0.0, total_comm_volume_ms - exposed_comm_ms)
    comm_hiding_ratio = hidden_comm_ms / total_comm_volume_ms

    return PDOverlapResult(
        mode=mode,
        link_gbps=link_gbps,
        layer_compute_ms=layer_compute_ms,
        layer_transfer_ms=layer_transfer_ms,
        compute_only_ms=compute_only_ms,
        total_comm_volume_ms=total_comm_volume_ms,
        total_time_ms=total_time_ms,
        exposed_comm_ms=exposed_comm_ms,
        hidden_comm_ms=hidden_comm_ms,
        comm_hiding_ratio=comm_hiding_ratio,
    )


def run_simulation_report() -> None:
    """Run both simulations and print compact verification tables (<= 68 cols)."""
    print("=" * 66)
    print("[Exp 1] PP=4 Micro-batch Bubble & Throughput (t_stage=10.0ms)")
    print("        100 tok/micro-batch (Ideal peak = 10,000.0 tok/s)")
    print("=" * 66)

    micro_batches_list = [1, 2, 4, 8, 16]
    m1_res = simulate_pp_schedule(num_stages=4, num_micro_batches=1)
    pp_results: list[PPSimulationResult] = [
        simulate_pp_schedule(
            num_stages=4,
            num_micro_batches=m,
            baseline_m1_throughput=m1_res.throughput_micro_batches_per_s,
        )
        for m in micro_batches_list
    ]

    pp_header = (
        f"{'M':>2} | {'T(ms)':>6} | {'TheoBub':>7} | {'SimBub':>7} | "
        f"{'TheoTok/s':>9} | {'SimTok/s':>8} | {'Gain':>5}"
    )
    print(pp_header)
    print("-" * 66)
    for r in pp_results:
        print(
            f"{r.num_micro_batches:>2} | "
            f"{r.total_time_ms:>6.2f} | "
            f"{r.theoretical_bubble_ratio * 100:>6.2f}% | "
            f"{r.simulated_bubble_ratio * 100:>6.2f}% | "
            f"{r.theoretical_throughput_tokens_per_s:>9.1f} | "
            f"{r.throughput_tokens_per_s:>8.1f} | "
            f"{r.speedup_vs_m1:>4.2f}x"
        )

    print("\n" + "=" * 66)
    print("[Exp 2] PD 80-Layer Serial vs Layer-wise Overlap (Llama-3-70B)")
    per_tok_bytes = 2 * 80 * 8 * 128 * 2
    total_kv_bytes = 10_000 * per_tok_bytes
    per_layer_bytes = total_kv_bytes // 80
    print(
        f"        10K tok: {per_tok_bytes // 1024} KiB/tok "
        f"({per_layer_bytes / 1e6:.2f} MB/layer, {total_kv_bytes / 1e9:.4f} GB)"
    )
    print("        t_comp = 2.00 ms/layer (80-layer compute = 160.00 ms)")
    print("=" * 66)

    pd_configs = [
        (400.0, False),
        (400.0, True),
        (100.0, False),
        (100.0, True),
    ]
    pd_header = (
        f"{'Mode':<22} | {'NIC':>4} | {'Lyr(ms)':>7} | "
        f"{'Tot(ms)':>7} | {'Exp(ms)':>7} | {'Hide':>6}"
    )
    print(pd_header)
    print("-" * 68)
    for link_gbps, overlap in pd_configs:
        res = simulate_pd_kv_transfer(link_gbps=link_gbps, overlap=overlap)
        short_mode = "Serial (Compute->Send)" if not overlap else "Overlap (Comp || RDMA)"
        print(
            f"{short_mode:<22} | "
            f"{res.link_gbps:>3.0f}G | "
            f"{res.layer_transfer_ms:>7.2f} | "
            f"{res.total_time_ms:>7.2f} | "
            f"{res.exposed_comm_ms:>7.2f} | "
            f"{res.comm_hiding_ratio * 100:>5.2f}%"
        )


if __name__ == "__main__":
    run_simulation_report()
