"""Quantitative simulator and numerical equivalence verifier for MoE and Expert Parallelism (EP).

Demonstrates and verifies four core properties of MoE inference systems:
1. Numerical Equivalence of Expert Parallelism (EP): All-to-All Dispatch -> Local Expert
   Compute -> All-to-All Combine matches single-device reference MoE to machine precision.
2. Collective Identity (Reduce-Scatter + All-Gather == All-Reduce): Exact matrix verification
   of the TP-to-EP sequence sharding transition using concrete integer matrices.
3. High-Concurrency Weight Amortization Collapse: Theoretical vs. Monte Carlo hit rate of
   256 experts (Top-8 routing) as batch size B scales from 1 to 2048.
4. Two-Batch Compute-Communication Overlap (TBO) & EPLB Straggler Mitigation: Discrete-event
   timeline simulation of Compute Stream || RDMA NIC Stream and load-skew reduction.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Matrix = list[list[float]]


@dataclass(frozen=True)
class EPEquivalenceResult:
    """Result of the EP vs. Single-Device MoE numerical equivalence check."""

    num_tokens: int
    d_model: int
    d_ffn: int
    num_experts: int
    top_k: int
    num_gpus: int
    gpu0_initial_tokens: int
    gpu1_initial_tokens: int
    gpu0_sent_dispatches: int
    gpu1_sent_dispatches: int
    gpu0_computed_dispatches: int
    gpu1_computed_dispatches: int
    max_abs_diff: float


@dataclass(frozen=True)
class CollectiveIdentityResult:
    """Result verifying Reduce-Scatter + All-Gather == All-Reduce."""

    all_reduce_gpu0: Matrix
    all_reduce_gpu1: Matrix
    reduce_scatter_gpu0: Matrix
    reduce_scatter_gpu1: Matrix
    all_gather_gpu0: Matrix
    all_gather_gpu1: Matrix
    max_abs_diff: float


@dataclass(frozen=True)
class ExpertHitStats:
    """Theoretical and simulated expert activation density at batch size B."""

    batch_size: int
    num_experts: int
    top_k: int
    theo_hit_ratio: float
    sim_hit_ratio: float
    sim_active_experts: float
    sim_tokens_per_active_expert: float


@dataclass(frozen=True)
class OverlapTimelineResult:
    """Discrete-event timeline result for Single-Batch vs. Two-Batch Overlap."""

    mode: str
    num_layers: int
    num_micro_batches: int
    total_time_ms: float
    compute_only_ms: float
    exposed_comm_ms: float
    hidden_comm_ms: float
    comm_hiding_ratio: float
    speedup_vs_serial: float


@dataclass(frozen=True)
class StragglerSimResult:
    """Load skew comparison between naive EP and Redundant Expert placement (EPLB)."""

    strategy: str
    num_gpus: int
    total_dispatches: int
    min_gpu_load: int
    mean_gpu_load: float
    max_gpu_load: int
    max_to_mean_ratio: float
    max_step_latency_ms: float


def _require_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value}")


def _require_positive_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")


def _require_non_negative_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value}")


def _matmul(a: Matrix, b: Matrix) -> Matrix:
    """Compute dense matrix product A @ B."""
    rows_a = len(a)
    cols_a = len(a[0])
    cols_b = len(b[0])
    out: Matrix = [[0.0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        row_a = a[i]
        row_out = out[i]
        for k in range(cols_a):
            aik = row_a[k]
            row_b = b[k]
            for j in range(cols_b):
                row_out[j] += aik * row_b[j]
    return out


def _relu(mat: Matrix) -> Matrix:
    return [[val if val > 0.0 else 0.0 for val in row] for row in mat]


def _softmax_row(row: list[float]) -> list[float]:
    max_v = max(row)
    exps = [math.exp(v - max_v) for v in row]
    denom = sum(exps)
    return [e / denom for e in exps]


def _rand_matrix(rows: int, cols: int, scale: float, rng: random.Random) -> Matrix:
    return [[rng.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]


def _run_expert_mlp(tokens: Matrix, w_up: Matrix, w_down: Matrix) -> Matrix:
    if not tokens:
        return []
    hidden = _relu(_matmul(tokens, w_up))
    return _matmul(hidden, w_down)


def verify_ep_equivalence(
    num_tokens: int = 100,
    d_model: int = 16,
    d_ffn: int = 32,
    num_experts: int = 4,
    top_k: int = 2,
    seed: int = 42,
) -> EPEquivalenceResult:
    """Verify EP (Dispatch -> Local Grouped Compute -> Combine) matches dense reference."""
    _require_positive_int(num_tokens, "num_tokens")
    _require_positive_int(d_model, "d_model")
    _require_positive_int(d_ffn, "d_ffn")
    _require_positive_int(num_experts, "num_experts")
    _require_positive_int(top_k, "top_k")
    if num_tokens % 2 != 0:
        raise ValueError(f"num_tokens must be even for 2-GPU split, got {num_tokens}")
    if num_experts % 2 != 0:
        raise ValueError(f"num_experts must be even for 2-GPU EP, got {num_experts}")
    if top_k > num_experts:
        raise ValueError(f"top_k ({top_k}) cannot exceed num_experts ({num_experts})")

    rng = random.Random(seed)
    x = _rand_matrix(num_tokens, d_model, 1.0, rng)
    w_router = _rand_matrix(d_model, num_experts, 0.5, rng)
    experts_up = [_rand_matrix(d_model, d_ffn, 0.4, rng) for _ in range(num_experts)]
    experts_down = [_rand_matrix(d_ffn, d_model, 0.4, rng) for _ in range(num_experts)]

    # 1. Single-GPU Reference MoE
    router_logits = _matmul(x, w_router)
    ref_out: Matrix = [[0.0] * d_model for _ in range(num_tokens)]
    for t in range(num_tokens):
        probs = _softmax_row(router_logits[t])
        ranked = sorted(range(num_experts), key=lambda idx: probs[idx], reverse=True)
        chosen = ranked[:top_k]
        weight_sum = sum(probs[idx] for idx in chosen)
        norm_weights = [probs[idx] / weight_sum for idx in chosen]
        for exp_id, gate_w in zip(chosen, norm_weights, strict=True):
            exp_vec = _run_expert_mlp([x[t]], experts_up[exp_id], experts_down[exp_id])[0]
            for d in range(d_model):
                ref_out[t][d] += gate_w * exp_vec[d]

    # 2. 2-GPU Expert Parallelism (EP = 2)
    # GPU 0 owns experts [0 .. E//2 - 1], GPU 1 owns experts [E//2 .. E - 1]
    half_tokens = num_tokens // 2
    experts_per_gpu = num_experts // 2
    gpu_tokens: list[Matrix] = [x[:half_tokens], x[half_tokens:]]

    # Step 1: Local Router scoring on each GPU
    gpu_routes: list[list[tuple[int, int, float]]] = [[], []]  # (local_row, exp_id, weight)
    for g in range(2):
        logits_g = _matmul(gpu_tokens[g], w_router)
        for local_i, row_logits in enumerate(logits_g):
            probs = _softmax_row(row_logits)
            ranked = sorted(range(num_experts), key=lambda idx: probs[idx], reverse=True)
            chosen = ranked[:top_k]
            weight_sum = sum(probs[idx] for idx in chosen)
            for exp_id in chosen:
                gpu_routes[g].append((local_i, exp_id, probs[exp_id] / weight_sum))

    # Step 2: All-to-All Dispatch
    # Payload tuple: (src_gpu, src_local_row, exp_id, gate_weight, feature_vec)
    inbox: list[list[tuple[int, int, int, float, list[float]]]] = [[], []]
    sent_counts = [0, 0]
    for src_g in range(2):
        for src_row, exp_id, gate_w in gpu_routes[src_g]:
            dst_g = 0 if exp_id < experts_per_gpu else 1
            if dst_g != src_g:
                sent_counts[src_g] += 1
            inbox[dst_g].append((src_g, src_row, exp_id, gate_w, gpu_tokens[src_g][src_row]))

    # Step 3: Local Grouped Compute per GPU (grouping rows by local expert ID)
    outbox: list[list[tuple[int, int, float, list[float]]]] = [[], []]
    for g in range(2):
        exp_buckets: dict[int, list[tuple[int, int, float, list[float]]]] = {}
        for src_g, src_row, exp_id, gate_w, vec in inbox[g]:
            exp_buckets.setdefault(exp_id, []).append((src_g, src_row, gate_w, vec))
        for exp_id, items in exp_buckets.items():
            batch_vecs = [item[3] for item in items]
            computed_vecs = _run_expert_mlp(batch_vecs, experts_up[exp_id], experts_down[exp_id])
            for (src_g, src_row, gate_w, _), out_vec in zip(items, computed_vecs, strict=True):
                outbox[src_g].append((src_g, src_row, gate_w, out_vec))

    # Step 4: All-to-All Combine back to originating GPUs
    gpu_outputs: list[Matrix] = [
        [[0.0] * d_model for _ in range(half_tokens)],
        [[0.0] * d_model for _ in range(half_tokens)],
    ]
    for g in range(2):
        for _, src_row, gate_w, out_vec in outbox[g]:
            for d in range(d_model):
                gpu_outputs[g][src_row][d] += gate_w * out_vec[d]

    ep_out = gpu_outputs[0] + gpu_outputs[1]
    max_diff = max(
        abs(ref_out[t][d] - ep_out[t][d]) for t in range(num_tokens) for d in range(d_model)
    )

    return EPEquivalenceResult(
        num_tokens=num_tokens,
        d_model=d_model,
        d_ffn=d_ffn,
        num_experts=num_experts,
        top_k=top_k,
        num_gpus=2,
        gpu0_initial_tokens=half_tokens,
        gpu1_initial_tokens=half_tokens,
        gpu0_sent_dispatches=sent_counts[0],
        gpu1_sent_dispatches=sent_counts[1],
        gpu0_computed_dispatches=len(inbox[0]),
        gpu1_computed_dispatches=len(inbox[1]),
        max_abs_diff=max_diff,
    )


def verify_reduce_scatter_identity() -> CollectiveIdentityResult:
    """Verify Reduce-Scatter + All-Gather == All-Reduce on exact [4, 2] partial matrices."""
    mat_a: Matrix = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
    mat_b: Matrix = [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]]

    # 1. Standard All-Reduce: both GPUs receive complete sum A + B
    full_sum: Matrix = [[mat_a[i][j] + mat_b[i][j] for j in range(2)] for i in range(len(mat_a))]
    ar_gpu0 = [row[:] for row in full_sum]
    ar_gpu1 = [row[:] for row in full_sum]

    # 2. Reduce-Scatter:
    # GPU 0 keeps top half of A and receives top half of B; reduces locally
    # GPU 1 keeps bottom half of B and receives bottom half of A; reduces locally
    a_top, a_bot = mat_a[:2], mat_a[2:]
    b_top, b_bot = mat_b[:2], mat_b[2:]
    rs_gpu0: Matrix = [[a_top[i][j] + b_top[i][j] for j in range(2)] for i in range(2)]
    rs_gpu1: Matrix = [[a_bot[i][j] + b_bot[i][j] for j in range(2)] for i in range(2)]

    # 3. All-Gather: exchange shards and concatenate along sequence dimension
    ag_gpu0 = [row[:] for row in rs_gpu0] + [row[:] for row in rs_gpu1]
    ag_gpu1 = [row[:] for row in rs_gpu0] + [row[:] for row in rs_gpu1]

    max_diff = max(
        max(abs(ar_gpu0[i][j] - ag_gpu0[i][j]), abs(ar_gpu1[i][j] - ag_gpu1[i][j]))
        for i in range(4)
        for j in range(2)
    )
    return CollectiveIdentityResult(
        all_reduce_gpu0=ar_gpu0,
        all_reduce_gpu1=ar_gpu1,
        reduce_scatter_gpu0=rs_gpu0,
        reduce_scatter_gpu1=rs_gpu1,
        all_gather_gpu0=ag_gpu0,
        all_gather_gpu1=ag_gpu1,
        max_abs_diff=max_diff,
    )


def simulate_expert_hit_rates(
    batch_sizes: list[int],
    num_experts: int = 256,
    top_k: int = 8,
    trials: int = 200,
    seed: int = 42,
) -> list[ExpertHitStats]:
    """Compare analytical occupancy vs. Monte Carlo hit rates for sparse MoE Decode."""
    _require_positive_int(num_experts, "num_experts")
    _require_positive_int(top_k, "top_k")
    _require_positive_int(trials, "trials")
    if top_k > num_experts:
        raise ValueError(f"top_k ({top_k}) cannot exceed num_experts ({num_experts})")
    for b in batch_sizes:
        _require_positive_int(b, "batch_size")

    rng = random.Random(seed)
    expert_pool = list(range(num_experts))
    results: list[ExpertHitStats] = []

    for b in batch_sizes:
        theo_hit_ratio = 1.0 - (1.0 - top_k / num_experts) ** b
        total_active = 0
        for _ in range(trials):
            activated: set[int] = set()
            for _ in range(b):
                activated.update(rng.sample(expert_pool, top_k))
            total_active += len(activated)

        avg_active = total_active / trials
        sim_hit_ratio = avg_active / num_experts
        tokens_per_active_exp = (b * top_k) / avg_active
        results.append(
            ExpertHitStats(
                batch_size=b,
                num_experts=num_experts,
                top_k=top_k,
                theo_hit_ratio=theo_hit_ratio,
                sim_hit_ratio=sim_hit_ratio,
                sim_active_experts=avg_active,
                sim_tokens_per_active_expert=tokens_per_active_exp,
            )
        )
    return results


def simulate_tbo_overlap(
    num_layers: int = 1,
    num_micro_batches: int = 2,
    layer_attn_ms: float = 4.0,
    layer_dispatch_ms: float = 3.0,
    layer_moe_ms: float = 4.0,
    layer_combine_ms: float = 3.0,
    baseline_serial_ms: float | None = None,
) -> OverlapTimelineResult:
    """Discrete-event simulation of Two-Batch Compute-Communication Overlap (TBO).

    Models two independent hardware engines per layer:
    - Compute Stream (Tensor Cores): runs Attention and MoE Grouped GEMM sequentially.
    - RDMA NIC Stream: runs All-to-All Dispatch and Combine sequentially.
    """
    _require_positive_int(num_layers, "num_layers")
    _require_positive_int(num_micro_batches, "num_micro_batches")
    _require_positive_finite(layer_attn_ms, "layer_attn_ms")
    _require_non_negative_finite(layer_dispatch_ms, "layer_dispatch_ms")
    _require_positive_finite(layer_moe_ms, "layer_moe_ms")
    _require_non_negative_finite(layer_combine_ms, "layer_combine_ms")
    if baseline_serial_ms is not None:
        _require_positive_finite(baseline_serial_ms, "baseline_serial_ms")

    mb_attn_ms = layer_attn_ms / num_micro_batches
    mb_disp_ms = layer_dispatch_ms / num_micro_batches
    mb_moe_ms = layer_moe_ms / num_micro_batches
    mb_comb_ms = layer_combine_ms / num_micro_batches

    compute_free = 0.0
    nic_free = 0.0
    # Track completion timestamp of each micro-batch entering the next layer
    mb_ready = [0.0] * num_micro_batches

    for _ in range(num_layers):
        next_mb_ready = [0.0] * num_micro_batches
        # Schedule each micro-batch's Attention -> Dispatch -> MoE -> Combine
        # Interleave across micro-batches in stage order to maximize stream overlap
        attn_done = [0.0] * num_micro_batches
        disp_done = [0.0] * num_micro_batches
        moe_done = [0.0] * num_micro_batches

        for m in range(num_micro_batches):
            t_start = max(compute_free, mb_ready[m])
            attn_done[m] = t_start + mb_attn_ms
            compute_free = attn_done[m]

        for m in range(num_micro_batches):
            t_start = max(nic_free, attn_done[m])
            disp_done[m] = t_start + mb_disp_ms
            nic_free = disp_done[m]

        for m in range(num_micro_batches):
            t_start = max(compute_free, disp_done[m])
            moe_done[m] = t_start + mb_moe_ms
            compute_free = moe_done[m]

        for m in range(num_micro_batches):
            t_start = max(nic_free, moe_done[m])
            next_mb_ready[m] = t_start + mb_comb_ms
            nic_free = next_mb_ready[m]

        mb_ready = next_mb_ready

    total_time_ms = max(mb_ready)
    compute_only_ms = num_layers * (layer_attn_ms + layer_moe_ms)
    total_comm_ms = num_layers * (layer_dispatch_ms + layer_combine_ms)
    exposed_comm_ms = total_time_ms - compute_only_ms
    hidden_comm_ms = total_comm_ms - exposed_comm_ms
    comm_hiding_ratio = hidden_comm_ms / total_comm_ms if total_comm_ms > 0.0 else 1.0
    ref_ms = baseline_serial_ms if baseline_serial_ms is not None else total_time_ms
    speedup = ref_ms / total_time_ms
    mode = "Serial (1-Batch)" if num_micro_batches == 1 else f"TBO ({num_micro_batches}-Batch)"

    return OverlapTimelineResult(
        mode=mode,
        num_layers=num_layers,
        num_micro_batches=num_micro_batches,
        total_time_ms=total_time_ms,
        compute_only_ms=compute_only_ms,
        exposed_comm_ms=exposed_comm_ms,
        hidden_comm_ms=hidden_comm_ms,
        comm_hiding_ratio=comm_hiding_ratio,
        speedup_vs_serial=speedup,
    )


def simulate_straggler_balancing(
    num_gpus: int = 64,
    num_experts: int = 256,
    total_tokens: int = 512,
    top_k: int = 8,
    hot_experts_count: int = 4,
    hot_traffic_share: float = 0.45,
    replicas_per_hot_expert: int = 4,
    ms_per_token_compute: float = 0.02,
    seed: int = 42,
) -> tuple[StragglerSimResult, StragglerSimResult]:
    """Compare skewed expert routing load vs. Redundant Expert placement (EPLB)."""
    _require_positive_int(num_gpus, "num_gpus")
    _require_positive_int(num_experts, "num_experts")
    _require_positive_int(total_tokens, "total_tokens")
    _require_positive_int(top_k, "top_k")
    _require_positive_int(hot_experts_count, "hot_experts_count")
    _require_positive_int(replicas_per_hot_expert, "replicas_per_hot_expert")
    _require_positive_finite(ms_per_token_compute, "ms_per_token_compute")
    if num_experts % num_gpus != 0:
        raise ValueError("num_experts must be divisible by num_gpus")
    if not (0.0 <= hot_traffic_share <= 1.0):
        raise ValueError("hot_traffic_share must be in [0, 1]")
    if hot_experts_count > num_experts or top_k > num_experts:
        raise ValueError("hot_experts_count and top_k cannot exceed num_experts")

    rng = random.Random(seed)
    experts_per_gpu = num_experts // num_gpus

    # Build skewed routing probability: hot experts spread across distinct GPUs
    stride = max(1, num_experts // hot_experts_count)
    hot_ids = {i * stride for i in range(hot_experts_count)}
    cold_count = num_experts - len(hot_ids)
    hot_w = hot_traffic_share / len(hot_ids)
    cold_w = (1.0 - hot_traffic_share) / cold_count if cold_count > 0 else 0.0
    weights = [hot_w if e in hot_ids else cold_w for e in range(num_experts)]

    # Sample dispatches (each token routes to top_k distinct experts weighted by skew)
    dispatches: list[int] = []
    for _ in range(total_tokens):
        chosen: set[int] = set()
        while len(chosen) < top_k:
            chosen.add(rng.choices(range(num_experts), weights=weights, k=1)[0])
        dispatches.extend(chosen)

    # 1. Naive EP: Expert e lives solely on GPU (e // experts_per_gpu)
    naive_loads = [0] * num_gpus
    for exp_id in dispatches:
        naive_loads[exp_id // experts_per_gpu] += 1

    naive_mean = sum(naive_loads) / num_gpus
    naive_max = max(naive_loads)
    naive_res = StragglerSimResult(
        strategy="Naive EP (No Replication)",
        num_gpus=num_gpus,
        total_dispatches=len(dispatches),
        min_gpu_load=min(naive_loads),
        mean_gpu_load=naive_mean,
        max_gpu_load=naive_max,
        max_to_mean_ratio=naive_max / naive_mean,
        max_step_latency_ms=naive_max * ms_per_token_compute,
    )

    # 2. Redundant Experts (EPLB): spread replicas of hot experts across coldest GPUs
    gpu_expert_map: list[list[int]] = [[exp_id // experts_per_gpu] for exp_id in range(num_experts)]
    hot_gpus = {hid // experts_per_gpu for hid in hot_ids}
    cold_gpus = [g for g in range(num_gpus) if g not in hot_gpus]
    replica_cursor = 0
    for hot_id in sorted(hot_ids):
        base_gpu = hot_id // experts_per_gpu
        added = 1
        attempts = 0
        pool = cold_gpus if cold_gpus else list(range(num_gpus))
        while added < replicas_per_hot_expert and attempts < num_gpus * 2:
            candidate = pool[replica_cursor % len(pool)]
            replica_cursor += 1
            attempts += 1
            if candidate != base_gpu and candidate not in gpu_expert_map[hot_id]:
                gpu_expert_map[hot_id].append(candidate)
                added += 1

    eplb_loads = [0] * num_gpus
    rr_counters = [0] * num_experts
    for exp_id in dispatches:
        candidates = gpu_expert_map[exp_id]
        target_gpu = candidates[rr_counters[exp_id] % len(candidates)]
        rr_counters[exp_id] += 1
        eplb_loads[target_gpu] += 1

    eplb_mean = sum(eplb_loads) / num_gpus
    eplb_max = max(eplb_loads)
    eplb_res = StragglerSimResult(
        strategy=f"EPLB ({replicas_per_hot_expert}x Hot Replicas)",
        num_gpus=num_gpus,
        total_dispatches=len(dispatches),
        min_gpu_load=min(eplb_loads),
        mean_gpu_load=eplb_mean,
        max_gpu_load=eplb_max,
        max_to_mean_ratio=eplb_max / eplb_mean,
        max_step_latency_ms=eplb_max * ms_per_token_compute,
    )

    return naive_res, eplb_res


def main() -> None:
    print("=" * 68)
    print("[Exp 1] 2-GPU EP Numerical Equivalence (100 tokens, Top-2 / 4 Exp)")
    print("=" * 68)
    ep = verify_ep_equivalence()
    print(f"Tokens: {ep.num_tokens} (GPU0={ep.gpu0_initial_tokens}, GPU1={ep.gpu1_initial_tokens})")
    print(
        f"Dispatch All-to-All: GPU0->GPU1={ep.gpu0_sent_dispatches} rows, "
        f"GPU1->GPU0={ep.gpu1_sent_dispatches} rows"
    )
    print(
        f"Local Compute Rows : GPU0={ep.gpu0_computed_dispatches} rows, "
        f"GPU1={ep.gpu1_computed_dispatches} rows (Total={ep.num_tokens * ep.top_k})"
    )
    print(f"Max Abs Diff vs Ref: {ep.max_abs_diff:.10e}")

    print("\n" + "=" * 68)
    print("[Exp 2] Collective Identity: Reduce-Scatter + All-Gather == All-Reduce")
    print("=" * 68)
    coll = verify_reduce_scatter_identity()
    print(f"Reduce-Scatter GPU0 [2,2]: {coll.reduce_scatter_gpu0}")
    print(f"Reduce-Scatter GPU1 [2,2]: {coll.reduce_scatter_gpu1}")
    print(f"All-Gather Full     [4,2]: {coll.all_gather_gpu0}")
    print(f"Max Abs Diff vs AllReduce: {coll.max_abs_diff:.10e}")

    print("\n" + "=" * 68)
    print("[Exp 3] MoE Decode Expert Hit Rate vs Batch B (N=256, K=8, MC=200)")
    print("=" * 68)
    print(f"{'Batch B':>7} | {'TheoHit':>8} | {'SimHit':>8} | {'ActExp':>7} | {'Tok/Exp':>7}")
    print("-" * 68)
    hits = simulate_expert_hit_rates([1, 8, 32, 64, 128, 256, 512, 1024, 2048])
    for h in hits:
        print(
            f"{h.batch_size:7d} | {h.theo_hit_ratio * 100:7.2f}% | "
            f"{h.sim_hit_ratio * 100:7.2f}% | {h.sim_active_experts:7.1f} | "
            f"{h.sim_tokens_per_active_expert:7.2f}"
        )

    print("\n" + "=" * 68)
    print("[Exp 4a] Two-Batch Compute-Comm Overlap (Attn=4ms, Disp=3ms, MoE=4ms, Comb=3ms)")
    print("=" * 68)
    print(
        f"{'Mode':<16} | {'Lyr':>3} | {'Tot(ms)':>7} | {'Exp(ms)':>7} | {'Hide':>7} | {'Gain':>5}"
    )
    print("-" * 68)
    for layers in (1, 10):
        s1 = simulate_tbo_overlap(num_layers=layers, num_micro_batches=1)
        s2 = simulate_tbo_overlap(
            num_layers=layers, num_micro_batches=2, baseline_serial_ms=s1.total_time_ms
        )
        for res in (s1, s2):
            print(
                f"{res.mode:<16} | {res.num_layers:3d} | {res.total_time_ms:7.2f} | "
                f"{res.exposed_comm_ms:7.2f} | {res.comm_hiding_ratio * 100:6.2f}% | "
                f"{res.speedup_vs_serial:4.2f}x"
            )

    print("\n" + "=" * 68)
    print("[Exp 4b] Straggler Load Skew Mitigation (64 GPUs, 256 Exp, 512 Tok x Top-8)")
    print("=" * 68)
    print(
        f"{'Strategy':<27} | {'Min':>4} | {'Mean':>5} | {'Max':>4} | {'Skew':>5} | {'Time(ms)':>8}"
    )
    print("-" * 68)
    naive, eplb = simulate_straggler_balancing()
    for st in (naive, eplb):
        print(
            f"{st.strategy:<27} | {st.min_gpu_load:4d} | {st.mean_gpu_load:5.1f} | "
            f"{st.max_gpu_load:4d} | {st.max_to_mean_ratio:4.2f}x | {st.max_step_latency_ms:8.2f}"
        )


if __name__ == "__main__":
    main()
