"""Quantitative simulator and numerical equivalence verifier for M4 (Chapters 14 & 19).

Covers pure-Python standard-library models and exact numerical checks for:
1. Chapter 14: Collective communication primitives (Broadcast, Reduce, All-Gather,
   Reduce-Scatter, All-Reduce, All-to-All) under the alpha-beta cost model,
   NVLink 4.0 vs. PCIe 5.0 vs. PCIe 4.0 latency/bandwidth crossover for Llama-3-70B,
   Sequence Parallelism (SP) activation memory reduction, and Megatron-LM SwiGLU /
   MHA Tensor Parallelism numerical equivalence.
2. Chapter 19: Million-token (1M) long-context KV & activation memory accounting,
   DeepSpeed-Ulysses vs. Ring Attention exact causal numerical equivalence (both
   contiguous and Zig-Zag striped partitioning), Zig-Zag causal load-balance proof,
   and cross-node communication / overlap boundary scaling.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Matrix = list[list[float]]
Vector = list[float]

VALID_COLLECTIVES: tuple[str, ...] = (
    "broadcast",
    "reduce",
    "all_gather",
    "reduce_scatter",
    "all_reduce",
    "all_to_all",
)


@dataclass(frozen=True)
class CollectiveCost:
    """Alpha-beta analytical cost for a collective communication primitive."""

    op: str
    num_ranks: int
    payload_bytes: int
    steps: int
    per_rank_tx_bytes: float
    latency_us: float
    bandwidth_us: float
    total_us: float


@dataclass(frozen=True)
class TPEquivalenceReport:
    """Numerical equivalence check for SwiGLU MLP and Attention Tensor Parallelism."""

    tp_size: int
    batch_tokens: int
    d_model: int
    d_ffn: int
    num_heads: int
    swiglu_max_abs_diff: float
    attention_max_abs_diff: float


@dataclass(frozen=True)
class InterconnectSpec:
    """Physical interconnect specification for alpha-beta TP communication modeling."""

    name: str
    short_name: str
    effective_bw_gbps: float  # Effective unidirectional ring bandwidth (GB/s, decimal)
    per_collective_alpha_us: float  # Fixed launch/sync startup latency per All-Reduce (us)


@dataclass(frozen=True)
class TPCommPoint:
    """Single-step 80-layer TP All-Reduce cost for a given token count and interconnect."""

    interconnect: str
    tokens: int
    payload_bytes: int
    per_call_us: float
    total_80_layer_ms: float
    latency_share: float


@dataclass(frozen=True)
class SPActivationStats:
    """Per-GPU activation footprint comparison for pure TP vs. TP + SP."""

    seq_len: int
    d_model: int
    tp_size: int
    num_replicated_tensors: int
    tp_only_mb_per_gpu: float
    tp_sp_mb_per_gpu: float
    reduction_ratio: float


@dataclass(frozen=True)
class LongContextMemoryBreakdown:
    """Memory footprint of a single long-context Prefill request on Llama-3-70B."""

    seq_len: int
    kv_total_gib: float
    kv_per_gpu_tp8_gib: float
    weights_per_gpu_tp8_gib: float
    single_ffn_intermediate_gib: float
    swiglu_dual_activation_gib: float


@dataclass(frozen=True)
class CausalPartitionLoad:
    """Causal attention workload balance statistics for Contiguous vs. Zig-Zag sharding."""

    scheme: str
    num_ranks: int
    per_rank_relative_units: tuple[float, ...]
    min_units: float
    mean_units: float
    max_units: float
    max_to_mean_ratio: float
    max_to_min_ratio: float


@dataclass(frozen=True)
class CPEquivalenceReport:
    """Exact numerical verification of Ulysses and Ring Attention (Contiguous & Zig-Zag)."""

    seq_len: int
    num_ranks: int
    num_heads: int
    head_dim: int
    ulysses_max_abs_diff: float
    ring_contiguous_max_abs_diff: float
    ring_zigzag_max_abs_diff: float


@dataclass(frozen=True)
class CPMethodScaling:
    """Analytical comparison of Ulysses vs. Ring Attention at a given CP degree and length."""

    cp_size: int
    seq_len: int
    ulysses_supported_no_kv_dup: bool
    ulysses_supported_with_kv_dup: bool
    ulysses_comm_mb_per_rank: float
    ring_kv_comm_mb_per_rank: float
    ring_step_compute_ms: float
    ring_step_comm_ms: float
    ring_comm_hidden_ratio: float
    ring_critical_seq_len: int


# Standard hardware specs used across Chapter 14 prose, tables, and SVG plots
NVLINK4_SPEC = InterconnectSpec(
    name="NVLink 4.0 (H100 SXM5)",
    short_name="NVLink 4.0",
    effective_bw_gbps=450.0,  # 900 GB/s bidirectional = 450 GB/s per ring direction
    per_collective_alpha_us=1.5,
)
PCIE5_SPEC = InterconnectSpec(
    name="PCIe 5.0 x16",
    short_name="PCIe 5.0",
    effective_bw_gbps=56.0,  # Effective unidirectional payload bandwidth (~64 GB/s raw)
    per_collective_alpha_us=12.0,
)
PCIE4_SPEC = InterconnectSpec(
    name="PCIe 4.0 x16",
    short_name="PCIe 4.0",
    effective_bw_gbps=28.0,  # Effective unidirectional payload bandwidth (~32 GB/s raw)
    per_collective_alpha_us=20.0,
)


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


def _rand_matrix(rows: int, cols: int, scale: float, rng: random.Random) -> Matrix:
    return [[rng.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


# =============================================================================
# Chapter 14: Collective Primitives, Alpha-Beta Model, and TP / SP
# =============================================================================


def collective_alpha_beta_cost(
    op: str,
    num_ranks: int,
    payload_bytes: int,
    step_alpha_us: float = 1.5,
    bandwidth_gbps: float = 450.0,
) -> CollectiveCost:
    """Compute analytical alpha-beta communication cost for a standard collective primitive.

    Uses standard ring / tree formulas where payload_bytes M is the full tensor size
    (for Broadcast/Reduce/All-Reduce/All-Gather/Reduce-Scatter/All-to-All total per rank
    before or after splitting):
    - broadcast / reduce (binomial tree): ceil(log2(N)) steps, critical-path / root TX = steps * M.
    - all_gather / reduce_scatter (ring): (N - 1) steps, total tx = ((N - 1)/N) * M.
    - all_reduce (ring): 2 * (N - 1) steps, total tx = 2 * ((N - 1)/N) * M.
    - all_to_all (direct/uniform): (N - 1) peer transfers, total tx = ((N - 1)/N) * M.
    """
    if op not in VALID_COLLECTIVES:
        raise ValueError(f"Unsupported collective '{op}'; expected one of {VALID_COLLECTIVES}")
    _require_positive_int(num_ranks, "num_ranks")
    _require_positive_int(payload_bytes, "payload_bytes")
    _require_non_negative_finite(step_alpha_us, "step_alpha_us")
    _require_positive_finite(bandwidth_gbps, "bandwidth_gbps")

    if num_ranks == 1:
        return CollectiveCost(
            op=op,
            num_ranks=1,
            payload_bytes=payload_bytes,
            steps=0,
            per_rank_tx_bytes=0.0,
            latency_us=0.0,
            bandwidth_us=0.0,
            total_us=0.0,
        )

    bw_bytes_per_us = bandwidth_gbps * 1e9 / 1e6  # bytes per microsecond
    ring_factor = (num_ranks - 1) / num_ranks

    if op in ("broadcast", "reduce"):
        steps = math.ceil(math.log2(num_ranks))
        per_rank_tx = float(steps * payload_bytes)
        latency_us = steps * step_alpha_us
        bandwidth_us = per_rank_tx / bw_bytes_per_us
    elif op in ("all_gather", "reduce_scatter"):
        steps = num_ranks - 1
        per_rank_tx = ring_factor * payload_bytes
        latency_us = steps * step_alpha_us
        bandwidth_us = per_rank_tx / bw_bytes_per_us
    elif op == "all_reduce":
        steps = 2 * (num_ranks - 1)
        per_rank_tx = 2.0 * ring_factor * payload_bytes
        latency_us = steps * step_alpha_us
        bandwidth_us = per_rank_tx / bw_bytes_per_us
    else:  # all_to_all
        steps = num_ranks - 1
        per_rank_tx = ring_factor * payload_bytes
        latency_us = steps * step_alpha_us
        bandwidth_us = per_rank_tx / bw_bytes_per_us

    return CollectiveCost(
        op=op,
        num_ranks=num_ranks,
        payload_bytes=payload_bytes,
        steps=steps,
        per_rank_tx_bytes=per_rank_tx,
        latency_us=latency_us,
        bandwidth_us=bandwidth_us,
        total_us=latency_us + bandwidth_us,
    )


def verify_tp_swiglu_and_attention(
    tp_size: int = 4,
    batch_tokens: int = 6,
    d_model: int = 16,
    d_ffn: int = 32,
    num_heads: int = 4,
    seed: int = 42,
) -> TPEquivalenceReport:
    """Verify exact numerical equivalence for SwiGLU MLP and Multi-Head Attention TP."""
    _require_positive_int(tp_size, "tp_size")
    _require_positive_int(batch_tokens, "batch_tokens")
    _require_positive_int(d_model, "d_model")
    _require_positive_int(d_ffn, "d_ffn")
    _require_positive_int(num_heads, "num_heads")
    if d_ffn % tp_size != 0:
        raise ValueError(f"d_ffn ({d_ffn}) must be divisible by tp_size ({tp_size})")
    if d_model % num_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
    if num_heads % tp_size != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by tp_size ({tp_size})")

    rng = random.Random(seed)
    x = _rand_matrix(batch_tokens, d_model, 0.8, rng)

    # --- 1. SwiGLU FFN: (SiLU(X W_gate) * (X W_up)) W_down ---
    w_gate = _rand_matrix(d_model, d_ffn, 0.4, rng)
    w_up = _rand_matrix(d_model, d_ffn, 0.4, rng)
    w_down = _rand_matrix(d_ffn, d_model, 0.4, rng)

    # Single-GPU reference
    g_ref = _matmul(x, w_gate)
    u_ref = _matmul(x, w_up)
    h_ref = [[_silu(g_ref[t][c]) * u_ref[t][c] for c in range(d_ffn)] for t in range(batch_tokens)]
    y_swiglu_ref = _matmul(h_ref, w_down)

    # TP: Column-parallel (W_gate, W_up), local elementwise SwiGLU (zero comm),
    # Row-parallel W_down + single All-Reduce Sum.
    chunk_ffn = d_ffn // tp_size
    y_swiglu_tp: Matrix = [[0.0] * d_model for _ in range(batch_tokens)]
    for r in range(tp_size):
        c0, c1 = r * chunk_ffn, (r + 1) * chunk_ffn
        wg_r = [row[c0:c1] for row in w_gate]
        wu_r = [row[c0:c1] for row in w_up]
        wd_r = w_down[c0:c1]
        gr = _matmul(x, wg_r)
        ur = _matmul(x, wu_r)
        hr = [[_silu(gr[t][c]) * ur[t][c] for c in range(chunk_ffn)] for t in range(batch_tokens)]
        partial = _matmul(hr, wd_r)
        for t in range(batch_tokens):
            for d in range(d_model):
                y_swiglu_tp[t][d] += partial[t][d]

    swiglu_diff = max(
        abs(y_swiglu_ref[t][d] - y_swiglu_tp[t][d])
        for t in range(batch_tokens)
        for d in range(d_model)
    )

    # --- 2. Multi-Head Causal Attention: Column-parallel QKV, Row-parallel W_O ---
    w_q = _rand_matrix(d_model, d_model, 0.3, rng)
    w_k = _rand_matrix(d_model, d_model, 0.3, rng)
    w_v = _rand_matrix(d_model, d_model, 0.3, rng)
    w_o = _rand_matrix(d_model, d_model, 0.3, rng)
    head_dim = d_model // num_heads

    def _causal_heads_attn(q_mat: Matrix, k_mat: Matrix, v_mat: Matrix, n_heads: int) -> Matrix:
        out_concat: Matrix = [[0.0] * (n_heads * head_dim) for _ in range(batch_tokens)]
        inv_scale = 1.0 / math.sqrt(head_dim)
        for h in range(n_heads):
            h0, h1 = h * head_dim, (h + 1) * head_dim
            for i in range(batch_tokens):
                scores = [
                    sum(q_mat[i][d] * k_mat[j][d] for d in range(h0, h1)) * inv_scale
                    for j in range(i + 1)
                ]
                m_s = max(scores)
                exps = [math.exp(s - m_s) for s in scores]
                denom = sum(exps)
                for j, e in enumerate(exps):
                    w = e / denom
                    for d in range(h0, h1):
                        out_concat[i][d] += w * v_mat[j][d]
        return out_concat

    q_ref = _matmul(x, w_q)
    k_ref = _matmul(x, w_k)
    v_ref = _matmul(x, w_v)
    attn_ref = _causal_heads_attn(q_ref, k_ref, v_ref, num_heads)
    y_attn_ref = _matmul(attn_ref, w_o)

    heads_per_rank = num_heads // tp_size
    cols_per_rank = heads_per_rank * head_dim
    y_attn_tp: Matrix = [[0.0] * d_model for _ in range(batch_tokens)]
    for r in range(tp_size):
        c0, c1 = r * cols_per_rank, (r + 1) * cols_per_rank
        qr = _matmul(x, [row[c0:c1] for row in w_q])
        kr = _matmul(x, [row[c0:c1] for row in w_k])
        vr = _matmul(x, [row[c0:c1] for row in w_v])
        local_attn = _causal_heads_attn(qr, kr, vr, heads_per_rank)
        partial_o = _matmul(local_attn, w_o[c0:c1])
        for t in range(batch_tokens):
            for d in range(d_model):
                y_attn_tp[t][d] += partial_o[t][d]

    attn_diff = max(
        abs(y_attn_ref[t][d] - y_attn_tp[t][d]) for t in range(batch_tokens) for d in range(d_model)
    )

    return TPEquivalenceReport(
        tp_size=tp_size,
        batch_tokens=batch_tokens,
        d_model=d_model,
        d_ffn=d_ffn,
        num_heads=num_heads,
        swiglu_max_abs_diff=swiglu_diff,
        attention_max_abs_diff=attn_diff,
    )


def analyze_tp_interconnect_sweep(
    token_counts: tuple[int, ...] = (1, 4, 16, 64, 256, 1024, 4096, 8192),
    tp_size: int = 8,
    num_layers: int = 80,
    d_model: int = 8192,
    bytes_per_elem: int = 2,
    specs: tuple[InterconnectSpec, ...] = (NVLINK4_SPEC, PCIE5_SPEC, PCIE4_SPEC),
) -> list[TPCommPoint]:
    """Compute 80-layer TP All-Reduce total latency across interconnects and token counts.

    Models per-call Ring All-Reduce latency as:
        T_call = alpha_call + (2 * (N - 1) / N) * M / B_eff
    where M = tokens * d_model * bytes_per_elem, and 2 All-Reduces occur per layer.
    """
    _require_positive_int(tp_size, "tp_size")
    _require_positive_int(num_layers, "num_layers")
    _require_positive_int(d_model, "d_model")
    _require_positive_int(bytes_per_elem, "bytes_per_elem")

    ring_mul = 2.0 * (tp_size - 1) / tp_size if tp_size > 1 else 0.0
    total_calls = 2 * num_layers
    points: list[TPCommPoint] = []

    for spec in specs:
        bw_bytes_per_us = spec.effective_bw_gbps * 1e3  # GB/s -> Bytes/us
        for tok in token_counts:
            _require_positive_int(tok, "tokens")
            payload = tok * d_model * bytes_per_elem
            bw_us = (ring_mul * payload) / bw_bytes_per_us
            lat_us = spec.per_collective_alpha_us if tp_size > 1 else 0.0
            call_us = lat_us + bw_us
            total_ms = (call_us * total_calls) / 1000.0
            lat_share = lat_us / call_us if call_us > 0.0 else 0.0
            points.append(
                TPCommPoint(
                    interconnect=spec.short_name,
                    tokens=tok,
                    payload_bytes=payload,
                    per_call_us=call_us,
                    total_80_layer_ms=total_ms,
                    latency_share=lat_share,
                )
            )
    return points


def tp_crossover_payload_bytes(spec: InterconnectSpec, tp_size: int = 8) -> float:
    """Return payload size M* (bytes) where Ring All-Reduce bandwidth time equals startup alpha."""
    _require_positive_int(tp_size, "tp_size")
    if tp_size == 1:
        return 0.0
    ring_mul = 2.0 * (tp_size - 1) / tp_size
    bw_bytes_per_us = spec.effective_bw_gbps * 1e3
    return spec.per_collective_alpha_us * bw_bytes_per_us / ring_mul


def analyze_sp_activation_savings(
    seq_len: int = 32_768,
    d_model: int = 8192,
    tp_size: int = 8,
    bytes_per_elem: int = 2,
    num_replicated_tensors: int = 4,
) -> SPActivationStats:
    """Compare per-GPU replicated activation memory (RMSNorm/Residual) for TP vs. TP+SP."""
    _require_positive_int(seq_len, "seq_len")
    _require_positive_int(d_model, "d_model")
    _require_positive_int(tp_size, "tp_size")
    _require_positive_int(bytes_per_elem, "bytes_per_elem")
    _require_positive_int(num_replicated_tensors, "num_replicated_tensors")

    single_bytes = seq_len * d_model * bytes_per_elem
    tp_only_mb = (num_replicated_tensors * single_bytes) / (1024.0 * 1024.0)
    tp_sp_mb = tp_only_mb / tp_size
    return SPActivationStats(
        seq_len=seq_len,
        d_model=d_model,
        tp_size=tp_size,
        num_replicated_tensors=num_replicated_tensors,
        tp_only_mb_per_gpu=tp_only_mb,
        tp_sp_mb_per_gpu=tp_sp_mb,
        reduction_ratio=1.0 - 1.0 / tp_size,
    )


# =============================================================================
# Chapter 19: Long-Context Memory, Ulysses, Ring Attention, and Zig-Zag Balance
# =============================================================================


def analyze_long_context_memory(
    seq_len: int = 1_048_576,
    num_layers: int = 80,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    d_ffn: int = 28_672,
    total_params_b: float = 70.55,
    bytes_per_elem: int = 2,
    tp_size: int = 8,
) -> LongContextMemoryBreakdown:
    """Account for KV Cache and unsharded FFN activation memory at 1M context on Llama-3-70B."""
    _require_positive_int(seq_len, "seq_len")
    _require_positive_int(num_layers, "num_layers")
    _require_positive_int(num_kv_heads, "num_kv_heads")
    _require_positive_int(head_dim, "head_dim")
    _require_positive_int(d_ffn, "d_ffn")
    _require_positive_finite(total_params_b, "total_params_b")
    _require_positive_int(bytes_per_elem, "bytes_per_elem")
    _require_positive_int(tp_size, "tp_size")

    gib = float(1024**3)
    kv_bytes_per_tok = 2 * num_layers * num_kv_heads * head_dim * bytes_per_elem
    kv_total_gib = (seq_len * kv_bytes_per_tok) / gib
    kv_per_gpu_tp8 = kv_total_gib / tp_size
    weights_total_gib = (total_params_b * 1e9 * bytes_per_elem) / gib
    weights_per_gpu_tp8 = weights_total_gib / tp_size
    single_ffn_gib = (seq_len * d_ffn * bytes_per_elem) / gib
    swiglu_dual_gib = 2.0 * single_ffn_gib

    return LongContextMemoryBreakdown(
        seq_len=seq_len,
        kv_total_gib=kv_total_gib,
        kv_per_gpu_tp8_gib=kv_per_gpu_tp8,
        weights_per_gpu_tp8_gib=weights_per_gpu_tp8,
        single_ffn_intermediate_gib=single_ffn_gib,
        swiglu_dual_activation_gib=swiglu_dual_gib,
    )


def analyze_causal_partition_balance(num_ranks: int = 8) -> tuple[CausalPartitionLoad, ...]:
    """Compare Contiguous vs. Zig-Zag causal attention work balance across P GPUs.

    Divides the sequence into 2*P equal micro-chunks (indexed 0 .. 2P - 1).
    The causal attention work of chunk c is proportional to (c + 0.5) triangular units
    (c full past chunks + 0.5 self lower-triangular chunk).
    - Contiguous: rank r holds chunks {2r, 2r + 1}.
    - Zig-Zag:    rank r holds symmetric chunks {r, 2P - 1 - r}.
    """
    _require_positive_int(num_ranks, "num_ranks")

    contig_units = tuple((2 * r + 0.5) + (2 * r + 1.5) for r in range(num_ranks))
    zigzag_units = tuple((r + 0.5) + (2 * num_ranks - 1 - r + 0.5) for r in range(num_ranks))

    def _summarize(name: str, units: tuple[float, ...]) -> CausalPartitionLoad:
        mn = min(units)
        mx = max(units)
        mean = sum(units) / len(units)
        return CausalPartitionLoad(
            scheme=name,
            num_ranks=num_ranks,
            per_rank_relative_units=units,
            min_units=mn,
            mean_units=mean,
            max_units=mx,
            max_to_mean_ratio=mx / mean,
            max_to_min_ratio=mx / mn,
        )

    return (
        _summarize("Contiguous Sequence Split", contig_units),
        _summarize("Zig-Zag Striped Split", zigzag_units),
    )


def verify_cp_ulysses_and_ring_equivalence(
    seq_len: int = 16,
    num_ranks: int = 4,
    num_heads: int = 4,
    head_dim: int = 8,
    seed: int = 42,
) -> CPEquivalenceReport:
    """Verify DeepSpeed-Ulysses and Ring Attention (Contiguous & Zig-Zag) match exact causal MHA."""
    _require_positive_int(seq_len, "seq_len")
    _require_positive_int(num_ranks, "num_ranks")
    _require_positive_int(num_heads, "num_heads")
    _require_positive_int(head_dim, "head_dim")
    if seq_len % (2 * num_ranks) != 0:
        raise ValueError(
            f"seq_len ({seq_len}) must be divisible by 2 * num_ranks ({2 * num_ranks})"
        )
    if num_heads % num_ranks != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_ranks ({num_ranks})")

    rng = random.Random(seed)
    scale = 1.0 / math.sqrt(head_dim)
    # Shape: [num_heads][seq_len][head_dim]
    q = [_rand_matrix(seq_len, head_dim, 0.8, rng) for _ in range(num_heads)]
    k = [_rand_matrix(seq_len, head_dim, 0.8, rng) for _ in range(num_heads)]
    v = [_rand_matrix(seq_len, head_dim, 0.8, rng) for _ in range(num_heads)]

    # 1. Exact Single-GPU Causal Attention Reference
    ref_out = [[[0.0] * head_dim for _ in range(seq_len)] for _ in range(num_heads)]
    for h in range(num_heads):
        for i in range(seq_len):
            scores = [
                sum(q[h][i][d] * k[h][j][d] for d in range(head_dim)) * scale for j in range(i + 1)
            ]
            m_s = max(scores)
            exps = [math.exp(s - m_s) for s in scores]
            denom = sum(exps)
            for j, e in enumerate(exps):
                w = e / denom
                for d in range(head_dim):
                    ref_out[h][i][d] += w * v[h][j][d]

    # 2. DeepSpeed-Ulysses: Sequence Sharded -> All-to-All -> Head Sharded -> Local Attn -> A2A
    seq_chunk = seq_len // num_ranks
    heads_per_rank = num_heads // num_ranks
    # Initially rank r owns positions [r*seq_chunk .. (r+1)*seq_chunk) for ALL heads
    # All-to-All #1: rank r receives ALL positions for its local heads [r*hpr .. (r+1)*hpr)
    ulysses_local_out: list[list[Matrix]] = []
    for r in range(num_ranks):
        h0, h1 = r * heads_per_rank, (r + 1) * heads_per_rank
        rank_heads_out: list[Matrix] = []
        for h in range(h0, h1):
            # Gathered full-sequence Q, K, V for local head h via All-to-All
            qh = [
                q[h][pos]
                for src in range(num_ranks)
                for pos in range(src * seq_chunk, (src + 1) * seq_chunk)
            ]
            kh = [
                k[h][pos]
                for src in range(num_ranks)
                for pos in range(src * seq_chunk, (src + 1) * seq_chunk)
            ]
            vh = [
                v[h][pos]
                for src in range(num_ranks)
                for pos in range(src * seq_chunk, (src + 1) * seq_chunk)
            ]
            oh: Matrix = [[0.0] * head_dim for _ in range(seq_len)]
            for i in range(seq_len):
                scores = [
                    sum(qh[i][d] * kh[j][d] for d in range(head_dim)) * scale for j in range(i + 1)
                ]
                m_s = max(scores)
                exps = [math.exp(s - m_s) for s in scores]
                denom = sum(exps)
                for j, e in enumerate(exps):
                    w = e / denom
                    for d in range(head_dim):
                        oh[i][d] += w * vh[j][d]
            rank_heads_out.append(oh)
        ulysses_local_out.append(rank_heads_out)

    # All-to-All #2: restore [num_heads][seq_len][head_dim] sharded by sequence
    ulysses_out = [[[0.0] * head_dim for _ in range(seq_len)] for _ in range(num_heads)]
    for src_r in range(num_ranks):
        for local_h_idx, oh in enumerate(ulysses_local_out[src_r]):
            global_h = src_r * heads_per_rank + local_h_idx
            for dst_r in range(num_ranks):
                for pos in range(dst_r * seq_chunk, (dst_r + 1) * seq_chunk):
                    ulysses_out[global_h][pos] = oh[pos][:]

    ulysses_diff = max(
        abs(ref_out[h][i][d] - ulysses_out[h][i][d])
        for h in range(num_heads)
        for i in range(seq_len)
        for d in range(head_dim)
    )

    # 3. Ring Attention helper using distributed blockwise Online Softmax
    def _run_ring_attention(rank_positions: list[list[int]]) -> list[Matrix]:
        # Each rank holds its assigned token positions and circulates (pos, K, V) in a ring
        out_full = [[[0.0] * head_dim for _ in range(seq_len)] for _ in range(num_heads)]
        for h in range(num_heads):
            # Per-rank Online Softmax state for each local query row
            m_state = [[-math.inf] * len(rank_positions[r]) for r in range(num_ranks)]
            l_state = [[0.0] * len(rank_positions[r]) for r in range(num_ranks)]
            acc_state = [
                [[0.0] * head_dim for _ in range(len(rank_positions[r]))] for r in range(num_ranks)
            ]

            # Initial KV ring buffer on each rank
            ring_buf = [
                [(pos, k[h][pos], v[h][pos]) for pos in rank_positions[r]] for r in range(num_ranks)
            ]

            for _step in range(num_ranks):
                for r in range(num_ranks):
                    kv_block = ring_buf[r]
                    for qi_idx, q_pos in enumerate(rank_positions[r]):
                        q_vec = q[h][q_pos]
                        valid_scores: list[tuple[float, Vector]] = []
                        for k_pos, k_vec, v_vec in kv_block:
                            if k_pos <= q_pos:
                                s = sum(q_vec[d] * k_vec[d] for d in range(head_dim)) * scale
                                valid_scores.append((s, v_vec))
                        if not valid_scores:
                            continue
                        block_m = max(s for s, _ in valid_scores)
                        prev_m = m_state[r][qi_idx]
                        new_m = max(prev_m, block_m)
                        alpha = 0.0 if prev_m == -math.inf else math.exp(prev_m - new_m)
                        l_new = alpha * l_state[r][qi_idx]
                        acc_row = [alpha * val for val in acc_state[r][qi_idx]]
                        for s, v_vec in valid_scores:
                            p = math.exp(s - new_m)
                            l_new += p
                            for d in range(head_dim):
                                acc_row[d] += p * v_vec[d]
                        m_state[r][qi_idx] = new_m
                        l_state[r][qi_idx] = l_new
                        acc_state[r][qi_idx] = acc_row

                # Ring shift: rank r sends its KV buffer to (r + 1) % num_ranks
                ring_buf = [ring_buf[(r - 1) % num_ranks] for r in range(num_ranks)]

            for r in range(num_ranks):
                for qi_idx, q_pos in enumerate(rank_positions[r]):
                    denom = l_state[r][qi_idx]
                    out_full[h][q_pos] = [val / denom for val in acc_state[r][qi_idx]]
        return out_full

    # Contiguous rank positions
    contig_pos = [list(range(r * seq_chunk, (r + 1) * seq_chunk)) for r in range(num_ranks)]
    ring_contig_out = _run_ring_attention(contig_pos)
    ring_contig_diff = max(
        abs(ref_out[h][i][d] - ring_contig_out[h][i][d])
        for h in range(num_heads)
        for i in range(seq_len)
        for d in range(head_dim)
    )

    # Zig-Zag rank positions: 2*P micro-chunks, rank r owns chunk r and chunk (2P - 1 - r)
    micro = seq_len // (2 * num_ranks)
    zigzag_pos = [
        list(range(r * micro, (r + 1) * micro))
        + list(range((2 * num_ranks - 1 - r) * micro, (2 * num_ranks - r) * micro))
        for r in range(num_ranks)
    ]
    ring_zigzag_out = _run_ring_attention(zigzag_pos)
    ring_zigzag_diff = max(
        abs(ref_out[h][i][d] - ring_zigzag_out[h][i][d])
        for h in range(num_heads)
        for i in range(seq_len)
        for d in range(head_dim)
    )

    return CPEquivalenceReport(
        seq_len=seq_len,
        num_ranks=num_ranks,
        num_heads=num_heads,
        head_dim=head_dim,
        ulysses_max_abs_diff=ulysses_diff,
        ring_contiguous_max_abs_diff=ring_contig_diff,
        ring_zigzag_max_abs_diff=ring_zigzag_diff,
    )


def analyze_ulysses_vs_ring_scaling(
    cp_sizes: tuple[int, ...] = (2, 4, 8, 16, 32, 64),
    seq_len: int = 1_048_576,
    num_q_heads: int = 64,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    bytes_per_elem: int = 2,
    effective_tflops: float = 500.0,  # Effective FlashAttention FP16 throughput per H100 (TFLOPS)
    link_bw_gbps: float = 50.0,  # 400 Gbps RDMA = 50 GB/s unidirectional P2P bandwidth
) -> list[CPMethodScaling]:
    """Compare Ulysses vs. Zig-Zag Ring Attention communication & overlap at 1M context.

    For one Transformer layer on Llama-3-70B (GQA H_Q=64, H_KV=8, d_h=128):
    - Ulysses performs 4 All-to-Alls (Q, K, V before attention + O after attention).
      With Q+O (2 * H_Q * d_h) and K+V (2 * H_KV * d_h) per token, each rank injects
      ((P - 1) / P) * (S / P) * (2*H_Q + 2*H_KV) * d_h * b bytes (or with KV replication
      when P > H_KV, K and V are replicated across groups so effective KV volume grows).
    - Ring Attention (Zig-Zag) circulates local K/V blocks (2 * H_KV * d_h * (S / P) * b)
      for (P - 1) P2P steps, overlapped against local causal attention compute.
      Each of the P ring steps computes ~ (1 / (2 * P)) of a rank's full square work:
      FLOPs_step = 4 * H_Q * d_h * (S / P)^2 * 0.5 = 2 * H_Q * d_h * (S / P)^2 (causal avg).
      Exact overlap holds when T_comp_step >= T_comm_step, yielding critical sequence length:
      S_min = P * (H_KV * bytes_per_elem * C_eff) / (H_Q * B_link).
    """
    _require_positive_int(seq_len, "seq_len")
    _require_positive_int(num_q_heads, "num_q_heads")
    _require_positive_int(num_kv_heads, "num_kv_heads")
    _require_positive_int(head_dim, "head_dim")
    _require_positive_int(bytes_per_elem, "bytes_per_elem")
    _require_positive_finite(effective_tflops, "effective_tflops")
    _require_positive_finite(link_bw_gbps, "link_bw_gbps")

    results: list[CPMethodScaling] = []
    c_eff_flops_s = effective_tflops * 1e12
    b_link_bytes_s = link_bw_gbps * 1e9

    for p in cp_sizes:
        _require_positive_int(p, "cp_size")
        no_dup = num_kv_heads % p == 0
        with_dup = num_q_heads % p == 0

        local_s = seq_len / p
        ring_factor = (p - 1) / p
        # Ulysses All-to-All per-rank TX volume (Q, O always sharded by H_Q; K, V by min(p, H_KV))
        eff_kv_heads_comm = max(num_kv_heads, p) if with_dup else num_kv_heads
        ulysses_bytes = (
            ring_factor
            * local_s
            * (2 * num_q_heads + 2 * eff_kv_heads_comm)
            * head_dim
            * bytes_per_elem
        )
        ulysses_mb = ulysses_bytes / 1e6

        # Ring Attention per-step P2P KV transfer (local K + V block)
        kv_block_bytes = 2.0 * num_kv_heads * head_dim * local_s * bytes_per_elem
        ring_total_mb = ((p - 1) * kv_block_bytes) / 1e6
        ring_step_comm_ms = (kv_block_bytes / b_link_bytes_s) * 1000.0

        # Causal average attention FLOPs per rank per ring step (Zig-Zag balanced):
        # Full causal attention FLOPs across all P ranks = 2 * H_Q * d_h * S^2
        # Divided across P ranks and P ring steps -> 2 * H_Q * d_h * (S / P)^2
        step_flops = 2.0 * num_q_heads * head_dim * (local_s**2)
        ring_step_comp_ms = (step_flops / c_eff_flops_s) * 1000.0

        # Total exposed comm across P-1 overlapped steps (assuming step 0 computes local KV
        # while sending step 1; last step needs no send)
        if p == 1:
            hidden_ratio = 1.0
        else:
            step_hidden = min(ring_step_comp_ms, ring_step_comm_ms)
            hidden_ratio = step_hidden / ring_step_comm_ms if ring_step_comm_ms > 0.0 else 1.0

        # Critical sequence length S_min where ring_step_comp_ms == ring_step_comm_ms:
        # 2 * H_Q * d_h * (S/P)^2 / C_eff = 2 * H_KV * d_h * (S/P) * bytes / B_link
        # => S / P = (H_KV * bytes * C_eff) / (H_Q * B_link)
        s_min = math.ceil(
            p * (num_kv_heads * bytes_per_elem * c_eff_flops_s) / (num_q_heads * b_link_bytes_s)
        )

        results.append(
            CPMethodScaling(
                cp_size=p,
                seq_len=seq_len,
                ulysses_supported_no_kv_dup=no_dup,
                ulysses_supported_with_kv_dup=with_dup,
                ulysses_comm_mb_per_rank=ulysses_mb,
                ring_kv_comm_mb_per_rank=ring_total_mb,
                ring_step_compute_ms=ring_step_comp_ms,
                ring_step_comm_ms=ring_step_comm_ms,
                ring_comm_hidden_ratio=hidden_ratio,
                ring_critical_seq_len=s_min,
            )
        )
    return results


def main() -> None:
    print("=" * 72)
    print("[Ch14-1] Collective Primitives Alpha-Beta (N=8, M=64 MiB, B=450 GB/s)")
    print("=" * 72)
    m_64mib = 64 * 1024 * 1024
    print(
        f"{'Primitive':<16} | {'Steps':>5} | {'TX(MiB)':>8} | "
        f"{'Lat(us)':>8} | {'BW(us)':>8} | {'Tot(us)':>8}"
    )
    print("-" * 72)
    for op in VALID_COLLECTIVES:
        c = collective_alpha_beta_cost(op, num_ranks=8, payload_bytes=m_64mib)
        print(
            f"{c.op:<16} | {c.steps:5d} | {c.per_rank_tx_bytes / (1024**2):8.2f} | "
            f"{c.latency_us:8.2f} | {c.bandwidth_us:8.2f} | {c.total_us:8.2f}"
        )

    print("\n" + "=" * 72)
    print("[Ch14-2] TP=4 SwiGLU & Multi-Head Attention Numerical Equivalence")
    print("=" * 72)
    tp_rep = verify_tp_swiglu_and_attention()
    print(f"SwiGLU Max Abs Diff    : {tp_rep.swiglu_max_abs_diff:.10e}")
    print(f"Attention Max Abs Diff : {tp_rep.attention_max_abs_diff:.10e}")

    print("\n" + "=" * 72)
    print("[Ch14-3] Llama-3-70B (80L, TP=8) NVLink 4.0 vs PCIe 5.0 vs PCIe 4.0")
    print("=" * 72)
    for spec in (NVLINK4_SPEC, PCIE5_SPEC, PCIE4_SPEC):
        m_star_kib = tp_crossover_payload_bytes(spec, tp_size=8) / 1024.0
        print(
            f"{spec.short_name:<12}: BW={spec.effective_bw_gbps:5.1f} GB/s, "
            f"alpha={spec.per_collective_alpha_us:4.1f} us, M*={m_star_kib:6.1f} KiB"
        )
    print(
        f"{'Tokens':>6} | {'Payload':>10} | {'NVLink4(ms)':>11} | "
        f"{'PCIe5(ms)':>10} | {'PCIe4(ms)':>10}"
    )
    print("-" * 72)
    sweep = analyze_tp_interconnect_sweep(token_counts=(1, 8, 32, 128, 512, 2048, 4096, 8192))
    by_tok: dict[int, dict[str, TPCommPoint]] = {}
    for pt in sweep:
        by_tok.setdefault(pt.tokens, {})[pt.interconnect] = pt
    for tok, row in by_tok.items():
        p_bytes = row["NVLink 4.0"].payload_bytes
        p_str = f"{p_bytes // 1024} KiB" if p_bytes < 1024**2 else f"{p_bytes / 1024**2:.1f} MiB"
        print(
            f"{tok:6d} | {p_str:>10} | {row['NVLink 4.0'].total_80_layer_ms:11.3f} | "
            f"{row['PCIe 5.0'].total_80_layer_ms:10.3f} | {row['PCIe 4.0'].total_80_layer_ms:10.3f}"
        )

    sp = analyze_sp_activation_savings()
    print(
        f"\n[Ch14-4] SP Activation Savings (S=32768, d=8192, TP=8, 4 tensors): "
        f"TP-only={sp.tp_only_mb_per_gpu:.0f} MiB/GPU -> TP+SP={sp.tp_sp_mb_per_gpu:.0f} MiB/GPU "
        f"(-{sp.reduction_ratio * 100:.1f}%)"
    )

    print("\n" + "=" * 72)
    print("[Ch19-1] Llama-3-70B 1M-Token (1,048,576) Prefill Memory Accounting")
    print("=" * 72)
    mem = analyze_long_context_memory()
    print(f"Total FP16 KV Cache            : {mem.kv_total_gib:.2f} GiB")
    print(f"KV Cache per GPU (TP=8)        : {mem.kv_per_gpu_tp8_gib:.2f} GiB")
    print(f"Weights per GPU (TP=8)         : {mem.weights_per_gpu_tp8_gib:.2f} GiB")
    print(f"Single FFN Tensor [1M, 28672]  : {mem.single_ffn_intermediate_gib:.2f} GiB")
    print(f"SwiGLU Gate+Up Dual Tensors    : {mem.swiglu_dual_activation_gib:.2f} GiB")

    print("\n" + "=" * 72)
    print("[Ch19-2] Ulysses & Ring Attention (Contiguous & Zig-Zag) Equivalence")
    print("=" * 72)
    cp_eq = verify_cp_ulysses_and_ring_equivalence()
    print(f"Ulysses Max Abs Diff        : {cp_eq.ulysses_max_abs_diff:.10e}")
    print(f"Ring Contiguous Max Abs Diff: {cp_eq.ring_contiguous_max_abs_diff:.10e}")
    print(f"Ring Zig-Zag Max Abs Diff   : {cp_eq.ring_zigzag_max_abs_diff:.10e}")

    print("\n" + "=" * 72)
    print("[Ch19-3] Causal Attention Load Balance (P=8)")
    print("=" * 72)
    for lb in analyze_causal_partition_balance(num_ranks=8):
        print(
            f"{lb.scheme:<26} | Min={lb.min_units:4.1f} | Mean={lb.mean_units:4.1f} | "
            f"Max={lb.max_units:4.1f} | Max/Mean={lb.max_to_mean_ratio:5.3f}x | "
            f"Max/Min={lb.max_to_min_ratio:5.2f}x"
        )

    print("\n" + "=" * 72)
    print("[Ch19-4] Ulysses vs Zig-Zag Ring Scaling (1M ctx, 400Gbps=50GB/s, 500 TFLOPS)")
    print("=" * 72)
    print(
        f"{'CP':>3} | {'UlyNoDup':>8} | {'UlyMB':>7} | {'RingMB':>8} | "
        f"{'StepCmp':>8} | {'StepNet':>8} | {'Hide':>7} | {'S_min':>8}"
    )
    print("-" * 72)
    for sc in analyze_ulysses_vs_ring_scaling():
        print(
            f"{sc.cp_size:3d} | {str(sc.ulysses_supported_no_kv_dup):>8} | "
            f"{sc.ulysses_comm_mb_per_rank:7.1f} | {sc.ring_kv_comm_mb_per_rank:8.1f} | "
            f"{sc.ring_step_compute_ms:7.2f}ms | {sc.ring_step_comm_ms:7.2f}ms | "
            f"{sc.ring_comm_hidden_ratio * 100:6.1f}% | {sc.ring_critical_seq_len:8d}"
        )


if __name__ == "__main__":
    main()
