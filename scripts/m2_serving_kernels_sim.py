"""Numerical verification and analytical models for Chapters 6-9 (M2).

Covers:
- Chapter 6: Static batching padding bubbles, discrete static vs continuous batching
  timeline simulation, Swap-out vs Recomputation preemption crossover, and
  Sarathi-Serve Chunked Prefill token budget analysis.
- Chapter 7: PagedAttention internal/external fragmentation, block table address
  translation, block size B trade-offs, Copy-on-Write savings, and prefix cache
  block alignment.
- Chapter 8: Standard Attention vs FlashAttention HBM I/O traffic, 1D Online Softmax
  step-by-step verification, 2D tiled FlashAttention equivalence, and FlashDecoding
  Split-K equivalence and SM utilization.
- Chapter 9: Eager CPU kernel launch wall vs CUDA Graph replay, kernel fusion HBM
  bandwidth accounting (Add + RMSNorm, SiLU * Gate), block-level fused Add+RMSNorm
  numerical verification, and CUDA Graph batch-size bucketing overhead.

Uses pure Python standard library with zero external runtime dependencies.
"""

from __future__ import annotations

import math
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import m1_roofline_memory_sim as m1_sim  # noqa: E402

KIB = m1_sim.KIB
MIB = m1_sim.MIB
GIB = m1_sim.GIB
GB = m1_sim.GB
TB = m1_sim.TB


def _require_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _require_non_negative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _require_positive_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")


def _require_non_negative_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")


# =============================================================================
# Chapter 6: Continuous Batching, Preemption & Chunked Prefill
# =============================================================================


@dataclass(frozen=True)
class StaticBatchBubbleStats:
    """Padding bubble metrics for a static batch of heterogeneous sequence lengths."""

    seq_lens: tuple[int, ...]
    batch_size: int
    max_len: int
    valid_tokens: int
    total_slots: int
    bubble_slots: int
    bubble_ratio: float


def static_batch_bubble(seq_lens: Sequence[int]) -> StaticBatchBubbleStats:
    """Compute static batching padding bubble overhead for a batch of output lengths."""
    if not seq_lens:
        raise ValueError("seq_lens must be non-empty")
    for length in seq_lens:
        _require_positive_int(length, "seq_len")
    lens_tuple = tuple(seq_lens)
    batch_size = len(lens_tuple)
    max_len = max(lens_tuple)
    valid_tokens = sum(lens_tuple)
    total_slots = batch_size * max_len
    bubble_slots = total_slots - valid_tokens
    bubble_ratio = bubble_slots / total_slots
    return StaticBatchBubbleStats(
        seq_lens=lens_tuple,
        batch_size=batch_size,
        max_len=max_len,
        valid_tokens=valid_tokens,
        total_slots=total_slots,
        bubble_slots=bubble_slots,
        bubble_ratio=bubble_ratio,
    )


@dataclass(frozen=True)
class TimelineRequest:
    """Discrete decode request for static vs continuous batching timeline comparison."""

    req_id: str
    gen_steps: int


@dataclass(frozen=True)
class ScheduledSpan:
    """Occupancy of a single slot in the discrete schedule timeline."""

    slot: int
    req_id: str
    start_step: int  # 0-based inclusive
    valid_end_step: int  # exclusive
    pad_end_step: int  # exclusive (>= valid_end_step)


@dataclass(frozen=True)
class ScheduleTimelineResult:
    """Result of simulating a request workload under static or continuous batching."""

    mode: str
    num_slots: int
    total_steps: int
    valid_slots: int
    bubble_slots: int
    total_slot_steps: int
    bubble_ratio: float
    avg_completion_step: float
    spans: tuple[ScheduledSpan, ...]


def simulate_static_batching(
    requests: Sequence[TimelineRequest],
    num_slots: int,
) -> ScheduleTimelineResult:
    """Simulate request-level static batching with fixed slot count."""
    if not requests:
        raise ValueError("requests must be non-empty")
    _require_positive_int(num_slots, "num_slots")
    for req in requests:
        _require_positive_int(req.gen_steps, f"{req.req_id}.gen_steps")

    spans: list[ScheduledSpan] = []
    completion_steps: list[int] = []
    cur_step = 0
    valid_slots = 0
    bubble_slots = 0

    for batch_start in range(0, len(requests), num_slots):
        batch = requests[batch_start : batch_start + num_slots]
        batch_max = max(r.gen_steps for r in batch)
        for slot_idx in range(num_slots):
            if slot_idx < len(batch):
                req = batch[slot_idx]
                spans.append(
                    ScheduledSpan(
                        slot=slot_idx,
                        req_id=req.req_id,
                        start_step=cur_step,
                        valid_end_step=cur_step + req.gen_steps,
                        pad_end_step=cur_step + batch_max,
                    )
                )
                valid_slots += req.gen_steps
                bubble_slots += batch_max - req.gen_steps
                # Under strict static batching, responses return when the batch finishes.
                completion_steps.append(cur_step + batch_max)
            else:
                bubble_slots += batch_max
        cur_step += batch_max

    total_slot_steps = cur_step * num_slots
    return ScheduleTimelineResult(
        mode="static",
        num_slots=num_slots,
        total_steps=cur_step,
        valid_slots=valid_slots,
        bubble_slots=bubble_slots,
        total_slot_steps=total_slot_steps,
        bubble_ratio=bubble_slots / total_slot_steps,
        avg_completion_step=sum(completion_steps) / len(completion_steps),
        spans=tuple(spans),
    )


def simulate_continuous_batching(
    requests: Sequence[TimelineRequest],
    num_slots: int,
) -> ScheduleTimelineResult:
    """Simulate iteration-level continuous batching with immediate exit and insertion."""
    if not requests:
        raise ValueError("requests must be non-empty")
    _require_positive_int(num_slots, "num_slots")
    for req in requests:
        _require_positive_int(req.gen_steps, f"{req.req_id}.gen_steps")

    queue = list(requests)
    # Each slot holds None or (req_id, start_step, remaining_steps)
    active: list[tuple[str, int, int] | None] = [None] * num_slots
    spans: list[ScheduledSpan] = []
    completion_steps: list[int] = []
    step = 0
    valid_slots = 0
    bubble_slots = 0

    while queue or any(slot is not None for slot in active):
        # Dynamic insertion into freed slots before stepping
        for idx in range(num_slots):
            if active[idx] is None and queue:
                req = queue.pop(0)
                active[idx] = (req.req_id, step, req.gen_steps)

        # Execute one iteration step
        step += 1
        for idx in range(num_slots):
            entry = active[idx]
            if entry is None:
                bubble_slots += 1
                continue
            req_id, start_step, remaining = entry
            valid_slots += 1
            if remaining == 1:
                spans.append(
                    ScheduledSpan(
                        slot=idx,
                        req_id=req_id,
                        start_step=start_step,
                        valid_end_step=step,
                        pad_end_step=step,
                    )
                )
                completion_steps.append(step)
                active[idx] = None
            else:
                active[idx] = (req_id, start_step, remaining - 1)

    total_slot_steps = step * num_slots
    return ScheduleTimelineResult(
        mode="continuous",
        num_slots=num_slots,
        total_steps=step,
        valid_slots=valid_slots,
        bubble_slots=bubble_slots,
        total_slot_steps=total_slot_steps,
        bubble_ratio=bubble_slots / total_slot_steps,
        avg_completion_step=sum(completion_steps) / len(completion_steps),
        spans=tuple(spans),
    )


DEFAULT_TIMELINE_WORKLOAD: tuple[TimelineRequest, ...] = (
    TimelineRequest("R1", 4),
    TimelineRequest("R2", 2),
    TimelineRequest("R3", 6),
    TimelineRequest("R4", 3),
    TimelineRequest("R5", 3),
    TimelineRequest("R6", 2),
)


@dataclass(frozen=True)
class PreemptionCostComparison:
    """Analytical comparison of Swap-out vs Recomputation preemption latency."""

    model_name: str
    seq_len: int
    kv_bytes: int
    pcie_eff_gbs: float
    effective_tflops: float
    swap_roundtrip_ms: float
    recompute_ms: float
    faster_strategy: str  # "swap" or "recompute"


def compare_preemption_swap_vs_recompute(
    model: m1_sim.ModelSpec,
    hw: m1_sim.HardwareSpec,
    seq_len: int,
    *,
    pcie_eff_gbs: float = 25.0,
    compute_mfu: float = 0.50,
    kv_bytes_per_elem: int = 2,
    weight_bits: float = 16.0,
    block_size: int = 16,
    dma_launch_us_per_block: float = 0.0,
) -> PreemptionCostComparison:
    """Compare round-trip PCIe Swap-out against GPU Prefill Recomputation.

    Swap round-trip moves KV out to host DRAM and back into HBM (2x KV volume),
    optionally accounting for per-block DMA setup overhead. Recomputation runs a
    fresh Prefill pass over all `seq_len` tokens (linear projections + causal
    attention), bounded by the hardware Roofline (compute vs weight read).
    """
    _require_positive_int(seq_len, "seq_len")
    _require_positive_finite(pcie_eff_gbs, "pcie_eff_gbs")
    _require_positive_finite(compute_mfu, "compute_mfu")
    if compute_mfu > 1.0:
        raise ValueError(f"compute_mfu must be <= 1.0, got {compute_mfu!r}")
    _require_positive_int(block_size, "block_size")
    _require_non_negative_finite(dma_launch_us_per_block, "dma_launch_us_per_block")

    kv_bytes = seq_len * model.kv_bytes_per_token(kv_bytes_per_elem)
    num_blocks = math.ceil(seq_len / block_size)
    swap_transfer_ms = (2.0 * kv_bytes / (pcie_eff_gbs * 1e9)) * 1e3
    swap_dma_ms = (2.0 * num_blocks * dma_launch_us_per_block) / 1e3
    swap_roundtrip_ms = swap_transfer_ms + swap_dma_ms

    # Causal prefill FLOPs: 2 * S * P_active (linear) + 2 * L * H_Q * d_h * S^2 (causal QK^T + PV)
    linear_flops = 2.0 * seq_len * model.active_params_b * 1e9
    attn_flops = 2.0 * model.num_layers * model.num_q_heads * model.head_dim * (seq_len**2)
    total_flops = linear_flops + attn_flops
    effective_tflops = hw.peak_fp16_tflops * compute_mfu
    compute_ms = (total_flops / (effective_tflops * 1e12)) * 1e3
    weight_mem_ms = (model.active_weight_bytes(weight_bits) / (hw.mem_bw_gbs * 1e9)) * 1e3
    recompute_ms = max(compute_ms, weight_mem_ms)

    faster = "swap" if swap_roundtrip_ms < recompute_ms else "recompute"
    return PreemptionCostComparison(
        model_name=model.name,
        seq_len=seq_len,
        kv_bytes=kv_bytes,
        pcie_eff_gbs=pcie_eff_gbs,
        effective_tflops=effective_tflops,
        swap_roundtrip_ms=swap_roundtrip_ms,
        recompute_ms=recompute_ms,
        faster_strategy=faster,
    )


@dataclass(frozen=True)
class ChunkedPrefillAnalysis:
    """Analytical comparison of monolithic prefill vs Sarathi-Serve Chunked Prefill."""

    prompt_len: int
    chunk_size: int
    num_chunks: int
    num_decode_reqs: int
    decode_only_itl_ms: float
    monolithic_prefill_stall_ms: float
    chunked_step_itl_ms: float
    monolithic_ttft_ms: float
    chunked_ttft_ms: float
    kv_reread_amplification: float


def analyze_chunked_prefill(
    model: m1_sim.ModelSpec,
    hw: m1_sim.HardwareSpec,
    *,
    prompt_len: int = 4096,
    chunk_size: int = 512,
    num_decode_reqs: int = 16,
    decode_ctx_len: int = 2048,
    compute_mfu: float = 0.50,
    fixed_overhead_ms: float = 0.5,
) -> ChunkedPrefillAnalysis:
    """Quantify ITL smoothing vs TTFT stretching under Chunked Prefill."""
    _require_positive_int(prompt_len, "prompt_len")
    _require_positive_int(chunk_size, "chunk_size")
    _require_positive_int(num_decode_reqs, "num_decode_reqs")
    _require_positive_int(decode_ctx_len, "decode_ctx_len")
    _require_positive_finite(compute_mfu, "compute_mfu")
    if compute_mfu > 1.0:
        raise ValueError(f"compute_mfu must be <= 1.0, got {compute_mfu!r}")
    _require_non_negative_finite(fixed_overhead_ms, "fixed_overhead_ms")

    num_chunks = math.ceil(prompt_len / chunk_size)
    weight_bytes = float(model.active_weight_bytes(16.0))
    kv_per_tok = float(model.kv_bytes_per_token(2))
    eff_tflops = hw.peak_fp16_tflops * compute_mfu

    # Baseline decode-only step (memory-bound)
    decode_kv_bytes = num_decode_reqs * decode_ctx_len * kv_per_tok
    decode_only_itl_ms = ((weight_bytes + decode_kv_bytes) / (hw.mem_bw_gbs * 1e9)) * 1e3 + (
        fixed_overhead_ms
    )

    # Helper to compute one mixed iteration with `p_tokens` prefill tokens at prefix offset `prefix`
    def _mixed_step_ms(p_tokens: int, prefix_len: int) -> float:
        total_m = p_tokens + num_decode_reqs
        linear_flops = 2.0 * total_m * model.active_params_b * 1e9
        # Causal attention for p_tokens attending to prefix_len + p_tokens (triangle + rectangle)
        attn_pairs = p_tokens * prefix_len + 0.5 * p_tokens * p_tokens
        attn_flops = 4.0 * model.num_layers * model.num_q_heads * model.head_dim * attn_pairs
        decode_attn_flops = (
            4.0
            * num_decode_reqs
            * model.num_layers
            * model.num_q_heads
            * model.head_dim
            * decode_ctx_len
        )
        comp_ms = ((linear_flops + attn_flops + decode_attn_flops) / (eff_tflops * 1e12)) * 1e3
        # Memory reads: weights + decode KV + prompt prefix KV read + new prompt KV write
        prompt_kv_io = (prefix_len + p_tokens) * kv_per_tok
        mem_ms = ((weight_bytes + decode_kv_bytes + prompt_kv_io) / (hw.mem_bw_gbs * 1e9)) * 1e3
        return max(comp_ms, mem_ms) + fixed_overhead_ms

    monolithic_ms = _mixed_step_ms(prompt_len, 0)

    chunk_steps: list[float] = []
    total_prompt_kv_tokens_io = 0
    processed = 0
    while processed < prompt_len:
        cur = min(chunk_size, prompt_len - processed)
        chunk_steps.append(_mixed_step_ms(cur, processed))
        total_prompt_kv_tokens_io += processed + cur
        processed += cur

    # Exact prompt KV traffic amplification relative to monolithic prefill (which writes S once):
    # Chunk k reads `processed` prior tokens + writes `cur` new tokens.
    # For K equal chunks (chunk_size | prompt_len), this reduces identically to (K + 1) / 2.
    kv_reread_amp = total_prompt_kv_tokens_io / prompt_len

    return ChunkedPrefillAnalysis(
        prompt_len=prompt_len,
        chunk_size=chunk_size,
        num_chunks=num_chunks,
        num_decode_reqs=num_decode_reqs,
        decode_only_itl_ms=decode_only_itl_ms,
        monolithic_prefill_stall_ms=monolithic_ms,
        chunked_step_itl_ms=max(chunk_steps),
        monolithic_ttft_ms=monolithic_ms,
        chunked_ttft_ms=sum(chunk_steps),
        kv_reread_amplification=kv_reread_amp,
    )


# =============================================================================
# Chapter 7: PagedAttention, Copy-on-Write & Prefix Caching
# =============================================================================


@dataclass(frozen=True)
class PagedAddressTranslation:
    """Exact logical-to-physical KV block address translation."""

    token_pos: int
    block_size: int
    logical_block: int
    block_offset: int
    physical_block: int
    byte_offset_in_block: int


def translate_token_address(
    token_pos: int,
    block_size: int,
    block_table: Sequence[int],
    token_bytes: int,
) -> PagedAddressTranslation:
    """Translate a sequence token index into physical block ID and byte offset."""
    _require_non_negative_int(token_pos, "token_pos")
    _require_positive_int(block_size, "block_size")
    _require_positive_int(token_bytes, "token_bytes")

    logical_block = token_pos // block_size
    block_offset = token_pos % block_size
    if logical_block >= len(block_table):
        raise IndexError(
            f"logical_block {logical_block} out of range for block_table of len {len(block_table)}"
        )
    physical_block = block_table[logical_block]
    _require_non_negative_int(physical_block, "physical_block")
    return PagedAddressTranslation(
        token_pos=token_pos,
        block_size=block_size,
        logical_block=logical_block,
        block_offset=block_offset,
        physical_block=physical_block,
        byte_offset_in_block=block_offset * token_bytes,
    )


@dataclass(frozen=True)
class FragmentationComparison:
    """Internal fragmentation comparison: Static Reservation vs PagedAttention."""

    block_size: int
    max_seq_len: int
    avg_seq_len: float
    static_waste_ratio: float
    paged_waste_ratio: float
    paged_blocks_per_seq_avg: float
    coalesced_kv_bytes_per_head_block: int


def analyze_paged_fragmentation(
    seq_lens: Sequence[int],
    max_seq_len: int,
    block_size: int,
    *,
    head_dim: int = 128,
    kv_bytes_per_elem: int = 2,
) -> FragmentationComparison:
    """Compute static vs PagedAttention internal waste for a concrete request batch."""
    if not seq_lens:
        raise ValueError("seq_lens must be non-empty")
    _require_positive_int(max_seq_len, "max_seq_len")
    _require_positive_int(block_size, "block_size")
    for s in seq_lens:
        _require_positive_int(s, "seq_len")
        if s > max_seq_len:
            raise ValueError(f"seq_len {s} exceeds max_seq_len {max_seq_len}")

    valid_total = sum(seq_lens)
    static_alloc = len(seq_lens) * max_seq_len
    paged_blocks = [math.ceil(s / block_size) for s in seq_lens]
    paged_alloc = sum(b * block_size for b in paged_blocks)

    return FragmentationComparison(
        block_size=block_size,
        max_seq_len=max_seq_len,
        avg_seq_len=valid_total / len(seq_lens),
        static_waste_ratio=(static_alloc - valid_total) / static_alloc,
        paged_waste_ratio=(paged_alloc - valid_total) / paged_alloc,
        paged_blocks_per_seq_avg=sum(paged_blocks) / len(paged_blocks),
        coalesced_kv_bytes_per_head_block=block_size * head_dim * kv_bytes_per_elem,
    )


@dataclass(frozen=True)
class CowParallelSamplingSavings:
    """Memory savings from Copy-on-Write sharing in parallel sampling (n > 1)."""

    prompt_len: int
    gen_len: int
    num_samples: int
    block_size: int
    naive_blocks: int
    cow_blocks: int
    saved_blocks: int
    memory_reduction_ratio: float


def analyze_cow_parallel_sampling(
    prompt_len: int,
    gen_len: int,
    num_samples: int,
    block_size: int = 16,
) -> CowParallelSamplingSavings:
    """Compute exact physical block usage with and without CoW for parallel sampling."""
    _require_positive_int(prompt_len, "prompt_len")
    _require_non_negative_int(gen_len, "gen_len")
    _require_positive_int(num_samples, "num_samples")
    _require_positive_int(block_size, "block_size")

    total_len = prompt_len + gen_len
    naive_blocks = num_samples * math.ceil(total_len / block_size)

    # Full prompt blocks are read-only and shared with ref_count = num_samples.
    # If prompt_len is not a multiple of block_size and gen_len > 0, the boundary block
    # triggers Copy-on-Write when each sample appends its first generated token.
    full_prompt_blocks = prompt_len // block_size
    if gen_len == 0:
        cow_blocks = math.ceil(prompt_len / block_size)
    else:
        private_tokens_per_sample = (prompt_len % block_size) + gen_len
        private_blocks_per_sample = math.ceil(private_tokens_per_sample / block_size)
        cow_blocks = full_prompt_blocks + num_samples * private_blocks_per_sample

    saved = naive_blocks - cow_blocks
    return CowParallelSamplingSavings(
        prompt_len=prompt_len,
        gen_len=gen_len,
        num_samples=num_samples,
        block_size=block_size,
        naive_blocks=naive_blocks,
        cow_blocks=cow_blocks,
        saved_blocks=saved,
        memory_reduction_ratio=saved / naive_blocks,
    )


def prefix_cache_aligned_hit_tokens(shared_prefix_tokens: int, block_size: int) -> int:
    """Return block-aligned prefix cache hit token count: floor(S / B) * B."""
    _require_non_negative_int(shared_prefix_tokens, "shared_prefix_tokens")
    _require_positive_int(block_size, "block_size")
    return (shared_prefix_tokens // block_size) * block_size


# =============================================================================
# Chapter 8: FlashAttention (Online Softmax + Tiling) & FlashDecoding Split-K
# =============================================================================


@dataclass(frozen=True)
class OnlineSoftmaxBlockStep:
    """Trace record for one tile in 1D Online Softmax."""

    tile_index: int
    tile_values: tuple[float, ...]
    tile_max: float
    new_max: float
    rescale_factor: float
    tile_exp_sum: float
    new_denom: float


def online_softmax_1d_trace(
    scores: Sequence[float],
    block_size: int,
) -> tuple[list[float], list[OnlineSoftmaxBlockStep]]:
    """Compute 1D tiled Online Softmax and return exact probabilities plus step trace."""
    if not scores:
        raise ValueError("scores must be non-empty")
    _require_positive_int(block_size, "block_size")

    m_prev = -math.inf
    l_prev = 0.0
    trace: list[OnlineSoftmaxBlockStep] = []

    for tile_idx, start in enumerate(range(0, len(scores), block_size)):
        tile = tuple(float(v) for v in scores[start : start + block_size])
        m_tile = max(tile)
        m_new = max(m_prev, m_tile)
        rescale = 0.0 if m_prev == -math.inf else math.exp(m_prev - m_new)
        p_tile_sum = sum(math.exp(v - m_new) for v in tile)
        l_new = l_prev * rescale + p_tile_sum
        trace.append(
            OnlineSoftmaxBlockStep(
                tile_index=tile_idx,
                tile_values=tile,
                tile_max=m_tile,
                new_max=m_new,
                rescale_factor=rescale,
                tile_exp_sum=p_tile_sum,
                new_denom=l_new,
            )
        )
        m_prev = m_new
        l_prev = l_new

    probs = [math.exp(float(v) - m_prev) / l_prev for v in scores]
    return probs, trace


def standard_attention(
    q: Sequence[Sequence[float]],
    k: Sequence[Sequence[float]],
    v: Sequence[Sequence[float]],
    *,
    causal: bool = False,
) -> tuple[list[list[float]], list[list[float]]]:
    """Reference exact scaled dot-product attention O = softmax(QK^T / sqrt(d_h)) V."""
    if not q or not k or not v:
        raise ValueError("q, k, v must be non-empty")
    if len(k) != len(v):
        raise ValueError("k and v must have the same sequence length")
    d_h = len(q[0])
    if d_h == 0 or any(len(row) != d_h for row in q) or any(len(row) != d_h for row in k):
        raise ValueError("q and k must have matching positive head_dim")
    d_v = len(v[0])
    if d_v == 0 or any(len(row) != d_v for row in v):
        raise ValueError("v rows must have matching positive dim")

    scale = 1.0 / math.sqrt(d_h)
    weights: list[list[float]] = []
    outputs: list[list[float]] = []

    for i, qi in enumerate(q):
        row_scores: list[float] = []
        for j, kj in enumerate(k):
            if causal and j > i:
                row_scores.append(-math.inf)
            else:
                dot = sum(a * b for a, b in zip(qi, kj, strict=True)) * scale
                row_scores.append(dot)
        m_i = max(row_scores)
        exps = [0.0 if s == -math.inf else math.exp(s - m_i) for s in row_scores]
        denom = sum(exps)
        probs = [e / denom for e in exps]
        weights.append(probs)

        out_row = [0.0] * d_v
        for j, p_ij in enumerate(probs):
            if p_ij == 0.0:
                continue
            vj = v[j]
            for c in range(d_v):
                out_row[c] += p_ij * vj[c]
        outputs.append(out_row)

    return outputs, weights


def flash_attention_tiled(
    q: Sequence[Sequence[float]],
    k: Sequence[Sequence[float]],
    v: Sequence[Sequence[float]],
    *,
    block_r: int,
    block_c: int,
    causal: bool = False,
) -> list[list[float]]:
    """Faithful FlashAttention-2 tiled Online Softmax forward pass (pure Python)."""
    if not q or not k or not v:
        raise ValueError("q, k, v must be non-empty")
    if len(k) != len(v):
        raise ValueError("k and v must have the same sequence length")
    _require_positive_int(block_r, "block_r")
    _require_positive_int(block_c, "block_c")

    seq_q = len(q)
    seq_kv = len(k)
    d_h = len(q[0])
    if d_h == 0 or any(len(row) != d_h for row in q) or any(len(row) != d_h for row in k):
        raise ValueError("q and k must have matching positive head_dim")
    d_v = len(v[0])
    if d_v == 0 or any(len(row) != d_v for row in v):
        raise ValueError("v rows must have matching positive dim")
    scale = 1.0 / math.sqrt(d_h)
    output: list[list[float]] = [[0.0] * d_v for _ in range(seq_q)]

    # Outer loop over Q tiles (FlashAttention-2 ordering keeps Q_i, O_i in registers/SRAM)
    for r_start in range(0, seq_q, block_r):
        r_end = min(seq_q, r_start + block_r)
        r_len = r_end - r_start
        m_acc = [-math.inf] * r_len
        l_acc = [0.0] * r_len
        o_acc = [[0.0] * d_v for _ in range(r_len)]

        # Inner loop over K_j, V_j tiles
        for c_start in range(0, seq_kv, block_c):
            c_end = min(seq_kv, c_start + block_c)
            if causal and c_start > r_end - 1:
                # Entire tile lies strictly above causal diagonal -> skip!
                continue

            for local_r in range(r_len):
                i = r_start + local_r
                qi = q[i]
                tile_scores: list[float] = []
                for j in range(c_start, c_end):
                    if causal and j > i:
                        tile_scores.append(-math.inf)
                    else:
                        tile_scores.append(
                            sum(a * b for a, b in zip(qi, k[j], strict=True)) * scale
                        )

                m_tile = max(tile_scores)
                if m_tile == -math.inf:
                    continue
                m_prev = m_acc[local_r]
                m_new = max(m_prev, m_tile)
                alpha = 0.0 if m_prev == -math.inf else math.exp(m_prev - m_new)

                p_tile = [0.0 if s == -math.inf else math.exp(s - m_new) for s in tile_scores]
                l_new = alpha * l_acc[local_r] + sum(p_tile)

                o_row = o_acc[local_r]
                for c in range(d_v):
                    o_row[c] *= alpha
                for offset, p_val in enumerate(p_tile):
                    if p_val == 0.0:
                        continue
                    vj = v[c_start + offset]
                    for c in range(d_v):
                        o_row[c] += p_val * vj[c]

                m_acc[local_r] = m_new
                l_acc[local_r] = l_new

        # Finalize O_i = O_tilde_i / l_i once per Q tile
        for local_r in range(r_len):
            inv_l = 1.0 / l_acc[local_r]
            output[r_start + local_r] = [val * inv_l for val in o_acc[local_r]]

    return output


def flash_decoding_split_k(
    q_vec: Sequence[float],
    k: Sequence[Sequence[float]],
    v: Sequence[Sequence[float]],
    *,
    num_splits: int,
) -> list[float]:
    """Faithful FlashDecoding Split-K decode attention (M=1 query, KV split along S)."""
    if not q_vec or not k or not v:
        raise ValueError("q_vec, k, v must be non-empty")
    if len(k) != len(v):
        raise ValueError("k and v must have the same sequence length")
    _require_positive_int(num_splits, "num_splits")

    seq_kv = len(k)
    d_h = len(q_vec)
    if any(len(row) != d_h for row in k):
        raise ValueError("k rows must match q_vec dimension")
    d_v = len(v[0])
    if d_v == 0 or any(len(row) != d_v for row in v):
        raise ValueError("v rows must have matching positive dim")
    scale = 1.0 / math.sqrt(d_h)

    # Stage 1: Independent parallel Split-K chunks produce partial (m_p, l_p, o_p)
    chunk_len = math.ceil(seq_kv / num_splits)
    partials: list[tuple[float, float, list[float]]] = []

    for split_idx in range(num_splits):
        start = split_idx * chunk_len
        end = min(seq_kv, start + chunk_len)
        if start >= end:
            continue
        scores = [
            sum(a * b for a, b in zip(q_vec, k[j], strict=True)) * scale for j in range(start, end)
        ]
        m_p = max(scores)
        exps = [math.exp(s - m_p) for s in scores]
        l_p = sum(exps)
        o_p = [0.0] * d_v
        for offset, e_val in enumerate(exps):
            vj = v[start + offset]
            for c in range(d_v):
                o_p[c] += e_val * vj[c]
        # Store normalized partial output o_hat_p = o_p / l_p alongside LSE_p = m_p + ln(l_p)
        o_hat_p = [val / l_p for val in o_p]
        partials.append((m_p, l_p, o_hat_p))

    # Stage 2: Log-sum-exp reduction across splits
    m_global = max(m_p for m_p, _, _ in partials)
    l_global = sum(l_p * math.exp(m_p - m_global) for m_p, l_p, _ in partials)

    out = [0.0] * d_v
    for m_p, l_p, o_hat_p in partials:
        weight = (l_p * math.exp(m_p - m_global)) / l_global
        for c in range(d_v):
            out[c] += weight * o_hat_p[c]
    return out


def verify_flash_attention_equivalence(
    *,
    seq_len: int = 32,
    head_dim: int = 16,
    block_r: int = 8,
    block_c: int = 8,
    num_splits: int = 4,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Return max abs errors: (non_causal_fa, causal_fa, flash_decoding_split_k)."""
    rng = random.Random(seed)
    q = [[rng.gauss(0.0, 1.0) for _ in range(head_dim)] for _ in range(seq_len)]
    k = [[rng.gauss(0.0, 1.0) for _ in range(head_dim)] for _ in range(seq_len)]
    v = [[rng.gauss(0.0, 1.0) for _ in range(head_dim)] for _ in range(seq_len)]

    ref_full, _ = standard_attention(q, k, v, causal=False)
    fa_full = flash_attention_tiled(q, k, v, block_r=block_r, block_c=block_c, causal=False)
    err_full = max(
        abs(a - b)
        for row_a, row_b in zip(ref_full, fa_full, strict=True)
        for a, b in zip(row_a, row_b, strict=True)
    )

    ref_causal, _ = standard_attention(q, k, v, causal=True)
    fa_causal = flash_attention_tiled(q, k, v, block_r=block_r, block_c=block_c, causal=True)
    err_causal = max(
        abs(a - b)
        for row_a, row_b in zip(ref_causal, fa_causal, strict=True)
        for a, b in zip(row_a, row_b, strict=True)
    )

    # Decode step: last query token attends to all keys/values
    ref_dec, _ = standard_attention([q[-1]], k, v, causal=False)
    fd_dec = flash_decoding_split_k(q[-1], k, v, num_splits=num_splits)
    err_fd = max(abs(a - b) for a, b in zip(ref_dec[0], fd_dec, strict=True))

    return err_full, err_causal, err_fd


@dataclass(frozen=True)
class AttentionHbmIoResult:
    """Analytical HBM traffic comparison: Standard Attention vs FlashAttention."""

    seq_len: int
    num_q_heads: int
    head_dim: int
    block_r: int
    standard_hbm_bytes: int
    flash_hbm_bytes: int
    io_reduction_factor: float
    standard_score_matrix_gib: float


def attention_hbm_io_comparison(
    seq_len: int,
    *,
    num_q_heads: int = 64,
    head_dim: int = 128,
    block_r: int = 128,
    bytes_per_elem: int = 2,
    causal: bool = True,
) -> AttentionHbmIoResult:
    """Compare HBM I/O bytes per attention layer: Standard vs FlashAttention-2.

    Standard attention (unfused):
      - QK^T: read Q, K (2 S d_h) + write S (S^2)
      - Softmax: read S (S^2) + write P (S^2)
      - PV: read P (S^2) + read V (S d_h) + write O (S d_h)
      Total elements per head = 4 S d_h + 4 S^2.
    FlashAttention-2 (tiled with Q-block size B_r):
      - Read Q once, write O once (2 S d_h)
      - For each of T_r = ceil(S / B_r) Q-blocks, read K and V:
        non-causal reads T_r * (2 S d_h); causal skips upper-right tiles (~half, i.e.,
        (T_r + 1) / 2 * (2 S d_h) average passes over K, V).
    """
    _require_positive_int(seq_len, "seq_len")
    _require_positive_int(num_q_heads, "num_q_heads")
    _require_positive_int(head_dim, "head_dim")
    _require_positive_int(block_r, "block_r")
    _require_positive_int(bytes_per_elem, "bytes_per_elem")

    std_elems_per_head = 4 * seq_len * head_dim + 4 * (seq_len**2)
    std_bytes = num_q_heads * std_elems_per_head * bytes_per_elem

    t_r = math.ceil(seq_len / block_r)
    if causal:
        # Q-block i (0-indexed) attends up to min(seq_len, (i + 1) * block_r) KV tokens.
        # When block_r divides seq_len, this equals (t_r + 1) / 2 * seq_len exactly.
        kv_tokens_read = sum(min(seq_len, (i + 1) * block_r) for i in range(t_r))
    else:
        kv_tokens_read = t_r * seq_len
    flash_elems_per_head = 2 * seq_len * head_dim + 2 * kv_tokens_read * head_dim
    flash_bytes = num_q_heads * flash_elems_per_head * bytes_per_elem

    # Peak single SxS matrix size across all heads in one layer (GiB)
    score_matrix_gib = (num_q_heads * (seq_len**2) * bytes_per_elem) / GIB

    return AttentionHbmIoResult(
        seq_len=seq_len,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        block_r=block_r,
        standard_hbm_bytes=std_bytes,
        flash_hbm_bytes=flash_bytes,
        io_reduction_factor=std_bytes / flash_bytes,
        standard_score_matrix_gib=score_matrix_gib,
    )


@dataclass(frozen=True)
class FlashDecodingParallelism:
    """SM occupancy comparison for long-context Decode: FlashAttention vs FlashDecoding."""

    batch_size: int
    num_heads_parallel: int
    num_sms: int
    num_splits: int
    fa_blocks: int
    fd_blocks: int
    fa_sm_utilization: float
    fd_sm_utilization: float


def analyze_flash_decoding_parallelism(
    batch_size: int,
    num_heads_parallel: int,
    num_sms: int,
    num_splits: int,
) -> FlashDecodingParallelism:
    """Compare active thread blocks and SM utilization with/without Split-K."""
    _require_positive_int(batch_size, "batch_size")
    _require_positive_int(num_heads_parallel, "num_heads_parallel")
    _require_positive_int(num_sms, "num_sms")
    _require_positive_int(num_splits, "num_splits")

    fa_blocks = batch_size * num_heads_parallel
    fd_blocks = fa_blocks * num_splits
    return FlashDecodingParallelism(
        batch_size=batch_size,
        num_heads_parallel=num_heads_parallel,
        num_sms=num_sms,
        num_splits=num_splits,
        fa_blocks=fa_blocks,
        fd_blocks=fd_blocks,
        fa_sm_utilization=min(1.0, fa_blocks / num_sms),
        fd_sm_utilization=min(1.0, fd_blocks / num_sms),
    )


# =============================================================================
# Chapter 9: CUDA Graph, Kernel Fusion & Triton
# =============================================================================


@dataclass(frozen=True)
class CpuLaunchWallResult:
    """Analytical Eager vs CUDA Graph decode step latency breakdown."""

    num_kernels: int
    cpu_launch_us_per_kernel: float
    gpu_exec_us_per_kernel: float
    graph_replay_overhead_us: float
    gpu_busy_ms: float
    eager_step_ms: float
    cuda_graph_step_ms: float
    speedup: float
    eager_gpu_idle_ratio: float


def analyze_cpu_launch_wall(
    *,
    num_kernels: int = 260,
    cpu_launch_us_per_kernel: float = 25.0,
    gpu_exec_us_per_kernel: float = 14.7,
    graph_replay_overhead_us: float = 35.0,
) -> CpuLaunchWallResult:
    """Model CPU-bound Eager kernel dispatch vs back-to-back CUDA Graph replay.

    In Eager mode, when CPU dispatch time exceeds GPU kernel execution time, the
    GPU stream starves between kernels so total latency is bounded by:
        max(N * t_cpu + t_gpu_last, N * t_gpu + t_cpu_first)
    In CUDA Graph mode, a single host launch dispatches the entire captured DAG:
        t_graph_replay + N * t_gpu.
    """
    _require_positive_int(num_kernels, "num_kernels")
    _require_positive_finite(cpu_launch_us_per_kernel, "cpu_launch_us_per_kernel")
    _require_positive_finite(gpu_exec_us_per_kernel, "gpu_exec_us_per_kernel")
    _require_non_negative_finite(graph_replay_overhead_us, "graph_replay_overhead_us")

    gpu_busy_us = num_kernels * gpu_exec_us_per_kernel
    eager_us = max(
        num_kernels * cpu_launch_us_per_kernel + gpu_exec_us_per_kernel,
        cpu_launch_us_per_kernel + gpu_busy_us,
    )
    graph_us = graph_replay_overhead_us + gpu_busy_us

    return CpuLaunchWallResult(
        num_kernels=num_kernels,
        cpu_launch_us_per_kernel=cpu_launch_us_per_kernel,
        gpu_exec_us_per_kernel=gpu_exec_us_per_kernel,
        graph_replay_overhead_us=graph_replay_overhead_us,
        gpu_busy_ms=gpu_busy_us / 1e3,
        eager_step_ms=eager_us / 1e3,
        cuda_graph_step_ms=graph_us / 1e3,
        speedup=eager_us / graph_us,
        eager_gpu_idle_ratio=max(0.0, (eager_us - gpu_busy_us) / eager_us),
    )


@dataclass(frozen=True)
class KernelFusionTrafficResult:
    """HBM byte traffic and ideal memory-bound speedup from kernel fusion."""

    op_name: str
    num_tokens: int
    hidden_dim: int
    bytes_per_elem: int
    naive_eager_bytes: int
    unfused_two_kernel_bytes: int
    fused_bytes: int
    naive_launches: int
    unfused_launches: int
    fused_launches: int
    saving_vs_unfused_ratio: float
    saving_vs_naive_ratio: float
    speedup_vs_unfused: float
    speedup_vs_naive: float


def analyze_add_rmsnorm_fusion(
    num_tokens: int,
    hidden_dim: int,
    *,
    bytes_per_elem: int = 2,
    save_residual_out: bool = True,
) -> KernelFusionTrafficResult:
    """Quantify HBM traffic for Add + RMSNorm across naive, 2-kernel, and fused forms.

    - Naive PyTorch Eager (5 kernels: add, pow2, mean, mul_rsqrt, mul_gamma):
      (3 + 2 + 1 + 2 + 2) * M * d * b + d * b = 10 M d b + d b.
    - Separate Add + Fused RMSNorm (2 kernels):
      Add (2R + 1W = 3 M d b) + RMSNorm (1R + 1W + gamma = 2 M d b + d b) = 5 M d b + d b.
    - Fused Add + RMSNorm (1 kernel):
      Read X, Read R, Read gamma, Write Z (+ Write updated residual Y if save_residual_out)
      = (4 M d + d) * b (or (3 M d + d) * b when Y is not saved).
    """
    _require_positive_int(num_tokens, "num_tokens")
    _require_positive_int(hidden_dim, "hidden_dim")
    _require_positive_int(bytes_per_elem, "bytes_per_elem")

    tensor_bytes = num_tokens * hidden_dim * bytes_per_elem
    gamma_bytes = hidden_dim * bytes_per_elem

    naive_bytes = 10 * tensor_bytes + gamma_bytes
    unfused_bytes = 5 * tensor_bytes + gamma_bytes
    fused_factor = 4 if save_residual_out else 3
    fused_bytes = fused_factor * tensor_bytes + gamma_bytes

    return KernelFusionTrafficResult(
        op_name="Add + RMSNorm",
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        bytes_per_elem=bytes_per_elem,
        naive_eager_bytes=naive_bytes,
        unfused_two_kernel_bytes=unfused_bytes,
        fused_bytes=fused_bytes,
        naive_launches=5,
        unfused_launches=2,
        fused_launches=1,
        saving_vs_unfused_ratio=(unfused_bytes - fused_bytes) / unfused_bytes,
        saving_vs_naive_ratio=(naive_bytes - fused_bytes) / naive_bytes,
        speedup_vs_unfused=unfused_bytes / fused_bytes,
        speedup_vs_naive=naive_bytes / fused_bytes,
    )


def analyze_silu_gate_fusion(
    num_tokens: int,
    d_ffn: int,
    *,
    bytes_per_elem: int = 2,
) -> KernelFusionTrafficResult:
    """Quantify HBM traffic for SwiGLU elementwise SiLU(G) * U fusion.

    - Naive Eager (3 kernels: sigmoid, mul for SiLU, mul with U):
      sigmoid (1R+1W=2) + silu_mul (2R+1W=3) + gate_mul (2R+1W=3) = 8 M d_ffn b.
    - Separate SiLU + Mul (2 kernels):
      SiLU (1R+1W=2) + Mul (2R+1W=3) = 5 M d_ffn b.
    - Fused SiLU * Gate (1 kernel):
      Read G, Read U, Write H = 3 M d_ffn b (40% traffic reduction vs 2-kernel).
    """
    _require_positive_int(num_tokens, "num_tokens")
    _require_positive_int(d_ffn, "d_ffn")
    _require_positive_int(bytes_per_elem, "bytes_per_elem")

    tensor_bytes = num_tokens * d_ffn * bytes_per_elem
    naive_bytes = 8 * tensor_bytes
    unfused_bytes = 5 * tensor_bytes
    fused_bytes = 3 * tensor_bytes

    return KernelFusionTrafficResult(
        op_name="SiLU * Gate",
        num_tokens=num_tokens,
        hidden_dim=d_ffn,
        bytes_per_elem=bytes_per_elem,
        naive_eager_bytes=naive_bytes,
        unfused_two_kernel_bytes=unfused_bytes,
        fused_bytes=fused_bytes,
        naive_launches=3,
        unfused_launches=2,
        fused_launches=1,
        saving_vs_unfused_ratio=(unfused_bytes - fused_bytes) / unfused_bytes,
        saving_vs_naive_ratio=(naive_bytes - fused_bytes) / naive_bytes,
        speedup_vs_unfused=unfused_bytes / fused_bytes,
        speedup_vs_naive=naive_bytes / fused_bytes,
    )


def fused_add_rmsnorm_reference(
    x: Sequence[Sequence[float]],
    residual: Sequence[Sequence[float]],
    gamma: Sequence[float],
    *,
    eps: float = 1e-6,
) -> tuple[list[list[float]], list[list[float]]]:
    """Reference unfused Add followed by RMSNorm returning (updated_residual, normed)."""
    if not x or len(x) != len(residual):
        raise ValueError("x and residual must be non-empty with equal row counts")
    d = len(gamma)
    if d == 0:
        raise ValueError("gamma must be non-empty")
    _require_positive_finite(eps, "eps")

    y_out: list[list[float]] = []
    z_out: list[list[float]] = []
    for x_row, r_row in zip(x, residual, strict=True):
        if len(x_row) != d or len(r_row) != d:
            raise ValueError("row length mismatch with gamma")
        y_row = [a + b for a, b in zip(x_row, r_row, strict=True)]
        mean_sq = sum(v * v for v in y_row) / d
        inv_rms = 1.0 / math.sqrt(mean_sq + eps)
        z_row = [v * inv_rms * g for v, g in zip(y_row, gamma, strict=True)]
        y_out.append(y_row)
        z_out.append(z_row)
    return y_out, z_out


def fused_add_rmsnorm_triton_model(
    x: Sequence[Sequence[float]],
    residual: Sequence[Sequence[float]],
    gamma: Sequence[float],
    *,
    block_size: int = 16,
    eps: float = 1e-6,
) -> tuple[list[list[float]], list[list[float]]]:
    """Simulate a block-level Triton fused Add + RMSNorm program over rows."""
    if not x or len(x) != len(residual):
        raise ValueError("x and residual must be non-empty with equal row counts")
    d = len(gamma)
    if d == 0:
        raise ValueError("gamma must be non-empty")
    _require_positive_int(block_size, "block_size")
    _require_positive_finite(eps, "eps")

    y_out: list[list[float]] = []
    z_out: list[list[float]] = []
    for x_row, r_row in zip(x, residual, strict=True):
        if len(x_row) != d or len(r_row) != d:
            raise ValueError("row length mismatch with gamma")
        # Pass 1 in on-chip registers/SRAM: fuse add + partial sum-of-squares per block
        y_row = [0.0] * d
        sq_sum = 0.0
        for start in range(0, d, block_size):
            end = min(d, start + block_size)
            for idx in range(start, end):
                val = x_row[idx] + r_row[idx]
                y_row[idx] = val
                sq_sum += val * val
        inv_rms = 1.0 / math.sqrt(sq_sum / d + eps)
        # Pass 2 from on-chip buffer: normalize and scale by gamma
        z_row = [0.0] * d
        for start in range(0, d, block_size):
            end = min(d, start + block_size)
            for idx in range(start, end):
                z_row[idx] = y_row[idx] * inv_rms * gamma[idx]
        y_out.append(y_row)
        z_out.append(z_row)
    return y_out, z_out


def select_cuda_graph_bucket(batch_size: int, buckets: Sequence[int]) -> tuple[int, float]:
    """Pick smallest captured CUDA Graph bucket >= batch_size and return (bucket, pad_ratio)."""
    _require_positive_int(batch_size, "batch_size")
    if not buckets:
        raise ValueError("buckets must be non-empty")
    for b in buckets:
        _require_positive_int(b, "bucket")
    sorted_buckets = sorted(buckets)
    for b in sorted_buckets:
        if b >= batch_size:
            return b, (b - batch_size) / b
    raise ValueError(
        f"batch_size {batch_size} exceeds largest captured bucket {sorted_buckets[-1]}"
    )


def main() -> None:
    """Print reproducible M2 tables and numerical verification summaries."""
    print("=== Chapter 6: Static Batching Padding Bubbles ===")
    for name, lens in (
        ("Extreme (B=4)", (16, 32, 64, 1024)),
        ("Moderate (B=4)", (64, 128, 256, 512)),
        ("Mild (B=4)", (200, 250, 300, 400)),
        ("Uniform (B=4)", (512, 512, 512, 512)),
    ):
        st = static_batch_bubble(lens)
        print(
            f"{name:15s}: max={st.max_len:4d}, valid={st.valid_tokens:4d}, "
            f"slots={st.total_slots:4d}, bubble={st.bubble_ratio:6.2%}"
        )

    st_tl = simulate_static_batching(DEFAULT_TIMELINE_WORKLOAD, num_slots=3)
    ct_tl = simulate_continuous_batching(DEFAULT_TIMELINE_WORKLOAD, num_slots=3)
    print(
        f"Timeline Static    : steps={st_tl.total_steps}, bubble={st_tl.bubble_slots}/"
        f"{st_tl.total_slot_steps} ({st_tl.bubble_ratio:.2%}), "
        f"avg_done={st_tl.avg_completion_step:.2f}"
    )
    print(
        f"Timeline Continuous: steps={ct_tl.total_steps}, bubble={ct_tl.bubble_slots}/"
        f"{ct_tl.total_slot_steps} ({ct_tl.bubble_ratio:.2%}), "
        f"avg_done={ct_tl.avg_completion_step:.2f}"
    )

    print("\n=== Chapter 6: Swap-out vs Recomputation (H100 SXM5) ===")
    for model, s_len, pcie, dma in (
        (m1_sim.QWEN25_7B, 4096, 40.0, 0.0),
        (m1_sim.QWEN25_7B, 4096, 2.0, 20.0),
        (m1_sim.LLAMA3_70B_MHA_COUNTERFACTUAL, 2048, 12.0, 0.0),
        (m1_sim.LLAMA3_70B_MHA_COUNTERFACTUAL, 2048, 40.0, 0.0),
    ):
        res = compare_preemption_swap_vs_recompute(
            model, m1_sim.H100_SXM5, s_len, pcie_eff_gbs=pcie, dma_launch_us_per_block=dma
        )
        print(
            f"{model.name:28s} S={s_len:4d} PCIe={pcie:4.1f}GB/s dma={dma:4.1f}us: "
            f"swap={res.swap_roundtrip_ms:6.2f}ms vs recomp={res.recompute_ms:6.2f}ms "
            f"-> {res.faster_strategy}"
        )

    cp = analyze_chunked_prefill(
        m1_sim.QWEN25_7B,
        m1_sim.H100_SXM5,
        prompt_len=4096,
        chunk_size=512,
        num_decode_reqs=16,
        decode_ctx_len=2048,
    )
    print(
        f"\nChunked Prefill (7B, H100, S=4096, C=512, B_dec=16): "
        f"dec_only={cp.decode_only_itl_ms:.2f}ms, "
        f"mono_stall={cp.monolithic_prefill_stall_ms:.2f}ms, "
        f"chunk_itl={cp.chunked_step_itl_ms:.2f}ms, chunk_ttft={cp.chunked_ttft_ms:.2f}ms, "
        f"kv_amp={cp.kv_reread_amplification:.1f}x"
    )

    print("\n=== Chapter 7: PagedAttention Fragmentation & CoW ===")
    sample_lens = (180, 240, 310, 520)
    for bsz in (16, 32, 64, 512):
        frag = analyze_paged_fragmentation(sample_lens, max_seq_len=4096, block_size=bsz)
        print(
            f"B={bsz:3d}: static_waste={frag.static_waste_ratio:.2%}, "
            f"paged_waste={frag.paged_waste_ratio:.2%}, "
            f"head_block_bytes={frag.coalesced_kv_bytes_per_head_block}B"
        )
    cow = analyze_cow_parallel_sampling(prompt_len=2048, gen_len=256, num_samples=4, block_size=16)
    print(
        f"CoW (n=4, P=2048, G=256, B=16): naive={cow.naive_blocks} blocks, "
        f"cow={cow.cow_blocks} blocks, saved={cow.memory_reduction_ratio:.2%}"
    )

    print("\n=== Chapter 8: Online Softmax, FlashAttention & FlashDecoding ===")
    probs, trace = online_softmax_1d_trace((1.0, 3.0, 2.0, 4.0), block_size=2)
    for stp in trace:
        print(
            f"Tile {stp.tile_index}: vals={stp.tile_values}, m_tile={stp.tile_max}, "
            f"m_new={stp.new_max}, alpha={stp.rescale_factor:.6f}, l_new={stp.new_denom:.6f}"
        )
    print("Online Softmax probs:", [round(p, 6) for p in probs])

    err_full, err_causal, err_fd = verify_flash_attention_equivalence()
    print(
        f"Equivalence max_abs_err -> full={err_full:.3e}, causal={err_causal:.3e}, "
        f"flash_decoding={err_fd:.3e}"
    )

    for s_len in (1024, 4096, 16384, 32768):
        io = attention_hbm_io_comparison(s_len, num_q_heads=64, head_dim=128, block_r=128)
        print(
            f"Attn IO (H=64, d=128, S={s_len:5d}): std={io.standard_hbm_bytes / GB:7.2f} GB, "
            f"flash={io.flash_hbm_bytes / GB:6.2f} GB, ratio={io.io_reduction_factor:5.2f}x, "
            f"single_SxS={io.standard_score_matrix_gib:6.2f} GiB"
        )

    fd_gqa = analyze_flash_decoding_parallelism(
        batch_size=1, num_heads_parallel=8, num_sms=132, num_splits=32
    )
    print(
        f"FlashDecoding SM util (B=1, H_kv=8, 132 SMs, splits=32): "
        f"FA={fd_gqa.fa_sm_utilization:.1%} -> FD={fd_gqa.fd_sm_utilization:.1%}"
    )

    print("\n=== Chapter 9: CPU Launch Wall & Kernel Fusion ===")
    wall = analyze_cpu_launch_wall()
    print(
        f"Launch Wall (260 kernels): gpu_busy={wall.gpu_busy_ms:.2f}ms, "
        f"eager={wall.eager_step_ms:.2f}ms, graph={wall.cuda_graph_step_ms:.2f}ms, "
        f"speedup={wall.speedup:.2f}x, eager_idle={wall.eager_gpu_idle_ratio:.1%}"
    )
    f_rms = analyze_add_rmsnorm_fusion(num_tokens=64, hidden_dim=8192)
    f_silu = analyze_silu_gate_fusion(num_tokens=64, d_ffn=28672)
    print(
        f"Add+RMSNorm (M=64, d=8192): naive={f_rms.naive_eager_bytes / MIB:.2f} MiB, "
        f"2-kern={f_rms.unfused_two_kernel_bytes / MIB:.2f} MiB, "
        f"fused={f_rms.fused_bytes / MIB:.2f} MiB "
        f"(save vs 2k={f_rms.saving_vs_unfused_ratio:.1%}, "
        f"vs naive={f_rms.saving_vs_naive_ratio:.1%})"
    )
    print(
        f"SiLU*Gate (M=64, d_ffn=28672): naive={f_silu.naive_eager_bytes / MIB:.2f} MiB, "
        f"2-kern={f_silu.unfused_two_kernel_bytes / MIB:.2f} MiB, "
        f"fused={f_silu.fused_bytes / MIB:.2f} MiB "
        f"(save vs 2k={f_silu.saving_vs_unfused_ratio:.1%}, "
        f"vs naive={f_silu.saving_vs_naive_ratio:.1%})"
    )


if __name__ == "__main__":
    main()
