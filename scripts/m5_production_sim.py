"""Reproducible numerical verifications, discrete simulations, and analytical models for M5.

Covers Part 4 (Chapters 20-23):
  - Chapter 20: FSM Logits Masking, XGrammar context-independent/dependent token splitting,
    bitmask compression, CPU/GPU asynchronous overlap, and Jump-Forward Decoding.
  - Chapter 21: VLM visual tiling & EPD disaggregation interference accounting, Long CoT
    tidal KV cache memory discrete simulation, and Best-of-N / MCTS PagedAttention sharing.
  - Chapter 22: Stateless Round-Robin 1/N cache miss law, multi-replica cluster routing
    discrete simulation (Round-Robin vs Pure Affinity vs KV-Aware Bounded Load), 3-tier
    HBM/DRAM/NVMe KV cache pool, and tidal day/night PD elastic role switching.
  - Chapter 23: Profiler bottleneck flame-graph timing anatomy, Poisson-arrival discrete
    batch-serving simulator with warmup/steady-state separation, TTFT/TPOT/Goodput Pareto
    frontier, and per-million-token inference unit economics.

All implementations use only the Python standard library and run deterministically on CPU.
"""

from __future__ import annotations

import argparse
import heapq
import math
import random
from dataclasses import dataclass

# =============================================================================
# Chapter 20: Structured Decoding (FSM, XGrammar Bitmask Split, Jump-Forward)
# =============================================================================


@dataclass(frozen=True)
class JsonFsmResult:
    """Verification metrics for lightweight JSON-schema FSM and XGrammar token split."""

    vocab_size: int
    total_states: int
    context_independent_tokens: int
    context_dependent_tokens: int
    exact_mask_match_all_states: bool
    unconstrained_valid_rate: float
    constrained_valid_rate: float
    standard_decode_steps: int
    jump_forward_steps: int
    step_reduction_ratio: float
    generated_json: str


@dataclass(frozen=True)
class BitmaskOverlapAnalysis:
    """Analytical overhead comparison for 151,936-token vocabulary bitmasking."""

    vocab_size: int
    bitmask_words_u32: int
    bitmask_bytes: int
    context_dependent_ratio: float
    naive_cpu_scan_us: float
    xgrammar_cpu_mask_us: float
    gpu_step_us: float
    serial_exposed_overhead_us: float
    async_exposed_overhead_us: float
    serial_overhead_pct: float
    async_overhead_pct: float


# A compact, deterministic BPE-like vocabulary for a tool-call JSON schema:
# {"tool":"<name>","retry":<bool>,"limit":<1..2 digits>}
# Plus nested array/object brackets to demonstrate stack-sensitive (CFG/PDA) tokens.
MINI_STRUCTURED_VOCAB: tuple[str, ...] = (
    '{"',  # 0
    "tool",  # 1
    '":"',  # 2
    "search",  # 3
    "calc",  # 4
    "fetch",  # 5
    '","',  # 6
    "retry",  # 7
    '":',  # 8
    "true",  # 9
    "false",  # 10
    ',"',  # 11
    "limit",  # 12
    "1",  # 13
    "2",  # 14
    "5",  # 15
    "0",  # 16
    "}",  # 17 (stack/context-dependent in general CFG/PDA)
    "]",  # 18 (stack/context-dependent in general CFG/PDA)
    "[",  # 19 (stack push in general CFG/PDA)
    "{",  # 20 (stack push in general CFG/PDA)
    ",",  # 21 (context-dependent separator in CFG/PDA)
    " ",  # 22
    "oops",  # 23 (invalid filler)
    "\\n",  # 24 (invalid filler)
    "null",  # 25 (invalid for schema)
    "abc",  # 26 (invalid for schema)
    "999",  # 27 (3 digits: violates 1..2 digit constraint)
)

# Deterministic finite-state transition table for exact JSON tool-call schema:
# States 0 -> 14 (14 is accepting)
_JSON_FSM_TRANSITIONS: dict[int, dict[str, int]] = {
    0: {'{"': 1},
    1: {"tool": 2},
    2: {'":"': 3},
    3: {"search": 4, "calc": 4, "fetch": 4},
    4: {'","': 5},
    5: {"retry": 6},
    6: {'":': 7},
    7: {"true": 8, "false": 8},
    8: {',"': 9},
    9: {"limit": 10},
    10: {'":': 11},
    11: {"1": 12, "2": 12, "5": 12},
    12: {"0": 13, "5": 13, "}": 14},
    13: {"}": 14},
    14: {},
}

_CONTEXT_DEPENDENT_TOKENS: frozenset[str] = frozenset({"{", "}", "[", "]", ","})


def compute_fsm_naive_bitmask(state: int, vocab: tuple[str, ...] = MINI_STRUCTURED_VOCAB) -> int:
    """Compute allowed-token bitmask by scanning every token in the vocabulary."""
    if state not in _JSON_FSM_TRANSITIONS:
        raise ValueError(f"Unknown FSM state: {state}")
    allowed = _JSON_FSM_TRANSITIONS[state]
    mask = 0
    for idx, tok in enumerate(vocab):
        if tok in allowed:
            mask |= 1 << idx
    return mask


def precompute_xgrammar_static_masks(
    vocab: tuple[str, ...] = MINI_STRUCTURED_VOCAB,
) -> tuple[dict[int, int], tuple[int, ...]]:
    """Split vocabulary into precomputed context-independent bitmasks and dynamic token IDs."""
    dynamic_ids = tuple(idx for idx, tok in enumerate(vocab) if tok in _CONTEXT_DEPENDENT_TOKENS)
    static_masks: dict[int, int] = {}
    for state, allowed in _JSON_FSM_TRANSITIONS.items():
        mask = 0
        for idx, tok in enumerate(vocab):
            if tok not in _CONTEXT_DEPENDENT_TOKENS and tok in allowed:
                mask |= 1 << idx
        static_masks[state] = mask
    return static_masks, dynamic_ids


def evaluate_xgrammar_runtime_bitmask(
    state: int,
    static_masks: dict[int, int],
    dynamic_ids: tuple[int, ...],
    vocab: tuple[str, ...] = MINI_STRUCTURED_VOCAB,
) -> int:
    """Combine precomputed static bitmask with lightweight checks on context-dependent tokens."""
    if state not in static_masks:
        raise ValueError(f"Unknown FSM state: {state}")
    mask = static_masks[state]
    allowed = _JSON_FSM_TRANSITIONS[state]
    for idx in dynamic_ids:
        if vocab[idx] in allowed:
            mask |= 1 << idx
    return mask


def masked_softmax(logits: list[float], bitmask: int) -> list[float]:
    """Apply hard grammar bitmask (disallowed -> -inf) and return normalized probabilities."""
    if not logits:
        raise ValueError("logits must be non-empty")
    valid_indices = [i for i in range(len(logits)) if (bitmask >> i) & 1]
    if not valid_indices:
        raise ValueError("bitmask allows zero valid tokens")
    max_logit = max(logits[i] for i in valid_indices)
    exps = [0.0] * len(logits)
    total = 0.0
    for i in valid_indices:
        val = math.exp(logits[i] - max_logit)
        exps[i] = val
        total += val
    return [v / total for v in exps]


def is_valid_schema_sequence(tokens: list[str]) -> bool:
    """Check whether a token sequence transitions from state 0 to accepting state 14."""
    state = 0
    for tok in tokens:
        nxt = _JSON_FSM_TRANSITIONS[state].get(tok)
        if nxt is None:
            return False
        state = nxt
    return state == 14


def verify_fsm_xgrammar_and_jump_forward(num_trials: int = 200, seed: int = 20) -> JsonFsmResult:
    """Verify exact equivalence of XGrammar split, 100% grammar validity, and Jump-Forward."""
    if num_trials <= 0:
        raise ValueError("num_trials must be positive")
    rng = random.Random(seed)
    vocab = MINI_STRUCTURED_VOCAB
    static_masks, dynamic_ids = precompute_xgrammar_static_masks(vocab)

    exact_match = all(
        compute_fsm_naive_bitmask(s, vocab)
        == evaluate_xgrammar_runtime_bitmask(s, static_masks, dynamic_ids, vocab)
        for s in _JSON_FSM_TRANSITIONS
    )

    unconstrained_valid = 0
    constrained_valid = 0
    sample_json = ""

    for trial in range(num_trials):
        # Unconstrained sampling: assign moderate bonus to valid next tokens plus noise
        u_tokens: list[str] = []
        state = 0
        for _ in range(14):
            logits = [rng.gauss(0.0, 1.0) for _ in vocab]
            if state in _JSON_FSM_TRANSITIONS:
                for tok in _JSON_FSM_TRANSITIONS[state]:
                    logits[vocab.index(tok)] += 5.4
            probs = masked_softmax(logits, (1 << len(vocab)) - 1)
            pick = _sample_from_probs(probs, rng)
            tok = vocab[pick]
            u_tokens.append(tok)
            if state in _JSON_FSM_TRANSITIONS and tok in _JSON_FSM_TRANSITIONS[state]:
                state = _JSON_FSM_TRANSITIONS[state][tok]
                if state == 14:
                    break
            else:
                state = -1
        if is_valid_schema_sequence(u_tokens):
            unconstrained_valid += 1

        # Constrained sampling via XGrammar split bitmask
        c_tokens: list[str] = []
        state = 0
        while state != 14:
            logits = [rng.gauss(0.0, 1.2) for _ in vocab]
            bitmask = evaluate_xgrammar_runtime_bitmask(state, static_masks, dynamic_ids, vocab)
            probs = masked_softmax(logits, bitmask)
            # Zero probability mass strictly outside bitmask
            for idx, p in enumerate(probs):
                if not ((bitmask >> idx) & 1):
                    assert p == 0.0
            pick = _sample_from_probs(probs, rng)
            tok = vocab[pick]
            c_tokens.append(tok)
            state = _JSON_FSM_TRANSITIONS[state][tok]
        if is_valid_schema_sequence(c_tokens):
            constrained_valid += 1
        if trial == 0:
            sample_json = "".join(c_tokens)

    # Jump-Forward Decoding step counting on a canonical 14-token JSON path:
    # {"tool":"search","retry":true,"limit":15}
    canonical_tokens = [
        '{"',
        "tool",
        '":"',
        "search",
        '","',
        "retry",
        '":',
        "true",
        ',"',
        "limit",
        '":',
        "1",
        "5",
        "}",
    ]
    assert is_valid_schema_sequence(canonical_tokens)
    std_steps = len(canonical_tokens)
    jf_steps = 0
    state = 0
    for tok in canonical_tokens:
        out_edges = _JSON_FSM_TRANSITIONS[state]
        if len(out_edges) > 1:
            # Ambiguous branch: requires an actual LLM forward pass
            jf_steps += 1
        # Single-outgoing-edge deterministic states are jumped forward without LLM decode!
        state = out_edges[tok]

    return JsonFsmResult(
        vocab_size=len(vocab),
        total_states=len(_JSON_FSM_TRANSITIONS),
        context_independent_tokens=len(vocab) - len(dynamic_ids),
        context_dependent_tokens=len(dynamic_ids),
        exact_mask_match_all_states=exact_match,
        unconstrained_valid_rate=unconstrained_valid / num_trials,
        constrained_valid_rate=constrained_valid / num_trials,
        standard_decode_steps=std_steps,
        jump_forward_steps=jf_steps,
        step_reduction_ratio=1.0 - (jf_steps / std_steps),
        generated_json=sample_json,
    )


def _sample_from_probs(probs: list[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += p
        if u <= acc:
            return idx
    return len(probs) - 1


def analyze_xgrammar_bitmask_overlap(
    vocab_size: int = 151_936,
    context_dependent_ratio: float = 0.01,
    per_token_check_ns: float = 45.0,
    bitmask_copy_apply_us: float = 12.0,
    gpu_step_us: float = 15_000.0,
) -> BitmaskOverlapAnalysis:
    """Analytical model of 151,936-token bitmask size, CPU cost, and async CPU/GPU overlap."""
    if vocab_size <= 0 or not (0.0 < context_dependent_ratio <= 1.0) or gpu_step_us <= 0.0:
        raise ValueError("Invalid parameters for bitmask overlap analysis")
    words_u32 = math.ceil(vocab_size / 32)
    bitmask_bytes = words_u32 * 4
    naive_cpu_us = (vocab_size * per_token_check_ns) / 1_000.0 + bitmask_copy_apply_us
    xgrammar_cpu_us = (
        vocab_size * context_dependent_ratio * per_token_check_ns
    ) / 1_000.0 + bitmask_copy_apply_us
    # Serial path exposes the entire CPU mask generation before GPU sampling
    serial_exposed = naive_cpu_us
    # Async overlap runs CPU mask preparation for step t+1 in parallel with GPU step t;
    # only the small GPU bitmask kernel apply (bitmask_copy_apply_us) or spillover is exposed.
    async_exposed = max(bitmask_copy_apply_us, xgrammar_cpu_us - gpu_step_us)
    return BitmaskOverlapAnalysis(
        vocab_size=vocab_size,
        bitmask_words_u32=words_u32,
        bitmask_bytes=bitmask_bytes,
        context_dependent_ratio=context_dependent_ratio,
        naive_cpu_scan_us=naive_cpu_us,
        xgrammar_cpu_mask_us=xgrammar_cpu_us,
        gpu_step_us=gpu_step_us,
        serial_exposed_overhead_us=serial_exposed,
        async_exposed_overhead_us=async_exposed,
        serial_overhead_pct=(serial_exposed / gpu_step_us) * 100.0,
        async_overhead_pct=(async_exposed / gpu_step_us) * 100.0,
    )


# =============================================================================
# Chapter 21: VLM EPD Disaggregation, Long CoT Tidal Memory, MCTS CoW Sharing
# =============================================================================


@dataclass(frozen=True)
class VlmTileProfile:
    """Visual token count and EPD interference accounting for dynamic-resolution VLM."""

    num_images: int
    tiles_per_image: int
    tokens_per_tile: int
    total_visual_tokens: int
    vit_encode_ms: float
    base_decode_itl_ms: float
    colocated_spike_itl_ms: float
    epd_isolated_itl_ms: float
    multiturn_vit_saved_ratio: float


@dataclass(frozen=True)
class CotTidalSimResult:
    """Discrete-step simulation of KV pool tidal memory under Short Chat vs Long CoT."""

    scenario_name: str
    total_steps: int
    kv_pool_capacity_tokens: int
    peak_kv_occupancy_pct: float
    mean_kv_occupancy_pct: float
    preemption_events: int
    wasted_recompute_tokens: int
    completed_requests: int
    occupancy_trace_pct: tuple[float, ...]


@dataclass(frozen=True)
class TreeSharingRow:
    """KV memory comparison for Best-of-N / MCTS parallel rollouts with PagedAttention CoW."""

    num_branches: int
    prompt_tokens: int
    shared_prefix_tokens: int
    unique_branch_tokens: int
    naive_kv_gib: float
    cow_shared_kv_gib: float
    memory_saved_pct: float


def analyze_vlm_epd_pipeline(
    num_images: int = 4,
    tiles_per_image: int = 5,
    patch_grid: int = 32,
    spatial_merge: int = 2,
    vit_ms_per_tile: float = 2.4,
    base_decode_itl_ms: float = 22.0,
    num_turns: int = 5,
) -> VlmTileProfile:
    """Compute VLM visual token expansion and Colocated vs EPD Decode ITL spike."""
    if num_images <= 0 or tiles_per_image <= 0 or patch_grid <= 0 or spatial_merge <= 0:
        raise ValueError("Image/tile dimensions must be positive")
    if patch_grid % spatial_merge != 0 or num_turns <= 0:
        raise ValueError("patch_grid must be divisible by spatial_merge and num_turns > 0")
    tokens_per_tile = (patch_grid // spatial_merge) ** 2
    total_visual_tokens = num_images * tiles_per_image * tokens_per_tile
    vit_encode_ms = num_images * tiles_per_image * vit_ms_per_tile
    # When ViT runs synchronously on the same GPU stream/engine process as Decode,
    # an arriving multimodal request injects the full ViT burst into concurrent ITL.
    colocated_spike = base_decode_itl_ms + vit_encode_ms
    # With EPD disaggregation, ViT runs on dedicated encode workers; only lightweight
    # embedding transfer (~0.73 ms over 400G RDMA for 35.0 MiB) touches Prefill, not Decode.
    epd_isolated = base_decode_itl_ms
    multiturn_saved = (num_turns - 1) / num_turns
    return VlmTileProfile(
        num_images=num_images,
        tiles_per_image=tiles_per_image,
        tokens_per_tile=tokens_per_tile,
        total_visual_tokens=total_visual_tokens,
        vit_encode_ms=vit_encode_ms,
        base_decode_itl_ms=base_decode_itl_ms,
        colocated_spike_itl_ms=colocated_spike,
        epd_isolated_itl_ms=epd_isolated,
        multiturn_vit_saved_ratio=multiturn_saved,
    )


def simulate_cot_tidal_memory(
    scenario: str,
    *,
    kv_pool_capacity_tokens: int = 65_536,
    total_steps: int = 120,
    tokens_per_step_granularity: int = 128,
    seed: int = 21,
) -> CotTidalSimResult:
    """Simulate KV cache tidal surges under short-chat vs Long CoT reasoning workloads.

    Each simulation step represents `tokens_per_step_granularity` decode iterations so that
    multi-thousand-token reasoning chains unfold cleanly across 120 macro-steps.
    Scenarios:
      - 'short_chat': short prompts (256-512), short outputs (128-512), steady arrival.
      - 'long_cot_uncontrolled': short prompts (128-256), heavy-tailed outputs (1K-14K),
        naive admission up to 96% KV occupancy -> tidal surges & preemptions.
      - 'long_cot_budget_guarded': identical Long CoT workload with thinking-budget cap
        (8K soft cap) + 75% admission headroom watermark -> zero preemptions.
    """
    valid_scenarios = ("short_chat", "long_cot_uncontrolled", "long_cot_budget_guarded")
    if scenario not in valid_scenarios:
        raise ValueError(f"scenario must be one of {valid_scenarios}")
    if kv_pool_capacity_tokens <= 0 or total_steps <= 0 or tokens_per_step_granularity <= 0:
        raise ValueError("Capacity, steps, and granularity must be positive")

    rng = random.Random(seed)
    # Generate a shared deterministic arrival schedule for fair comparison between CoT modes
    waiting: list[tuple[int, int, int]] = []  # (prompt_len, target_out_len, current_len)
    running: list[list[int]] = []  # [prompt_len, target_out_len, current_total_len]
    preemption_events = 0
    wasted_recompute_tokens = 0
    completed = 0
    trace: list[float] = []

    admission_watermark = 0.72 if scenario == "long_cot_budget_guarded" else 0.96
    max_running_cap = 10 if scenario == "long_cot_budget_guarded" else 28
    thinking_budget_cap = 6_144 if scenario == "long_cot_budget_guarded" else 100_000

    for step in range(total_steps):
        # Burst arrivals in two tidal waves (steps 5..35 and 55..85)
        in_wave = (5 <= step <= 35) or (55 <= step <= 85)
        arrivals = 2 if (in_wave and step % 2 == 0) else (1 if step % 5 == 0 else 0)
        for _ in range(arrivals):
            if scenario == "short_chat":
                prompt_len = rng.choice([256, 384, 512])
                out_len = rng.choice([256, 384, 512, 640])
            else:
                prompt_len = rng.choice([128, 192, 256])
                # Heavy-tailed Long CoT length distribution (most 2K-4K, 35% deep 8K-14K)
                u = rng.random()
                if u < 0.35:
                    out_len = rng.choice([8_192, 10_240, 12_288, 14_336])
                elif u < 0.75:
                    out_len = rng.choice([3_072, 4_096, 5_120])
                else:
                    out_len = rng.choice([1_024, 1_536, 2_048])
                out_len = min(out_len, thinking_budget_cap)
            waiting.append((prompt_len, out_len, prompt_len))

        # Admit waiting requests if under watermark and concurrency cap
        while waiting and len(running) < max_running_cap:
            p_len, o_len, cur_len = waiting[0]
            used = sum(r[2] for r in running)
            reserve = 2_048 if scenario == "long_cot_budget_guarded" else p_len
            if used + max(cur_len, reserve) <= int(kv_pool_capacity_tokens * admission_watermark):
                waiting.pop(0)
                running.append([p_len, o_len, cur_len])
            else:
                break

        # Advance all running sequences by one macro-step
        for r in running:
            r[2] = min(r[0] + r[1], r[2] + tokens_per_step_granularity)

        # Check KV pool overflow -> LIFO preemption (recompute victim)
        while sum(r[2] for r in running) > kv_pool_capacity_tokens and running:
            victim = running.pop()  # LIFO victim
            preemption_events += 1
            wasted_recompute_tokens += victim[2]
            # Victim retains prompt + already generated tokens as its next prefill length
            waiting.insert(0, (victim[0], victim[1], victim[2]))

        # Retire finished requests
        still_running: list[list[int]] = []
        for r in running:
            if r[2] >= r[0] + r[1]:
                completed += 1
            else:
                still_running.append(r)
        running = still_running

        used_after = sum(r[2] for r in running)
        trace.append((used_after / kv_pool_capacity_tokens) * 100.0)

    return CotTidalSimResult(
        scenario_name=scenario,
        total_steps=total_steps,
        kv_pool_capacity_tokens=kv_pool_capacity_tokens,
        peak_kv_occupancy_pct=max(trace) if trace else 0.0,
        mean_kv_occupancy_pct=sum(trace) / len(trace) if trace else 0.0,
        preemption_events=preemption_events,
        wasted_recompute_tokens=wasted_recompute_tokens,
        completed_requests=completed,
        occupancy_trace_pct=tuple(trace),
    )


def analyze_mcts_cow_sharing(
    branch_counts: tuple[int, ...] = (1, 4, 8, 16, 32),
    *,
    prompt_tokens: int = 2_048,
    shared_prefix_tokens: int = 2_048,
    unique_branch_tokens: int = 1_024,
    kv_kib_per_token: float = 320.0,  # Llama-3-70B FP16
) -> list[TreeSharingRow]:
    """Quantify KV memory saved by PagedAttention CoW prefix sharing in Best-of-N / MCTS."""
    if kv_kib_per_token <= 0.0:
        raise ValueError("kv_kib_per_token must be positive")
    rows: list[TreeSharingRow] = []
    for n in branch_counts:
        if n <= 0:
            raise ValueError("branch count must be positive")
        naive_tokens = n * (prompt_tokens + shared_prefix_tokens + unique_branch_tokens)
        # With CoW tree sharing, prompt + common reasoning trunk are stored once;
        # only unique branch leaves allocate distinct physical KV blocks.
        cow_tokens = prompt_tokens + shared_prefix_tokens + n * unique_branch_tokens
        naive_gib = (naive_tokens * kv_kib_per_token) / (1024.0 * 1024.0)
        cow_gib = (cow_tokens * kv_kib_per_token) / (1024.0 * 1024.0)
        saved_pct = (1.0 - cow_gib / naive_gib) * 100.0
        rows.append(
            TreeSharingRow(
                num_branches=n,
                prompt_tokens=prompt_tokens,
                shared_prefix_tokens=shared_prefix_tokens,
                unique_branch_tokens=unique_branch_tokens,
                naive_kv_gib=naive_gib,
                cow_shared_kv_gib=cow_gib,
                memory_saved_pct=saved_pct,
            )
        )
    return rows


# =============================================================================
# Chapter 22: Cluster KV-Aware Routing, 3-Tier KV Pool, Dynamic PD Elasticity
# =============================================================================


@dataclass(frozen=True)
class RoutingSimMetrics:
    """Cluster-level prefix cache hit rate and TTFT statistics for a routing policy."""

    policy: str
    num_replicas: int
    total_requests: int
    cache_hit_rate: float
    mean_ttft_ms: float
    p99_ttft_ms: float
    max_replica_load_ratio: float


@dataclass(frozen=True)
class TieredKvSpec:
    """Latency and capacity characteristics for 3-tier KV cache storage (HBM/DRAM/NVMe)."""

    tier_name: str
    capacity_per_node_gib: float
    effective_bw_gb_s: float
    restore_4k_llama70b_ms: float
    restore_4k_deepseekv3_ms: float
    prefill_recompute_4k_ms: float
    prefill_recompute_4k_deepseekv3_ms: float
    faster_than_recompute_llama70b: bool
    faster_than_recompute_deepseekv3: bool


@dataclass(frozen=True)
class PdElasticityRow:
    """Throughput comparison of static vs dynamically rebalanced PD cluster across day/night."""

    period: str
    prompt_len: int
    output_len: int
    static_p_nodes: int
    static_d_nodes: int
    static_req_per_s: float
    elastic_p_nodes: int
    elastic_d_nodes: int
    elastic_req_per_s: float
    throughput_gain_pct: float


def stateless_rr_hit_probability(num_replicas: int, prior_visits: int = 1) -> float:
    """Analytical cache hit probability under stateless random/RR routing across N replicas."""
    if num_replicas <= 0 or prior_visits < 0:
        raise ValueError("num_replicas must be >= 1 and prior_visits >= 0")
    if prior_visits == 0:
        return 0.0
    return 1.0 - ((num_replicas - 1) / num_replicas) ** prior_visits


def simulate_cluster_routing(
    policy: str,
    *,
    num_replicas: int = 8,
    num_requests: int = 1_600,
    per_replica_arrival_rps: float = 12.5,
    shared_prefix_len: int = 4_096,
    suffix_len: int = 512,
    prefill_tok_per_ms: float = 40.0,  # 40k tok/s: 115.2 ms miss, 12.8 ms hit
    cache_capacity_prefixes: int = 18,
    bounded_load_factor: float = 1.25,
    seed: int = 22,
) -> RoutingSimMetrics:
    """Discrete-event simulation comparing Round-Robin, Pure Affinity, and KV-Aware Bounded Load.

    Models a realistic mix of:
      - 32% traffic from 2 ultra-hot shared-agent prefixes (stresses pure affinity hotspots)
      - 68% traffic from multi-turn user sessions (each session runs 3-5 turns with the same prefix,
        stressing stateless Round-Robin with the 1/N cache miss law and LRU eviction).
    Total cluster load scales proportionally with `num_replicas` (`per_replica_arrival_rps * N`).
    """
    valid_policies = ("round_robin", "pure_affinity", "kv_aware_bounded")
    if policy not in valid_policies:
        raise ValueError(f"policy must be one of {valid_policies}")
    if num_replicas <= 0 or num_requests <= 0 or per_replica_arrival_rps <= 0.0:
        raise ValueError("Invalid cluster simulation parameters")

    rng = random.Random(seed)
    total_arrival_rps = per_replica_arrival_rps * num_replicas

    # Generate realistic multi-turn session stream + hot shared-agent prefix traffic
    # Session prefixes have IDs >= 2; hot shared prefixes have IDs 0 and 1.
    # Pool of active sessions scales with num_replicas so per-replica working set stays realistic.
    active_sessions: list[list[int]] = []  # [prefix_id, remaining_turns]
    next_session_id = 2
    target_active_sessions = max(12, 8 * num_replicas)
    for _ in range(target_active_sessions):
        active_sessions.append([next_session_id, rng.randint(3, 5)])
        next_session_id += 1

    # Replica state: next_free_time_ms, LRU dict of cached prefixes (key -> last_used_idx)
    replica_free_ms = [0.0] * num_replicas
    replica_caches: list[dict[int, int]] = [{} for _ in range(num_replicas)]
    replica_counts = [0] * num_replicas

    def _primary(pid: int) -> int:
        return ((pid * 2654435761) >> 16) % num_replicas

    def _secondary(pid: int) -> int:
        return (_primary(pid) + 1) % num_replicas

    now_ms = 0.0
    hits = 0
    ttft_list: list[float] = []

    for req_idx in range(num_requests):
        now_ms += rng.expovariate(total_arrival_rps / 1000.0)
        # 32% hot shared-agent prefixes (ID 0 or 1); 68% multi-turn user sessions
        if rng.random() < 0.32:
            prefix_id = 0 if rng.random() < 0.65 else 1
        else:
            slot = rng.randrange(len(active_sessions))
            prefix_id = active_sessions[slot][0]
            active_sessions[slot][1] -= 1
            if active_sessions[slot][1] <= 0:
                active_sessions[slot] = [next_session_id, rng.randint(3, 5)]
                next_session_id += 1

        q_delays = [max(0.0, replica_free_ms[r] - now_ms) for r in range(num_replicas)]
        avg_q = sum(q_delays) / num_replicas
        prim = _primary(prefix_id)
        sec = _secondary(prefix_id)

        if policy == "round_robin":
            chosen = req_idx % num_replicas
        elif policy == "pure_affinity":
            chosen = prim
        else:
            # KV-Aware Bounded Load: joint cost = queue_delay + expected_prefill_ms
            # + overload penalty when a hot replica exceeds bounded load threshold.
            best_score = float("inf")
            chosen = 0
            hit_saving_ms = shared_prefix_len / prefill_tok_per_ms
            bound_q = max(hit_saving_ms * 0.35, avg_q * bounded_load_factor)
            for r in range(num_replicas):
                is_cached = prefix_id in replica_caches[r]
                exec_ms = (
                    (suffix_len / prefill_tok_per_ms)
                    if is_cached
                    else ((shared_prefix_len + suffix_len) / prefill_tok_per_ms)
                )
                overload_pen = 0.0
                if q_delays[r] > bound_q:
                    overload_pen = (q_delays[r] - bound_q) * 3.0
                ring_bias = -2.0 if r == prim else (-0.8 if r == sec else 0.0)
                score = q_delays[r] + exec_ms + overload_pen + ring_bias
                if score < best_score:
                    best_score = score
                    chosen = r

        cache_hit = prefix_id in replica_caches[chosen]
        if cache_hit:
            hits += 1
            prefill_ms = suffix_len / prefill_tok_per_ms
        else:
            prefill_ms = (shared_prefix_len + suffix_len) / prefill_tok_per_ms

        start_ms = max(now_ms, replica_free_ms[chosen])
        finish_ms = start_ms + prefill_ms
        replica_free_ms[chosen] = finish_ms
        replica_counts[chosen] += 1
        ttft_list.append(finish_ms - now_ms)

        # Update replica LRU prefix cache
        cache = replica_caches[chosen]
        cache[prefix_id] = req_idx
        if len(cache) > cache_capacity_prefixes:
            oldest_key = min(cache, key=lambda k: cache[k])
            del cache[oldest_key]

    ttft_sorted = sorted(ttft_list)
    p99_idx = min(len(ttft_sorted) - 1, int(0.99 * len(ttft_sorted)))
    mean_count = num_requests / num_replicas
    return RoutingSimMetrics(
        policy=policy,
        num_replicas=num_replicas,
        total_requests=num_requests,
        cache_hit_rate=hits / num_requests,
        mean_ttft_ms=sum(ttft_sorted) / len(ttft_sorted),
        p99_ttft_ms=ttft_sorted[p99_idx],
        max_replica_load_ratio=max(replica_counts) / mean_count,
    )


def analyze_tiered_kv_pool(seq_len: int = 4_096) -> list[TieredKvSpec]:
    """Analytical restore latency for 3-tier KV cache pool (HBM / DRAM / RDMA / NVMe)."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    # Llama-3-70B FP16: 320 KiB/tok -> 4096 tok = 1.25 GiB = 1.342 GB
    llama_bytes = seq_len * 320 * 1024
    # DeepSeek-V3 MLA FP16: 70,272 B/tok -> 4096 tok = 274.5 MiB = 287.8 MB
    ds_bytes = seq_len * 70_272
    # Prefill recompute of 4K tokens on 8x H100 (TP=8, effective 50% MFU ~ 3,956 TFLOPS):
    # Llama-3-70B: 2 * 4096 * 70.55e9 FLOPs = 5.78e14 FLOPs -> ~146.1 ms
    recompute_ms = (2.0 * seq_len * 70.55e9) / (8.0 * 494.5e12) * 1000.0
    # DeepSeek-V3 (37B active params) linear recompute floor on equivalent 3,956 TFLOPS -> ~76.6 ms
    recompute_ds_ms = (2.0 * seq_len * 37.0e9) / (8.0 * 494.5e12) * 1000.0

    tiers = [
        ("L1: 本地 GPU HBM3", 640.0, 3_350.0, 0.02),
        ("L2a: 宿主机 DRAM (PCIe 5.0)", 2_048.0, 50.0, 0.20),
        ("L2b: 远端节点 DRAM (400G RDMA)", 16_384.0, 45.0, 0.35),
        ("L3: 本地 NVMe SSD 阵列", 30_720.0, 7.0, 1.20),
    ]
    out: list[TieredKvSpec] = []
    for name, cap_gib, bw_gbs, fixed_ms in tiers:
        t_llama = fixed_ms + (llama_bytes / (bw_gbs * 1e9)) * 1000.0
        t_ds = fixed_ms + (ds_bytes / (bw_gbs * 1e9)) * 1000.0
        out.append(
            TieredKvSpec(
                tier_name=name,
                capacity_per_node_gib=cap_gib,
                effective_bw_gb_s=bw_gbs,
                restore_4k_llama70b_ms=t_llama,
                restore_4k_deepseekv3_ms=t_ds,
                prefill_recompute_4k_ms=recompute_ms,
                prefill_recompute_4k_deepseekv3_ms=recompute_ds_ms,
                faster_than_recompute_llama70b=t_llama < recompute_ms,
                faster_than_recompute_deepseekv3=t_ds < recompute_ds_ms,
            )
        )
    return out


def analyze_pd_elastic_role_switching(
    total_nodes: int = 16,
    prefill_tok_per_s_per_node: float = 28_000.0,
    decode_tok_per_s_per_node: float = 3_500.0,
) -> list[PdElasticityRow]:
    """Compare static 8P:8D ratio vs elastic role switching across diurnal workload shifts."""
    if total_nodes < 2:
        raise ValueError("total_nodes must be >= 2")
    static_p = total_nodes // 2
    static_d = total_nodes - static_p

    periods = [
        ("日间交互对话 (短输入/长思维链)", 1_024, 1_536),
        ("午间常规问答 (均衡负载)", 2_048, 512),
        ("夜间文档批处理 (超长输入/短摘要)", 16_384, 256),
    ]
    rows: list[PdElasticityRow] = []
    for label, s_in, s_out in periods:
        # Static throughput limited by bottleneck pool: min(P*cap_P/s_in, D*cap_D/s_out)
        static_rps = min(
            static_p * prefill_tok_per_s_per_node / s_in,
            static_d * decode_tok_per_s_per_node / s_out,
        )
        # Optimal integer split (p_opt, total_nodes - p_opt) maximizing min throughput
        best_rps = -1.0
        best_p = 1
        for p_cnt in range(1, total_nodes):
            d_cnt = total_nodes - p_cnt
            rps = min(
                p_cnt * prefill_tok_per_s_per_node / s_in,
                d_cnt * decode_tok_per_s_per_node / s_out,
            )
            if rps > best_rps:
                best_rps = rps
                best_p = p_cnt
        gain = ((best_rps / static_rps) - 1.0) * 100.0
        rows.append(
            PdElasticityRow(
                period=label,
                prompt_len=s_in,
                output_len=s_out,
                static_p_nodes=static_p,
                static_d_nodes=static_d,
                static_req_per_s=static_rps,
                elastic_p_nodes=best_p,
                elastic_d_nodes=total_nodes - best_p,
                elastic_req_per_s=best_rps,
                throughput_gain_pct=gain,
            )
        )
    return rows


# =============================================================================
# Chapter 23: Profiling Anatomy, Poisson SLA/Goodput Pareto & Unit Economics
# =============================================================================


@dataclass(frozen=True)
class ProfilerBottleneckTrack:
    """Breakdown of a single 10 ms profiler window across four bottleneck signatures."""

    track_name: str
    bottleneck_type: str
    gpu_compute_pct: float
    hbm_memory_pct: float
    comm_wait_pct: float
    cpu_idle_bubble_pct: float


@dataclass(frozen=True)
class GoodputOperatingPoint:
    """Steady-state SLA latency and Goodput operating point from Poisson discrete simulation."""

    config_name: str
    arrival_rate_rps: float
    steady_requests: int
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    sla_pass_rate: float
    raw_output_tok_per_s: float
    goodput_rps: float
    goodput_output_tok_per_s: float


@dataclass(frozen=True)
class TokenEconomicsResult:
    """Break-even per-million input/output token cost model for an 8x H100 inference node."""

    hourly_node_cost_usd: float
    effective_utilization: float
    effective_input_tok_per_s: float
    effective_output_tok_per_s: float
    cost_per_1m_input_usd: float
    cost_per_1m_output_usd: float
    blended_cost_per_1m_usd: float
    output_to_input_cost_ratio: float


def get_profiler_bottleneck_tracks() -> list[ProfilerBottleneckTrack]:
    """Return canonical Nsight Systems / PyTorch Profiler timeline breakdowns."""
    return [
        ProfilerBottleneckTrack(
            track_name="1. CPU 发射墙 (Eager 小批)",
            bottleneck_type="Host Launch Bound",
            gpu_compute_pct=12.0,
            hbm_memory_pct=18.0,
            comm_wait_pct=4.0,
            cpu_idle_bubble_pct=66.0,
        ),
        ProfilerBottleneckTrack(
            track_name="2. 健康 Decode (CUDA Graph)",
            bottleneck_type="HBM Bandwidth Bound",
            gpu_compute_pct=18.0,
            hbm_memory_pct=74.0,
            comm_wait_pct=5.0,
            cpu_idle_bubble_pct=3.0,
        ),
        ProfilerBottleneckTrack(
            track_name="3. 通信墙 (跨机 PCIe TP)",
            bottleneck_type="NCCL Comm Bound",
            gpu_compute_pct=14.0,
            hbm_memory_pct=20.0,
            comm_wait_pct=58.0,
            cpu_idle_bubble_pct=8.0,
        ),
        ProfilerBottleneckTrack(
            track_name="4. 健康 Prefill (大块 GEMM)",
            bottleneck_type="Tensor Core Compute Bound",
            gpu_compute_pct=78.0,
            hbm_memory_pct=12.0,
            comm_wait_pct=6.0,
            cpu_idle_bubble_pct=4.0,
        ),
    ]


def simulate_poisson_sla_goodput(
    config_name: str,
    arrival_rate_rps: float,
    *,
    num_requests: int = 500,
    warmup_requests: int = 80,
    ttft_sla_ms: float = 500.0,
    tpot_sla_ms: float = 50.0,
    seed: int = 23,
) -> GoodputOperatingPoint:
    """Discrete-event Poisson serving simulator separating warmup and steady-state SLA metrics.

    Models three serving configurations on an equivalent 8-GPU budget:
      - 'colocated_no_chunk': naive continuous batching without chunking (long prefill stalls ITL)
      - 'colocated_chunk512': chunked prefill (token budget=512) balancing TTFT and TPOT
      - 'pd_disaggregated': dedicated Prefill + Decode pools decoupling TTFT from TPOT
    """
    valid_configs = ("colocated_no_chunk", "colocated_chunk512", "pd_disaggregated")
    if config_name not in valid_configs:
        raise ValueError(f"config_name must be one of {valid_configs}")
    if arrival_rate_rps <= 0.0 or num_requests <= warmup_requests:
        raise ValueError("Invalid arrival rate or warmup count")

    rng = random.Random(seed)
    # Generate identical Poisson arrival stream & bimodal prompt/output lengths across configs
    arrivals: list[tuple[float, int, int]] = []
    t_ms = 0.0
    for _ in range(num_requests):
        t_ms += rng.expovariate(arrival_rate_rps / 1000.0)
        # Bimodal prompt lengths: 75% medium (512-1024), 25% long (3072-4096)
        p_len = rng.choice([3_072, 4_096]) if rng.random() < 0.25 else rng.choice([512, 768, 1_024])
        o_len = rng.choice([128, 192, 256, 320])
        arrivals.append((t_ms, p_len, o_len))

    # Analytical-discrete event model capturing queue contention & phase interference:
    # We track active decoding requests via a min-heap of completion times (ms).
    ttfts: list[float] = []
    tpots: list[float] = []
    steady_out_tokens = 0
    steady_start_ms = arrivals[warmup_requests][0]
    steady_end_ms = steady_start_ms

    # Capacity parameters for an equivalent compute/memory cluster unit
    if config_name == "colocated_no_chunk":
        prefill_rate_tok_ms = 24.0  # shared GPU prefill speed
        base_step_ms = 14.0
        batch_slope_ms = 0.72
        prefill_itl_penalty = 0.52  # unchunked prefill directly stalls concurrent decode ITL
    elif config_name == "colocated_chunk512":
        prefill_rate_tok_ms = 21.0  # slight chunk overhead (~12%)
        base_step_ms = 15.0
        batch_slope_ms = 0.65
        prefill_itl_penalty = 0.14  # chunking bounds decode ITL interference sharply
    else:
        # PD disaggregated: dedicated P pool (faster TTFT queue isolation) & dedicated D pool
        prefill_rate_tok_ms = 19.5
        base_step_ms = 15.5
        batch_slope_ms = 0.44
        prefill_itl_penalty = 0.0  # physical isolation eliminates P->D ITL spikes

    prefill_free_ms = 0.0
    # Min-heap of active decode finish timestamps
    active_decode_ends: list[float] = []

    for idx, (arr_ms, p_len, o_len) in enumerate(arrivals):
        while active_decode_ends and active_decode_ends[0] <= arr_ms:
            heapq.heappop(active_decode_ends)

        # Prefill queue + service time
        p_service_ms = p_len / prefill_rate_tok_ms
        # In colocated mode, heavy concurrent decode steals HBM BW & slows prefill slightly
        if config_name != "pd_disaggregated":
            decode_drag = 1.0 + 0.012 * len(active_decode_ends)
            p_service_ms *= decode_drag
        p_start = max(arr_ms, prefill_free_ms)
        p_end = p_start + p_service_ms
        prefill_free_ms = p_end
        ttft = p_end - arr_ms

        # Estimate concurrent batch size at decode entry
        while active_decode_ends and active_decode_ends[0] <= p_end:
            heapq.heappop(active_decode_ends)
        conc = len(active_decode_ends) + 1

        # Compute per-output-token time (TPOT) under batch concurrency + colocated prefill stalls
        tpot = base_step_ms + batch_slope_ms * conc
        if prefill_itl_penalty > 0.0:
            # Expected prefill arrival rate colliding with this decode window
            # Larger prompts at higher arrival rate cause more frequent ITL interruptions
            avg_p_ms = 1_536.0 / prefill_rate_tok_ms
            collision_util = min(0.95, (arrival_rate_rps / 1000.0) * avg_p_ms)
            # Without chunking, long 4K prefills (~170 ms) inject large ITL spikes
            burst_factor = 1.0 + 0.35 * (p_len / 4_096.0)
            tpot += prefill_itl_penalty * collision_util * avg_p_ms * burst_factor

        decode_dur_ms = tpot * max(1, o_len - 1)
        finish_ms = p_end + decode_dur_ms
        heapq.heappush(active_decode_ends, finish_ms)

        if idx >= warmup_requests:
            ttfts.append(ttft)
            tpots.append(tpot)
            steady_out_tokens += o_len
            steady_end_ms = max(steady_end_ms, arr_ms)

    steady_n = len(ttfts)
    ttft_sorted = sorted(ttfts)
    tpot_sorted = sorted(tpots)
    p50_i = steady_n // 2
    p99_i = min(steady_n - 1, int(0.99 * steady_n))

    passed = sum(
        1 for t1, t2 in zip(ttfts, tpots, strict=True) if t1 <= ttft_sla_ms and t2 <= tpot_sla_ms
    )
    sla_rate = passed / steady_n
    window_s = max(1e-6, (steady_end_ms - steady_start_ms) / 1000.0)
    effective_rps = steady_n / window_s
    raw_out_tps = steady_out_tokens / window_s

    return GoodputOperatingPoint(
        config_name=config_name,
        arrival_rate_rps=arrival_rate_rps,
        steady_requests=steady_n,
        ttft_p50_ms=ttft_sorted[p50_i],
        ttft_p99_ms=ttft_sorted[p99_i],
        tpot_p50_ms=tpot_sorted[p50_i],
        tpot_p99_ms=tpot_sorted[p99_i],
        sla_pass_rate=sla_rate,
        raw_output_tok_per_s=raw_out_tps,
        goodput_rps=effective_rps * sla_rate,
        goodput_output_tok_per_s=raw_out_tps * sla_rate,
    )


def sweep_goodput_pareto(
    rates: tuple[float, ...] = (1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5),
    *,
    ttft_sla_ms: float = 500.0,
    tpot_sla_ms: float = 50.0,
) -> dict[str, list[GoodputOperatingPoint]]:
    """Sweep arrival rates across all three serving architectures to trace Pareto curves."""
    results: dict[str, list[GoodputOperatingPoint]] = {}
    for cfg in ("colocated_no_chunk", "colocated_chunk512", "pd_disaggregated"):
        results[cfg] = [
            simulate_poisson_sla_goodput(
                cfg,
                r,
                ttft_sla_ms=ttft_sla_ms,
                tpot_sla_ms=tpot_sla_ms,
                seed=23,
            )
            for r in rates
        ]
    return results


def calculate_inference_token_economics(
    *,
    node_capex_usd: float = 300_000.0,
    amortization_years: float = 3.0,
    node_power_kw: float = 10.2,
    pue: float = 1.35,
    electricity_usd_per_kwh: float = 0.12,
    hosting_opex_usd_per_hr: float = 2.50,
    effective_utilization: float = 0.55,
    peak_input_tok_per_s: float = 24_000.0,
    peak_output_tok_per_s: float = 4_800.0,
    prefill_resource_share: float = 0.55,
) -> TokenEconomicsResult:
    """Analytical unit-economics model for $/1M input and $/1M output tokens on an 8x H100 node."""
    if not (0.0 < effective_utilization <= 1.0) or not (0.0 < prefill_resource_share < 1.0):
        raise ValueError("utilization and prefill_resource_share must be in (0, 1)")
    if amortization_years <= 0.0 or peak_input_tok_per_s <= 0.0 or peak_output_tok_per_s <= 0.0:
        raise ValueError("Amortization years and peak token rates must be positive")
    if (
        node_capex_usd < 0.0
        or node_power_kw < 0.0
        or pue <= 0.0
        or electricity_usd_per_kwh < 0.0
        or hosting_opex_usd_per_hr < 0.0
    ):
        raise ValueError("Hardware, power, PUE, and hosting cost inputs must be non-negative")

    hours_total = amortization_years * 365.0 * 24.0
    capex_per_hr = node_capex_usd / hours_total
    power_per_hr = node_power_kw * pue * electricity_usd_per_kwh
    hourly_cost = capex_per_hr + power_per_hr + hosting_opex_usd_per_hr

    # Allocate node cost across Prefill (compute-bound input) vs Decode (bandwidth-bound output)
    eff_in_tps = peak_input_tok_per_s * effective_utilization
    eff_out_tps = peak_output_tok_per_s * effective_utilization

    in_tokens_per_hr = eff_in_tps * 3_600.0
    out_tokens_per_hr = eff_out_tps * 3_600.0

    in_cost_hr = hourly_cost * prefill_resource_share
    out_cost_hr = hourly_cost * (1.0 - prefill_resource_share)

    cost_1m_in = (in_cost_hr / in_tokens_per_hr) * 1_000_000.0
    cost_1m_out = (out_cost_hr / out_tokens_per_hr) * 1_000_000.0
    blended_1m = (hourly_cost / (in_tokens_per_hr + out_tokens_per_hr)) * 1_000_000.0

    return TokenEconomicsResult(
        hourly_node_cost_usd=hourly_cost,
        effective_utilization=effective_utilization,
        effective_input_tok_per_s=eff_in_tps,
        effective_output_tok_per_s=eff_out_tps,
        cost_per_1m_input_usd=cost_1m_in,
        cost_per_1m_output_usd=cost_1m_out,
        blended_cost_per_1m_usd=blended_1m,
        output_to_input_cost_ratio=cost_1m_out / cost_1m_in,
    )


def main() -> int:
    """Print reproducible quantitative summary tables for Chapters 20-23."""
    parser = argparse.ArgumentParser(description="Run M5 (Chapters 20-23) simulations and models.")
    parser.parse_args()

    print("=== Chapter 20: FSM, XGrammar Split & Jump-Forward ===")
    fsm = verify_fsm_xgrammar_and_jump_forward()
    print(
        f"  Vocab={fsm.vocab_size} (static={fsm.context_independent_tokens}, "
        f"dynamic={fsm.context_dependent_tokens}) | exact_match={fsm.exact_mask_match_all_states}"
    )
    print(
        f"  Valid Rate: unconstrained={fsm.unconstrained_valid_rate:.1%} vs "
        f"constrained={fsm.constrained_valid_rate:.1%}"
    )
    print(
        f"  Jump-Forward: {fsm.standard_decode_steps} -> {fsm.jump_forward_steps} steps "
        f"(saved {fsm.step_reduction_ratio:.1%}) | sample={fsm.generated_json}"
    )
    bm = analyze_xgrammar_bitmask_overlap()
    print(
        f"  151,936 Vocab Bitmask: {bm.bitmask_words_u32} u32 words "
        f"({bm.bitmask_bytes / 1024:.2f} KiB)"
    )
    print(
        f"  Naive CPU scan={bm.naive_cpu_scan_us:.1f} us "
        f"({bm.serial_overhead_pct:.2f}% of 15ms step) "
        f"vs XGrammar CPU={bm.xgrammar_cpu_mask_us:.1f} us | "
        f"Async exposed={bm.async_exposed_overhead_us:.1f} us ({bm.async_overhead_pct:.3f}%)"
    )

    print("\n=== Chapter 21: VLM EPD & Long CoT Tidal Memory ===")
    vlm = analyze_vlm_epd_pipeline()
    print(
        f"  VLM (4 img x 5 tiles x {vlm.tokens_per_tile} tok) = "
        f"{vlm.total_visual_tokens} visual tok | "
        f"ViT={vlm.vit_encode_ms:.1f} ms | Colocated ITL spike={vlm.colocated_spike_itl_ms:.1f} ms "
        f"vs EPD={vlm.epd_isolated_itl_ms:.1f} ms | "
        f"5-turn cache save={vlm.multiturn_vit_saved_ratio:.0%}"
    )
    for sc in ("short_chat", "long_cot_uncontrolled", "long_cot_budget_guarded"):
        res = simulate_cot_tidal_memory(sc)
        print(
            f"  {sc:24s} | peak={res.peak_kv_occupancy_pct:5.1f}% | "
            f"mean={res.mean_kv_occupancy_pct:5.1f}% | preempts={res.preemption_events:2d} | "
            f"wasted_tok={res.wasted_recompute_tokens:6d} | done={res.completed_requests:2d}"
        )
    for row in analyze_mcts_cow_sharing():
        print(
            f"  MCTS N={row.num_branches:2d} | Naive={row.naive_kv_gib:6.2f} GiB | "
            f"CoW={row.cow_shared_kv_gib:5.2f} GiB | Saved={row.memory_saved_pct:5.1f}%"
        )

    print("\n=== Chapter 22: Cluster KV-Aware Routing & Tiered Pool ===")
    for n in (1, 2, 4, 8, 16, 32):
        rr = simulate_cluster_routing("round_robin", num_replicas=n)
        pa = simulate_cluster_routing("pure_affinity", num_replicas=n)
        kv = simulate_cluster_routing("kv_aware_bounded", num_replicas=n)
        print(
            f"  N={n:2d} | RR hit={rr.cache_hit_rate:5.1%} (P99={rr.p99_ttft_ms:6.1f}ms) | "
            f"Affinity hit={pa.cache_hit_rate:5.1%} (P99={pa.p99_ttft_ms:6.1f}ms) | "
            f"KV-Bounded hit={kv.cache_hit_rate:5.1%} (P99={kv.p99_ttft_ms:6.1f}ms)"
        )
    for tier in analyze_tiered_kv_pool():
        print(
            f"  {tier.tier_name:30s} | cap={tier.capacity_per_node_gib:7.0f} GiB | "
            f"BW={tier.effective_bw_gb_s:6.1f} GB/s | "
            f"70B 4K={tier.restore_4k_llama70b_ms:6.2f} ms "
            f"(Recomp={tier.prefill_recompute_4k_ms:.1f} ms) | "
            f"V3 4K={tier.restore_4k_deepseekv3_ms:5.2f} ms "
            f"(Recomp={tier.prefill_recompute_4k_deepseekv3_ms:.1f} ms)"
        )
    for erow in analyze_pd_elastic_role_switching():
        print(
            f"  {erow.period:22s} | Static 8P:8D={erow.static_req_per_s:5.2f} rps | "
            f"Elastic {erow.elastic_p_nodes}P:{erow.elastic_d_nodes}D="
            f"{erow.elastic_req_per_s:5.2f} rps (+{erow.throughput_gain_pct:.1f}%)"
        )

    print("\n=== Chapter 23: Poisson SLA/Goodput Pareto & Unit Economics ===")
    pareto = sweep_goodput_pareto()
    for cfg, pts in pareto.items():
        best = max(pts, key=lambda p: p.goodput_output_tok_per_s)
        print(
            f"  {cfg:20s} | Peak Goodput={best.goodput_output_tok_per_s:7.1f} tok/s "
            f"@ lam={best.arrival_rate_rps:4.1f} rps (SLA={best.sla_pass_rate:5.1%}, "
            f"TTFT99={best.ttft_p99_ms:5.1f}ms, TPOT99={best.tpot_p99_ms:4.1f}ms)"
        )
    for util in (0.30, 0.55, 0.80):
        ec = calculate_inference_token_economics(effective_utilization=util)
        print(
            f"  Util={util:.0%} | Node=${ec.hourly_node_cost_usd:.2f}/hr | "
            f"In=${ec.cost_per_1m_input_usd:.3f}/1M | Out=${ec.cost_per_1m_output_usd:.3f}/1M | "
            f"Ratio={ec.output_to_input_cost_ratio:.1f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
