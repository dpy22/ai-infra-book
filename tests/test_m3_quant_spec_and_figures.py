"""Tests for Chapters 10-13 quantization, speculative decoding, Mini-vLLM, and M3 SVGs."""

from __future__ import annotations

import importlib.util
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


m3_sim = _load_script("m3_quant_spec_sim")
mini_vllm = _load_script("mini_vllm_demo")
fig_gen = _load_script("generate_m3_figures")


# =============================================================================
# Chapter 10 Tests: Outliers, Group-wise, GPTQ Hessian & AWQ
# =============================================================================


def test_int4_normal_outlier_collapse_and_groupwise_isolation() -> None:
    w_norm = (-1.2, -0.4, 0.0, 0.8, 1.6)
    w_out = (-1.2, -0.4, 0.0, 0.8, 64.0)

    r_norm = m3_sim.quantize_sym_int(w_norm, bits=4)
    assert r_norm.scale == pytest.approx(1.6 / 7.0)
    assert r_norm.quantized == (-5, -2, 0, 4, 7)
    assert r_norm.max_abs_error == pytest.approx(0.1142857, abs=1e-5)

    r_out = m3_sim.quantize_sym_int(w_out, bits=4)
    assert r_out.scale == pytest.approx(64.0 / 7.0)
    assert r_out.quantized == (0, 0, 0, 0, 7)
    assert r_out.max_abs_error == pytest.approx(1.2)

    r_grp = m3_sim.quantize_groupwise_sym_int(w_out, group_size=4, bits=4)
    assert r_grp.quantized == (-7, -2, 0, 5, 7)
    assert r_grp.scales[0] == pytest.approx(1.2 / 7.0)
    assert r_grp.scales[1] == pytest.approx(64.0 / 7.0)
    assert r_grp.max_abs_error < 0.06

    # Asymmetric INT4 spans [0, 15] and accurately handles shifted positive-only vectors
    r_asym = m3_sim.quantize_asym_int((1.0, 1.5, 2.0, 2.5), bits=4)
    assert r_asym.max_abs_error < 0.06
    assert m3_sim.effective_bits_per_weight(4, 128, 16, 4) == pytest.approx(4.15625)


def test_gptq_cholesky_matches_explicit_inverse_and_beats_rtn() -> None:
    # 3-column hand-workable correlated micro-example
    x_micro3 = [
        [1.0, 1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 0.8, 0.5],
        [-1.0, -0.8, -0.5],
        [0.5, 0.5, 1.0],
        [-0.5, -0.5, -1.0],
    ]
    g3_chol = m3_sim.gptq_quantize_row(
        (0.35, 0.35, 0.70), x_micro3, bits=4, damp_ratio=0.01, use_cholesky=True
    )
    g3_inv = m3_sim.gptq_quantize_row(
        (0.35, 0.35, 0.70), x_micro3, bits=4, damp_ratio=0.01, use_cholesky=False
    )
    assert g3_chol.quantized == g3_inv.quantized == (4, 3, 7)
    assert g3_chol.gptq_output_mse == pytest.approx(g3_inv.gptq_output_mse, abs=1e-12)
    assert g3_chol.mse_reduction_ratio > 200.0

    # 16-column correlated calibration benchmark
    rng = random.Random(42)
    x_cal16 = [
        [
            sum(lat[k] * ((j + k + 1) % 5 - 2) for k in range(4)) + rng.gauss(0.0, 0.25)
            for j in range(16)
        ]
        for lat in ([rng.gauss(0.0, 1.5) for _ in range(4)] for _ in range(128))
    ]
    w16 = [rng.uniform(-0.8, 0.8) for _ in range(16)]
    r_chol = m3_sim.gptq_quantize_row(w16, x_cal16, bits=4, damp_ratio=0.01, use_cholesky=True)
    r_inv = m3_sim.gptq_quantize_row(w16, x_cal16, bits=4, damp_ratio=0.01, use_cholesky=False)
    assert r_chol.quantized == r_inv.quantized
    assert r_chol.gptq_output_mse == pytest.approx(r_inv.gptq_output_mse, abs=1e-12)
    assert r_chol.mse_reduction_ratio > 10.0


def test_awq_693x_micro_experiment_and_w4a16_bandwidth() -> None:
    awq = m3_sim.run_awq_micro_experiment()
    assert awq.y_true == pytest.approx(6.45)
    assert awq.y_naive == pytest.approx(7.17142857, abs=1e-5)
    assert awq.err_naive == pytest.approx(0.72142857, abs=1e-5)
    assert awq.err_awq == pytest.approx(0.10403, abs=1e-4)
    assert awq.improvement_factor == pytest.approx(6.93, abs=0.02)

    w4 = m3_sim.analyze_w4a16_memory_and_floor("Llama-3-70B", 70.55, 3350.0)
    assert w4.fp16_weight_gb == pytest.approx(141.10)
    assert w4.w4a16_weight_gb == pytest.approx(36.65, abs=0.02)
    assert w4.bandwidth_speedup == pytest.approx(3.85, abs=0.02)


# =============================================================================
# Chapter 11 Tests: W8A8 Crossover, SmoothQuant, FP8 & KV Quantization
# =============================================================================


def test_w4a16_vs_w8a8_roofline_crossover_and_smoothquant() -> None:
    cross = m3_sim.analyze_w4a16_vs_w8a8_crossover()
    assert cross.w4a16_ridge_tokens == pytest.approx(73.8, abs=0.1)
    assert cross.w8a8_ridge_tokens == pytest.approx(295.4, abs=0.1)
    assert cross.crossover_tokens == pytest.approx(147.6, abs=0.1)
    assert cross.peak_compute_advantage == pytest.approx(2.0, abs=0.01)

    rng = random.Random(11)
    x_mat = [[rng.gauss(0.0, 1.0) for _ in range(16)] for _ in range(32)]
    for row in x_mat:
        row[2] = rng.gauss(48.0, 4.0)
        row[9] = rng.gauss(-36.0, 3.0)
    w_mat = [[rng.gauss(0.0, 0.35) for _ in range(16)] for _ in range(16)]
    sq = m3_sim.smoothquant_migrate_and_compare(x_mat, w_mat, alpha=0.5, bits=8)
    assert sq.x_max_after < sq.x_max_before / 3.0
    assert sq.w_max_after > sq.w_max_before
    assert sq.smooth_rel_l2_error < sq.naive_rel_l2_error
    assert sq.error_reduction_factor > 1.5


def test_fp8_grids_tile_block_scaling_and_kv_quantization() -> None:
    assert m3_sim.FP8_E4M3_POS_GRID[-1] == pytest.approx(448.0)
    assert m3_sim.FP8_E5M2_POS_GRID[-1] == pytest.approx(57344.0)
    assert len(m3_sim.FP4_E2M1_POS_GRID) == 8

    rng = random.Random(19)
    a_mat = [[rng.gauss(0.0, 0.05) for _ in range(256)] for _ in range(8)]
    a_mat[0][5] = 2500.0
    w_mat = [[rng.gauss(0.0, 0.5) for _ in range(256)] for _ in range(256)]
    w_mat[10][12] = 600.0
    fp8_cmp = m3_sim.compare_fp8_per_tensor_vs_blockwise(a_mat, w_mat, tile_k=128, block_n=128)
    assert fp8_cmp.mean_token_fine_grained_rel_l2 < fp8_cmp.mean_token_per_tensor_rel_l2 / 3.0
    assert fp8_cmp.error_reduction_factor > 3.5

    kv = m3_sim.simulate_kv_cache_quantization()
    assert kv.fp16_kv_bytes_per_token == 320 * 1024
    assert kv.memory_saving_ratio == pytest.approx(0.4921875)
    assert kv.k_per_channel_rel_err < kv.k_per_token_rel_err / 3.0
    assert kv.v_per_token_rel_err < 0.01

    mx = m3_sim.analyze_microscaling_formats()
    assert mx["W4A16_INT4_g128_sym"]["effective_bits"] == pytest.approx(4.125)
    assert mx["MXFP4_E2M1_g32"]["effective_bits"] == pytest.approx(4.25)
    assert mx["NVFP4_E2M1_g16"]["effective_bits"] == pytest.approx(4.50)


# =============================================================================
# Chapter 12 Tests: Speculative Decoding, Rejection Sampling & Tree Attention
# =============================================================================


def test_speculative_rejection_sampling_and_speedup_models() -> None:
    chk = m3_sim.verify_rejection_sampling_equivalence(
        target_p=(0.50, 0.25, 0.15, 0.10),
        draft_q=(0.20, 0.45, 0.25, 0.10),
        num_trials=80_000,
        seed=42,
    )
    assert chk.acceptance_prob == pytest.approx(0.70)
    assert chk.max_analytical_err < 1e-14
    assert chk.monte_carlo_tvd < 0.01

    # Edge case: draft equals target -> 100% acceptance, zero rejection
    exact = m3_sim.verify_rejection_sampling_equivalence(
        target_p=(0.6, 0.4), draft_q=(0.6, 0.4), num_trials=2000, seed=1
    )
    assert exact.acceptance_prob == pytest.approx(1.0)
    assert exact.max_analytical_err < 1e-14

    # MAL edge cases & 70B speedup projection
    assert m3_sim.speculative_mal(0.0, 4) == pytest.approx(1.0)
    assert m3_sim.speculative_mal(1.0, 4) == pytest.approx(5.0)
    sp = m3_sim.speculative_speedup(0.75, 3, t_target_ms=70.0, t_draft_ms=5.0, t_overhead_ms=2.0)
    assert sp.mal == pytest.approx(1 + 0.75 + 0.75**2 + 0.75**3)
    assert sp.speedup == pytest.approx(sp.mal * 70.0 / 87.0)


@pytest.mark.parametrize(
    ("num_prefix", "parents"),
    [
        (2, (-1, 0, 1)),  # linear draft chain
        (3, (-1, 0, 0, 1, 2)),  # balanced binary tree
        (4, (-1, -1, 0, 0, 1, 2, 5)),  # multi-root Medusa/EAGLE tree
    ],
)
def test_tree_attention_mask_exact_equivalence(num_prefix: int, parents: tuple[int, ...]) -> None:
    res = m3_sim.verify_tree_attention_equivalence(
        num_prefix=num_prefix, parents=parents, head_dim=8, seed=99
    )
    assert res.max_abs_diff < 1e-12
    # Siblings must never attend to each other
    for i, pi in enumerate(parents):
        for j, pj in enumerate(parents):
            if i != j and pi == pj:
                assert res.tree_mask[num_prefix + i][num_prefix + j] == 0


def test_m3_sim_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        m3_sim.quantize_sym_int(())
    with pytest.raises(ValueError):
        m3_sim.quantize_groupwise_sym_int((1.0, 2.0), group_size=0)
    with pytest.raises(ValueError):
        m3_sim.verify_rejection_sampling_equivalence((0.5, 0.6), (0.5, 0.5))
    with pytest.raises(ValueError):
        m3_sim.speculative_mal(1.2, 3)
    with pytest.raises(ValueError):
        m3_sim.build_tree_attention_mask(2, (0,))  # invalid self-parent


# =============================================================================
# Chapter 13 Tests: Mini-vLLM Single-GPU Engine Capstone
# =============================================================================


def test_mini_vllm_early_exit_prefix_cache_and_chunked_prefill_exact_equivalence() -> None:
    cfg = mini_vllm.EngineConfig(
        block_size=4,
        num_kv_blocks=16,
        max_num_seqs=3,
        max_num_batched_tokens=6,
        enable_prefix_caching=True,
    )
    engine = mini_vllm.MiniLLMEngine(cfg, model_seed=42)
    shared_sys = [1, 2, 3, 4, 5, 6, 7, 8]
    # Prompt length 10 = 2 full blocks (8 tokens) + 2 tail tokens
    s_short = engine.add_request(
        "short", shared_sys + [9, 10], mini_vllm.SamplingParams(max_tokens=2)
    )
    # Run 2 steps so s_short completes prefill and registers both full blocks
    engine.step()
    engine.step()
    s_long = engine.add_request(
        "long", shared_sys + [11, 12], mini_vllm.SamplingParams(max_tokens=5)
    )
    s_other = engine.add_request("other", [20, 21, 22], mini_vllm.SamplingParams(max_tokens=3))

    traces = engine.run_to_completion()
    # Early exit: short request finishes well before long request
    assert s_short.finish_step is not None and s_long.finish_step is not None
    assert s_short.finish_step < s_long.finish_step
    # Prefix cache hit: s_long reuses both full 4-token blocks (8 tokens)
    assert s_long.cached_prefix_tokens == 8
    assert engine.block_manager.prefix_cache_hits >= 2
    # Chunked prefill token budget strictly enforced on every single step
    assert all(tr.scheduled_tokens <= cfg.max_num_batched_tokens for tr in traces)
    # All physical blocks reclaimed after completion
    assert engine.block_manager.num_free_blocks == cfg.num_kv_blocks
    # Exact bit-for-bit equivalence with naive unpaged single-request generation
    for seq in (s_short, s_long, s_other):
        ref = mini_vllm.reference_unpaged_generate(
            engine.model, seq.prompt_tokens, seq.sampling_params, cfg.eos_token_id
        )
        assert seq.output_tokens == ref


def test_mini_vllm_preemption_recovery_and_exact_consistency() -> None:
    cfg = mini_vllm.EngineConfig(
        block_size=4,
        num_kv_blocks=6,
        max_num_seqs=3,
        max_num_batched_tokens=6,
        enable_prefix_caching=True,
    )
    engine = mini_vllm.MiniLLMEngine(cfg, model_seed=42)
    seqs = [
        engine.add_request(
            "r0", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], mini_vllm.SamplingParams(max_tokens=4)
        ),
        engine.add_request(
            "r1", [1, 2, 3, 4, 5, 6, 7, 8, 11, 12], mini_vllm.SamplingParams(max_tokens=5)
        ),
        engine.add_request(
            "r2", [15, 16, 17, 18, 19, 20, 21], mini_vllm.SamplingParams(max_tokens=4)
        ),
    ]
    engine.run_to_completion()
    assert engine.scheduler.preemption_count >= 1
    assert engine.block_manager.num_free_blocks == cfg.num_kv_blocks
    for seq in seqs:
        assert seq.is_finished
        ref = mini_vllm.reference_unpaged_generate(
            engine.model, seq.prompt_tokens, seq.sampling_params, cfg.eos_token_id
        )
        assert seq.output_tokens == ref


def test_mini_vllm_copy_on_write_and_exact_multiple_prefix_boundary() -> None:
    bm = mini_vllm.BlockManager(num_blocks=8, block_size=4, head_dim=4, enable_prefix_caching=True)
    # Prompt length 6 (1 full block + 2 partial tokens in trailing block)
    parent = mini_vllm.Sequence(seq_id=0, prompt_tokens=[1, 2, 3, 4, 5, 6])
    slots = bm.allocate_prefix_and_slots(parent, target_total_tokens=6)
    for idx, (bid, off) in enumerate(slots):
        bm.blocks[bid].k_slots[off] = [float(idx + 1)] * 4
        bm.blocks[bid].v_slots[off] = [float(idx + 10)] * 4
    parent.num_computed_tokens = 6
    bm.register_full_blocks(parent)

    child = bm.fork_sequence(parent, new_seq_id=1)
    assert child.block_table == parent.block_table
    assert bm.blocks[parent.block_table[-1]].ref_count == 2

    # Appending to child must trigger CoW on the shared partially filled trailing block
    child.output_tokens.append(99)
    new_slots = bm.allocate_prefix_and_slots(child, target_total_tokens=7)
    assert bm.cow_copies == 1
    assert child.block_table[0] == parent.block_table[0]  # full block stays shared
    assert child.block_table[1] != parent.block_table[1]  # trailing block forked privately
    # Existing partial KV contents preserved in child's forked block
    assert bm.blocks[child.block_table[1]].k_slots[0] == [5.0] * 4
    assert bm.blocks[child.block_table[1]].k_slots[1] == [6.0] * 4
    assert new_slots == [(child.block_table[1], 2)]

    # Exact-multiple prompt (8 tokens = 2 full blocks): cache must leave >= 1 tail token to compute
    assert len(bm.match_prefix_blocks([1, 2, 3, 4])) == 0
    assert len(bm.match_prefix_blocks([1, 2, 3, 4, 9])) == 1


def test_mini_vllm_temperature_sampling_and_oom_guard() -> None:
    cfg = mini_vllm.EngineConfig(
        block_size=4, num_kv_blocks=10, max_num_seqs=2, max_num_batched_tokens=8
    )
    engine = mini_vllm.MiniLLMEngine(cfg, model_seed=7)
    params = mini_vllm.SamplingParams(max_tokens=5, temperature=0.8, seed=123)
    seq = engine.add_request("stochastic", [3, 4, 5, 6, 7], params)
    engine.run_to_completion()
    ref = mini_vllm.reference_unpaged_generate(
        engine.model, seq.prompt_tokens, params, cfg.eos_token_id
    )
    assert seq.output_tokens == ref

    # Single sequence exceeding entire physical KV pool must raise MemoryError cleanly
    tiny_cfg = mini_vllm.EngineConfig(block_size=4, num_kv_blocks=1, max_num_batched_tokens=8)
    tiny_engine = mini_vllm.MiniLLMEngine(tiny_cfg)
    tiny_engine.add_request("too-big", [1, 2, 3, 4, 5, 6], mini_vllm.SamplingParams(max_tokens=2))
    with pytest.raises(MemoryError):
        tiny_engine.run_to_completion()


def test_mini_vllm_demo_trace_invariants_eos_and_validation() -> None:
    # Verify exact 10-step Chapter 13 walkthrough trace (Table 13.1)
    cfg = mini_vllm.EngineConfig(
        block_size=4, num_kv_blocks=6, max_num_seqs=3, max_num_batched_tokens=6
    )
    engine = mini_vllm.MiniLLMEngine(cfg, model_seed=42)
    shared_sys = [1, 2, 3, 4, 5, 6, 7, 8]
    s0 = engine.add_request(
        "req-short", shared_sys + [9, 10], mini_vllm.SamplingParams(max_tokens=2)
    )
    s1 = engine.add_request(
        "req-long", shared_sys + [11, 12], mini_vllm.SamplingParams(max_tokens=6)
    )
    s2 = engine.add_request(
        "req-tight", [15, 16, 17, 18, 19, 20, 21], mini_vllm.SamplingParams(max_tokens=4)
    )
    traces = engine.run_to_completion()
    assert len(traces) == 10
    assert traces[2].finished_seq_ids == (0,)
    assert traces[5].free_blocks_after == 0
    assert traces[6].preempted_seq_ids == (2,)
    assert traces[7].finished_seq_ids == (1,)
    assert traces[9].finished_seq_ids == (2,)
    assert s1.cached_prefix_tokens == 4
    assert s2.cached_prefix_tokens == 8  # warm LRU recovery of its own 2 full blocks
    assert engine.block_manager.num_free_blocks == cfg.num_kv_blocks
    for seq in (s0, s1, s2):
        ref = mini_vllm.reference_unpaged_generate(
            engine.model, seq.prompt_tokens, seq.sampling_params, cfg.eos_token_id
        )
        assert seq.output_tokens == ref

    # Verify early EOS stop releases blocks and sets FINISHED_EOS
    eos_cfg = mini_vllm.EngineConfig(
        block_size=4, num_kv_blocks=8, max_num_seqs=2, max_num_batched_tokens=8, eos_token_id=29
    )
    eos_engine = mini_vllm.MiniLLMEngine(eos_cfg, model_seed=42)
    eos_seq = eos_engine.add_request(
        "eos-stop", shared_sys + [9, 10], mini_vllm.SamplingParams(max_tokens=10)
    )
    eos_engine.run_to_completion()
    assert eos_seq.status == mini_vllm.SequenceStatus.FINISHED_EOS
    assert eos_seq.output_tokens == [29]
    assert eos_engine.block_manager.num_free_blocks == eos_cfg.num_kv_blocks

    # Verify duplicate-prefix concurrent admission & eviction keeps hash table consistent
    dup_cfg = mini_vllm.EngineConfig(
        block_size=4, num_kv_blocks=6, max_num_seqs=2, max_num_batched_tokens=12
    )
    dup_engine = mini_vllm.MiniLLMEngine(dup_cfg, model_seed=42)
    d0 = dup_engine.add_request("dup0", [1, 2, 3, 4, 5], mini_vllm.SamplingParams(max_tokens=2))
    d1 = dup_engine.add_request("dup1", [1, 2, 3, 4, 6], mini_vllm.SamplingParams(max_tokens=3))
    dup_engine.run_to_completion()
    assert dup_engine.block_manager.num_free_blocks == dup_cfg.num_kv_blocks
    for seq in (d0, d1):
        assert seq.output_tokens == mini_vllm.reference_unpaged_generate(
            dup_engine.model, seq.prompt_tokens, seq.sampling_params, dup_cfg.eos_token_id
        )

    # Invalid configuration / request parameters rejected cleanly
    with pytest.raises(ValueError):
        mini_vllm.SamplingParams(max_tokens=0)
    with pytest.raises(ValueError):
        mini_vllm.SamplingParams(temperature=-0.1)
    with pytest.raises(ValueError):
        mini_vllm.EngineConfig(max_num_batched_tokens=0)
    with pytest.raises(ValueError):
        engine.add_request("empty", [])
    with pytest.raises(ValueError):
        engine.add_request("req-short", [1, 2, 3])


def test_mini_vllm_stress_no_prefix_budget_one_and_invariants() -> None:
    def _assert_bm_invariants(eng: Any) -> None:
        bm = eng.block_manager
        assert len(bm.free_blocks) == len(set(bm.free_blocks))
        actual_refs = [0] * len(bm.blocks)
        for grp in eng.groups.values():
            for seq in grp.sequences:
                if seq.is_finished or seq.status in (
                    mini_vllm.SequenceStatus.WAITING,
                    mini_vllm.SequenceStatus.PREEMPTED,
                ):
                    assert seq.block_table == []
                for bid in seq.block_table:
                    actual_refs[bid] += 1
        for bid, blk in enumerate(bm.blocks):
            assert blk.ref_count == actual_refs[bid]
            assert (bid in bm.free_blocks) == (blk.ref_count == 0)
        for h, bid in bm.hash_to_block.items():
            assert bm.blocks[bid].block_hash == h

    # 1. Prefix caching disabled + multi-sequence preemption
    cfg_no_pc = mini_vllm.EngineConfig(
        block_size=4,
        num_kv_blocks=6,
        max_num_seqs=4,
        max_num_batched_tokens=6,
        enable_prefix_caching=False,
    )
    eng_no_pc = mini_vllm.MiniLLMEngine(cfg_no_pc, model_seed=42)
    seqs_no_pc = [
        eng_no_pc.add_request(
            "np0", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], mini_vllm.SamplingParams(max_tokens=5)
        ),
        eng_no_pc.add_request(
            "np1", [1, 2, 3, 4, 5, 6, 7, 8, 11, 12], mini_vllm.SamplingParams(max_tokens=6)
        ),
        eng_no_pc.add_request(
            "np2", [15, 16, 17, 18, 19, 20, 21], mini_vllm.SamplingParams(max_tokens=5)
        ),
    ]
    while eng_no_pc.scheduler.has_unfinished():
        tr = eng_no_pc.step()
        assert tr.scheduled_tokens <= cfg_no_pc.max_num_batched_tokens
        _assert_bm_invariants(eng_no_pc)
    assert eng_no_pc.scheduler.preemption_count >= 1
    assert eng_no_pc.block_manager.prefix_cache_hits == 0
    for seq in seqs_no_pc:
        assert seq.output_tokens == mini_vllm.reference_unpaged_generate(
            eng_no_pc.model, seq.prompt_tokens, seq.sampling_params, cfg_no_pc.eos_token_id
        )

    # 2. Extreme Chunked Prefill (max_num_batched_tokens=1) with prefix caching ON & OFF
    for pc in (True, False):
        cfg_b1 = mini_vllm.EngineConfig(
            block_size=3,
            num_kv_blocks=5,
            max_num_seqs=3,
            max_num_batched_tokens=1,
            enable_prefix_caching=pc,
        )
        eng_b1 = mini_vllm.MiniLLMEngine(cfg_b1, model_seed=17)
        s_a = eng_b1.add_request("a", [1, 2, 3, 4, 5, 6], mini_vllm.SamplingParams(max_tokens=4))
        s_b = eng_b1.add_request("b", [1, 2, 3, 4, 5, 7], mini_vllm.SamplingParams(max_tokens=3))
        while eng_b1.scheduler.has_unfinished():
            tr = eng_b1.step()
            assert tr.scheduled_tokens == 1
            _assert_bm_invariants(eng_b1)
        for seq in (s_a, s_b):
            assert seq.output_tokens == mini_vllm.reference_unpaged_generate(
                eng_b1.model, seq.prompt_tokens, seq.sampling_params, cfg_b1.eos_token_id
            )

    # 3. Live duplicate prefix block heals hash_to_block after earlier duplicate is evicted
    bm = mini_vllm.BlockManager(num_blocks=3, block_size=4, head_dim=4, enable_prefix_caching=True)
    seq_a = mini_vllm.Sequence(seq_id=0, prompt_tokens=[1, 2, 3, 4, 5])
    seq_b = mini_vllm.Sequence(seq_id=1, prompt_tokens=[1, 2, 3, 4, 6])
    bm.allocate_prefix_and_slots(seq_a, 4)
    bm.allocate_prefix_and_slots(seq_b, 4)
    seq_a.num_computed_tokens = 4
    seq_b.num_computed_tokens = 4
    bm.register_full_blocks(seq_a)
    bm.register_full_blocks(seq_b)
    bm.free(seq_a)
    # Allocate 2 fresh blocks so seq_a's freed block is evicted from hash_to_block
    seq_c = mini_vllm.Sequence(seq_id=2, prompt_tokens=[9, 10, 11, 12, 13, 14, 15, 16])
    bm.allocate_prefix_and_slots(seq_c, 8)
    # seq_b still owns a valid copy of [1,2,3,4]; re-registering heals hash_to_block
    bm.register_full_blocks(seq_b)
    assert bm.match_prefix_blocks([1, 2, 3, 4, 99]) == [seq_b.block_table[0]]


# =============================================================================
# SVG Generation & Geometry Regression Tests for Chapters 10-12
# =============================================================================


def test_generate_m3_svg_figures_valid_xml_and_synced_with_repo(tmp_path: Path) -> None:
    generated = fig_gen.generate_all_m3_figures(tmp_path)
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
            f"Committed figure {committed.name} is out of sync with generate_m3_figures.py"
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
        elif ch in "→✓∈≥":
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


def test_m3_svg_figures_have_no_text_overlap_or_box_overflow() -> None:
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
