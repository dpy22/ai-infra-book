"""Tests for the DeepSeek MLA Matrix Absorption verifier and scaling analyzer."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

_SIM_PATH = Path(__file__).resolve().parent.parent / "scripts" / "mla_absorption_sim.py"
_SPEC = importlib.util.spec_from_file_location("mla_absorption_sim", _SIM_PATH)
assert _SPEC is not None and _SPEC.loader is not None
mla_sim: Any = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = mla_sim
_SPEC.loader.exec_module(mla_sim)


def test_mla_absorption_matches_naive_decompression_with_rope() -> None:
    res = mla_sim.verify_mla_absorption(
        seq_len=100, d_model=64, num_heads=4, d_nope=16, d_rope=8, d_c=24, seed=42
    )
    assert res.naive_decompressed_kv_elements == 100 * 4 * 2 * 16
    assert res.absorbed_cached_kv_elements == 100 * (24 + 8)
    assert res.kv_reduction_ratio == pytest.approx(0.75)
    assert res.max_abs_diff < 1e-12


def test_mla_scaling_stats_reflect_v3_compression_and_read_savings() -> None:
    stats = mla_sim.analyze_deepseek_v3_kv_scaling()
    by_name = {s.arch: s for s in stats}
    mha = by_name["MHA-128 (Baseline)"]
    gqa = by_name["GQA-8 (Llama-3 Style)"]
    naive_mla = by_name["MLA (Naive Decompress)"]
    absorbed_mla = by_name["MLA (Matrix Absorbed)"]

    assert absorbed_mla.kv_elements_per_tok_layer == 576
    assert absorbed_mla.compression_vs_mha == pytest.approx(32768 / 576)
    assert absorbed_mla.total_kv_gb_at_load < gqa.total_kv_gb_at_load
    assert absorbed_mla.decode_kv_read_mb_per_req < naive_mla.decode_kv_read_mb_per_req
    assert absorbed_mla.decode_kv_read_mb_per_req < mha.decode_kv_read_mb_per_req * 0.02


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        mla_sim.verify_mla_absorption(d_rope=7)
    with pytest.raises(ValueError):
        mla_sim.verify_mla_absorption(seq_len=0)
    with pytest.raises(ValueError):
        mla_sim.analyze_deepseek_v3_kv_scaling(batch_size=0)
