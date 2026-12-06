"""Tests for Chapter 2 numerical verification script (causal attention, RoPE, sampling)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest

_SIM_PATH = Path(__file__).resolve().parent.parent / "scripts" / "ch02_transformer_sim.py"
_SPEC = importlib.util.spec_from_file_location("ch02_transformer_sim", _SIM_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ch02_sim: Any = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ch02_sim
_SPEC.loader.exec_module(ch02_sim)


def test_causal_self_attention_four_token_micro_example() -> None:
    res = ch02_sim.causal_self_attention()
    assert len(res.weights) == 4
    for i, row in enumerate(res.weights):
        assert sum(row) == pytest.approx(1.0)
        for j in range(i + 1, 4):
            assert row[j] == 0.0

    # Row 1: only sees token 1
    assert res.weights[0] == pytest.approx((1.0, 0.0, 0.0, 0.0))
    # Row 2: scaled scores [2.0, 1.0]
    e2, e1 = math.exp(2.0), math.exp(1.0)
    assert res.weights[1] == pytest.approx((e2 / (e2 + e1), e1 / (e2 + e1), 0.0, 0.0))
    # Row 3: scaled scores [0.0, 2.0, 1.0]
    denom3 = 1.0 + e2 + e1
    assert res.weights[2] == pytest.approx((1.0 / denom3, e2 / denom3, e1 / denom3, 0.0))
    # Output of row 1 equals v_1 = (2, 0, 0, 0)
    assert res.outputs[0] == pytest.approx((2.0, 0.0, 0.0, 0.0))


@pytest.mark.parametrize("prefix_len", [1, 2, 3, 4])
def test_causal_prefix_invariance_is_exact(prefix_len: int) -> None:
    diff = ch02_sim.verify_causal_prefix_invariance(prefix_len=prefix_len)
    assert diff == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize(
    ("dim", "pos_m", "pos_n", "shift"),
    [
        (2, 2, 1, 3),
        (4, 7, 3, 128),
        (8, 15, 0, 4096),
        (64, 33, 12, 1024),
    ],
)
def test_rope_relative_position_invariance_and_norm_preservation(
    dim: int, pos_m: int, pos_n: int, shift: int
) -> None:
    q = tuple((i + 1) * 0.17 - 0.5 for i in range(dim))
    k = tuple(((i * 3) % 7) * 0.23 - 0.4 for i in range(dim))
    s1, s2, err = ch02_sim.verify_rope_relative_invariance(q, k, pos_m, pos_n, shift)
    assert s1 == pytest.approx(s2, abs=1e-11)
    assert err < 1e-11

    # Orthogonal rotation strictly preserves Euclidean norm
    q_rot = ch02_sim.apply_rope(q, pos_m)
    norm_orig = math.sqrt(ch02_sim.dot(q, q))
    norm_rot = math.sqrt(ch02_sim.dot(q_rot, q_rot))
    assert norm_rot == pytest.approx(norm_orig, abs=1e-12)


def test_sampling_strategies_and_entropy_monotonicity() -> None:
    greedy = ch02_sim.greedy_distribution()
    assert greedy.top_token == "巴黎"
    assert greedy.probabilities == (1.0, 0.0, 0.0, 0.0, 0.0)
    assert greedy.entropy_bits == 0.0

    t_low = ch02_sim.temperature_distribution(temperature=0.5)
    t_mid = ch02_sim.temperature_distribution(temperature=1.0)
    t_high = ch02_sim.temperature_distribution(temperature=2.0)
    assert sum(t_low.probabilities) == pytest.approx(1.0)
    assert sum(t_mid.probabilities) == pytest.approx(1.0)
    assert sum(t_high.probabilities) == pytest.approx(1.0)
    assert t_low.probabilities[0] > t_mid.probabilities[0] > t_high.probabilities[0]
    assert t_low.entropy_bits < t_mid.entropy_bits < t_high.entropy_bits

    # Top-k = 1 matches greedy; Top-k = 3 zeros out bottom two candidates
    tk1 = ch02_sim.top_k_distribution(k=1)
    assert tk1.probabilities == pytest.approx(greedy.probabilities)
    tk3 = ch02_sim.top_k_distribution(k=3)
    assert tk3.probabilities[3] == 0.0 and tk3.probabilities[4] == 0.0
    assert sum(tk3.probabilities) == pytest.approx(1.0)
    tk_all = ch02_sim.top_k_distribution(k=99)
    assert tk_all.probabilities == pytest.approx(t_mid.probabilities)

    # Top-p = 0.80 keeps only top 2 tokens since 0.564 + 0.254 = 0.818 >= 0.80
    tp80 = ch02_sim.top_p_distribution(p=0.80)
    assert tp80.probabilities[0] > 0.68 and tp80.probabilities[1] > 0.30
    assert tp80.probabilities[2:] == (0.0, 0.0, 0.0)
    assert sum(tp80.probabilities) == pytest.approx(1.0)

    # Top-p tiny keeps only argmax; Top-p = 1.0 keeps all
    assert ch02_sim.top_p_distribution(p=1e-6).probabilities == pytest.approx(greedy.probabilities)
    assert ch02_sim.top_p_distribution(p=1.0).probabilities == pytest.approx(t_mid.probabilities)


def test_sign_aware_repetition_penalty() -> None:
    # Identity when penalty == 1.0
    assert ch02_sim.apply_repetition_penalty(
        ch02_sim.SAMPLING_LOGITS, {0, 4}, penalty=1.0
    ) == pytest.approx(ch02_sim.SAMPLING_LOGITS)

    # Penalizing only "巴黎" matches Chapter 2 Table 2.2 verbatim
    penalized_paris = ch02_sim.apply_repetition_penalty(ch02_sim.SAMPLING_LOGITS, {0}, penalty=1.5)
    dist_paris = ch02_sim.temperature_distribution(logits=penalized_paris, temperature=1.0)
    assert dist_paris.top_token == "法国"
    assert dist_paris.probabilities == pytest.approx((0.323, 0.394, 0.177, 0.080, 0.026), abs=1e-3)
    assert dist_paris.entropy_bits == pytest.approx(1.928, abs=1e-3)

    # Positive logit divided, negative logit multiplied
    penalized = ch02_sim.apply_repetition_penalty(ch02_sim.SAMPLING_LOGITS, {0, 4}, penalty=1.5)
    assert penalized[0] == pytest.approx(3.0 / 1.5)
    assert penalized[1] == pytest.approx(2.2)
    assert penalized[4] == pytest.approx(-0.5 * 1.5)

    # Penalizing "巴黎" and "柏林" further suppresses the negative-logit candidate
    dist = ch02_sim.temperature_distribution(logits=penalized, temperature=1.0)
    assert dist.top_token == "法国"
    assert dist.probabilities[4] < dist_paris.probabilities[4]


def test_softmax_small_temperature_large_logits_is_numerically_stable() -> None:
    probs = ch02_sim.softmax((1e308, 0.0), temperature=1e-10)
    assert probs == pytest.approx((1.0, 0.0))


def test_ch02_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        ch02_sim.causal_self_attention(q=(), k=(), v=())
    with pytest.raises(ValueError):
        ch02_sim.causal_self_attention(
            q=((1.0, 2.0), (1.0,)),
            k=((1.0, 2.0), (1.0, 2.0)),
            v=((1.0, 2.0), (1.0, 2.0)),
        )
    with pytest.raises(ValueError):
        ch02_sim.verify_causal_prefix_invariance(prefix_len=0)
    with pytest.raises(ValueError):
        ch02_sim.apply_rope((1.0, 2.0, 3.0), position=0)
    with pytest.raises(ValueError):
        ch02_sim.apply_rope((1.0, 2.0), position=-1)
    with pytest.raises(ValueError):
        ch02_sim.softmax((1.0, 2.0), temperature=0.0)
    with pytest.raises(ValueError):
        ch02_sim.top_k_distribution(k=0)
    with pytest.raises(ValueError):
        ch02_sim.top_p_distribution(p=0.0)
    with pytest.raises(ValueError):
        ch02_sim.top_p_distribution(p=1.2)
    with pytest.raises(ValueError):
        ch02_sim.apply_repetition_penalty((1.0, -1.0), {0}, penalty=0.9)
    with pytest.raises(ValueError):
        ch02_sim.apply_repetition_penalty((1.0, -1.0), {5}, penalty=1.5)
    with pytest.raises(ValueError):
        ch02_sim.softmax((1.0, float("inf")))
    with pytest.raises(ValueError):
        ch02_sim.softmax((1.0, float("nan")))
    with pytest.raises(ValueError):
        ch02_sim.greedy_distribution(("a", "b"), (float("nan"), 1.0))
    with pytest.raises(ValueError):
        ch02_sim.apply_repetition_penalty((float("nan"), 1.0), {0}, penalty=1.5)
    with pytest.raises(ValueError):
        ch02_sim.apply_rope((float("nan"), 1.0), position=0)
