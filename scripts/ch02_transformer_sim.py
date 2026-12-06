"""Numerical verification for Chapter 2: Causal Self-Attention, RoPE, and Decoding Sampling.

Verifies without external numerical dependencies (pure Python standard library):
1. A 4-token ("深度", "学习", "非常", "有趣"), d_k=4 worked micro-example of scaled
   dot-product causal self-attention, including prefix causal invariance.
2. RoPE (Rotary Position Embedding) relative-position dot-product invariance across
   arbitrary position translations.
3. Decoding sampling transformations on a 5-token candidate vocabulary:
   Greedy, Temperature scaling, Top-k filtering, Top-p (Nucleus) filtering, and
   sign-aware Repetition Penalty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TOKENS_4: tuple[str, ...] = ("深度", "学习", "非常", "有趣")

DEFAULT_Q: tuple[tuple[float, ...], ...] = (
    (1.0, 0.0, 0.0, 0.0),
    (2.0, 0.0, 1.0, 0.0),
    (0.0, 2.0, 0.0, 0.0),
    (1.0, 2.0, 1.0, 1.0),
)

DEFAULT_K: tuple[tuple[float, ...], ...] = (
    (2.0, 0.0, 0.0, 0.0),
    (1.0, 2.0, 0.0, 0.0),
    (0.0, 1.0, 2.0, 0.0),
    (0.0, 0.0, 1.0, 2.0),
)

DEFAULT_V: tuple[tuple[float, ...], ...] = (
    (2.0, 0.0, 0.0, 0.0),
    (0.0, 2.0, 1.0, 0.0),
    (0.0, 0.0, 2.0, 1.0),
    (1.0, 0.0, 0.0, 2.0),
)

SAMPLING_CANDIDATES: tuple[str, ...] = ("巴黎", "法国", "伦敦", "里昂", "柏林")
SAMPLING_LOGITS: tuple[float, ...] = (3.0, 2.2, 1.4, 0.6, -0.5)


@dataclass(frozen=True)
class CausalAttentionResult:
    """Outputs of scaled dot-product causal self-attention."""

    raw_scores: tuple[tuple[float, ...], ...]
    scaled_scores: tuple[tuple[float, ...], ...]
    weights: tuple[tuple[float, ...], ...]
    outputs: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class SamplingDistribution:
    """Normalized next-token probability distribution and summary statistics."""

    tokens: tuple[str, ...]
    probabilities: tuple[float, ...]
    entropy_bits: float
    top_token: str


def _validate_matrix(mat: tuple[tuple[float, ...], ...], name: str) -> tuple[int, int]:
    if not mat:
        raise ValueError(f"{name} must not be empty")
    cols = len(mat[0])
    if cols == 0:
        raise ValueError(f"{name} rows must not be empty")
    for row in mat:
        if len(row) != cols:
            raise ValueError(f"{name} must be rectangular")
        for val in row:
            if not math.isfinite(val):
                raise ValueError(f"{name} contains non-finite value: {val}")
    return len(mat), cols


def dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Compute Euclidean inner product of two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b, strict=True))


def _validate_logits(logits: tuple[float, ...], *, allow_neg_inf: bool = False) -> None:
    if not logits:
        raise ValueError("logits must not be empty")
    has_finite = False
    for val in logits:
        if math.isfinite(val):
            has_finite = True
        elif allow_neg_inf and val == float("-inf"):
            continue
        else:
            raise ValueError(f"logits contains invalid non-finite value: {val}")
    if not has_finite:
        raise ValueError("logits must contain at least one finite entry")


def softmax(logits: tuple[float, ...], temperature: float = 1.0) -> tuple[float, ...]:
    """Compute numerically stable softmax with positive temperature scaling."""
    _validate_logits(logits, allow_neg_inf=True)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    max_val = max(x for x in logits if math.isfinite(x))
    exps: list[float] = []
    for x in logits:
        if x == float("-inf"):
            exps.append(0.0)
        else:
            # Subtract max_val before dividing by temperature to prevent +inf overflow at small T
            diff = (x - max_val) / temperature
            exps.append(0.0 if diff == float("-inf") else math.exp(diff))
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("softmax normalization denominator is invalid")
    return tuple(e / total for e in exps)


def shannon_entropy_bits(probs: tuple[float, ...]) -> float:
    """Compute Shannon entropy in bits for a probability distribution."""
    return -sum(p * math.log2(p) for p in probs if p > 0.0)


def causal_self_attention(
    q: tuple[tuple[float, ...], ...] = DEFAULT_Q,
    k: tuple[tuple[float, ...], ...] = DEFAULT_K,
    v: tuple[tuple[float, ...], ...] = DEFAULT_V,
) -> CausalAttentionResult:
    """Compute exact scaled dot-product causal self-attention."""
    seq_q, d_k = _validate_matrix(q, "q")
    seq_k, d_k2 = _validate_matrix(k, "k")
    seq_v, d_v = _validate_matrix(v, "v")
    if seq_q != seq_k or seq_k != seq_v:
        raise ValueError(f"Sequence lengths must match: {seq_q}, {seq_k}, {seq_v}")
    if d_k != d_k2:
        raise ValueError(f"Q and K feature dims must match: {d_k} vs {d_k2}")

    scale = math.sqrt(d_k)
    raw_rows: list[tuple[float, ...]] = []
    scaled_rows: list[tuple[float, ...]] = []
    weight_rows: list[tuple[float, ...]] = []

    for i in range(seq_q):
        raw_row = tuple(dot(q[i], k[j]) for j in range(seq_k))
        scaled_row = tuple(raw_row[j] / scale if j <= i else float("-inf") for j in range(seq_k))
        weights_row = softmax(scaled_row, temperature=1.0)
        raw_rows.append(raw_row)
        scaled_rows.append(scaled_row)
        weight_rows.append(weights_row)

    output_rows: list[tuple[float, ...]] = []
    for i in range(seq_q):
        out_vec = tuple(sum(weight_rows[i][j] * v[j][c] for j in range(seq_k)) for c in range(d_v))
        output_rows.append(out_vec)

    return CausalAttentionResult(
        raw_scores=tuple(raw_rows),
        scaled_scores=tuple(scaled_rows),
        weights=tuple(weight_rows),
        outputs=tuple(output_rows),
    )


def verify_causal_prefix_invariance(
    q: tuple[tuple[float, ...], ...] = DEFAULT_Q,
    k: tuple[tuple[float, ...], ...] = DEFAULT_K,
    v: tuple[tuple[float, ...], ...] = DEFAULT_V,
    prefix_len: int = 3,
) -> float:
    """Return max absolute output difference between prefix-only and full causal attention."""
    if isinstance(prefix_len, bool) or prefix_len < 1 or prefix_len > len(q):
        raise ValueError(f"prefix_len must be in [1, {len(q)}], got {prefix_len}")
    full_res = causal_self_attention(q, k, v)
    prefix_res = causal_self_attention(q[:prefix_len], k[:prefix_len], v[:prefix_len])
    max_diff = 0.0
    for i in range(prefix_len):
        for full_val, pref_val in zip(full_res.outputs[i], prefix_res.outputs[i], strict=True):
            max_diff = max(max_diff, abs(full_val - pref_val))
    return max_diff


def apply_rope(
    vec: tuple[float, ...],
    position: int,
    base: float = 10_000.0,
) -> tuple[float, ...]:
    """Apply standard pairwise 2D Rotary Position Embedding (RoPE) to an even-dim vector."""
    if len(vec) == 0 or len(vec) % 2 != 0:
        raise ValueError(f"RoPE requires non-empty even dimension, got {len(vec)}")
    if not all(math.isfinite(x) for x in vec):
        raise ValueError("RoPE input vector must contain only finite values")
    if isinstance(position, bool) or position < 0:
        raise ValueError(f"position must be an integer >= 0, got {position}")
    if not math.isfinite(base) or base <= 1.0:
        raise ValueError(f"base must be finite and > 1.0, got {base}")

    d = len(vec)
    rotated: list[float] = []
    for pair_idx in range(d // 2):
        theta = base ** (-2.0 * pair_idx / d)
        angle = position * theta
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        x0 = vec[2 * pair_idx]
        x1 = vec[2 * pair_idx + 1]
        rotated.append(x0 * cos_a - x1 * sin_a)
        rotated.append(x0 * sin_a + x1 * cos_a)
    return tuple(rotated)


def verify_rope_relative_invariance(
    q: tuple[float, ...],
    k: tuple[float, ...],
    pos_m: int,
    pos_n: int,
    shift: int,
    base: float = 10_000.0,
) -> tuple[float, float, float]:
    """Verify <RoPE(q, m), RoPE(k, n)> == <RoPE(q, m+shift), RoPE(k, n+shift)>."""
    if isinstance(shift, bool) or shift < 0:
        raise ValueError(f"shift must be an integer >= 0, got {shift}")
    score_orig = dot(apply_rope(q, pos_m, base=base), apply_rope(k, pos_n, base=base))
    score_shifted = dot(
        apply_rope(q, pos_m + shift, base=base),
        apply_rope(k, pos_n + shift, base=base),
    )
    return score_orig, score_shifted, abs(score_orig - score_shifted)


def apply_repetition_penalty(
    logits: tuple[float, ...],
    seen_indices: set[int],
    penalty: float,
) -> tuple[float, ...]:
    """Apply sign-aware repetition penalty (divide positive logits, multiply negative logits)."""
    _validate_logits(logits, allow_neg_inf=True)
    if not math.isfinite(penalty) or penalty < 1.0:
        raise ValueError(f"penalty must be finite and >= 1.0, got {penalty}")
    for idx in seen_indices:
        if isinstance(idx, bool) or idx < 0 or idx >= len(logits):
            raise ValueError(f"seen index {idx} out of range [0, {len(logits) - 1}]")
    adjusted: list[float] = []
    for idx, val in enumerate(logits):
        if idx in seen_indices and math.isfinite(val):
            adjusted.append(val / penalty if val > 0.0 else val * penalty)
        else:
            adjusted.append(val)
    return tuple(adjusted)


def greedy_distribution(
    tokens: tuple[str, ...] = SAMPLING_CANDIDATES,
    logits: tuple[float, ...] = SAMPLING_LOGITS,
) -> SamplingDistribution:
    """Return deterministic one-hot distribution placing mass 1.0 on the argmax token."""
    if len(tokens) != len(logits) or not tokens:
        raise ValueError("tokens and logits must have equal non-zero length")
    _validate_logits(logits, allow_neg_inf=True)
    best_idx = max(range(len(logits)), key=lambda i: logits[i])
    probs = tuple(1.0 if i == best_idx else 0.0 for i in range(len(tokens)))
    return SamplingDistribution(
        tokens=tokens,
        probabilities=probs,
        entropy_bits=0.0,
        top_token=tokens[best_idx],
    )


def temperature_distribution(
    tokens: tuple[str, ...] = SAMPLING_CANDIDATES,
    logits: tuple[float, ...] = SAMPLING_LOGITS,
    temperature: float = 1.0,
) -> SamplingDistribution:
    """Compute temperature-scaled softmax distribution."""
    if len(tokens) != len(logits) or not tokens:
        raise ValueError("tokens and logits must have equal non-zero length")
    probs = softmax(logits, temperature=temperature)
    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    return SamplingDistribution(
        tokens=tokens,
        probabilities=probs,
        entropy_bits=shannon_entropy_bits(probs),
        top_token=tokens[best_idx],
    )


def top_k_distribution(
    tokens: tuple[str, ...] = SAMPLING_CANDIDATES,
    logits: tuple[float, ...] = SAMPLING_LOGITS,
    k: int = 3,
    temperature: float = 1.0,
) -> SamplingDistribution:
    """Keep top-k highest-logit candidates, mask the rest to -inf, and renormalize."""
    if len(tokens) != len(logits) or not tokens:
        raise ValueError("tokens and logits must have equal non-zero length")
    _validate_logits(logits, allow_neg_inf=True)
    if isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k}")
    effective_k = min(k, len(logits))
    ranked = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)
    kept = set(ranked[:effective_k])
    masked = tuple(logits[i] if i in kept else float("-inf") for i in range(len(logits)))
    probs = softmax(masked, temperature=temperature)
    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    return SamplingDistribution(
        tokens=tokens,
        probabilities=probs,
        entropy_bits=shannon_entropy_bits(probs),
        top_token=tokens[best_idx],
    )


def top_p_distribution(
    tokens: tuple[str, ...] = SAMPLING_CANDIDATES,
    logits: tuple[float, ...] = SAMPLING_LOGITS,
    p: float = 0.80,
    temperature: float = 1.0,
) -> SamplingDistribution:
    """Nucleus (Top-p) filtering: keep minimal prefix whose cumulative probability >= p."""
    if len(tokens) != len(logits) or not tokens:
        raise ValueError("tokens and logits must have equal non-zero length")
    if not math.isfinite(p) or not (0.0 < p <= 1.0):
        raise ValueError(f"p must be in (0, 1], got {p}")
    base_probs = softmax(logits, temperature=temperature)
    ranked = sorted(range(len(base_probs)), key=lambda i: base_probs[i], reverse=True)
    kept: set[int] = set()
    cum = 0.0
    for idx in ranked:
        kept.add(idx)
        cum += base_probs[idx]
        if cum >= p:
            break
    masked = tuple(logits[i] if i in kept else float("-inf") for i in range(len(logits)))
    probs = softmax(masked, temperature=temperature)
    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    return SamplingDistribution(
        tokens=tokens,
        probabilities=probs,
        entropy_bits=shannon_entropy_bits(probs),
        top_token=tokens[best_idx],
    )


def main() -> None:
    """Print Chapter 2 numerical verification tables."""
    attn = causal_self_attention()
    prefix_diff = verify_causal_prefix_invariance(prefix_len=3)
    print("=== 4-Token Causal Self-Attention (d_k = 4, sqrt(d_k) = 2) ===")
    for token, row in zip(TOKENS_4, attn.weights, strict=True):
        formatted = "  ".join(f"{w:.4f}" for w in row)
        print(f"  {token}: [{formatted}]  sum={sum(row):.4f}")
    print("  Outputs O = A V:")
    for token, out_row in zip(TOKENS_4, attn.outputs, strict=True):
        formatted = "  ".join(f"{val:.4f}" for val in out_row)
        print(f"  {token}: [{formatted}]")
    print(f"  Prefix(3) vs Full(4) max abs diff = {prefix_diff:.2e}")

    s1, s2, rope_err = verify_rope_relative_invariance(
        q=(1.2, -0.4, 0.7, 1.5),
        k=(0.5, 1.1, -0.8, 0.3),
        pos_m=7,
        pos_n=3,
        shift=128,
    )
    print("\n=== RoPE Relative Position Invariance ===")
    print(f"  <RoPE(q,7), RoPE(k,3)> = {s1:.10f}")
    print(f"  <RoPE(q,135), RoPE(k,131)> = {s2:.10f}  abs_diff={rope_err:.2e}")

    print("\n=== Decoding Sampling Strategies (5-Token Micro-Example) ===")
    configs = [
        ("Greedy", greedy_distribution()),
        ("Temp T=0.5", temperature_distribution(temperature=0.5)),
        ("Temp T=1.0", temperature_distribution(temperature=1.0)),
        ("Temp T=2.0", temperature_distribution(temperature=2.0)),
        ("Top-k (k=3)", top_k_distribution(k=3, temperature=1.0)),
        ("Top-p (p=0.80)", top_p_distribution(p=0.80, temperature=1.0)),
        (
            "RepPenalty (a=1.5 on 巴黎)",
            temperature_distribution(
                logits=apply_repetition_penalty(SAMPLING_LOGITS, {0}, penalty=1.5),
                temperature=1.0,
            ),
        ),
        (
            "RepPenalty (a=1.5 on 巴黎,柏林)",
            temperature_distribution(
                logits=apply_repetition_penalty(SAMPLING_LOGITS, {0, 4}, penalty=1.5),
                temperature=1.0,
            ),
        ),
    ]
    header = "  " + f"{'Strategy':<30}" + "  ".join(f"{tok:>6}" for tok in SAMPLING_CANDIDATES)
    print(header + "   H(bits)")
    for name, dist in configs:
        probs_str = "  ".join(f"{prob:6.3f}" for prob in dist.probabilities)
        print(f"  {name:<30}{probs_str}   {dist.entropy_bits:.3f}")


if __name__ == "__main__":
    main()
