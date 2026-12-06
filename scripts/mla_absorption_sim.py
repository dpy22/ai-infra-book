"""Numerical equivalence verifier and memory/bandwidth analyzer for DeepSeek MLA.

Demonstrates and verifies:
1. Exact numerical equivalence between Naive Decompression MLA and Matrix-Absorbed MLA
   (with Decoupled RoPE) across S = 100 context tokens during Decode.
2. KV Cache footprint and Decode memory-bandwidth comparison across MHA-128, GQA-8,
   Naive MLA, and Matrix-Absorbed MLA at DeepSeek-V3 scale (61 layers, 128 heads).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Matrix = list[list[float]]
Vector = list[float]


@dataclass(frozen=True)
class MLAAbsorptionResult:
    """Result comparing Naive Decompression MLA vs. Matrix-Absorbed MLA."""

    seq_len: int
    d_model: int
    num_heads: int
    d_nope: int
    d_rope: int
    d_c: int
    naive_decompressed_kv_elements: int
    absorbed_cached_kv_elements: int
    kv_reduction_ratio: float
    max_abs_diff: float


@dataclass(frozen=True)
class MLAScalingStats:
    """Memory and bandwidth footprint for one attention architecture at scale."""

    arch: str
    kv_elements_per_tok_layer: int
    kv_bytes_per_tok_all_layers: int
    total_kv_gb_at_load: float
    decode_kv_read_mb_per_req: float
    compression_vs_mha: float


def _require_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value}")


def _rand_vec(length: int, scale: float, rng: random.Random) -> Vector:
    return [rng.uniform(-scale, scale) for _ in range(length)]


def _rand_mat(rows: int, cols: int, scale: float, rng: random.Random) -> Matrix:
    return [_rand_vec(cols, scale, rng) for _ in range(rows)]


def _vec_mat(vec: Vector, mat: Matrix) -> Vector:
    rows = len(mat)
    cols = len(mat[0])
    out = [0.0] * cols
    for r in range(rows):
        vr = vec[r]
        row_m = mat[r]
        for c in range(cols):
            out[c] += vr * row_m[c]
    return out


def _vec_mat_t(vec: Vector, mat: Matrix) -> Vector:
    """Compute vec @ mat^T where mat has shape [out_dim, in_dim]."""
    return [sum(v * w for v, w in zip(vec, row, strict=True)) for row in mat]


def _dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _softmax(scores: Vector) -> Vector:
    max_s = max(scores)
    exps = [math.exp(s - max_s) for s in scores]
    denom = sum(exps)
    return [e / denom for e in exps]


def _apply_rope(vec: Vector, pos: int, base: float = 10000.0) -> Vector:
    """Apply standard 2D pairwise Rotary Position Embedding to a vector."""
    dim = len(vec)
    out = [0.0] * dim
    for i in range(0, dim, 2):
        theta = pos / (base ** (i / dim))
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        x0, x1 = vec[i], vec[i + 1]
        out[i] = x0 * cos_t - x1 * sin_t
        out[i + 1] = x0 * sin_t + x1 * cos_t
    return out


def verify_mla_absorption(
    seq_len: int = 100,
    d_model: int = 64,
    num_heads: int = 4,
    d_nope: int = 16,
    d_rope: int = 8,
    d_c: int = 24,
    seed: int = 42,
) -> MLAAbsorptionResult:
    """Verify Naive Decompression MLA == Matrix-Absorbed MLA with Decoupled RoPE."""
    _require_positive_int(seq_len, "seq_len")
    _require_positive_int(d_model, "d_model")
    _require_positive_int(num_heads, "num_heads")
    _require_positive_int(d_nope, "d_nope")
    _require_positive_int(d_rope, "d_rope")
    _require_positive_int(d_c, "d_c")
    if d_rope % 2 != 0:
        raise ValueError(f"d_rope must be even for RoPE pairs, got {d_rope}")

    rng = random.Random(seed)
    scale = 1.0 / math.sqrt(d_nope + d_rope)

    # Projection weights
    w_dkv = _rand_mat(d_model, d_c, 0.25, rng)
    w_kr = _rand_mat(d_model, d_rope, 0.25, rng)

    # Per-head projections: Q_nope, Q_rope, W_UK [d_c, d_nope], W_UV [d_c, d_nope], W_O
    w_q_nope = [_rand_mat(d_model, d_nope, 0.25, rng) for _ in range(num_heads)]
    w_q_rope = [_rand_mat(d_model, d_rope, 0.25, rng) for _ in range(num_heads)]
    w_uk = [_rand_mat(d_c, d_nope, 0.25, rng) for _ in range(num_heads)]
    w_uv = [_rand_mat(d_c, d_nope, 0.25, rng) for _ in range(num_heads)]
    w_o = [_rand_mat(d_nope, d_model, 0.25, rng) for _ in range(num_heads)]

    # Build historical KV Cache for positions m = 0 .. seq_len - 1
    c_kv_cache: Matrix = []
    k_rope_cache_rotated: Matrix = []
    for pos in range(seq_len):
        h_m = _rand_vec(d_model, 1.0, rng)
        c_kv_cache.append(_vec_mat(h_m, w_dkv))
        k_r_raw = _vec_mat(h_m, w_kr)
        k_rope_cache_rotated.append(_apply_rope(k_r_raw, pos))

    # Current Decode token at position t = seq_len
    h_t = _rand_vec(d_model, 1.0, rng)
    q_nope = [_vec_mat(h_t, w_q_nope[h]) for h in range(num_heads)]
    q_rope_rot = [_apply_rope(_vec_mat(h_t, w_q_rope[h]), seq_len) for h in range(num_heads)]

    # =========================================================================
    # Path A: Naive Decompression MLA (reconstruct full K and V for all S)
    # =========================================================================
    naive_out = [0.0] * d_model
    for h in range(num_heads):
        # Explicitly decompress c_kv_cache [S, d_c] -> K_nope [S, d_nope], V [S, d_nope]
        k_nope_full = [_vec_mat(c_m, w_uk[h]) for c_m in c_kv_cache]
        v_full = [_vec_mat(c_m, w_uv[h]) for c_m in c_kv_cache]

        q_full = q_nope[h] + q_rope_rot[h]
        scores = [
            _dot(q_full, k_nope_full[m] + k_rope_cache_rotated[m]) * scale for m in range(seq_len)
        ]
        attn_w = _softmax(scores)

        # Weighted sum of decompressed V
        head_out = [0.0] * d_nope
        for m in range(seq_len):
            wm = attn_w[m]
            vm = v_full[m]
            for d in range(d_nope):
                head_out[d] += wm * vm[d]

        proj_out = _vec_mat(head_out, w_o[h])
        for d in range(d_model):
            naive_out[d] += proj_out[d]

    # =========================================================================
    # Path B: Matrix-Absorbed MLA (ZERO decompression of C_KV!)
    # =========================================================================
    absorbed_out = [0.0] * d_model
    for h in range(num_heads):
        # 1. Absorb W_UK^T into the single query row: [1, d_nope] @ [d_nope, d_c] -> [1, d_c]
        q_absorbed = _vec_mat_t(q_nope[h], w_uk[h])

        # 2. Score directly against compressed c_kv_cache + tiny decoupled RoPE branch
        scores = [
            (_dot(q_absorbed, c_kv_cache[m]) + _dot(q_rope_rot[h], k_rope_cache_rotated[m])) * scale
            for m in range(seq_len)
        ]
        attn_w = _softmax(scores)

        # 3. Weighted sum directly on compressed c_kv_cache -> single [1, d_c] latent vector
        u_h = [0.0] * d_c
        for m in range(seq_len):
            wm = attn_w[m]
            cm = c_kv_cache[m]
            for d in range(d_c):
                u_h[d] += wm * cm[d]

        # 4. Project ONLY this single [1, d_c] row through W_UV then W_O
        v_single = _vec_mat(u_h, w_uv[h])
        proj_out = _vec_mat(v_single, w_o[h])
        for d in range(d_model):
            absorbed_out[d] += proj_out[d]

    max_diff = max(abs(a - b) for a, b in zip(naive_out, absorbed_out, strict=True))
    naive_elems = seq_len * num_heads * 2 * d_nope
    absorbed_elems = seq_len * (d_c + d_rope)
    return MLAAbsorptionResult(
        seq_len=seq_len,
        d_model=d_model,
        num_heads=num_heads,
        d_nope=d_nope,
        d_rope=d_rope,
        d_c=d_c,
        naive_decompressed_kv_elements=naive_elems,
        absorbed_cached_kv_elements=absorbed_elems,
        kv_reduction_ratio=1.0 - (absorbed_elems / naive_elems),
        max_abs_diff=max_diff,
    )


def analyze_deepseek_v3_kv_scaling(
    num_layers: int = 61,
    num_heads: int = 128,
    head_dim: int = 128,
    gqa_kv_heads: int = 8,
    d_c: int = 512,
    d_rope: int = 64,
    bytes_per_elem: int = 2,
    batch_size: int = 128,
    ctx_len: int = 32768,
) -> list[MLAScalingStats]:
    """Compare KV Cache capacity and Decode read bandwidth across MHA, GQA, and MLA."""
    _require_positive_int(num_layers, "num_layers")
    _require_positive_int(num_heads, "num_heads")
    _require_positive_int(head_dim, "head_dim")
    _require_positive_int(gqa_kv_heads, "gqa_kv_heads")
    _require_positive_int(d_c, "d_c")
    _require_positive_int(d_rope, "d_rope")
    _require_positive_int(bytes_per_elem, "bytes_per_elem")
    _require_positive_int(batch_size, "batch_size")
    _require_positive_int(ctx_len, "ctx_len")

    mha_elems = 2 * num_heads * head_dim
    gqa_elems = 2 * gqa_kv_heads * head_dim
    mla_elems = d_c + d_rope

    configs = [
        ("MHA-128 (Baseline)", mha_elems, mha_elems),
        (f"GQA-{gqa_kv_heads} (Llama-3 Style)", gqa_elems, gqa_elems),
        ("MLA (Naive Decompress)", mla_elems, mha_elems),
        ("MLA (Matrix Absorbed)", mla_elems, mla_elems),
    ]

    results: list[MLAScalingStats] = []
    total_tokens = batch_size * ctx_len
    for name, cache_elems, read_elems in configs:
        cache_bytes_tok = cache_elems * bytes_per_elem * num_layers
        total_gb = (cache_bytes_tok * total_tokens) / 1e9
        decode_read_mb = (read_elems * bytes_per_elem * num_layers * ctx_len) / 1e6
        ratio = mha_elems / cache_elems
        results.append(
            MLAScalingStats(
                arch=name,
                kv_elements_per_tok_layer=cache_elems,
                kv_bytes_per_tok_all_layers=cache_bytes_tok,
                total_kv_gb_at_load=total_gb,
                decode_kv_read_mb_per_req=decode_read_mb,
                compression_vs_mha=ratio,
            )
        )
    return results


def main() -> None:
    print("=" * 68)
    print("[Exp 1] MLA Matrix Absorption + Decoupled RoPE Equivalence Check")
    print("=" * 68)
    res = verify_mla_absorption()
    print(
        f"Config: S={res.seq_len}, d_model={res.d_model}, heads={res.num_heads}, "
        f"d_nope={res.d_nope}, d_rope={res.d_rope}, d_c={res.d_c}"
    )
    print(f"Naive Decompressed KV Elements : {res.naive_decompressed_kv_elements}")
    print(f"MLA Absorbed Cached Elements   : {res.absorbed_cached_kv_elements}")
    print(f"KV Cache Reduction Ratio       : {res.kv_reduction_ratio * 100:.2f}%")
    print(f"Max Abs Diff (Naive vs Absorb) : {res.max_abs_diff:.10e}")

    print("\n" + "=" * 68)
    print("[Exp 2] DeepSeek-V3 Scale KV Cache (L=61, FP16, B=128, S=32768)")
    print("=" * 68)
    print(
        f"{'Architecture':<24} | {'Elem/Tok':>8} | {'Pool(GB)':>8} | "
        f"{'Read/Req(MB)':>12} | {'Ratio':>6}"
    )
    print("-" * 68)
    for st in analyze_deepseek_v3_kv_scaling():
        print(
            f"{st.arch:<24} | {st.kv_elements_per_tok_layer:8d} | "
            f"{st.total_kv_gb_at_load:8.1f} | {st.decode_kv_read_mb_per_req:12.1f} | "
            f"{st.compression_vs_mha:5.1f}x"
        )


if __name__ == "__main__":
    main()
