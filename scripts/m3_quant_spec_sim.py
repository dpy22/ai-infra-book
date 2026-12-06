"""Numerical verification and analytical models for Chapters 10-12 (M3).

Pure Python standard library implementation (zero torch/vllm/numpy dependencies) covering:
- Chapter 10: Symmetric/asymmetric INT4 quantization, outlier collapse, group-wise isolation,
  GPTQ second-order Hessian column-by-column compensation, AWQ activation-aware scaling,
  and W4A16 HBM bandwidth/metadata modeling.
- Chapter 11: W4A16 vs W8A8 Roofline crossover, SmoothQuant difficulty migration,
  FP8 (E4M3 / E5M2) software codecs, DeepSeek-V3 tile-wise (1x128) & block-wise (128x128)
  scaling, FP8/INT8 KV Cache quantization error, and MXFP4/NVFP4 microscaling accounting.
- Chapter 12: Speculative decoding rejection sampling exact marginal proof & Monte Carlo
  check, MAL / speedup / break-even modeling, and Medusa/EAGLE Tree Attention Mask
  construction & single-pass numerical equivalence verification.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

MIB = 1024**2
GIB = 1024**3


# =============================================================================
# Chapter 10: W4A16, Outliers, Group-wise, GPTQ Hessian & AWQ Scaling
# =============================================================================


@dataclass(frozen=True)
class QuantResult:
    """Result of uniform quantization and dequantization for a 1D vector."""

    scale: float
    zero_point: int
    quantized: tuple[int, ...]
    dequantized: tuple[float, ...]
    abs_errors: tuple[float, ...]
    max_abs_error: float
    mean_abs_error: float


@dataclass(frozen=True)
class GroupQuantResult:
    """Result of group-wise symmetric quantization."""

    group_size: int
    scales: tuple[float, ...]
    quantized: tuple[int, ...]
    dequantized: tuple[float, ...]
    abs_errors: tuple[float, ...]
    max_abs_error: float
    mean_abs_error: float


@dataclass(frozen=True)
class GPTQRowResult:
    """Result of quantizing a single weight row with GPTQ second-order compensation."""

    quantized: tuple[int, ...]
    dequantized: tuple[float, ...]
    scale: float
    rtn_output_mse: float
    gptq_output_mse: float
    mse_reduction_ratio: float


@dataclass(frozen=True)
class AWQMicroResult:
    """Result of the 4-channel AWQ activation-aware scaling micro-experiment."""

    y_true: float
    y_naive: float
    y_awq: float
    err_naive: float
    err_awq: float
    improvement_factor: float
    scales: tuple[float, ...]


@dataclass(frozen=True)
class W4A16MemoryAnalysis:
    """Storage and decode bandwidth analysis for W4A16 vs FP16 weights."""

    model_name: str
    params_billions: float
    group_size: int
    effective_bits: float
    fp16_weight_gb: float
    w4a16_weight_gb: float
    compression_ratio: float
    fp16_decode_floor_ms: float
    w4a16_decode_floor_ms: float
    bandwidth_speedup: float


def quantize_sym_int(values: tuple[float, ...] | list[float], bits: int = 4) -> QuantResult:
    """Perform uniform symmetric signed integer quantization and dequantization."""
    if not values:
        raise ValueError("values must be non-empty")
    if bits < 2 or bits > 16:
        raise ValueError("bits must be between 2 and 16")
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    max_abs = max(abs(v) for v in values)
    scale = max_abs / qmax if max_abs > 0.0 else 1.0
    quantized: list[int] = []
    dequantized: list[float] = []
    errors: list[float] = []
    for v in values:
        q = max(qmin, min(qmax, round(v / scale)))
        dq = q * scale
        quantized.append(q)
        dequantized.append(dq)
        errors.append(abs(v - dq))
    return QuantResult(
        scale=scale,
        zero_point=0,
        quantized=tuple(quantized),
        dequantized=tuple(dequantized),
        abs_errors=tuple(errors),
        max_abs_error=max(errors),
        mean_abs_error=sum(errors) / len(errors),
    )


def quantize_asym_int(values: tuple[float, ...] | list[float], bits: int = 4) -> QuantResult:
    """Perform uniform asymmetric unsigned integer quantization [0, 2^b - 1] with exact zero."""
    if not values:
        raise ValueError("values must be non-empty")
    if bits < 2 or bits > 16:
        raise ValueError("bits must be between 2 and 16")
    qmin = 0
    qmax = (1 << bits) - 1
    vmin = min(0.0, min(values))
    vmax = max(0.0, max(values))
    span = vmax - vmin
    scale = span / qmax if span > 0.0 else 1.0
    zero_point = max(qmin, min(qmax, round(-vmin / scale))) if span > 0.0 else 0
    quantized: list[int] = []
    dequantized: list[float] = []
    errors: list[float] = []
    for v in values:
        q = max(qmin, min(qmax, round(v / scale) + zero_point))
        dq = (q - zero_point) * scale
        quantized.append(q)
        dequantized.append(dq)
        errors.append(abs(v - dq))
    return QuantResult(
        scale=scale,
        zero_point=zero_point,
        quantized=tuple(quantized),
        dequantized=tuple(dequantized),
        abs_errors=tuple(errors),
        max_abs_error=max(errors),
        mean_abs_error=sum(errors) / len(errors),
    )


def quantize_groupwise_sym_int(
    values: tuple[float, ...] | list[float], group_size: int = 4, bits: int = 4
) -> GroupQuantResult:
    """Perform group-wise symmetric quantization to isolate extreme outliers."""
    if not values:
        raise ValueError("values must be non-empty")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    scales: list[float] = []
    quantized: list[int] = []
    dequantized: list[float] = []
    for start in range(0, len(values), group_size):
        chunk = values[start : start + group_size]
        res = quantize_sym_int(chunk, bits=bits)
        scales.append(res.scale)
        quantized.extend(res.quantized)
        dequantized.extend(res.dequantized)
    errors = [abs(a - b) for a, b in zip(values, dequantized, strict=True)]
    return GroupQuantResult(
        group_size=group_size,
        scales=tuple(scales),
        quantized=tuple(quantized),
        dequantized=tuple(dequantized),
        abs_errors=tuple(errors),
        max_abs_error=max(errors),
        mean_abs_error=sum(errors) / len(errors),
    )


def effective_bits_per_weight(
    weight_bits: int = 4,
    group_size: int = 128,
    scale_bits: int = 16,
    zero_point_bits: int = 4,
) -> float:
    """Compute effective storage bits per weight including group-wise quantization metadata."""
    if weight_bits <= 0 or group_size <= 0 or scale_bits < 0 or zero_point_bits < 0:
        raise ValueError("bit widths must be non-negative and weight_bits/group_size positive")
    return weight_bits + (scale_bits + zero_point_bits) / group_size


def _cholesky_lower(matrix: list[list[float]]) -> list[list[float]]:
    """Compute lower-triangular Cholesky factor L such that L @ L.T = matrix."""
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            acc = sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                diag = matrix[i][i] - acc
                if diag <= 0.0:
                    raise ValueError("Matrix is not positive definite")
                lower[i][j] = math.sqrt(diag)
            else:
                lower[i][j] = (matrix[i][j] - acc) / lower[j][j]
    return lower


def _invert_spd_matrix(matrix: list[list[float]]) -> list[list[float]]:
    """Invert a symmetric positive-definite matrix via Cholesky factorization."""
    n = len(matrix)
    lower = _cholesky_lower(matrix)
    # Solve L @ Y = I (lower triangular forward substitution)
    inv_l = [[0.0] * n for _ in range(n)]
    for col in range(n):
        for row in range(col, n):
            rhs = 1.0 if row == col else 0.0
            acc = sum(lower[row][k] * inv_l[k][col] for k in range(col, row))
            inv_l[row][col] = (rhs - acc) / lower[row][row]
    # H^-1 = L^-T @ L^-1
    inv = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            inv[i][j] = sum(inv_l[k][i] * inv_l[k][j] for k in range(max(i, j), n))
    return inv


def compute_hessian(
    activations: list[list[float]], damp_ratio: float = 0.01
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute damped Hessian H = (2/N) X^T X + lambda I and its inverse H^-1."""
    if not activations or not activations[0]:
        raise ValueError("activations must be a non-empty 2D matrix")
    n_samples = len(activations)
    dim = len(activations[0])
    if any(len(row) != dim for row in activations):
        raise ValueError("all activation rows must share the same dimension")
    if damp_ratio < 0.0:
        raise ValueError("damp_ratio must be non-negative")

    hess = [[0.0] * dim for _ in range(dim)]
    scale = 2.0 / n_samples
    for row in activations:
        for i in range(dim):
            xi = row[i]
            for j in range(i, dim):
                hess[i][j] += scale * xi * row[j]
    for i in range(dim):
        for j in range(i):
            hess[i][j] = hess[j][i]

    mean_diag = sum(hess[i][i] for i in range(dim)) / dim
    damp = damp_ratio * mean_diag if mean_diag > 0.0 else 1e-6
    for i in range(dim):
        hess[i][i] += damp
    return hess, _invert_spd_matrix(hess)


def gptq_quantize_row(
    weights: tuple[float, ...] | list[float],
    activations: list[list[float]],
    *,
    bits: int = 4,
    damp_ratio: float = 0.01,
    use_cholesky: bool = True,
) -> GPTQRowResult:
    """Quantize one weight row with GPTQ second-order Hessian error compensation.

    Supports both the Cholesky-of-H^-1 formulation (Frantar et al., ICLR 2023) and
    explicit remaining-submatrix inversion so unit tests can verify exact equivalence.
    """
    dim = len(weights)
    if dim == 0:
        raise ValueError("weights must be non-empty")
    hess, h_inv = compute_hessian(activations, damp_ratio=damp_ratio)
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    max_abs = max(abs(v) for v in weights)
    scale = max_abs / qmax if max_abs > 0.0 else 1.0

    # Baseline RTN (round-to-nearest) using identical scale
    rtn_deq = [max(qmin, min(qmax, round(w / scale))) * scale for w in weights]

    # GPTQ column-by-column quantization with error compensation
    work = list(weights)
    quantized: list[int] = []
    dequantized: list[float] = []

    if use_cholesky:
        # H^-1 = L @ L^T; column j of L matches row j of U = L^T in GPTQ Algorithm 1
        chol_l = _cholesky_lower(h_inv)
        for j in range(dim):
            w_cur = work[j]
            q_j = max(qmin, min(qmax, round(w_cur / scale)))
            w_hat = q_j * scale
            quantized.append(q_j)
            dequantized.append(w_hat)
            err = (w_cur - w_hat) / chol_l[j][j]
            for k in range(j + 1, dim):
                work[k] -= err * chol_l[k][j]
    else:
        for j in range(dim):
            w_cur = work[j]
            q_j = max(qmin, min(qmax, round(w_cur / scale)))
            w_hat = q_j * scale
            quantized.append(q_j)
            dequantized.append(w_hat)
            if j + 1 < dim:
                sub_h = [row[j:] for row in hess[j:]]
                sub_inv = _invert_spd_matrix(sub_h)
                err = (w_cur - w_hat) / sub_inv[0][0]
                for offset in range(1, dim - j):
                    work[j + offset] -= err * sub_inv[offset][0]

    def _output_mse(w_hat_vec: list[float]) -> float:
        total = 0.0
        for row in activations:
            y_true = sum(x * w for x, w in zip(row, weights, strict=True))
            y_hat = sum(x * w for x, w in zip(row, w_hat_vec, strict=True))
            diff = y_true - y_hat
            total += diff * diff
        return total / len(activations)

    rtn_mse = _output_mse(rtn_deq)
    gptq_mse = _output_mse(dequantized)
    reduction = rtn_mse / gptq_mse if gptq_mse > 0.0 else math.inf
    return GPTQRowResult(
        quantized=tuple(quantized),
        dequantized=tuple(dequantized),
        scale=scale,
        rtn_output_mse=rtn_mse,
        gptq_output_mse=gptq_mse,
        mse_reduction_ratio=reduction,
    )


def run_awq_micro_experiment(
    x_activation: tuple[float, ...] = (1.0, 2.0, 50.0, 1.5),
    w_channel: tuple[float, ...] = (0.2, 0.4, 0.1, 0.3),
    alpha: float = 0.5,
    bits: int = 4,
) -> AWQMicroResult:
    """Run the 4-channel AWQ activation-aware scaling micro-experiment (6.93x error reduction)."""
    if len(x_activation) != len(w_channel) or not x_activation:
        raise ValueError("x_activation and w_channel must be non-empty and same length")
    y_true = sum(x * w for x, w in zip(x_activation, w_channel, strict=True))
    naive = quantize_sym_int(w_channel, bits=bits)
    y_naive = sum(x * w for x, w in zip(x_activation, naive.dequantized, strict=True))
    err_naive = abs(y_true - y_naive)

    scales = tuple(max(abs(x), 1e-6) ** alpha for x in x_activation)
    w_scaled = [w * s for w, s in zip(w_channel, scales, strict=True)]
    x_scaled = [x / s for x, s in zip(x_activation, scales, strict=True)]
    awq_q = quantize_sym_int(w_scaled, bits=bits)
    y_awq = sum(x * w for x, w in zip(x_scaled, awq_q.dequantized, strict=True))
    err_awq = abs(y_true - y_awq)
    improvement = err_naive / err_awq if err_awq > 0.0 else math.inf
    return AWQMicroResult(
        y_true=y_true,
        y_naive=y_naive,
        y_awq=y_awq,
        err_naive=err_naive,
        err_awq=err_awq,
        improvement_factor=improvement,
        scales=scales,
    )


def analyze_w4a16_memory_and_floor(
    model_name: str,
    params_billions: float,
    hbm_bw_gbs: float,
    *,
    group_size: int = 128,
    zero_point_bits: int = 4,
) -> W4A16MemoryAnalysis:
    """Compute FP16 vs W4A16 weight footprint and single-request decode bandwidth floor."""
    if params_billions <= 0.0 or hbm_bw_gbs <= 0.0:
        raise ValueError("params_billions and hbm_bw_gbs must be positive")
    eff_bits = effective_bits_per_weight(
        weight_bits=4, group_size=group_size, scale_bits=16, zero_point_bits=zero_point_bits
    )
    fp16_gb = params_billions * 2.0
    w4a16_gb = params_billions * (eff_bits / 8.0)
    fp16_ms = fp16_gb / hbm_bw_gbs * 1000.0
    w4a16_ms = w4a16_gb / hbm_bw_gbs * 1000.0
    return W4A16MemoryAnalysis(
        model_name=model_name,
        params_billions=params_billions,
        group_size=group_size,
        effective_bits=eff_bits,
        fp16_weight_gb=fp16_gb,
        w4a16_weight_gb=w4a16_gb,
        compression_ratio=fp16_gb / w4a16_gb,
        fp16_decode_floor_ms=fp16_ms,
        w4a16_decode_floor_ms=w4a16_ms,
        bandwidth_speedup=fp16_ms / w4a16_ms,
    )


# =============================================================================
# Chapter 11: W8A8 Roofline Crossover, SmoothQuant, FP8 & KV Quantization
# =============================================================================


@dataclass(frozen=True)
class RooflineCrossoverResult:
    """Roofline crossover between W4A16 (FP16 TC) and W8A8 (FP8/INT8 TC)."""

    gpu_name: str
    w4a16_ridge_tokens: float
    w8a8_ridge_tokens: float
    crossover_tokens: float
    peak_compute_advantage: float


@dataclass(frozen=True)
class SmoothQuantResult:
    """Error comparison between naive W8A8 INT8 and SmoothQuant W8A8 INT8."""

    alpha: float
    scales: tuple[float, ...]
    naive_rel_l2_error: float
    smooth_rel_l2_error: float
    error_reduction_factor: float
    x_max_before: float
    x_max_after: float
    w_max_before: float
    w_max_after: float


@dataclass(frozen=True)
class FP8ScalingComparison:
    """Comparison of Per-Tensor FP8 vs Tile/Block-wise FP8 (DeepSeek-V3 style)."""

    per_tensor_rel_l2: float
    fine_grained_rel_l2: float
    mean_token_per_tensor_rel_l2: float
    mean_token_fine_grained_rel_l2: float
    error_reduction_factor: float
    per_tensor_max_err: float
    fine_grained_max_err: float


@dataclass(frozen=True)
class KVQuantResult:
    """Attention output fidelity and memory capacity under FP8/INT8 KV Cache quantization."""

    fp16_kv_bytes_per_token: int
    quant_kv_bytes_per_token: float
    memory_saving_ratio: float
    k_per_tensor_rel_err: float
    k_per_token_rel_err: float
    k_per_channel_rel_err: float
    v_per_token_rel_err: float


def analyze_w4a16_vs_w8a8_crossover(
    gpu_name: str = "H100 SXM5",
    fp16_tflops: float = 989.0,
    fp8_tflops: float = 1979.0,
    hbm_bw_tbs: float = 3.35,
    w4a16_eff_bits: float = 4.0,
    w8a8_eff_bits: float = 8.0,
) -> RooflineCrossoverResult:
    """Compute Roofline ridge tokens and crossover token count between W4A16 and W8A8.

    For a linear layer with P parameters and M batched tokens:
    - FLOPs = 2 * P * M
    - Weight bytes = P * (eff_bits / 8)
    - W4A16 time = max(P * b4 / BW, 2 * P * M / C_fp16)
    - W8A8 time  = max(P * b8 / BW, 2 * P * M / C_fp8)
    """
    if fp16_tflops <= 0 or fp8_tflops <= 0 or hbm_bw_tbs <= 0:
        raise ValueError("Hardware compute and bandwidth specs must be positive")
    if w4a16_eff_bits <= 0 or w8a8_eff_bits <= 0:
        raise ValueError("Effective bit widths must be positive")
    b4 = w4a16_eff_bits / 8.0
    b8 = w8a8_eff_bits / 8.0
    w4_ridge = (fp16_tflops / hbm_bw_tbs) * b4 / 2.0
    w8_ridge = (fp8_tflops / hbm_bw_tbs) * b8 / 2.0
    # Crossover occurs when W4A16 compute time equals W8A8 bandwidth time
    crossover = (fp16_tflops / hbm_bw_tbs) * b8 / 2.0
    return RooflineCrossoverResult(
        gpu_name=gpu_name,
        w4a16_ridge_tokens=w4_ridge,
        w8a8_ridge_tokens=w8_ridge,
        crossover_tokens=crossover,
        peak_compute_advantage=fp8_tflops / fp16_tflops,
    )


def smoothquant_migrate_and_compare(
    activations: list[list[float]],
    weights: list[list[float]],
    *,
    alpha: float = 0.5,
    bits: int = 8,
) -> SmoothQuantResult:
    """Compare naive per-tensor W8A8 INT8 vs SmoothQuant migrated W8A8 INT8.

    activations: shape [M, C_in]
    weights:     shape [C_in, C_out]
    """
    if not activations or not weights:
        raise ValueError("activations and weights must be non-empty")
    m_rows = len(activations)
    c_in = len(activations[0])
    c_out = len(weights[0])
    if len(weights) != c_in:
        raise ValueError("weights row count must match activation column count")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")

    def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        out = [[0.0] * len(b[0]) for _ in range(len(a))]
        for i in range(len(a)):
            for j in range(len(b[0])):
                out[i][j] = sum(a[i][k] * b[k][j] for k in range(len(b)))
        return out

    def _quant_matrix_per_tensor(mat: list[list[float]]) -> list[list[float]]:
        flat = [v for row in mat for v in row]
        q_res = quantize_sym_int(flat, bits=bits)
        cols = len(mat[0])
        return [list(q_res.dequantized[i * cols : (i + 1) * cols]) for i in range(len(mat))]

    def _rel_l2(ref: list[list[float]], approx: list[list[float]]) -> float:
        num = sum(
            (ref[i][j] - approx[i][j]) ** 2 for i in range(len(ref)) for j in range(len(ref[0]))
        )
        den = sum(ref[i][j] ** 2 for i in range(len(ref)) for j in range(len(ref[0])))
        return math.sqrt(num / den) if den > 0.0 else 0.0

    y_ref = _matmul(activations, weights)
    y_naive = _matmul(_quant_matrix_per_tensor(activations), _quant_matrix_per_tensor(weights))
    naive_err = _rel_l2(y_ref, y_naive)

    # Channel-wise max|X_j| and max|W_j|
    x_col_max = [max(abs(activations[i][k]) for i in range(m_rows)) for k in range(c_in)]
    w_row_max = [max(abs(weights[k][j]) for j in range(c_out)) for k in range(c_in)]
    scales = tuple(
        (max(x_col_max[k], 1e-6) ** alpha) / (max(w_row_max[k], 1e-6) ** (1.0 - alpha))
        for k in range(c_in)
    )
    x_smooth = [[activations[i][k] / scales[k] for k in range(c_in)] for i in range(m_rows)]
    w_smooth = [[weights[k][j] * scales[k] for j in range(c_out)] for k in range(c_in)]
    y_smooth = _matmul(_quant_matrix_per_tensor(x_smooth), _quant_matrix_per_tensor(w_smooth))
    smooth_err = _rel_l2(y_ref, y_smooth)

    return SmoothQuantResult(
        alpha=alpha,
        scales=scales,
        naive_rel_l2_error=naive_err,
        smooth_rel_l2_error=smooth_err,
        error_reduction_factor=naive_err / smooth_err if smooth_err > 0.0 else math.inf,
        x_max_before=max(x_col_max),
        x_max_after=max(abs(v) for row in x_smooth for v in row),
        w_max_before=max(w_row_max),
        w_max_after=max(abs(v) for row in w_smooth for v in row),
    )


def _build_fp8_grid(exp_bits: int, mant_bits: int, max_finite: float) -> tuple[float, ...]:
    """Enumerate all exact non-negative finite magnitudes representable in an FP8 format."""
    bias = (1 << (exp_bits - 1)) - 1
    values: set[float] = {0.0}
    max_exp_field = (1 << exp_bits) - 1
    for exp_field in range(max_exp_field + 1):
        for mant_field in range(1 << mant_bits):
            if exp_field == 0:
                val = (mant_field / (1 << mant_bits)) * (2.0 ** (1 - bias))
            else:
                val = (1.0 + mant_field / (1 << mant_bits)) * (2.0 ** (exp_field - bias))
            if val <= max_finite + 1e-12:
                values.add(val)
    return tuple(sorted(values))


FP8_E4M3_MAX = 448.0
FP8_E5M2_MAX = 57344.0
FP8_E4M3_POS_GRID: tuple[float, ...] = _build_fp8_grid(4, 3, FP8_E4M3_MAX)
FP8_E5M2_POS_GRID: tuple[float, ...] = _build_fp8_grid(5, 2, FP8_E5M2_MAX)
FP4_E2M1_POS_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def quantize_float_grid_scalar(val: float, pos_grid: tuple[float, ...]) -> float:
    """Round a scalar to the nearest representable value on a symmetric float grid."""
    if val == 0.0:
        return 0.0
    sign = -1.0 if val < 0.0 else 1.0
    mag = abs(val)
    if mag >= pos_grid[-1]:
        return sign * pos_grid[-1]
    # Binary search nearest neighbor (ties to even index in grid)
    lo, hi = 0, len(pos_grid) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if pos_grid[mid] <= mag:
            lo = mid
        else:
            hi = mid
    d_lo = mag - pos_grid[lo]
    d_hi = pos_grid[hi] - mag
    if d_lo < d_hi or (d_lo == d_hi and lo % 2 == 0):
        return sign * pos_grid[lo]
    return sign * pos_grid[hi]


def quantize_fp8_block(values: list[float], fmt: str = "e4m3") -> tuple[float, list[float]]:
    """Scale and quantize a 1D block into FP8 E4M3 or E5M2, then dequantize to FP32."""
    if fmt == "e4m3":
        grid, fmax = FP8_E4M3_POS_GRID, FP8_E4M3_MAX
    elif fmt == "e5m2":
        grid, fmax = FP8_E5M2_POS_GRID, FP8_E5M2_MAX
    else:
        raise ValueError(f"Unsupported FP8 format: {fmt}")
    max_abs = max((abs(v) for v in values), default=0.0)
    scale = max_abs / fmax if max_abs > 0.0 else 1.0
    deq = [quantize_float_grid_scalar(v / scale, grid) * scale for v in values]
    return scale, deq


def compare_fp8_per_tensor_vs_blockwise(
    activations: list[list[float]],
    weights: list[list[float]],
    *,
    tile_k: int = 128,
    block_n: int = 128,
) -> FP8ScalingComparison:
    """Compare Per-Tensor FP8 E4M3 vs DeepSeek-V3 Tile-wise (1xK) / Block-wise (KxN) FP8 GEMM."""
    m_rows = len(activations)
    k_dim = len(activations[0])
    n_cols = len(weights[0])
    if len(weights) != k_dim:
        raise ValueError("Dimension mismatch between activations and weights")

    def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        out = [[0.0] * n_cols for _ in range(m_rows)]
        for i in range(m_rows):
            for j in range(n_cols):
                out[i][j] = sum(a[i][k] * b[k][j] for k in range(k_dim))
        return out

    y_ref = _matmul(activations, weights)

    # 1. Per-Tensor FP8 E4M3
    _, a_flat = quantize_fp8_block([v for row in activations for v in row], fmt="e4m3")
    _, w_flat = quantize_fp8_block([v for row in weights for v in row], fmt="e4m3")
    a_pt = [a_flat[i * k_dim : (i + 1) * k_dim] for i in range(m_rows)]
    w_pt = [w_flat[k * n_cols : (k + 1) * n_cols] for k in range(k_dim)]
    y_pt = _matmul(a_pt, w_pt)

    # 2. Tile-wise (1 x tile_k) activations + Block-wise (tile_k x block_n) weights + FP32 accum
    y_fg = [[0.0] * n_cols for _ in range(m_rows)]
    for k0 in range(0, k_dim, tile_k):
        k1 = min(k0 + tile_k, k_dim)
        # Tile-wise quantization for each activation row
        a_tiles = [quantize_fp8_block(activations[i][k0:k1], fmt="e4m3")[1] for i in range(m_rows)]
        for n0 in range(0, n_cols, block_n):
            n1 = min(n0 + block_n, n_cols)
            w_block_flat = [weights[k][j] for k in range(k0, k1) for j in range(n0, n1)]
            _, w_block_dq = quantize_fp8_block(w_block_flat, fmt="e4m3")
            w_width = n1 - n0
            # High-precision FP32 accumulation across K tiles
            for i in range(m_rows):
                a_tile = a_tiles[i]
                for local_j in range(w_width):
                    acc = 0.0
                    for local_k in range(k1 - k0):
                        acc += a_tile[local_k] * w_block_dq[local_k * w_width + local_j]
                    y_fg[i][n0 + local_j] += acc

    def _metrics(approx: list[list[float]]) -> tuple[float, float, float]:
        sq_err = 0.0
        sq_ref = 0.0
        max_e = 0.0
        row_rels: list[float] = []
        for i in range(m_rows):
            r_err = 0.0
            r_ref = 0.0
            for j in range(n_cols):
                diff = abs(y_ref[i][j] - approx[i][j])
                max_e = max(max_e, diff)
                r_err += diff * diff
                r_ref += y_ref[i][j] * y_ref[i][j]
            sq_err += r_err
            sq_ref += r_ref
            row_rels.append(math.sqrt(r_err / r_ref) if r_ref > 0.0 else 0.0)
        global_rel = math.sqrt(sq_err / sq_ref) if sq_ref > 0.0 else 0.0
        mean_row_rel = sum(row_rels) / len(row_rels)
        return global_rel, mean_row_rel, max_e

    pt_rel, pt_row_rel, pt_max = _metrics(y_pt)
    fg_rel, fg_row_rel, fg_max = _metrics(y_fg)
    return FP8ScalingComparison(
        per_tensor_rel_l2=pt_rel,
        fine_grained_rel_l2=fg_rel,
        mean_token_per_tensor_rel_l2=pt_row_rel,
        mean_token_fine_grained_rel_l2=fg_row_rel,
        error_reduction_factor=pt_row_rel / fg_row_rel if fg_row_rel > 0.0 else math.inf,
        per_tensor_max_err=pt_max,
        fine_grained_max_err=fg_max,
    )


def simulate_kv_cache_quantization(
    *,
    num_layers: int = 80,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    seq_len: int = 32,
    seed: int = 42,
) -> KVQuantResult:
    """Compare Per-Tensor, Per-Token, and Per-Channel INT8 quantization on K/V with spikes."""
    rng = random.Random(seed)
    d = 32  # compact simulation head_dim for fast deterministic verification
    q = [rng.gauss(0.0, 0.6) for _ in range(d)]
    # K has persistent channel outliers (classic KIVI / KVQuant empirical finding)
    k_mat: list[list[float]] = []
    v_mat: list[list[float]] = []
    for _ in range(seq_len):
        k_row = [rng.gauss(0.0, 0.5) for _ in range(d)]
        k_row[3] = rng.gauss(22.0, 1.5)  # persistent channel outlier in K
        k_row[11] = rng.gauss(-18.0, 1.2)
        k_mat.append(k_row)
        v_mat.append([rng.gauss(0.0, 0.7) for _ in range(d)])

    def _attn(k_use: list[list[float]], v_use: list[list[float]]) -> list[float]:
        inv_sqrt = 1.0 / math.sqrt(d)
        logits = [sum(q[c] * k_use[t][c] for c in range(d)) * inv_sqrt for t in range(seq_len)]
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        s = sum(exps)
        probs = [e / s for e in exps]
        return [sum(probs[t] * v_use[t][c] for t in range(seq_len)) for c in range(d)]

    def _rel_err(ref: list[float], cand: list[float]) -> float:
        num = sum((a - b) ** 2 for a, b in zip(ref, cand, strict=True))
        den = sum(a * a for a in ref)
        return math.sqrt(num / den) if den > 0.0 else 0.0

    ref_out = _attn(k_mat, v_mat)

    # K Per-Tensor INT8 (using INT8 to clearly expose outlier dynamic range pressure)
    k_flat_q = quantize_sym_int([v for row in k_mat for v in row], bits=8).dequantized
    k_pt = [list(k_flat_q[t * d : (t + 1) * d]) for t in range(seq_len)]

    # K Per-Token INT8 (each token still contains the channel spike -> hurts non-spike channels)
    k_tok = [list(quantize_sym_int(row, bits=8).dequantized) for row in k_mat]

    # K Per-Channel INT8 (isolates persistent channel spike across tokens!)
    k_ch = [[0.0] * d for _ in range(seq_len)]
    for c in range(d):
        col = [k_mat[t][c] for t in range(seq_len)]
        col_dq = quantize_sym_int(col, bits=8).dequantized
        for t in range(seq_len):
            k_ch[t][c] = col_dq[t]

    # V Per-Token INT8 (smooth across channels -> per-token works cleanly)
    v_tok = [list(quantize_sym_int(row, bits=8).dequantized) for row in v_mat]

    fp16_bytes = 2 * num_layers * num_kv_heads * head_dim * 2
    # FP8/INT8 KV payload (1B/elem) + 1 FP16 scale (2B) per head per token for K and V
    quant_bytes = 2 * num_layers * num_kv_heads * (head_dim * 1.0 + 2.0)

    return KVQuantResult(
        fp16_kv_bytes_per_token=fp16_bytes,
        quant_kv_bytes_per_token=quant_bytes,
        memory_saving_ratio=1.0 - quant_bytes / fp16_bytes,
        k_per_tensor_rel_err=_rel_err(ref_out, _attn(k_pt, v_mat)),
        k_per_token_rel_err=_rel_err(ref_out, _attn(k_tok, v_mat)),
        k_per_channel_rel_err=_rel_err(ref_out, _attn(k_ch, v_mat)),
        v_per_token_rel_err=_rel_err(ref_out, _attn(k_mat, v_tok)),
    )


def analyze_microscaling_formats() -> dict[str, dict[str, float]]:
    """Compare effective bits/param and scale overhead for MXFP4, NVFP4, and INT4-g128."""
    return {
        "W4A16_INT4_g128_sym": {
            "group_size": 128.0,
            "scale_bits": 16.0,
            "effective_bits": effective_bits_per_weight(4, 128, 16, 0),
        },
        "MXFP4_E2M1_g32": {
            "group_size": 32.0,
            "scale_bits": 8.0,  # OCP E8M0 shared exponent
            "effective_bits": effective_bits_per_weight(4, 32, 8, 0),
        },
        "NVFP4_E2M1_g16": {
            "group_size": 16.0,
            "scale_bits": 8.0,  # FP8 E4M3 micro-scale (+ negligible per-tensor FP32 scale)
            "effective_bits": effective_bits_per_weight(4, 16, 8, 0),
        },
    }


# =============================================================================
# Chapter 12: Speculative Decoding, Rejection Sampling & Tree Attention Mask
# =============================================================================


@dataclass(frozen=True)
class RejectionSamplingCheck:
    """Analytical and Monte Carlo verification of lossless speculative rejection sampling."""

    acceptance_prob: float
    residual_dist: tuple[float, ...]
    analytical_marginal: tuple[float, ...]
    max_analytical_err: float
    empirical_marginal: tuple[float, ...]
    monte_carlo_tvd: float


@dataclass(frozen=True)
class SpeculativeSpeedupResult:
    """Analytical MAL and end-to-end speedup for speculative decoding."""

    alpha: float
    draft_k: int
    mal: float
    speedup: float
    breakeven_mal: float


@dataclass(frozen=True)
class TreeAttentionVerification:
    """Verification that single-pass Tree Attention matches branch-by-branch causal attention."""

    num_prefix: int
    num_tree_nodes: int
    tree_mask: tuple[tuple[int, ...], ...]
    position_ids: tuple[int, ...]
    max_abs_diff: float


def verify_rejection_sampling_equivalence(
    target_p: tuple[float, ...],
    draft_q: tuple[float, ...],
    *,
    num_trials: int = 80_000,
    seed: int = 42,
) -> RejectionSamplingCheck:
    """Verify P_final(x) == p(x) both analytically and via deterministic Monte Carlo sampling."""
    if len(target_p) != len(draft_q) or not target_p:
        raise ValueError("target_p and draft_q must be non-empty and have equal length")
    if abs(sum(target_p) - 1.0) > 1e-6 or abs(sum(draft_q) - 1.0) > 1e-6:
        raise ValueError("target_p and draft_q must each sum to 1.0")
    if any(p < 0.0 for p in target_p) or any(q < 0.0 for q in draft_q):
        raise ValueError("probabilities must be non-negative")

    vocab = len(target_p)
    accept_mass = sum(min(p, q) for p, q in zip(target_p, draft_q, strict=True))
    reject_mass = max(0.0, 1.0 - accept_mass)
    raw_res = [max(0.0, p - q) for p, q in zip(target_p, draft_q, strict=True)]
    res_sum = sum(raw_res)
    residual = (
        tuple(v / res_sum for v in raw_res) if res_sum > 1e-15 else tuple(0.0 for _ in range(vocab))
    )

    analytical = tuple(
        min(p, q) + reject_mass * r for p, q, r in zip(target_p, draft_q, residual, strict=True)
    )
    max_ana_err = max(abs(a - p) for a, p in zip(analytical, target_p, strict=True))

    # Monte Carlo simulation
    rng = random.Random(seed)
    counts = [0] * vocab
    for _ in range(num_trials):
        # Sample x ~ q
        u = rng.random()
        cdf = 0.0
        x = vocab - 1
        for idx, qv in enumerate(draft_q):
            cdf += qv
            if u <= cdf:
                x = idx
                break
        accept_ratio = 1.0 if draft_q[x] == 0.0 else min(1.0, target_p[x] / draft_q[x])
        if rng.random() <= accept_ratio:
            counts[x] += 1
        else:
            # Sample correction token from residual distribution p'
            u2 = rng.random()
            cdf2 = 0.0
            corr = vocab - 1
            for idx, rv in enumerate(residual):
                cdf2 += rv
                if u2 <= cdf2:
                    corr = idx
                    break
            counts[corr] += 1

    empirical = tuple(c / num_trials for c in counts)
    tvd = 0.5 * sum(abs(e - p) for e, p in zip(empirical, target_p, strict=True))
    return RejectionSamplingCheck(
        acceptance_prob=accept_mass,
        residual_dist=residual,
        analytical_marginal=analytical,
        max_analytical_err=max_ana_err,
        empirical_marginal=empirical,
        monte_carlo_tvd=tvd,
    )


def speculative_mal(alpha: float, draft_k: int) -> float:
    """Compute Mean Acceptance Length: MAL = 1 + sum_{i=1}^K alpha^i."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if draft_k < 0:
        raise ValueError("draft_k must be non-negative")
    if abs(1.0 - alpha) < 1e-12:
        return float(draft_k + 1)
    return (1.0 - alpha ** (draft_k + 1)) / (1.0 - alpha)


def speculative_speedup(
    alpha: float,
    draft_k: int,
    t_target_ms: float,
    t_draft_ms: float,
    t_overhead_ms: float = 0.0,
) -> SpeculativeSpeedupResult:
    """Compute analytical speculative decoding speedup and break-even MAL."""
    if t_target_ms <= 0.0 or t_draft_ms < 0.0 or t_overhead_ms < 0.0:
        raise ValueError("t_target_ms must be positive and draft/overhead non-negative")
    mal = speculative_mal(alpha, draft_k)
    denom = 1.0 + draft_k * (t_draft_ms / t_target_ms) + (t_overhead_ms / t_target_ms)
    return SpeculativeSpeedupResult(
        alpha=alpha,
        draft_k=draft_k,
        mal=mal,
        speedup=mal / denom,
        breakeven_mal=denom,
    )


def build_tree_attention_mask(
    num_prefix: int, parents: tuple[int, ...]
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Build exact (num_prefix + M) x (num_prefix + M) Tree Attention Mask and depth positions.

    `parents` has length M (number of candidate draft tree nodes).
    `parents[i] == -1` indicates a root child immediately following the prefix;
    `0 <= parents[i] < i` indicates node `i` is a child of tree node `parents[i]`.
    """
    if num_prefix <= 0:
        raise ValueError("num_prefix must be positive")
    if not parents:
        raise ValueError("parents must be non-empty")
    m_nodes = len(parents)
    for idx, p in enumerate(parents):
        if p < -1 or p >= idx:
            raise ValueError(f"Invalid topological parent {p} for tree node {idx}")

    total = num_prefix + m_nodes
    mask = [[0] * total for _ in range(total)]

    # Standard causal mask for prefix tokens
    for i in range(num_prefix):
        for j in range(i + 1):
            mask[i][j] = 1

    # Prefix positions 0..num_prefix-1, tree node positions = num_prefix + depth
    depths = [0] * m_nodes
    for idx, p in enumerate(parents):
        depths[idx] = 0 if p == -1 else depths[p] + 1
        row = num_prefix + idx
        # Every tree node attends to the entire prefix
        for j in range(num_prefix):
            mask[row][j] = 1
        # Plus itself and all strict ancestors along its root-to-node path
        cur = idx
        while cur != -1:
            mask[row][num_prefix + cur] = 1
            cur = parents[cur]

    positions = tuple(range(num_prefix)) + tuple(num_prefix + d for d in depths)
    return tuple(tuple(r) for r in mask), positions


def verify_tree_attention_equivalence(
    num_prefix: int = 3,
    parents: tuple[int, ...] = (-1, 0, 0, 1, 2),
    head_dim: int = 8,
    seed: int = 42,
) -> TreeAttentionVerification:
    """Verify single-pass Tree Attention matches independent branch-by-branch causal attention."""
    tree_mask, pos_ids = build_tree_attention_mask(num_prefix, parents)
    total = num_prefix + len(parents)
    rng = random.Random(seed)
    q = [[rng.gauss(0.0, 1.0) for _ in range(head_dim)] for _ in range(total)]
    k = [[rng.gauss(0.0, 1.0) for _ in range(head_dim)] for _ in range(total)]
    v = [[rng.gauss(0.0, 1.0) for _ in range(head_dim)] for _ in range(total)]
    inv_sqrt = 1.0 / math.sqrt(head_dim)

    # 1. Single parallel forward pass using tree_mask
    tree_out: list[list[float]] = []
    for i in range(total):
        visible = [j for j in range(total) if tree_mask[i][j] == 1]
        scores = [sum(q[i][d] * k[j][d] for d in range(head_dim)) * inv_sqrt for j in visible]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        denom = sum(exps)
        probs = [e / denom for e in exps]
        out_i = [
            sum(probs[idx] * v[visible[idx]][d] for idx in range(len(visible)))
            for d in range(head_dim)
        ]
        tree_out.append(out_i)

    # 2. Independent branch-by-branch standard causal attention for every tree node
    max_diff = 0.0
    for node_idx in range(len(parents)):
        # Reconstruct unique root-to-node path
        path: list[int] = []
        cur = node_idx
        while cur != -1:
            path.append(num_prefix + cur)
            cur = parents[cur]
        path.reverse()
        seq_indices = list(range(num_prefix)) + path
        qi = q[num_prefix + node_idx]
        scores = [sum(qi[d] * k[j][d] for d in range(head_dim)) * inv_sqrt for j in seq_indices]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        denom = sum(exps)
        probs = [e / denom for e in exps]
        branch_out = [
            sum(probs[idx] * v[seq_indices[idx]][d] for idx in range(len(seq_indices)))
            for d in range(head_dim)
        ]
        for a, b in zip(tree_out[num_prefix + node_idx], branch_out, strict=True):
            max_diff = max(max_diff, abs(a - b))

    return TreeAttentionVerification(
        num_prefix=num_prefix,
        num_tree_nodes=len(parents),
        tree_mask=tree_mask,
        position_ids=pos_ids,
        max_abs_diff=max_diff,
    )


def main() -> None:
    """Print reproducible numerical verification tables for Chapters 10-12."""
    print("=== Chapter 10: Outlier Collapse, Group-wise, GPTQ & AWQ ===")
    w_norm = (-1.2, -0.4, 0.0, 0.8, 1.6)
    w_out = (-1.2, -0.4, 0.0, 0.8, 64.0)
    r_norm = quantize_sym_int(w_norm, bits=4)
    r_out = quantize_sym_int(w_out, bits=4)
    r_grp = quantize_groupwise_sym_int(w_out, group_size=4, bits=4)
    print(f"Normal INT4:     S={r_norm.scale:.4f}, max_err={r_norm.max_abs_error:.4f}")
    print(
        f"Outlier INT4:    S={r_out.scale:.4f}, q={r_out.quantized}, "
        f"max_err={r_out.max_abs_error:.4f}"
    )
    print(
        f"Group-wise G=4:  scales={[round(s, 4) for s in r_grp.scales]}, "
        f"max_err={r_grp.max_abs_error:.4f}"
    )

    # GPTQ 3-column hand-workable micro-example & 16-column correlated benchmark
    x_micro3 = [
        [1.0, 1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 0.8, 0.5],
        [-1.0, -0.8, -0.5],
        [0.5, 0.5, 1.0],
        [-0.5, -0.5, -1.0],
    ]
    g3 = gptq_quantize_row((0.35, 0.35, 0.70), x_micro3, bits=4, damp_ratio=0.01)
    print(
        f"GPTQ 3-col micro: RTN_MSE={g3.rtn_output_mse:.6f}, GPTQ_MSE={g3.gptq_output_mse:.6f}, "
        f"q={g3.quantized}, reduction={g3.mse_reduction_ratio:.1f}x"
    )
    rng = random.Random(42)
    x_cal16 = [
        [
            sum(lat[k] * ((j + k + 1) % 5 - 2) for k in range(4)) + rng.gauss(0.0, 0.25)
            for j in range(16)
        ]
        for lat in ([rng.gauss(0.0, 1.5) for _ in range(4)] for _ in range(128))
    ]
    w_cal16 = [rng.uniform(-0.8, 0.8) for _ in range(16)]
    g16 = gptq_quantize_row(w_cal16, x_cal16, bits=4, damp_ratio=0.01)
    print(
        f"GPTQ 16-col bench: RTN_MSE={g16.rtn_output_mse:.6f}, GPTQ_MSE={g16.gptq_output_mse:.6f}, "
        f"reduction={g16.mse_reduction_ratio:.2f}x"
    )

    awq = run_awq_micro_experiment()
    print(
        f"AWQ 4-ch micro:  naive_err={awq.err_naive:.4f}, awq_err={awq.err_awq:.4f}, "
        f"improvement={awq.improvement_factor:.2f}x"
    )
    w4_70b = analyze_w4a16_memory_and_floor("Llama-3-70B", 70.55, 3350.0)
    print(
        f"Llama-3-70B H100: FP16={w4_70b.fp16_weight_gb:.2f} GB "
        f"({w4_70b.fp16_decode_floor_ms:.2f} ms), "
        f"W4A16={w4_70b.w4a16_weight_gb:.2f} GB ({w4_70b.w4a16_decode_floor_ms:.2f} ms), "
        f"speedup={w4_70b.bandwidth_speedup:.2f}x"
    )

    print("\n=== Chapter 11: W8A8 Roofline, SmoothQuant, FP8 Block-wise & KV Quant ===")
    cross = analyze_w4a16_vs_w8a8_crossover()
    print(
        f"H100 Crossover:  W4A16 ridge={cross.w4a16_ridge_tokens:.1f} tok, "
        f"W8A8 ridge={cross.w8a8_ridge_tokens:.1f} tok, crossover={cross.crossover_tokens:.1f} tok"
    )
    rng2 = random.Random(11)
    sq_x = [[rng2.gauss(0.0, 1.0) for _ in range(16)] for _ in range(32)]
    for row in sq_x:
        row[2] = rng2.gauss(48.0, 4.0)
        row[9] = rng2.gauss(-36.0, 3.0)
    sq_w = [[rng2.gauss(0.0, 0.35) for _ in range(16)] for _ in range(16)]
    sq_res = smoothquant_migrate_and_compare(sq_x, sq_w, alpha=0.5, bits=8)
    print(
        f"SmoothQuant INT8: naive={sq_res.naive_rel_l2_error:.4%}, "
        f"smooth={sq_res.smooth_rel_l2_error:.4%}, gain={sq_res.error_reduction_factor:.2f}x"
    )

    rng3 = random.Random(19)
    fp8_a = [[rng3.gauss(0.0, 0.05) for _ in range(256)] for _ in range(8)]
    fp8_a[0][5] = 2500.0
    fp8_w = [[rng3.gauss(0.0, 0.5) for _ in range(256)] for _ in range(256)]
    fp8_w[10][12] = 600.0
    fp8_cmp = compare_fp8_per_tensor_vs_blockwise(fp8_a, fp8_w, tile_k=128, block_n=128)
    print(
        f"FP8 Tile/Block:  mean_tok_pt={fp8_cmp.mean_token_per_tensor_rel_l2:.4%}, "
        f"mean_tok_fg={fp8_cmp.mean_token_fine_grained_rel_l2:.4%}, "
        f"gain={fp8_cmp.error_reduction_factor:.2f}x"
    )
    kv_res = simulate_kv_cache_quantization()
    print(
        f"KV Cache Quant:  saving={kv_res.memory_saving_ratio:.2%}, "
        f"K_pt={kv_res.k_per_tensor_rel_err:.4%}, K_tok={kv_res.k_per_token_rel_err:.4%}, "
        f"K_ch={kv_res.k_per_channel_rel_err:.4%}, V_tok={kv_res.v_per_token_rel_err:.4%}"
    )

    print("\n=== Chapter 12: Speculative Rejection Sampling & Tree Attention ===")
    rej = verify_rejection_sampling_equivalence(
        target_p=(0.50, 0.25, 0.15, 0.10),
        draft_q=(0.20, 0.45, 0.25, 0.10),
    )
    print(
        f"Rejection Check: accept={rej.acceptance_prob:.2f}, "
        f"ana_err={rej.max_analytical_err:.2e}, mc_tvd={rej.monte_carlo_tvd:.4f}"
    )
    sp70 = speculative_speedup(
        alpha=0.75, draft_k=3, t_target_ms=70.0, t_draft_ms=5.0, t_overhead_ms=2.0
    )
    print(f"70B Speculative: MAL={sp70.mal:.3f}, speedup={sp70.speedup:.2f}x")
    tree = verify_tree_attention_equivalence()
    print(
        f"Tree Attention:  prefix={tree.num_prefix}, nodes={tree.num_tree_nodes}, "
        f"positions={tree.position_ids}, max_diff={tree.max_abs_diff:.2e}"
    )


if __name__ == "__main__":
    main()
