"""Micro-level numerical demonstration of LLM Quantization and AWQ principles.

Demonstrates:
1. Normal Symmetrical INT4 Quantization.
2. Catastrophic Outlier Collapse (The 64.0 Problem).
3. Group-wise Quantization (Isolating outliers).
4. AWQ (Activation-aware Equivalent Transformation) Error Mitigation.
"""

from __future__ import annotations

import math


def quantize_sym_int4(
    values: list[float], qmin: int = -7, qmax: int = 7
) -> tuple[float, list[int], list[float]]:
    """Perform symmetrical INT4 quantization and dequantization."""
    max_val = max(abs(v) for v in values)
    scale = max_val / qmax if max_val > 0 else 1.0
    quantized: list[int] = []
    dequantized: list[float] = []

    for v in values:
        q = round(v / scale)
        q_clipped = max(qmin, min(qmax, q))
        quantized.append(q_clipped)
        dequantized.append(q_clipped * scale)

    return scale, quantized, dequantized


def run_experiment() -> None:
    print("=" * 65)
    print("      【实验一：模型量化微观数学与 AWQ 核心原理验证】")
    print("=" * 65)

    # 1. 对照组：正常权重分布 (无极端离群值)
    w_normal = [-1.2, -0.4, 0.0, 0.8, 1.6]
    scale_norm, q_norm, deq_norm = quantize_sym_int4(w_normal)

    print("\n[Case 1: 正常均匀权重分布]")
    print(f"原始权重 (FP16): {w_normal}")
    print(f"计算 Scale (刻度): {scale_norm:.4f} (max/7)")
    print(f"INT4 量化整数:   {q_norm}")
    print(f"反量化还原数值:   {[round(x, 4) for x in deq_norm]}")
    errors_norm = [abs(a - b) for a, b in zip(w_normal, deq_norm, strict=True)]
    print(f"各元素绝对误差:   {[round(e, 4) for e in errors_norm]}")
    avg_err = sum(errors_norm) / len(errors_norm)
    print(f"最大误差: {max(errors_norm):.4f}, 平均误差: {avg_err:.4f}")
    print("结论: 误差在可控范围内 (<0.12)，语义结构完整保留。")

    # 2. 灾难组：混入 1 个超级极端离群值 (64.0)
    w_outlier = [-1.2, -0.4, 0.0, 0.8, 64.0]
    scale_out, q_out, deq_out = quantize_sym_int4(w_outlier)

    print("\n" + "-" * 65)
    print("[Case 2: 混入 0.1% 离群值 (姚明进班级)]")
    print(f"原始权重 (FP16): {w_outlier}")
    print(f"计算 Scale (刻度): {scale_out:.4f} (刻度被拉得巨大！)")
    print(f"INT4 量化整数:   {q_out}")
    print(f"反量化还原数值:   {[round(x, 4) for x in deq_out]}")
    errors_out = [abs(a - b) for a, b in zip(w_outlier, deq_out, strict=True)]
    print(f"各元素绝对误差:   {[round(e, 4) for e in errors_out]}")
    print("警告: 前 4 个正常特征被全部强行压缩成 0！模型出现灾难性语义崩塌！")

    # 3. 救场方案 A：分组量化 (Group-wise Quantization, group_size=4)
    print("\n" + "-" * 65)
    print("[Case 3: 救场方案 A —— 分组量化 (Group-wise, GroupSize=4)]")
    group_1 = w_outlier[:4]
    group_2 = w_outlier[4:]
    s1, q1, deq1 = quantize_sym_int4(group_1)
    s2, q2, deq2 = quantize_sym_int4(group_2)

    print(f"第 1 组 (前4个): 刻度 S1={s1:.4f} -> 量化: {q1} -> 还原: {[round(x, 4) for x in deq1]}")
    print(f"第 2 组 (第5个): 刻度 S2={s2:.4f} -> 量化: {q2} -> 还原: {[round(x, 4) for x in deq2]}")
    all_deq_group = deq1 + deq2
    errors_group = [abs(a - b) for a, b in zip(w_outlier, all_deq_group, strict=True)]
    print(f"分组后绝对误差:   {[round(e, 4) for e in errors_group]}")
    print("结论: 分组成功隔离了极端值，前 4 个正常参数的精度满血复活！")

    # 4. 救场方案 B：AWQ (激活感知等价缩放)
    print("\n" + "-" * 65)
    print("[Case 4: 救场方案 B —— AWQ 激活感知保护机制]")
    w_channel = [0.2, 0.4, 0.1, 0.3]
    x_activation = [1.0, 2.0, 50.0, 1.5]

    y_true = sum(x * w for x, w in zip(x_activation, w_channel, strict=True))

    _, _, deq_naive = quantize_sym_int4(w_channel)
    y_naive = sum(x * w for x, w in zip(x_activation, deq_naive, strict=True))
    err_naive = abs(y_true - y_naive)

    s_factors = [math.sqrt(x) for x in x_activation]
    w_scaled = [w * s for w, s in zip(w_channel, s_factors, strict=True)]
    x_scaled = [x / s for x, s in zip(x_activation, s_factors, strict=True)]

    _, _, deq_scaled = quantize_sym_int4(w_scaled)
    y_awq = sum(x * w for x, w in zip(x_scaled, deq_scaled, strict=True))
    err_awq = abs(y_true - y_awq)

    print(f"通道输入激活值 X: {x_activation} (通道 3 激活值高达 50.0!)")
    print(f"原始通道权重 W:   {w_channel}")
    print(f"标准真实输出 Y = X*W: {y_true:.4f}")
    print("-" * 40)
    print(f"1. 朴素量化还原输出: {y_naive:.4f} | 误差: {err_naive:.4f}")
    print(f"2. AWQ 等价缩放输出: {y_awq:.4f} | 误差: {err_awq:.4f}")
    print(f"★ AWQ 相对误差优化比: {err_naive / max(err_awq, 1e-6):.2f}x 精度改善！")
    print("=" * 65)


if __name__ == "__main__":
    run_experiment()
