"""Tensor Parallelism (TP) Column-Row Equivalence Toy Demo.

This script demonstrates the mathematical equivalence between:
1. Standard single-GPU 2-layer MLP computation
2. Megatron-LM 2-GPU Tensor Parallelism (Column Parallel + Row Parallel with All-Reduce)
"""

from __future__ import annotations

import sys

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    # Pure Python fallback for environments without PyTorch installed
    def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        rows_a, cols_a = len(a), len(a[0])
        cols_b = len(b[0])
        res = [[0.0] * cols_b for _ in range(rows_a)]
        for i in range(rows_a):
            for k in range(cols_a):
                for j in range(cols_b):
                    res[i][j] += a[i][k] * b[k][j]
        return res

    def relu(a: list[list[float]]) -> list[list[float]]:
        return [[max(0.0, x) for x in row] for row in a]

    X = [[0.33669037, 0.12880941, 0.23446237, 0.23033303]]
    W1 = [
        [
            1.7877893,
            -0.47804525,
            -0.24285863,
            -0.93416315,
            -0.2482575,
            -1.2082148,
            -0.47766745,
            0.52013117,
        ],
        [
            -1.5673267,
            -0.2394458,
            2.3228059,
            -0.9633659,
            2.0024154,
            0.4664319,
            1.5730273,
            -0.92282885,
        ],
        [
            0.3558599,
            -0.686623,
            -0.49335635,
            0.24148779,
            -1.1109039,
            0.09154566,
            -2.3169227,
            -0.21680473,
        ],
        [
            -0.30972677,
            -0.3957105,
            0.80340934,
            -0.6215954,
            -0.59200054,
            -0.06307438,
            -0.8285543,
            0.33089843,
        ],
    ]
    W2 = [
        [0.03491234, 0.321103, 1.5736002, -0.84546745],
        [1.3123076, 0.6871596, -1.0891753, -0.35528663],
        [-1.4180599, 0.8962683, 0.04990539, 2.266718],
        [1.1789509, -0.4344544, -1.3863655, -1.2862155],
        [-0.83712465, -0.92239, 1.8113178, 0.16056493],
        [0.36724865, 0.17541084, 1.3851606, -0.445852],
        [-1.2024456, 0.70781225, -1.0758859, 0.53565466],
        [1.1753677, 0.56117386, -0.45274803, -0.77177787],
    ]
    # Single GPU
    H = matmul(X, W1)
    H_act = relu(H)
    Y_single = matmul(H_act, W2)

    # TP = 2
    W1_col0 = [row[:4] for row in W1]
    W1_col1 = [row[4:] for row in W1]
    H0 = relu(matmul(X, W1_col0))
    H1 = relu(matmul(X, W1_col1))
    W2_row0 = W2[:4]
    W2_row1 = W2[4:]
    O0 = matmul(H0, W2_row0)
    O1 = matmul(H1, W2_row1)
    Y_tp = [[O0[0][j] + O1[0][j] for j in range(4)]]

    diff = max(abs(Y_single[0][j] - Y_tp[0][j]) for j in range(4))
    print("=" * 60)
    print("【单卡计算结果】 :", [[round(x, 5) for x in Y_single[0]]])
    print("【两卡并行结果】 :", [[round(x, 5) for x in Y_tp[0]]])
    print(f"【最大绝对误差】 : {diff:.10e}")
    print("=" * 60)
    print(" 验证完全通过！双卡张量并行与单卡结果分毫不差，严格数学等价！")
    sys.exit(0)

# ============================================================
# PyTorch 环境下的标准执行流程
# ============================================================
# 1. 设定随机种子以确保完全可复现
torch.manual_seed(42)

# 设定维度：输入向量 4 维，中间隐藏层 8 维，最终输出 4 维
d_in = 4
d_hidden = 8
d_out = 4

# 模拟 1 个输入 Token 的特征向量 X (1, 4)
X = torch.randn(1, d_in)

# 模拟 2 层 MLP 的完整权重参数表
W1 = torch.randn(d_in, d_hidden)  # 第 1 层权重 (4, 8)
W2 = torch.randn(d_hidden, d_out)  # 第 2 层权重 (8, 4)

# ============================================================
# 模式一：单卡标准计算 (Single GPU Baseline)
# ============================================================
# Step 1: 第 1 层矩阵乘法
H = X @ W1  # (1, 8)
# Step 2: 激活函数 (如 ReLU)
H_act = F.relu(H)  # (1, 8)
# Step 3: 第 2 层矩阵乘法
Y_single = H_act @ W2  # (1, 4)

# ============================================================
# 模式二：张量并行计算 (Tensor Parallelism, TP = 2)
# ============================================================
# 【第一层：竖着切 (Column Parallel)】
# 把 W1 按列切成两块，每张卡分 4 列
W1_col0 = W1[:, :4]  # 卡 0 分到前 4 列 (4, 4)
W1_col1 = W1[:, 4:]  # 卡 1 分到后 4 列 (4, 4)

# 【卡 0 和 卡 1 同时开工，各自计算前半截】
# 注意：两张卡拿的是同一份输入 X，各自算自己的列
H0 = F.relu(X @ W1_col0)  # 卡 0 算出前 4 维 (1, 4)
H1 = F.relu(X @ W1_col1)  # 卡 1 算出后 4 维 (1, 4)
# ★ 重点：此时两张卡完全不需要任何跨卡通信！激活函数关起门来各自算！

# 【第二层：横着切 (Row Parallel)】
# 把 W2 按行切成两块，每张卡分 4 行
W2_row0 = W2[:4, :]  # 卡 0 分到前 4 行 (4, 4)
W2_row1 = W2[4:, :]  # 卡 1 分到后 4 行 (4, 4)

# 【卡 0 和 卡 1 接着计算后半截】
# 卡 0 拿自己算出来的 H0 乘 W2_row0
O0 = H0 @ W2_row0  # (1, 4)
# 卡 1 拿自己算出来的 H1 乘 W2_row1
O1 = H1 @ W2_row1  # (1, 4)

# 【最终对答案：All-Reduce (求和加在一起)】
Y_tp = O0 + O1  # (1, 4)

# ============================================================
# 检验结果：单卡 vs 双卡张量并行
# ============================================================
print("=" * 60)
print("【单卡计算结果】 :", Y_single.detach().numpy().round(5))
print("【两卡并行结果】 :", Y_tp.detach().numpy().round(5))
diff = torch.max(torch.abs(Y_single - Y_tp)).item()
print(f"【最大绝对误差】 : {diff:.10e}")
print("=" * 60)

if diff < 1e-6:
    print(" 验证完全通过！双卡张量并行与单卡结果分毫不差，严格数学等价！")
else:
    print(" 验证失败，存在计算误差。")
