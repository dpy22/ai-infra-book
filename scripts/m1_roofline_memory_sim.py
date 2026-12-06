"""Analytical Roofline, KV Cache, Memory Ledger, and Decode Batching models for Chapters 3-5.

All quantitative tables, worked examples, and SVG figures across Chapters 3, 4, and 5
derive directly from these first-principles formulas using pure Python standard library.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

KIB = 1024
MIB = 1024**2
GIB = 1024**3
GB = 10**9
TB = 10**12


@dataclass(frozen=True)
class HardwareSpec:
    """Hardware compute and memory bandwidth profile."""

    name: str
    short_name: str
    num_sms: int
    peak_fp16_tflops: (
        float  # Dense FP16 Tensor Core (FP32 accumulate), decimal TFLOPS (1e12 FLOP/s)
    )
    mem_bw_gbs: float  # Peak off-chip memory bandwidth in decimal GB/s (1e9 B/s)
    vram_gib: float  # On-device memory capacity in GiB

    @property
    def ridge_point(self) -> float:
        """Hardware Roofline ridge point in FLOPs/Byte."""
        return (self.peak_fp16_tflops * 1e12) / (self.mem_bw_gbs * 1e9)

    def attainable_tflops(self, operational_intensity: float) -> float:
        """Return Roofline attainable throughput (TFLOPS) for a given operational intensity."""
        _require_positive_finite(operational_intensity, "operational_intensity")
        mem_cap_tflops = (operational_intensity * self.mem_bw_gbs * 1e9) / 1e12
        return min(self.peak_fp16_tflops, mem_cap_tflops)


@dataclass(frozen=True)
class ModelSpec:
    """Specimen LLM architecture aligned with Appendix A."""

    name: str
    total_params_b: float
    active_params_b: float
    num_layers: int
    d_model: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    d_ffn: int
    vocab_size: int
    mla_kv_elements_per_layer: int | None = None  # If set, overrides 2 * H_kv * d_h (e.g. MLA)

    def weight_bytes(self, weight_bits: float = 16.0, scale_overhead_ratio: float = 0.0) -> int:
        """Estimate total parameter bytes (decimal parameter count * bytes/param * overhead)."""
        _require_positive_finite(weight_bits, "weight_bits")
        _require_non_negative_finite(scale_overhead_ratio, "scale_overhead_ratio")
        raw = self.total_params_b * 1e9 * (weight_bits / 8.0)
        return int(round(raw * (1.0 + scale_overhead_ratio)))

    def active_weight_bytes(
        self, weight_bits: float = 16.0, scale_overhead_ratio: float = 0.0
    ) -> int:
        """Estimate active parameter bytes read per forward pass (dense: equals weight_bytes)."""
        _require_positive_finite(weight_bits, "weight_bits")
        _require_non_negative_finite(scale_overhead_ratio, "scale_overhead_ratio")
        raw = self.active_params_b * 1e9 * (weight_bits / 8.0)
        return int(round(raw * (1.0 + scale_overhead_ratio)))

    def kv_bytes_per_token(self, kv_bytes_per_elem: int = 2) -> int:
        """Compute exact KV Cache size in bytes for 1 token across all layers."""
        _require_positive_int(kv_bytes_per_elem, "kv_bytes_per_elem")
        if self.mla_kv_elements_per_layer is not None:
            return self.num_layers * self.mla_kv_elements_per_layer * kv_bytes_per_elem
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * kv_bytes_per_elem


@dataclass(frozen=True)
class GemmRooflineResult:
    """Roofline analysis for a single matrix multiplication [M, K] x [K, N]."""

    m: int
    k: int
    n: int
    bytes_per_elem: int
    flops: float
    total_bytes: float
    operational_intensity: float
    attainable_tflops: float
    compute_time_us: float
    memory_time_us: float
    roofline_time_us: float
    compute_utilization: float
    bottleneck: str  # "memory-bound" or "compute-bound"


@dataclass(frozen=True)
class MemoryLedger:
    """Four-part single-GPU VRAM ledger in GiB."""

    label: str
    total_vram_gib: float
    weights_gib: float
    activations_gib: float
    system_reserve_gib: float
    kv_pool_gib: float
    kv_bytes_per_token: int
    fits_on_single_gpu: bool

    def max_kv_tokens(self) -> int:
        """Maximum KV tokens accommodated by the KV pool (0 if model does not fit)."""
        if not self.fits_on_single_gpu or self.kv_pool_gib <= 0.0:
            return 0
        return int((self.kv_pool_gib * GIB) // self.kv_bytes_per_token)

    def max_concurrent_requests(self, seq_len: int) -> int:
        """Maximum concurrent requests of length seq_len accommodated by the KV pool."""
        _require_positive_int(seq_len, "seq_len")
        return self.max_kv_tokens() // seq_len


@dataclass(frozen=True)
class BatchDecodePoint:
    """Analytical Roofline metrics for one decode step at batch size B."""

    batch_size: int
    seq_len: int
    weight_bytes: float
    kv_bytes: float
    total_bytes: float
    total_flops: float
    operational_intensity: float
    compute_time_ms: float
    memory_time_ms: float
    step_time_ms: float  # Single-user ITL lower bound (incl. fixed launch overhead)
    throughput_tok_s: float  # Aggregate system decode throughput B / step_time_s
    kv_memory_gib: float
    fits_memory: bool
    bottleneck: str


RTX_4070_LAPTOP = HardwareSpec(
    name="NVIDIA GeForce RTX 4070 Laptop",
    short_name="RTX 4070 Laptop",
    num_sms=36,
    peak_fp16_tflops=40.1,  # 36 SMs * 512 FP16-FP32acc FLOPs/clk * 2.175 GHz (dense)
    mem_bw_gbs=256.0,  # 128-bit GDDR6 @ 16 Gbps
    vram_gib=8.0,
)

H100_SXM5 = HardwareSpec(
    name="NVIDIA H100 SXM5 (80 GiB)",
    short_name="H100 SXM5",
    num_sms=132,
    peak_fp16_tflops=989.0,  # Dense FP16 Tensor Core peak (official datasheet: 989.5 TFLOPS)
    mem_bw_gbs=3350.0,  # 3.35 TB/s HBM3
    vram_gib=80.0,
)

RTX_4090 = HardwareSpec(
    name="NVIDIA GeForce RTX 4090 (24 GiB)",
    short_name="RTX 4090",
    num_sms=128,
    peak_fp16_tflops=165.2,  # Dense FP16 Tensor Core (FP32 accumulate)
    mem_bw_gbs=1008.0,  # 384-bit GDDR6X
    vram_gib=24.0,
)

QWEN25_05B = ModelSpec(
    name="Qwen2.5-0.5B-Instruct",
    total_params_b=0.49,
    active_params_b=0.49,
    num_layers=24,
    d_model=896,
    num_q_heads=14,
    num_kv_heads=2,
    head_dim=64,
    d_ffn=4864,
    vocab_size=151936,
)

QWEN25_7B = ModelSpec(
    name="Qwen2.5-7B-Instruct",
    total_params_b=7.61,
    active_params_b=7.61,
    num_layers=28,
    d_model=3584,
    num_q_heads=28,
    num_kv_heads=4,
    head_dim=128,
    d_ffn=18944,
    vocab_size=152064,
)

LLAMA3_70B = ModelSpec(
    name="Llama-3-70B",
    total_params_b=70.55,
    active_params_b=70.55,
    num_layers=80,
    d_model=8192,
    num_q_heads=64,
    num_kv_heads=8,
    head_dim=128,
    d_ffn=28672,
    vocab_size=128256,
)

LLAMA3_70B_MHA_COUNTERFACTUAL = ModelSpec(
    name="Llama-3-70B (若为 MHA)",
    total_params_b=70.55,
    active_params_b=70.55,
    num_layers=80,
    d_model=8192,
    num_q_heads=64,
    num_kv_heads=64,
    head_dim=128,
    d_ffn=28672,
    vocab_size=128256,
)

DEEPSEEK_V3 = ModelSpec(
    name="DeepSeek-V3 (671B, MLA)",
    total_params_b=671.0,
    active_params_b=37.0,
    num_layers=61,
    d_model=7168,
    num_q_heads=128,
    num_kv_heads=128,
    head_dim=128,
    d_ffn=18432,
    vocab_size=129280,
    mla_kv_elements_per_layer=512 + 64,  # d_c + d_R = 576
)


def _require_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value}")


def _require_positive_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")


def _require_non_negative_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value}")


def analyze_gemm_roofline(
    hw: HardwareSpec,
    m: int,
    k: int,
    n: int,
    bytes_per_elem: int = 2,
) -> GemmRooflineResult:
    """Analyze [M, K] x [K, N] matrix multiplication under the Roofline model."""
    _require_positive_int(m, "m")
    _require_positive_int(k, "k")
    _require_positive_int(n, "n")
    _require_positive_int(bytes_per_elem, "bytes_per_elem")

    flops = float(2 * m * k * n)
    total_bytes = float(bytes_per_elem * (m * k + k * n + m * n))
    oi = flops / total_bytes
    attainable = hw.attainable_tflops(oi)
    compute_time_us = (flops / (hw.peak_fp16_tflops * 1e12)) * 1e6
    memory_time_us = (total_bytes / (hw.mem_bw_gbs * 1e9)) * 1e6
    roofline_time_us = max(compute_time_us, memory_time_us)
    utilization = attainable / hw.peak_fp16_tflops
    bottleneck = "compute-bound" if oi >= hw.ridge_point else "memory-bound"

    return GemmRooflineResult(
        m=m,
        k=k,
        n=n,
        bytes_per_elem=bytes_per_elem,
        flops=flops,
        total_bytes=total_bytes,
        operational_intensity=oi,
        attainable_tflops=attainable,
        compute_time_us=compute_time_us,
        memory_time_us=memory_time_us,
        roofline_time_us=roofline_time_us,
        compute_utilization=utilization,
        bottleneck=bottleneck,
    )


def single_seq_weight_bandwidth_floor_ms(
    model: ModelSpec,
    mem_bw_gbs: float,
    weight_bits: float = 16.0,
    scale_overhead_ratio: float = 0.0,
) -> tuple[float, float]:
    """Return (weight_read_time_ms, max_tokens_per_s) for reading active weights once."""
    _require_positive_finite(mem_bw_gbs, "mem_bw_gbs")
    w_bytes = model.active_weight_bytes(
        weight_bits=weight_bits, scale_overhead_ratio=scale_overhead_ratio
    )
    time_s = w_bytes / (mem_bw_gbs * GB)
    return time_s * 1000.0, 1.0 / time_s


def compute_memory_ledger(
    label: str,
    model: ModelSpec,
    total_vram_gib: float,
    weight_bits: float = 16.0,
    scale_overhead_ratio: float = 0.0,
    kv_bytes_per_elem: int = 2,
    gpu_memory_utilization: float = 0.90,
    activations_gib: float = 1.5,
) -> MemoryLedger:
    """Compute the four-part single-GPU VRAM ledger."""
    _require_positive_finite(total_vram_gib, "total_vram_gib")
    if not math.isfinite(gpu_memory_utilization) or not (0.0 < gpu_memory_utilization <= 1.0):
        raise ValueError(f"gpu_memory_utilization must be in (0, 1], got {gpu_memory_utilization}")
    _require_non_negative_finite(activations_gib, "activations_gib")

    weights_gib = (
        model.weight_bytes(weight_bits=weight_bits, scale_overhead_ratio=scale_overhead_ratio) / GIB
    )
    engine_budget_gib = total_vram_gib * gpu_memory_utilization
    system_reserve_gib = total_vram_gib - engine_budget_gib
    remaining_kv_gib = engine_budget_gib - weights_gib - activations_gib
    fits = remaining_kv_gib > 0.0
    kv_pool_gib = max(0.0, remaining_kv_gib)

    return MemoryLedger(
        label=label,
        total_vram_gib=total_vram_gib,
        weights_gib=weights_gib,
        activations_gib=activations_gib,
        system_reserve_gib=system_reserve_gib,
        kv_pool_gib=kv_pool_gib,
        kv_bytes_per_token=model.kv_bytes_per_token(kv_bytes_per_elem=kv_bytes_per_elem),
        fits_on_single_gpu=fits,
    )


def simulate_decode_batching(
    hw: HardwareSpec,
    model: ModelSpec,
    batch_sizes: tuple[int, ...],
    seq_len: int,
    kv_pool_gib: float,
    weight_bits: float = 16.0,
    scale_overhead_ratio: float = 0.0,
    kv_bytes_per_elem: int = 2,
    fixed_overhead_ms: float = 0.5,
) -> list[BatchDecodePoint]:
    """Simulate decode ITL, throughput, and operational intensity across batch sizes."""
    _require_positive_int(seq_len, "seq_len")
    _require_positive_finite(kv_pool_gib, "kv_pool_gib")
    _require_non_negative_finite(fixed_overhead_ms, "fixed_overhead_ms")

    w_bytes = float(
        model.active_weight_bytes(
            weight_bits=weight_bits, scale_overhead_ratio=scale_overhead_ratio
        )
    )
    kv_per_token = model.kv_bytes_per_token(kv_bytes_per_elem=kv_bytes_per_elem)
    results: list[BatchDecodePoint] = []

    for b in batch_sizes:
        _require_positive_int(b, "batch_size")
        kv_read_bytes = float(b * seq_len * kv_per_token)
        total_bytes = w_bytes + kv_read_bytes
        # Linear projections (~2 * B * P_active) + Attention QK^T & AV (~4 * B * L * H_q * d_h * S)
        linear_flops = 2.0 * b * (model.active_params_b * 1e9)
        attn_flops = 4.0 * b * model.num_layers * model.num_q_heads * model.head_dim * seq_len
        total_flops = linear_flops + attn_flops
        oi = total_flops / total_bytes

        compute_ms = (total_flops / (hw.peak_fp16_tflops * 1e12)) * 1000.0
        memory_ms = (total_bytes / (hw.mem_bw_gbs * 1e9)) * 1000.0
        step_ms = max(compute_ms, memory_ms) + fixed_overhead_ms
        throughput = b / (step_ms / 1000.0)
        kv_mem_gib = kv_read_bytes / GIB
        fits = kv_mem_gib <= kv_pool_gib
        bottleneck = "compute-bound" if compute_ms >= memory_ms else "memory-bound"

        results.append(
            BatchDecodePoint(
                batch_size=b,
                seq_len=seq_len,
                weight_bytes=w_bytes,
                kv_bytes=kv_read_bytes,
                total_bytes=total_bytes,
                total_flops=total_flops,
                operational_intensity=oi,
                compute_time_ms=compute_ms,
                memory_time_ms=memory_ms,
                step_time_ms=step_ms,
                throughput_tok_s=throughput,
                kv_memory_gib=kv_mem_gib,
                fits_memory=fits,
                bottleneck=bottleneck,
            )
        )
    return results


def main() -> None:
    """Print Chapters 3, 4, and 5 analytical verification tables."""
    print("=== Chapter 3: Hardware Ridge Points & GEMV vs GEMM ([M,4096]x[4096,4096], FP16) ===")
    for hw in (RTX_4070_LAPTOP, H100_SXM5):
        print(
            f"  {hw.short_name}: Peak={hw.peak_fp16_tflops:.1f} TFLOPS, "
            f"BW={hw.mem_bw_gbs:.0f} GB/s, Ridge I*={hw.ridge_point:.1f} FLOPs/Byte"
        )
        for m in (1, 32, 256, 1024):
            r = analyze_gemm_roofline(hw, m=m, k=4096, n=4096, bytes_per_elem=2)
            print(
                f"    M={m:4d}: OI={r.operational_intensity:6.1f}  "
                f"Attainable={r.attainable_tflops:6.2f} TFLOPS  "
                f"Util={r.compute_utilization * 100:5.1f}%  "
                f"t={r.roofline_time_us:7.2f} us  [{r.bottleneck}]"
            )

    print("\n=== Chapter 4: KV Cache Scaling & Single-Seq Decode Bandwidth Ceilings ===")
    for model in (
        QWEN25_05B,
        QWEN25_7B,
        LLAMA3_70B,
        LLAMA3_70B_MHA_COUNTERFACTUAL,
        DEEPSEEK_V3,
    ):
        kv_b = model.kv_bytes_per_token(2)
        kv_kib = kv_b / KIB
        kv_32k_gib = (kv_b * 32768) / GIB
        print(
            f"  {model.name:<28} {kv_b:10,d} B ({kv_kib:7.2f} KiB/tok)  32K={kv_32k_gib:6.2f} GiB"
        )
    for label, model, bw in (
        ("Llama-3-70B FP16 @ 2.0 TB/s", LLAMA3_70B, 2000.0),
        ("Llama-3-70B FP16 @ H100 3.35 TB/s", LLAMA3_70B, 3350.0),
        ("Qwen2.5-0.5B FP16 @ 4070 Laptop 256 GB/s", QWEN25_05B, 256.0),
    ):
        t_ms, tps = single_seq_weight_bandwidth_floor_ms(model, mem_bw_gbs=bw)
        print(f"  {label:<42} t_weight={t_ms:6.2f} ms  ceiling={tps:6.1f} tok/s")

    print("\n=== Chapter 5: Single-GPU Four-Part Memory Ledgers ===")
    ledgers = [
        compute_memory_ledger(
            "24 GiB (RTX 4090) + Qwen2.5-7B FP16",
            QWEN25_7B,
            total_vram_gib=24.0,
            weight_bits=16.0,
            activations_gib=1.5,
        ),
        compute_memory_ledger(
            "80 GiB (H100) + Qwen2.5-7B FP16",
            QWEN25_7B,
            total_vram_gib=80.0,
            weight_bits=16.0,
            activations_gib=3.83,
        ),
        compute_memory_ledger(
            "80 GiB (H100) + Llama-3-70B W4A16",
            LLAMA3_70B,
            total_vram_gib=80.0,
            weight_bits=4.0,
            scale_overhead_ratio=0.067,
            activations_gib=4.95,
        ),
        compute_memory_ledger(
            "80 GiB (H100) + Llama-3-70B FP16",
            LLAMA3_70B,
            total_vram_gib=80.0,
            weight_bits=16.0,
            activations_gib=4.95,
        ),
    ]
    for lg in ledgers:
        print(
            f"  {lg.label:<38} W={lg.weights_gib:6.2f}  Act={lg.activations_gib:4.2f}  "
            f"Res={lg.system_reserve_gib:4.2f}  KV={lg.kv_pool_gib:5.2f} GiB  "
            f"MaxTok={lg.max_kv_tokens():>9,d}  MaxReq(4K)={lg.max_concurrent_requests(4096):>4d}"
        )

    print("\n=== Chapter 5: Decode Batching Hockey Stick (H100 80 GiB, Qwen2.5-7B FP16) ===")
    qwen7b_h100_ledger = ledgers[1]
    for ctx_len in (2048, 8192):
        print(f"  -- Context length S = {ctx_len} --")
        pts = simulate_decode_batching(
            H100_SXM5,
            QWEN25_7B,
            batch_sizes=(1, 4, 16, 64, 128, 256, 512),
            seq_len=ctx_len,
            kv_pool_gib=qwen7b_h100_ledger.kv_pool_gib,
            fixed_overhead_ms=0.5,
        )
        for pt in pts:
            mem_flag = "OK" if pt.fits_memory else "OOM"
            print(
                f"    B={pt.batch_size:3d}: OI={pt.operational_intensity:6.1f}  "
                f"ITL={pt.step_time_ms:6.2f} ms  TPS={pt.throughput_tok_s:8.1f}  "
                f"KV={pt.kv_memory_gib:5.2f} GiB [{pt.bottleneck}/{mem_flag}]"
            )


if __name__ == "__main__":
    main()
