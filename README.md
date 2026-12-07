# 《大模型推理系统：从第一性原理到大规模工程实践》

> 一本面向零基础自学者与系统工程师的开源中文教材。从真实推理困惑与物理直觉出发，借助小尺度数值微例、纯 Python 离散仿真与工业实测证据，贯通大模型推理从单卡请求生命周期到大规模生产集群的全栈工程链条。

- **在线阅读（GitHub Pages / VitePress）**：<https://dpy22.github.io/ai-infra-book/>
- **PDF 电子书与印刷版下载（GitHub Releases）**：
  - [电子阅读版 PDF（A4 单面均衡版，推荐屏幕阅读与直接打印）](https://github.com/dpy22/ai-infra-book/releases/latest/download/ai-infra-book.pdf)
  - [双面装订印刷版 PDF（A4 镜像页边距 + 版权扉页）](https://github.com/dpy22/ai-infra-book/releases/latest/download/ai-infra-book-print.pdf)
- **配套教学脚本与 PDF 构建**：本仓库内置全书纯 Python 仿真/验证/SVG 绘图脚本与 XeLaTeX 传统黑白印刷 PDF 构建工具，可在个人电脑直接复现正文中的数值账本与全部 47 幅矢量插图。

---

## 全书结构（四篇 24 章 + 4 附录）

1. **第一篇：建立直觉——大模型推理的第一性原理（第 1–5 章）**
   一个请求的一生、从推理视角解剖 Transformer 与采样、GPU 硬件物理与 Roofline 模型、Prefill/Decode 二象性与 KV Cache、单卡显存全景账本与容量规划。
2. **第二篇：压榨单卡——调度、显存、算子与低精度加速（第 6–13 章）**
   连续批处理与 Chunked Prefill、PagedAttention 与前缀缓存、FlashAttention 与 FlashDecoding、CUDA Graph 与 Triton 算子融合、W4A16（GPTQ/AWQ）、FP8/KV 量化与 FP4 趋势、投机采样家族、从零构建 Mini-vLLM 实战闭环。
3. **第三篇：超越单卡——分布式并行与超大规模架构（第 14–19 章）**
   集合通信原语与节点内张量并行（TP/SP）、流水线并行（PP）、Prefill-Decode 物理解耦、MoE 与专家并行（EP）、DeepSeek MLA 矩阵吸收与解耦 RoPE、百万上下文 Context Parallelism 与 Ring Attention。
4. **第四篇：走向生产——现代推理系统工程与前沿负载（第 20–24 章）**
   确定性约束解码（FSM/XGrammar）、多模态（VLM）与长思维链（CoT）调度、大规模集群 KV-Aware 路由与分级缓存池、全链路 Profiling 与 SLA/Goodput 成本核算、四大工业级推理引擎（vLLM / SGLang / TensorRT-LLM / NVIDIA Dynamo）全景对比。
5. **附录（A–D）**
   数学符号表与三大贯通标本模型速查、配套教学与仿真脚本复现指南、全部 24 章分级习题提示与解答、中英文专业术语索引。

---

## 配套教学与仿真脚本（纯 Python）

仓库 `scripts/` 目录完整收录了教材涉及的教学验证、离散事件仿真与 SVG 矢量图生成脚本，无需 GPU 集群即可运行：

| 模块 | 代表脚本 | 验证内容 |
| :--- | :--- | :--- |
| 第一篇：硬件与基础原理 | `scripts/ch02_transformer_sim.py`、`scripts/m1_roofline_memory_sim.py` | Causal Mask 等价性、Roofline 拐点与 Prefill/Decode 访存账本 |
| 第二篇：单卡调度与 Mini-vLLM | `scripts/m2_serving_kernels_sim.py`、`scripts/mini_vllm_demo.py` | 连续批处理、PagedAttention 块表分配、Prefix Cache 与 Mini-vLLM 调度 |
| 第二篇：量化与投机采样 | `scripts/m3_quant_spec_sim.py`、`scripts/quant_micro_bench.py`、`scripts/mla_absorption_sim.py` | W4A16 分组量化、AWQ 显著通道缩放、投机采样期望与 MLA 矩阵吸收 |
| 第三篇：分布式与并行架构 | `scripts/tp_toy_demo.py`、`scripts/moe_ep_sim.py`、`scripts/pd_pp_sim.py`、`scripts/m4_distributed_sim.py` | Megatron 列/行切分恒等式、MoE All-to-All、PD 分离与 PP 气泡曲线 |
| 第四篇：生产服务仿真 | `scripts/m5_production_sim.py` | 泊松排队尾延迟、Goodput 帕累托曲线与全生命周期成本核算 |
| 教材校验、配图与建站 | `scripts/validate_book.py`、`scripts/generate_m1_figures.py`–`m5`、`scripts/generate_arch_figures.py`、`scripts/build_vitepress_docs.py`、`scripts/build_book_pdf.py` | 全书结构与文风检查、47 幅 SVG 矢量图生成、VitePress 站点转换与传统黑白印刷 PDF 编译 |

---

## 版权许可（仅限非商业用途）

本项目版权由 Peiyao Duan 持有（详见 [LICENSE](LICENSE)）：

- **教材正文、SVG 矢量配图与教学资料**：采用 **[CC BY-NC-SA 4.0（署名-非商业性使用-相同方式共享 4.0 国际）](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)** 许可协议。读者可免费阅读、学习与非商业署名分享；**未经事先书面授权，禁止任何形式的商业使用**（包括但不限于商业出版、付费课程、付费训练营教材或付费知识专栏搬运）。
- **配套仿真脚本与验证工具**：仅限个人学习、学术研究与非商业教学使用，禁止未授权的商业集成与商业分发。

## 引用说明

如果在学术论文、课程讲义、技术博客或工程文档中引用本书内容，欢迎注明出处（仓库根目录提供标准 [CITATION.cff](CITATION.cff) 元数据）：

- **GB/T 7714**：`Peiyao Duan. 大模型推理系统：从第一性原理到大规模工程实践 [EB/OL]. (2026). https://dpy22.github.io/ai-infra-book/.`
- **APA**：`Duan, P. (2026). LLM Inference Systems: From First Principles to Large-Scale Engineering Practice [大模型推理系统：从第一性原理到大规模工程实践]. https://dpy22.github.io/ai-infra-book/`
- **BibTeX**：

```bibtex
@book{duan2026llminferencesystems,
  author    = {Peiyao Duan},
  title     = {大模型推理系统：从第一性原理到大规模工程实践},
  publisher = {GitHub Pages (Online Open Textbook)},
  year      = {2026},
  url       = {https://dpy22.github.io/ai-infra-book/},
  note      = {Licensed under CC BY-NC-SA 4.0 (Non-Commercial)}
}
```

---

## 本地校验、在线站与 PDF 构建

```bash
# 1. 零依赖全书结构、引用与叙事规范门禁（Python >= 3.10）
make book-check

# 2. 生成 VitePress 文档并构建现代在线电子书（需 Node.js >= 20）
npm install
make web-build
make web-preview

# 3. 编译出版级中文印刷 PDF（需 XeLaTeX / TeX Live 与 Inkscape）
make book-pdf
# 或生成双面装订印刷版：python3 scripts/build_book_pdf.py --mode print --output dist/ai-infra-book-print.pdf
```

## GitHub Pages 自动发布

推送到 `main` 分支后，[.github/workflows/book-pages.yml](.github/workflows/book-pages.yml) 会自动执行 `validate_book.py` 门禁检查、`build_vitepress_docs.py` 页面生成与 VitePress 构建部署，更新 [https://dpy22.github.io/ai-infra-book/](https://dpy22.github.io/ai-infra-book/)。
