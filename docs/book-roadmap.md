# 《大模型推理系统：从第一性原理到大规模工程实践》全书规划总纲

本文档定义由原始技术讲义全面重构演进的**正式出版与 GitHub Pages 在线电子书双轨全书规划**（四篇 24 章 + 4 附录）。全书遵循 [docs/book-spec.md](book-spec.md) 的零基础友好教学规范与出版级排版标准，原审计依据见 [docs/book-audit.md](book-audit.md)。

---

## 一、 全书三大贯通标本模型

为消除跨章节数字基准不统一的问题，全书从第 1 章到第 24 章统一锚定以下三组经典开源模型作为推演与实测标本：

| 标本定位 | 模型名称 | 关键结构参数 | 全书核心用途 |
| :--- | :--- | :--- | :--- |
| **教学实操标本** | `Qwen2.5-0.5B-Instruct` / `7B-Instruct` | 0.5B: $L=24, d=896, H_Q=14, H_{\mathrm{KV}}=2, d_h=64$；7B: $L=28, d=3584, H_Q=28, H_{\mathrm{KV}}=4, d_h=128$ | 本机 8GB 消费级 GPU 真实 API/流式实测、Mini-vLLM 原型与微基准验证 |
| **工业稠密标本** | `Llama-3-70B` | $L=80, d=8192, H_Q=64, H_{\mathrm{KV}}=8, d_h=128, d_{\mathrm{ffn}}=28672$ | 显存账本、带宽上限、TP/PP、PD 解耦与量化加速比标准核算 |
| **稀疏与压缩标本** | `DeepSeek-V3 (671B)` | $L=61, d=7168, H=128$，256 路由专家 + 1 共享专家（激活 37B），MLA $d_c=512, d_R=64$ | MoE 专家并行（EP）、TBO 算传重叠与 MLA 低秩压缩/矩阵吸收核算 |

---

## 二、 全书目录规划：四篇 24 章 + 4 附录

### 第一篇：建立直觉——大模型推理的第一性原理（第 1–5 章）

> **篇定位**：面向零基础学习者，仅假设基础 Python 与基础线性代数。从“一个请求的一生”切入，依次打通计算图、解码采样、GPU 硬件物理、Prefill/Decode 二象性与显存全景账本，建立全书统一的直觉坐标系。

| 章号 | 章节标题与书稿路径 | 核心驱动问题 | 前置依赖 | 核心知识点与能力产出 | 配套实验/证据等级 | 状态与来源迁移 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **第 01 章** | **初识大模型推理：一个请求的一生**<br>`book/chapters/01-tour-of-inference.qmd` | 从按下回车到屏幕上蹦出文字，后台到底经历了哪几步？为什么总是一个字一个字输出？ | Python 基础 | 请求四站旅程、Tokenizer 与词表直觉、自回归生成循环、Prefill/Decode 初印象、TTFT/ITL/TPOT/吞吐/Goodput 五大指标 | `真实 GPU 实测`（0.5B 长短 Prompt 对比线索） | **已完成（M0 叙事样章）** |
| **第 02 章** | **从推理视角解剖 Transformer：张量流与解码采样**<br>`book/chapters/02-transformer-anatomy.qmd` | 文字如何变成高维坐标？模型怎样从概率分布中选出下一个词？ | 第 01 章 | Token ID 与 Embedding、RoPE 位置编码直觉、QKV 注意力与 $\sqrt{d_k}$ 缩放、因果掩码、SwiGLU MLP、LM Head 与 Weight Tying、Greedy/Temperature/Top-$k$/Top-$p$/Repetition Penalty 采样 | `数值验证`（手算 4 词因果注意力与采样分布） | **已完成（M1）**<br>（整合原 `04-tensor-parallelism` 前置 + 补全 RoPE 与采样） |
| **第 03 章** | **GPU 硬件物理与 Roofline 性能模型**<br>`book/chapters/03-gpu-and-roofline.qmd` | 为什么 GPU 算力很大但推理有时很慢？怎样判断算子卡在算力还是卡在显存带宽？ | 第 02 章 | CPU vs GPU 设计哲学、SM/CUDA Core/Tensor Core、HBM vs L2 vs SRAM 存储层次、Warp 调度与合并访存、算术强度与 Roofline 模型第一性原理 | `解析估算`（双硬件 Roofline 与 GEMM/GEMV 落点分析） | **已完成（M1）** |
| **第 04 章** | **Prefill 与 Decode 二象性及 KV Cache 原理**<br>`book/chapters/04-prefill-decode-kv-cache.qmd` | 为什么首字很慢而吐字却卡在带宽？算过的历史 K/V 为什么永远不必重算？ | 第 02、03 章 | Prefill（GEMM）vs Decode（GEMV）算术强度对比、单请求带宽天花板、因果掩码与 KV Cache 空间换时间、每 Token KV 体积公式推导 | `真实 GPU 实测`（0.5B TTFT/ITL 分离） + `解析估算` | **已完成（M1）**<br>（原 `01-foundations` 去重重构） |
| **第 05 章** | **显存全景账本、平摊访存与容量规划**<br>`book/chapters/05-memory-accounting-and-batching.qmd` | 一张显卡除了权重还装了什么？同时服务多少并发就会 OOM？ | 第 04 章 | 显存四部分账本（权重 + KV + 激活 + 系统开销）、Batch 平摊权重访存与 KV 不平摊定律、并发上限与显存安全水位计算 | `解析估算`（四部分显存账本与曲棍球棒拐点仿真） | **已完成（M1）** |

### 第二篇：压榨单卡——调度、显存、算子与低精度加速（第 6–13 章）

> **篇定位**：在不跨卡的前提下，从系统调度、显存虚拟化、IO 感知算子、图捕获融合、低精度量化到投机解码，把单张 GPU 的算力与显存利用率压榨到物理极限，最终以手写 Mini-vLLM 完成单卡闭环。

| 章号 | 章节标题与书稿路径 | 核心驱动问题 | 前置依赖 | 核心知识点与能力产出 | 配套实验/证据等级 | 状态与来源迁移 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **第 06 章** | **连续批处理与分块预填充**<br>`book/chapters/06-continuous-batching.qmd` | 用户输出长短不一时，如何消除静态批处理的 70\%+ 气泡并防止长输入卡死老用户？ | 第 05 章 | 静态批处理气泡公式、迭代级调度状态机、早退出与动态插队、抢占（Swap vs Recompute）、Chunked Prefill 与 Token Budget | `真实 GPU 实测`（FIFO vs 连续批处理 1.45x） + `离散仿真` | **已完成（M2）**<br>（原 `02-caching-scheduling` 上半重构） |
| **第 07 章** | **PagedAttention、写时复制与前缀缓存**<br>`book/chapters/07-paged-attention-prefix-cache.qmd` | 不知道回复多长时，如何把显存利用率从 20\% 提升到 95\% 以上并跳过重复前缀？ | 第 06 章 | 内部/外部碎片危机、操作系统分页借喻、逻辑块与物理块表映射、Block Size 权衡、Copy-on-Write 与 Radix Tree 前缀缓存 | `真实 GPU 实测`（$192=3\times 64$ Block 命中实证） + `解析估算` | **已完成（M2）**<br>（原 `02-caching-scheduling` 下半重构） |
| **第 08 章** | **IO 感知算子革命：FlashAttention 与 FlashDecoding**<br>`book/chapters/08-flash-attention-decoding.qmd` | 标准注意力的 $S\times S$ 矩阵为什么会把 HBM 带宽拖垮？如何分块一次算完？ | 第 03、04 章 | $S\times S$ 中间矩阵 HBM 读写瓶颈、SRAM 分块（Tiling）、Online Softmax 递推公式严格推导、FlashAttention-2/3 与 FlashDecoding Split-K | `数值验证`（分块 Online Softmax 与 Split-K 等价检验） + `解析估算` | **已完成（M2）** |
| **第 09 章** | **消除 CPU 发射税：CUDA Graph、算子融合与 Triton 实战**<br>`book/chapters/09-cuda-graph-fusion-triton.qmd` | 小模型/小 Batch 时 CPU 派发 Kernel 的时间比 GPU 计算还长，怎么办？ | 第 03、08 章 | Kernel Launch CPU 开销、CUDA Graph 静态图捕获与动态 Shape 桶化、算子融合（RMSNorm+Residual/SiLU\*Gate）与 Triton 入门内核 | `解析估算`（发射墙与融合带宽账本） + `数值验证`（块级融合等价） | **已完成（M2）** |
| **第 10 章** | **仅权重量化（W4A16）：离群值、分组量化、GPTQ 与 AWQ**<br>`book/chapters/10-weight-quantization-w4a16.qmd` | 把 16-bit 权重压成 4-bit 为什么会崩？如何精准保护关键通道？ | 第 04 章 | 对称/非对称量化映射、激活离群值现象、Group-wise 隔离、GPTQ 二阶海森补偿、AWQ 等价缩放与 LayerNorm 融合、W4A16 寄存器反量化 | `数值验证`（GPTQ 海森补偿 + AWQ 6.93x 实验） + `解析估算` | **已完成（M3）**<br>（原 `03-quantization-speculative` 上半清洗重构 + 补 GPTQ 与 Marlin） |
| **第 11 章** | **原生低精度算力与 KV 量化：SmoothQuant、FP8、KV 量化与 FP4 趋势**<br>`book/chapters/11-low-precision-compute-fp8-kv.qmd` | Prefill 与大 Batch 场景如何同时量化激活和 KV Cache 来吃满 Tensor Core？ | 第 10 章 | SmoothQuant 迁移难度、FP8（E4M3/E5M2）Tile-wise/Block-wise 缩放、FP8/INT8 KV Cache 量化、校准集与精度评测、MXFP4/NVFP4 演进 | `数值验证` + `解析估算` | **已完成（M3）** |
| **第 12 章** | **打破串行魔咒：投机采样家族与树状并行验证**<br>`book/chapters/12-speculative-decoding.qmd` | 如何在保证输出分布 100\% 数学无损的前提下，一次前向吐出多个 Token？ | 第 02、04 章 | 拒绝采样与残差分布严格无损证明、MAL 与加速比公式、Draft/Prompt Lookup、Medusa 与 EAGLE-2/3 树状注意力掩码 | `真实 GPU 实测`（0.5B 盈亏平衡与 2.31x 摘录实证） + `数值验证` | **已完成（M3）**<br>（原 `03-quantization-speculative` 下半清洗重构 + 补 Medusa/EAGLE 树状验证） |
| **第 13 章** | **单卡收官实战：从零构建 Mini-vLLM 推理引擎**<br>`book/chapters/13-mini-vllm-capstone.qmd` | 前面学的所有单卡调度、块表与解码器如何组装成一个真正能跑的推理引擎？ | 第 06–12 章 | 串联 `Sequence`/`SequenceGroup`、`ContinuousScheduler`、Chunked Prefill、`BlockManager`、CoW/PrefixCache 与分页 `ModelRunner` 的极简闭环实现 | `离散仿真` + `数值验证`（纯标准库 Mini-vLLM 与无分页基线逐词一致） | **已完成（M3）** |

### 第三篇：超越单卡——分布式并行与超大规模架构（第 14–19 章）

> **篇定位**：当模型权重或超长上下文突破单卡显存与算力边界，系统必须跨卡、跨节点协作。本篇从集合通信第一性原理出发，依次拆解 TP、PP、PD 解耦、MoE/EP、MLA 与 CP/Ring Attention。

| 章号 | 章节标题与书稿路径 | 核心驱动问题 | 前置依赖 | 核心知识点与能力产出 | 配套实验/证据等级 | 状态与来源迁移 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **第 14 章** | **集合通信原语与节点内张量并行（TP / SP）**<br>`book/chapters/14-collective-comm-and-tp.qmd` | 多卡之间如何高效地交换张量？为什么同一层内只需 2 次 All-Reduce？ | 第 02、05 章 | Broadcast/All-Gather/Reduce-Scatter/All-Reduce/All-to-All、$\alpha$-$\beta$ 通信模型、Megatron 列/行切分对消、SwiGLU 与 GQA 整除律、SP 激活压缩、NVLink vs PCIe | `数值验证`（双卡/四卡 TP 零误差） + `解析估算` | **已完成（M4）**<br>（原 `04-tensor-parallelism` 清洗去重 + 新增集合通信导论与 SP） |
| **第 15 章** | **跨节点接力：流水线并行（PP）与气泡消除**<br>`book/chapters/15-pipeline-parallelism.qmd` | 模型大到一台 8 卡服务器都装不下时，如何按层切分跨机部署并压低流水线空转？ | 第 14 章 | 跨机 TP 通信瓶颈、机内 TP + 跨机 PP 混合拓扑、纯前向推理无 1F1B 特性、微批次气泡公式 $\frac{P-1}{P-1+M}$、TP 降延迟 vs PP 提吞吐决策边界 | `离散仿真`（`pd_pp_sim.py`） | **已完成（M4）**<br>（原 `05-pipeline-pd-disaggregation` 下半拆章深化） |
| **第 16 章** | **Prefill-Decode 物理解耦与跨网 KV 迁移**<br>`book/chapters/16-pd-disaggregation.qmd` | 为什么把计算密集和访存密集硬混在同一批卡上注定互伤？拆开后 KV 怎么传？ | 第 06、14 章 | P/D 混部四重结构性冲突、Chunked Prefill 局限、DistServe/Splitwise/Mooncake 演进、$3.05\,\mathrm{GiB}$ 字节账本、GPUDirect RDMA 与逐层算传重叠（隐藏 98.75\%） | `离散仿真`（`pd_pp_sim.py`） | **已完成（M4）**<br>（原 `05-pipeline-pd-disaggregation` 上半拆章清洗） |
| **第 17 章** | **稀疏扩展基石：MoE 混合专家与专家并行（EP）**<br>`book/chapters/17-moe-and-expert-parallelism.qmd` | 如何在参数量扩张 10 倍的同时保持单 Token 算力不暴涨？多卡专家怎么路由？ | 第 14 章 | 条件计算与共享专家、梯度分化、辅助均衡损失与无辅助损失偏置、Decode 高并发带宽退化、EP Dispatch/Combine All-to-All、TBO 重叠（97.5\%）与 EPLB | `数值验证` + `离散仿真`（`moe_ep_sim.py`） | **已完成（M4）**<br>（原 `06-moe-expert-parallelism` 散文体迁移重构） |
| **第 18 章** | **极限显存压缩：DeepSeek MLA、矩阵吸收与解耦 RoPE**<br>`book/chapters/18-mla-and-kv-compression.qmd` | 如何在保留多头表达力的同时，把 KV Cache 压缩超过 50 倍且不增加解码计算量？ | 第 02、08、17 章 | MHA/MQA/GQA 困境、低秩联合投影、结合律矩阵吸收（K 吸收进 Q、V 移出求和）、解耦 RoPE（576 维 / 56.9x）、FlashMLA 与 SWA/跨层共享 KV 横向比较 | `数值验证`（`mla_absorption_sim.py` 56.9x） | **已完成（M4）**<br>（原 `07-mla-attention` 散文体迁移 + 补横向对比） |
| **第 19 章** | **百万级超长上下文：Context Parallelism 与 Ring Attention**<br>`book/chapters/19-context-parallelism-ring.qmd` | 单条输入长达 100 万 Token 时单卡装不下 KV 怎么办？ | 第 08、14 章 | 1M 上下文显存爆炸账本、DeepSpeed-Ulysses（All-to-All 头切）、Ring Attention 环形 P2P 与临界隐藏长度 $S_{\min}$、因果负载不均与 Zig-Zag 对称切分、USP 混合并行 | `数值验证` + `解析估算`（`m4_distributed_sim.py`） | **已完成（M4）** |

### 第四篇：走向生产——现代推理系统工程与前沿负载（第 20–24 章）

> **篇定位**：打通从“模型跑起来”到“高可用、可观测、满足严苛 SLA 的大规模商业推理服务”的最后一公里。

| 章号 | 章节标题与书稿路径 | 核心驱动问题 | 前置依赖 | 核心知识点与能力产出 | 配套实验/证据等级 | 状态与来源迁移 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **第 20 章** | **确定性推理与约束解码：FSM、XGrammar 与零开销掩码**<br>`book/chapters/20-structured-decoding-fsm.qmd` | Agent 调用工具要求 100\% 合法 JSON，如何在不拖慢解码速度下做语法约束？ | 第 02、09 章 | 正则/CFG/JSON Schema 编译为有限状态机（FSM）、词表位掩码（Bitmask）、上下文无关与相关 Token 预计算（XGrammar）、CPU/GPU 异步重叠与 Jump-Forward 跳跃解码 | `数值验证` + `解析估算`（`m5_production_sim.py`） | **已完成（M5）** |
| **第 21 章** | **前沿负载架构：多模态（VLM）与长思维链（CoT）调度**<br>`book/chapters/21-vlm-and-long-cot.qmd` | 图像编码和超长思考链输出把推理系统变成了什么新形状？ | 第 06、16 章 | 视觉切片/ViT/Projector 与 EPD 三段式解耦、多模态图像哈希缓存、Long CoT 潮汐显存与思考预算护栏、Best-of-$N$/MCTS 分页 CoW 共享 | `离散仿真` + `解析估算`（`m5_production_sim.py`） | **已完成（M5）** |
| **第 22 章** | **大规模集群网关：KV-Aware 路由、分层缓存与弹性扩缩**<br>`book/chapters/22-cluster-routing-kv-pool.qmd` | 数百个推理实例组成集群时，网关该把请求派给谁才能命中最多前缀缓存？ | 第 07、16 章 | 无状态轮询 $1/N$ 失效定律、KV-Aware 有界负载一致哈希与联合代价函数、HBM/DRAM/NVMe 三级全局 KV 池、昼夜潮汐 PD 弹性角色切换 | `离散仿真` + `解析估算`（`m5_production_sim.py`） | **已完成（M5）** |
| **第 23 章** | **全链路性能工程：Profiling、SLA 压测与 Goodput 调优**<br>`book/chapters/23-profiling-sla-goodput.qmd` | 线上出现毛刺或吞吐不达标时，如何系统化定位瓶颈并做商业化成本核算？ | 全书基础 | Nsight Systems / PyTorch Profiler 火焰图四类瓶颈、泊松到达与预热隔离压测、双 SLA Goodput 帕累托前沿、每百万输入/输出词元商业成本核算 | `离散仿真` + `解析估算`（`m5_production_sim.py`） | **已完成（M5）** |
| **第 24 章** | **工业级推理引擎全景剖析与演进趋势**<br>`book/chapters/24-serving-engines-panorama.qmd` | vLLM、SGLang、TensorRT-LLM 与 NVIDIA Dynamo 的核心设计取舍有何不同？ | 全书 | 现代推理引擎三层共性抽象、四大系统深度横评与选型决策矩阵、超节点 NVLink Domain / 原生 FP4 / 非对称硬件 / 长思维链协同演进展望 | `架构对照分析` | **已完成（M5）** |

### 附录（A–D）

| 附录 | 标题与书稿路径 | 内容定位 | 当前状态 |
| :---: | :--- | :--- | :---: |
| **附录 A** | **数学符号表、单位规范与标本模型速查**<br>`book/appendices/a-notation.qmd` | 全书符号统一约定、十进制/二进制单位规范、三大标本模型参数速查 | **已完成** |
| **附录 B** | **配套代码与实验复现指南**<br>`book/appendices/b-reproducibility.qmd` | 仓库结构、`make` 命令体系、CPU 检查、全书仿真脚本与本机 GPU 实验边界 | **已完成** |
| **附录 C** | **课后习题提示与关键解答**<br>`book/appendices/c-exercise-hints.qmd` | 各章分级习题的解题思路与定量核算过程（含第 1–24 章全部完整解答） | **已完成（第 1–24 章全覆盖）** |
| **附录 D** | **中英文专业术语对照与索引**<br>`book/appendices/d-glossary.qmd` | 全书核心术语中英文对照、简称与简明工程释义（覆盖第 1–24 章） | **已完成** |

---

## 三、 分阶段成书路线图（M0–M5）

全书沿用 **Quarto Book（GitHub Pages 在线书籍 + `ctexbook` 印刷级 PDF）+ Mermaid（架构/时序图）+ Matplotlib 矢量 SVG/PDF（Roofline 与实测定量曲线）** 的双轨技术栈，按以下六个里程碑渐进完稿：

| 里程碑 | 核心目标与交付范围 | 质量门禁与验收标准 | 状态 |
| :---: | :--- | :--- | :---: |
| **M0** | **文风标杆与第 1 章重写**：在 `docs/book-spec.md` 确立散文优先与列表克制红线；将正文列表密度 $\le 15\%$、说明书体与禁止连续列表块检测接入 `scripts/validate_book.py`、单元测试与 Pages CI 门禁；彻底重写 `book/index.qmd`、`book/preface.qmd` 与第 1 章为叙事教材体标杆，并修正全书交叉引用前缀。 | `index.qmd` / `preface.qmd` 列表占比 $< 10\%$，第 1 章正文主体列表占比 $\le 12\%$，零连续列表块与说明书体违例；`make book-check` 与 `make check` 全绿。 | **已完成** |
| **M1** | **第一篇第 2–5 章（零基础地基闭环）**：新写第 2 章（Transformer 张量流与采样）、第 3 章（GPU 与 Roofline，配矢量 Roofline 图）、第 5 章（显存账本与容量规划）；将原第 1 讲去重重构为第 4 章（Prefill/Decode 与 KV Cache）；补齐附录 C 第 2–5 章解答。 | 零基础读者从第 1 到第 5 章无概念跳崖；第 2–5 章移除骨架标记并通过文风与引文门禁。 | **已完成** |
| **M2** | **第二篇上第 6–9 章（单卡调度与算子）**：清洗迁移原第 2 讲拆分为第 6 章（连续批处理与分块预填充）与第 7 章（PagedAttention、写时复制与前缀缓存）；新写第 8 章（FlashAttention 与 FlashDecoding）与第 9 章（CUDA Graph、算子融合与 Triton 实战）；补齐对应配图与附录 C 第 6–9 章解答。 | 单卡调度、显存虚拟化与底层算子闭环；真实 GPU 实测与数值验证严格标注证据分级并通过 `make book-check`。 | **已完成** |
| **M3** | **第二篇下第 10–13 章（量化/投机与 Mini-vLLM）**：清洗迁移并扩充原第 3 讲拆分为第 10 章（W4A16、GPTQ 与 AWQ）与第 12 章（投机采样与树状并行验证）；新写第 11 章（SmoothQuant、FP8、KV 量化与 FP4 趋势）与第 13 章（从零构建 Mini-vLLM 单卡收官闭环）；补齐对应实验与附录 C 第 10–13 章解答。 | 单卡优化全链路闭环，Mini-vLLM 端到端闭环可复现；全部章节通过文风、引文与证据分级门禁。 | **已完成** |
| **M4** | **第三篇第 14–19 章（分布式与万亿架构）**：清洗迁移原第 4–7 讲（第 14 章补集合通信导论并去重、原第 5 讲拆分为第 15 章 PP 与第 16 章 PD 解耦并彻底清洗口语、第 17 章 MoE/EP、第 18 章 MLA 与横向对比）；新写第 19 章（CP 与 Ring Attention）；补齐对应仿真图与附录 C 第 14–19 章解答。 | 全部分布式仿真脚本与正文数值一致，零口语禁词，正文列表密度与连续列表块全部满足红线。 | **已完成** |
| **M5** | **第四篇第 20–24 章与出版统稿终审**：新写第 20 章（FSM/XGrammar 约束解码与 Jump-Forward）、第 21 章（多模态 VLM/EPD 与长思维链 CoT 潮汐）、第 22 章（集群 KV-Aware 路由、三级 KV 池与 PD 弹性切换）、第 23 章（Profiling 火焰图、泊松压测、Goodput 帕累托曲线与单位成本核算）、第 24 章（四大工业引擎全景对比与硬件-算法协同演进）并补齐第 20–24 章习题解答；完成全书 24 章移除骨架豁免、全书表格 $\le 6$ 列与 `@` 引用规范留白统稿复核（注：本地环境未安装 Quarto/XeLaTeX，HTML/PDF 最终渲染由 GitHub Pages CI 或装有 Quarto 的环境执行）。 | 全书 24 章与 4 附录完稿，26 份正文全部通过 `make book-check` 与全套 `pytest` / `mypy --strict` 门禁，BibTeX 与交叉引用 100\% 闭环。 | **已完成** |
