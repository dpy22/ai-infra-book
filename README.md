# 《大模型推理系统：从第一性原理到大规模工程实践》

> 面向零基础自学者与系统工程师的开源教材 —— 唯一作者：**Peiyao Duan**。从问题与直觉出发，借鉴 *OSTEP* / *CS:APP* / *DDIA* / *The Scaling Book* 叙事风格，以正式出版与 GitHub Pages 在线电子书为双轨目标。

- **在线阅读（GitHub Pages）**：<https://dpy22.github.io/ai-infra-book/>
- **配套实验、仿真脚本与真实 GPU 基准仓库**：<https://github.com/dpy22/inference-lab>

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
   数学符号表与三大贯通标本模型速查、配套实验复现指南、全部 24 章分级习题提示与解答、中英文专业术语索引。

---

## 版权许可（仅限非商业用途）

本项目由唯一作者 **Peiyao Duan** 独立创作与维护（详见 [LICENSE](LICENSE)）：

- **教材正文、SVG 矢量配图与教学资料**：采用 **[CC BY-NC-SA 4.0（署名-非商业性使用-相同方式共享 4.0 国际）](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)** 许可协议。读者可免费阅读、学习与非商业署名分享；**未经作者书面许可，禁止任何形式的商业使用**（包括但不限于商业出版、付费课程、付费训练营教材或付费知识专栏搬运）。
- **配套校验脚本与代码**：仅限个人学习、学术研究与非商业教学使用，禁止未授权的商业集成与商业分发。

## 引用说明

如果在学术论文、课程讲义、技术博客或工程文档中引用本书内容，欢迎注明唯一作者 **Peiyao Duan** 与出处（仓库根目录已配置标准 [CITATION.cff](CITATION.cff)，GitHub 页面可直接点击 **Cite this repository**）：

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

## 本地校验与构建

本仓库使用 **Quarto Book** 作为单一数据源，同步产出在线 HTML 电子书与 `ctexbook` 印刷级中文 PDF。

```bash
# 1. 零外部依赖结构、引文与叙事体文风门禁校验（Python >= 3.10 标准库即可）
make book-check

# 2. 本地预览或构建在线电子书（需安装 Quarto >= 1.5）
make book-preview
make book-html

# 3. 编译出版级中文印刷 PDF（需额外安装 XeLaTeX 与中文字体）
make book-pdf
```

## 启用 GitHub Pages 自动发布

推送到 `main` 分支后，[.github/workflows/book-pages.yml](.github/workflows/book-pages.yml) 会自动执行 `validate_book.py` 门禁检查并渲染部署在线书籍。只需在 GitHub 仓库的 **Settings → Pages → Build and deployment → Source** 中选择 **GitHub Actions** 即可完成上线。
