<script setup lang="ts">
import { ref } from 'vue'
import { withBase } from 'vitepress'

const copiedBibtex = ref(false)

const bibtexText = `@book{duan2026llminferencesystems,
  author    = {Peiyao Duan},
  title     = {大模型推理系统：从第一性原理到大规模工程实践},
  publisher = {GitHub Pages (Online Open Textbook)},
  year      = {2026},
  url       = {https://dpy22.github.io/ai-infra-book/},
  note      = {Licensed under CC BY-NC-SA 4.0 (Non-Commercial)}
}`

const parts = [
  {
    badge: '第一篇 · 第 1–5 章',
    title: '建立物理直觉',
    desc: '从单条推理请求的生命周期出发，建立 Transformer 张量流、GPU Roofline 性能模型、Prefill/Decode 二象性与单卡显存全景账本。',
    link: '/chapters/01-tour-of-inference',
    action: '进入第一篇',
  },
  {
    badge: '第二篇 · 第 6–13 章',
    title: '压榨单卡极限',
    desc: '剖析连续批处理、PagedAttention 与前缀缓存、FlashDecoding、CUDA Graph 算子融合、低精度量化、投机采样及 Mini-vLLM 实战。',
    link: '/chapters/06-continuous-batching',
    action: '进入第二篇',
  },
  {
    badge: '第三篇 · 第 14–19 章',
    title: '分布式与超大规模',
    desc: '深入集合通信与 TP/SP、流水线并行气泡理论、Prefill-Decode 物理解耦、MoE 专家并行、DeepSeek MLA 与 Ring Attention。',
    link: '/chapters/14-collective-comm-and-tp',
    action: '进入第三篇',
  },
  {
    badge: '第四篇 · 第 20–24 章',
    title: '走向生产工程',
    desc: '掌握 XGrammar 约束解码、多模态与长思维链调度、KV-Aware 集群网关、全链路 Profiling 与主流工业级推理引擎全景横评。',
    link: '/chapters/20-structured-decoding-fsm',
    action: '进入第四篇',
  },
]

const appendices = [
  {
    code: '附录 A',
    title: '符号与标本模型',
    link: '/appendices/a-notation',
  },
  {
    code: '附录 B',
    title: '仿真与复现说明',
    link: '/appendices/b-reproducibility',
  },
  {
    code: '附录 C',
    title: '习题提示与解答',
    link: '/appendices/c-exercise-hints',
  },
  {
    code: '附录 D',
    title: '中英文术语索引',
    link: '/appendices/d-glossary',
  },
]

const paths = [
  {
    kicker: '零基础 / 后端与全栈工程师',
    title: '从第 1 章起循序建立系统地图',
    desc: '先读前言与第 1–5 章掌握算力、带宽与显存账本直觉，再随小尺度算例推演现代推理服务。',
    link: '/preface',
    cta: '从前言开始',
  },
  {
    kicker: '模型 / 算法研发背景',
    title: '补齐硬件边界与系统工程视角',
    desc: '快速略过计算图基础，直入 Roofline 与显存规划，重点精读单卡内核调度、量化与分布式并行。',
    link: '/chapters/03-gpu-and-roofline',
    cta: '直达第 3 章',
  },
  {
    kicker: 'AI Infra 一线实践者',
    title: '按生产瓶颈直查公式与架构',
    desc: '通过附录 A 速查标本模型参数口径，直接定位到 PD 解耦、MLA 吸收、前缀路由与调优章节。',
    link: '/appendices/a-notation',
    cta: '查看附录 A',
  },
]

async function copyBibtex() {
  try {
    await navigator.clipboard.writeText(bibtexText)
    copiedBibtex.value = true
    setTimeout(() => {
      copiedBibtex.value = false
    }, 1800)
  } catch {
    copiedBibtex.value = false
  }
}
</script>

<template>
  <div class="home-shell">
    <div class="home-container">
      <section class="home-hero-card">
        <div class="home-hero-eyebrow">开源在线教材</div>
        <h1 class="home-hero-title">
          大模型推理系统
          <span class="home-hero-subtitle">从第一性原理到大规模工程实践</span>
        </h1>
        <p class="home-hero-lead">
          面向零基础自学者与系统工程师，从物理直觉与小尺度手算出发，系统梳理大模型推理的核心机制、工程权衡与生产架构。
        </p>
        <div class="home-hero-actions">
          <a class="home-btn home-btn-primary" :href="withBase('/preface')">开始阅读 · 前言</a>
          <a class="home-btn home-btn-secondary" :href="withBase('/chapters/01-tour-of-inference')">
            第 1 章：请求的一生
          </a>
          <a class="home-btn home-btn-secondary" :href="withBase('/chapters/13-mini-vllm-capstone')">
            Mini-vLLM 实战
          </a>
          <a
            class="home-btn home-btn-secondary"
            href="https://github.com/dpy22/ai-infra-book/releases/latest/download/ai-infra-book.pdf"
          >
            下载 PDF 版
          </a>
        </div>
      </section>

      <section class="home-section">
        <div class="home-section-head">
          <h2 class="home-section-title">全书体系</h2>
          <span class="home-section-meta">4 篇 · 24 章 · 4 附录</span>
        </div>
        <div class="home-grid-2">
          <a
            v-for="part in parts"
            :key="part.link"
            class="home-card"
            :href="withBase(part.link)"
          >
            <div class="home-card-badge">{{ part.badge }}</div>
            <h3 class="home-card-title">{{ part.title }}</h3>
            <p class="home-card-desc">{{ part.desc }}</p>
            <span class="home-card-link">{{ part.action }} →</span>
          </a>
        </div>

        <div class="home-appendix-grid">
          <a
            v-for="app in appendices"
            :key="app.link"
            class="home-appendix-card"
            :href="withBase(app.link)"
          >
            <span class="home-appendix-code">{{ app.code }}</span>
            <span class="home-appendix-title">{{ app.title }}</span>
          </a>
        </div>
      </section>

      <section class="home-section">
        <div class="home-section-head">
          <h2 class="home-section-title">阅读路径</h2>
        </div>
        <div class="home-grid-3">
          <a
            v-for="item in paths"
            :key="item.link"
            class="home-card"
            :href="withBase(item.link)"
          >
            <div class="home-card-badge">{{ item.kicker }}</div>
            <h3 class="home-card-title">{{ item.title }}</h3>
            <p class="home-card-desc">{{ item.desc }}</p>
            <span class="home-card-link">{{ item.cta }} →</span>
          </a>
        </div>
      </section>

      <section class="home-section">
        <div class="home-section-head">
          <h2 class="home-section-title">许可与引用</h2>
        </div>
        <div class="home-grid-2">
          <div class="home-card home-card-static">
            <div class="home-card-badge">CC BY-NC-SA 4.0（非商业用途）</div>
            <p class="home-card-desc">
              本书文字、原创矢量配图与教学资料面向个人学习及非商业高校课程免费开放；未经事先书面授权，禁止任何形式的商业使用或付费分发。
            </p>
            <div class="home-cite-lines">
              <div>
                <strong>GB/T 7714</strong>：<code>Peiyao Duan. 大模型推理系统：从第一性原理到大规模工程实践 [EB/OL]. (2026). https://dpy22.github.io/ai-infra-book/.</code>
              </div>
              <div>
                <strong>APA</strong>：<code>Duan, P. (2026). LLM Inference Systems: From First Principles to Large-Scale Engineering Practice. https://dpy22.github.io/ai-infra-book/</code>
              </div>
            </div>
          </div>

          <div class="home-card home-card-static">
            <div class="home-bib-header">
              <div class="home-card-badge" style="margin-bottom: 0">BibTeX</div>
              <button type="button" class="home-copy-btn" @click="copyBibtex">
                {{ copiedBibtex ? '已复制' : '复制' }}
              </button>
            </div>
            <pre class="home-bib-pre"><code>{{ bibtexText }}</code></pre>
          </div>
        </div>
      </section>
    </div>
  </div>
</template>
