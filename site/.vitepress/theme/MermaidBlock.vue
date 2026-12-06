<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import { useData, withBase } from 'vitepress'

const props = defineProps<{
  id?: string
  label?: string
  caption: string
  codeB64: string
}>()

const { isDark } = useData()
const svgHtml = ref<string>('')
const errorMsg = ref<string>('')

type MermaidApi = {
  initialize: (cfg: Record<string, unknown>) => void
  render: (id: string, code: string) => Promise<{ svg: string }>
}

function decodeBase64Utf8(b64: string): string {
  const binary = atob(b64)
  const bytes = Uint8Array.from(binary, (c) => c.charCodeAt(0))
  return new TextDecoder('utf-8').decode(bytes)
}

function loadMermaidGlobal(): Promise<MermaidApi> {
  const win = window as unknown as {
    mermaid?: MermaidApi
    __vpMermaidLoader?: Promise<MermaidApi>
  }
  if (win.mermaid) return Promise.resolve(win.mermaid)
  if (win.__vpMermaidLoader) return win.__vpMermaidLoader

  win.__vpMermaidLoader = new Promise<MermaidApi>((resolve, reject) => {
    const script = document.createElement('script')
    script.src = withBase('/vendor/mermaid.min.js')
    script.async = true
    script.onload = () => {
      if (win.mermaid) {
        resolve(win.mermaid)
      } else {
        reject(new Error('mermaid script loaded without window.mermaid'))
      }
    }
    script.onerror = () => reject(new Error('failed to load /vendor/mermaid.min.js'))
    document.head.appendChild(script)
  })
  return win.__vpMermaidLoader
}

async function renderDiagram() {
  try {
    const mermaid = await loadMermaidGlobal()
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'loose',
      theme: isDark.value ? 'dark' : 'neutral',
      themeVariables: isDark.value
        ? {
            primaryColor: '#1E293B',
            primaryTextColor: '#E2E8F0',
            primaryBorderColor: '#60A5FA',
            lineColor: '#94A3B8',
            fontFamily: '"Noto Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif',
            fontSize: '13px',
          }
        : {
            primaryColor: '#EEF4FA',
            primaryTextColor: '#1D2430',
            primaryBorderColor: '#234E85',
            lineColor: '#3B5B84',
            fontFamily: '"Noto Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif',
            fontSize: '13px',
          },
      flowchart: {
        useMaxWidth: false,
        htmlLabels: true,
        curve: 'basis',
        padding: 20,
        nodeSpacing: 36,
        rankSpacing: 46,
      },
    })
    const code = decodeBase64Utf8(props.codeB64)
    const renderId = `mmd-${(props.id || 'diag').replace(/[^a-zA-Z0-9_-]/g, '')}-${Math.random().toString(36).slice(2, 8)}`
    const { svg } = await mermaid.render(renderId, code)
    svgHtml.value = svg
    errorMsg.value = ''
  } catch (err) {
    errorMsg.value = err instanceof Error ? err.message : String(err)
  }
}

onMounted(() => {
  void renderDiagram()
})

watch(isDark, () => {
  void renderDiagram()
})
</script>

<template>
  <figure :id="id || undefined" class="book-figure book-mermaid">
    <div v-if="svgHtml" class="book-mermaid-frame" v-html="svgHtml" />
    <pre v-else class="book-mermaid-fallback">{{ decodeBase64Utf8(codeB64) }}</pre>
    <p v-if="errorMsg" class="book-mermaid-error">Mermaid 渲染提示：{{ errorMsg }}</p>
    <figcaption class="book-figure-caption">
      <strong v-if="label">{{ label }}</strong><span v-if="label">：</span>{{ caption }}
    </figcaption>
  </figure>
</template>
