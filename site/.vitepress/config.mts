import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vitepress'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const sidebarPath = path.resolve(__dirname, 'sidebar.generated.json')

const sidebar = fs.existsSync(sidebarPath)
  ? JSON.parse(fs.readFileSync(sidebarPath, 'utf-8'))
  : []

export default defineConfig({
  base: '/ai-infra-book/',
  lang: 'zh-CN',
  title: '大模型推理系统：从第一性原理到大规模工程实践',
  titleTemplate: ':title · 大模型推理系统：从第一性原理到大规模工程实践',
  description: '《大模型推理系统：从第一性原理到大规模工程实践》开源中文教材',
  cleanUrls: true,
  lastUpdated: true,

  head: [
    ['meta', { name: 'theme-color', content: '#234E85' }],
  ],

  markdown: {
    math: true,
  },

  themeConfig: {
    siteTitle: '大模型推理系统',
    logo: undefined,
    nav: [
      { text: '首页', link: '/' },
      { text: '前言', link: '/preface' },
      { text: '第 1 章', link: '/chapters/01-tour-of-inference' },
      { text: 'Mini-vLLM', link: '/chapters/13-mini-vllm-capstone' },
      { text: '术语与附录', link: '/appendices/a-notation' },
      { text: '下载 PDF', link: 'https://github.com/dpy22/ai-infra-book/releases/latest/download/ai-infra-book.pdf' },
    ],
    sidebar,
    outline: {
      level: [2, 3],
      label: '本页目录',
    },
    docFooter: {
      prev: '上一章',
      next: '下一章',
    },
    darkModeSwitchLabel: '外观主题',
    lightModeSwitchTitle: '切换浅色模式',
    darkModeSwitchTitle: '切换深色模式',
    sidebarMenuLabel: '全书目录',
    returnToTopLabel: '回到顶部',
    lastUpdated: {
      text: '最近更新',
    },
    search: {
      provider: 'local',
      options: {
        translations: {
          button: {
            buttonText: '搜索全书',
            buttonAriaLabel: '搜索全书',
          },
          modal: {
            noResultsText: '未找到相关内容',
            resetButtonTitle: '清空查询条件',
            footer: {
              selectText: '跳转',
              navigateText: '切换',
              closeText: '关闭',
            },
          },
        },
      },
    },
    socialLinks: [
      { icon: 'github', link: 'https://github.com/dpy22/ai-infra-book' },
    ],
    footer: {
      message: '开源教材 · 仅限个人学习与非商业学术教学用途（CC BY-NC-SA 4.0）',
      copyright: '© 2026 Peiyao Duan',
    },
  },
})
