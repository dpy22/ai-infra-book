import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import BookFigure from './BookFigure.vue'
import MermaidBlock from './MermaidBlock.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('BookFigure', BookFigure)
    app.component('MermaidBlock', MermaidBlock)
  },
} satisfies Theme
