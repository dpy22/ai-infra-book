import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import Layout from './Layout.vue'
import BookFigure from './BookFigure.vue'
import MermaidBlock from './MermaidBlock.vue'
import HomePage from './HomePage.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  Layout,
  enhanceApp({ app }) {
    app.component('BookFigure', BookFigure)
    app.component('MermaidBlock', MermaidBlock)
    app.component('HomePage', HomePage)
  },
} satisfies Theme
