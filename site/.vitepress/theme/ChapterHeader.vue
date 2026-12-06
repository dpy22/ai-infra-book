<script setup lang="ts">
import { computed } from 'vue'
import { useData } from 'vitepress'

const { frontmatter } = useData()

const hasMeta = computed(() => Boolean(frontmatter.value?.chapterLabel))
const formattedWords = computed(() => {
  const wc = Number(frontmatter.value?.wordCount || 0)
  return wc > 0 ? wc.toLocaleString('en-US') : ''
})
</script>

<template>
  <div v-if="hasMeta" class="chapter-meta-bar">
    <span class="chapter-meta-pill">{{ frontmatter.chapterLabel }}</span>
    <span v-if="frontmatter.part" class="chapter-meta-part">{{ frontmatter.part }}</span>
    <span v-if="frontmatter.readingMinutes" class="chapter-meta-stat">
      约 {{ frontmatter.readingMinutes }} 分钟阅读<template v-if="formattedWords"> · 约 {{ formattedWords }} 字</template>
    </span>
  </div>
</template>
