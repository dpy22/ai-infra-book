<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute } from 'vitepress'

const progress = ref(0)
const route = useRoute()

function updateProgress() {
  if (typeof window === 'undefined') return
  const docEl = document.documentElement
  const scrollTop = window.scrollY || docEl.scrollTop || 0
  const maxScroll = docEl.scrollHeight - window.innerHeight
  if (maxScroll <= 0) {
    progress.value = 0
    return
  }
  progress.value = Math.min(100, Math.max(0, (scrollTop / maxScroll) * 100))
}

onMounted(() => {
  updateProgress()
  window.addEventListener('scroll', updateProgress, { passive: true })
  window.addEventListener('resize', updateProgress, { passive: true })
})

onBeforeUnmount(() => {
  window.removeEventListener('scroll', updateProgress)
  window.removeEventListener('resize', updateProgress)
})

watch(
  () => route.path,
  () => {
    progress.value = 0
    if (typeof window !== 'undefined') {
      requestAnimationFrame(updateProgress)
    }
  },
)
</script>

<template>
  <div class="reading-progress-track" aria-hidden="true">
    <div class="reading-progress-fill" :style="{ width: `${progress}%` }" />
  </div>
</template>
