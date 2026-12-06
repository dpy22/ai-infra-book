<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'

const props = defineProps<{
  id?: string
  src: string
  label?: string
  caption: string
}>()

const zoomed = ref(false)
const resolvedSrc = computed(() => withBase(props.src))

function openZoom() {
  zoomed.value = true
}

function closeZoom() {
  zoomed.value = false
}

function onKeyDown(ev: KeyboardEvent) {
  if (ev.key === 'Escape' && zoomed.value) {
    closeZoom()
  }
}

onMounted(() => {
  window.addEventListener('keydown', onKeyDown)
})

onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKeyDown)
})
</script>

<template>
  <figure :id="id || undefined" class="book-figure">
    <div
      class="book-figure-frame book-figure-zoomable"
      role="button"
      tabindex="0"
      :aria-label="`放大查看 ${label || ''} ${caption}`"
      @click="openZoom"
      @keydown.enter.prevent="openZoom"
      @keydown.space.prevent="openZoom"
    >
      <img :src="resolvedSrc" :alt="caption" loading="lazy" />
      <span class="book-figure-zoom-hint">点击放大</span>
    </div>
    <figcaption class="book-figure-caption">
      <slot>
        <strong v-if="label">{{ label }}</strong><span v-if="label">：</span>{{ caption }}
      </slot>
    </figcaption>

    <Teleport to="body">
      <div v-if="zoomed" class="book-lightbox-backdrop" @click="closeZoom">
        <div class="book-lightbox-dialog" @click.stop>
          <button type="button" class="book-lightbox-close" aria-label="关闭大图" @click="closeZoom">
            关闭 (Esc)
          </button>
          <div class="book-lightbox-canvas">
            <img :src="resolvedSrc" :alt="caption" />
          </div>
          <p class="book-lightbox-caption">
            <strong v-if="label">{{ label }}</strong><span v-if="label">：</span>{{ caption }}
          </p>
        </div>
      </div>
    </Teleport>
  </figure>
</template>
