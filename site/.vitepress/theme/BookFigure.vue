<script setup lang="ts">
import { computed } from 'vue'
import { withBase } from 'vitepress'

const props = defineProps<{
  id?: string
  src: string
  label?: string
  caption: string
}>()

const resolvedSrc = computed(() => withBase(props.src))
</script>

<template>
  <figure :id="id || undefined" class="book-figure">
    <div class="book-figure-frame">
      <img :src="resolvedSrc" :alt="caption" loading="lazy" />
    </div>
    <figcaption class="book-figure-caption">
      <strong v-if="label">{{ label }}</strong><span v-if="label">：</span>{{ caption }}
    </figcaption>
  </figure>
</template>
