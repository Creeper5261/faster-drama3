<script lang="ts">
  import {onDestroy,untrack} from 'svelte'
  import type {Clip, Controls} from './types'
  let {list, controls}: {list:HTMLElement,controls:Controls} = $props()
  const size = 16
  let clips = $state.raw<Clip[]>([])
  let active = $state.raw<Clip|null>(null)
  // Native flow keeps the scroll extent stable. Mount rows only near the viewport.
  const observer = new IntersectionObserver(entries => {
    for (const {target,isIntersecting} of entries) {
      if (target.isConnected) target.dispatchEvent(new CustomEvent('near',{detail:isIntersecting}))
    }
  }, {root:untrack(()=>list),rootMargin:'540px 0px'})
  onDestroy(()=>observer.disconnect())
  export function update(items: Clip[], playing: Clip|null) {
    clips = items
    active = playing
  }
  export function playing(item: Clip|null) { active = item }
</script>
{#each Array(Math.ceil(clips.length / size)) as _, index}
  <Block {observer} {controls} {active} items={clips.slice(index*size,(index+1)*size)} first={index===0}/>
{/each}
<script module lang="ts">
  import Block from './Block.svelte'
</script>
