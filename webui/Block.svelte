<script lang="ts">
  import type {Clip,Controls} from './types'
  let {items,controls,observer,active,first}: {
    items:Clip[],controls:Controls,observer:IntersectionObserver,active:Clip|null,first:boolean
  } = $props()
  let near = $state(false)
  let focused = $state(false)
  function observe(node:HTMLElement) {
    const change=(e:Event)=>{near=(e as CustomEvent<boolean>).detail}
    node.addEventListener('near',change)
    observer.observe(node)
    return ()=>{observer.unobserve(node);node.removeEventListener('near',change)}
  }
  function bind(node:HTMLElement,opt:Clip) {
    Object.assign(node,{opt})
    controls.hooks.sync(node)
  }
  // Read mutable metadata again after background transcription or folder renames.
  const rows=$derived(near || first || focused ? items.map(opt=>({
    opt,...controls.info(opt),data:opt.dataset,star:!!opt.dataset.starred
  })) : [])
</script>
<div {@attach observe} style:height={items.length*54+'px'} role="group"
  onfocusin={()=>focused=true} onfocusout={()=>focused=false}>
  {#each rows as row (row.opt)}
    <div class="clip-row" style:position="relative" {@attach node=>bind(node,row.opt)}>
      <button class="clip-play" title={[row.data.name,row.label,row.data.filename,row.data.note].filter(Boolean).join('\n')} aria-label={'试听 '+row.label}
        aria-pressed={active===row.opt} onclick={()=>controls.listen(row.opt)}></button>
      <button class="clip-use" onclick={()=>row.words?controls.hooks.use(row.opt):controls.listen(row.opt,true)}>
        {row.label}<span>{[row.data.filename || row.data.name.split('/').pop(),row.data.tags,!row.words && (row.data.failed?'识别失败，点击重试':'后台转写中')].filter(Boolean).join(' · ')}</span>
      </button>
      <button class="clip-edit" title="校对原话、填写语气或添加标签" onclick={()=>controls.listen(row.opt,true)}>编辑</button>
      <button class="clip-star" title={row.star?'取消收藏':'收藏参考'} aria-label={row.star?'取消收藏':'收藏参考'}
        aria-pressed={row.star} onclick={e=>controls.favorite(row.opt,e.currentTarget)}></button>
      <button class="attach" aria-label="追加参考" onclick={()=>controls.hooks.toggle(row.opt.value.slice(1))}></button>
    </div>
  {/each}
</div>
