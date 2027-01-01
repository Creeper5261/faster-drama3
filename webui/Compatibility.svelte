<script lang="ts">
  const software = location.hash === '#compat'
  let busy = $state(false)
  let status = $state('')
  async function switchMode() {
    busy = true
    status = ''
    try {
      const r = await fetch('/window', {
        method:'POST', headers:{'Content-Type':'application/json','X-Workspace-Mode':software?'normal':'software'}
      })
      status = r.ok ? '已请求打开新窗口，当前窗口仍可使用。' :
        '请在装有 Microsoft Edge 的 Windows 本机使用兼容模式。'
    } catch {
      status = '启动失败，请检查本地工作台连接。'
    } finally { busy = false }
  }
</script>
<div class="row">
  <span class="grow">兼容模式{software?' · 当前窗口':''}</span>
  <button type="button" disabled={busy} onclick={switchMode}
    title="用独立的 Edge 窗口切换界面渲染方式，保留当前窗口">
    {software?'打开普通窗口':'打开兼容窗口'}
  </button>
</div>
<small>如果界面明显卡顿，兼容模式可能有帮助。新窗口使用软件渲染，配音引擎沿用当前设置。单句记录与草稿分开保存，参考音频和批量项目共享。</small>
{#if status}<small role="status">{status}</small>{/if}
