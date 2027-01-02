import { referenceFrames } from './wav.js';
const $ = (id) => document.getElementById(id);

export async function configure(body) {
  const r = await fetch('/preview/engine', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(180000),
  });
  const result = await r.json();
  if (!r.ok) throw Error(result.error.message);
  return result;
}

export function parseLines(value) {
  return value
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => {
      const parts = /^([^:：<>\[\]，。！？,!?]{1,32})[：:](?!\d)/u.exec(s);
      return { role: parts?.[1].trim() || '', text: s.slice(parts?.[0].length || 0).trim() };
    });
}

const presets = [
  { temperature: 0.55, top_p: 0.6, top_k: 20 },
  { temperature: 0.7, top_p: 0.7, top_k: 30 },
  { temperature: 0.85, top_p: 0.8, top_k: 40 },
];
function preset(s = presets[1]) {
  return presets.findIndex((p) => Object.keys(p).every((k) => p[k] === s[k]));
}

export function showSampling(s) {
  $('style').selectedIndex = preset(s) < 0 ? 3 : preset(s);
  for (const [k,v] of Object.entries(s || presets[1])) if ($(k)) $(k).value = v;
}

export function production({ selectedRefs, importDialogue, preferences, save, pause, state, reset, busy, draft, notify }) {
  document.querySelectorAll('[data-dismiss]').forEach((b) => (b.onclick = () => b.closest('dialog').close()));
  const device = $('device'),
    lanes = $('lanes'),
    budget = $('budget'),
    cap = $('cap');
  function explain() {
    const cpu = device.value === 'cpu';
    budget.disabled = lanes.disabled = cpu;
    $('manualBudget').hidden = cap.disabled = cpu || budget.value !== '-1';
    $('planHint').textContent = cpu
      ? 'CPU 使用单路，生成可能需要较长时间。'
      : lanes.value === '0'
        ? '显存只能装下部分专家时，优先生成要试听的第一条，其余按可用显存并行。批量配音优先并行。'
        : lanes.value === '1'
          ? '优先单条生成速度。'
          : '固定并行会占用额外显存，可能降低单条速度。';
  }
  device.onchange = budget.onchange = lanes.onchange = explain;
  const fields = {seed:'seedPolicy', copies:'defaultCopies', warm:'warmMode',
    startup:'startup', asr:'autoAsr', audioKey:'audioKey', textKey:'textKey', match:'match', naming:'naming'};
  // Keep the user's preference while fixed mode temporarily overrides it.
  let retrySilent;
  function showRetryPolicy() {
    const fixed = $('seedPolicy').value === 'fixed';
    $('retrySilent').disabled = fixed;
    $('retrySilent').checked = !fixed && retrySilent;
    $('retrySilentHint').textContent = fixed
      ? '固定种子已停用自动换种。每次从指定种子开始，多条按顺序递增。'
      : retrySilent ? '短句开头持续静音时，自动换一次种子。生成记录会显示两个种子。'
                    : '短句开头持续静音时停止生成，保留原种子。';
  }
  $('seedPolicy').onchange = showRetryPolicy;
  $('retrySilent').onchange = () => {
    retrySilent = $('retrySilent').checked;
    showRetryPolicy();
  };
  function page(id) {
    for (const tab of $('prefTabs').children) {
      $(tab.dataset.page).hidden = tab.dataset.page !== id;
      tab.setAttribute('aria-pressed', String(tab.dataset.page === id));
    }
  }
  for (const tab of $('prefTabs').children) tab.onclick = () => page(tab.dataset.page);
  $('warmMode').onchange = () => {
    $('warmHint').textContent = {
      smart:'空闲时准备最近选过的参考，优先当前选择。生成任务随时优先。',
      current:'只准备当前选择的参考，切换后取消上一次预热。',
      off:'点击生成时再处理参考。仍可手动预热。',
    }[$('warmMode').value];
  };
  $('naming').oninput = () => {
    const example = {speaker:'小雨', text:'你好', seed:17, line:'01', take:'1-1'};
    $('exampleName').textContent = '预览　' + $('naming').value.replace(/\{(\w+)\}/g,
      (raw, k) => Object.hasOwn(example,k) ? example[k] : raw) + '.wav';
  };
  let opening = 0;
  async function gpuSetting(enabled) {
    const response = await fetch('/window', {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({enabled})
    });
    if (!response.ok) throw new Error('无法读写界面加速设置');
    return (await response.json()).enabled;
  }
  function refHint() {
    const n = Math.max(1,selectedRefs()?.length || 0);
    const positions = +$('positions').value || state()?.placement?.positions || 512;
    const frames = referenceFrames(+$('refSeconds').value,positions,n);
    $('refSecondsHint').textContent = '按上下文 ' + positions + ' 个位置、' + n +
      ' 条参考计算，每条最多约 ' + (frames*2048/44100).toFixed(2) + ' 秒。';
  }
  $('refSeconds').oninput = $('positions').oninput = refHint;
  function engineValues() {
    const cpu = device.value === 'cpu';
    return {
      model: $('modelFile').value, device: device.value,
      positions: +$('positions').value, parallel: cpu ? 1 : +lanes.value,
      vram: cpu ? 0 : budget.value === '-1' ? +cap.value : +budget.value,
    };
  }
  let baseline;
  function changed() {
    return baseline && JSON.stringify(engineValues()) !== baseline;
  }
  function updateSave() {
    $('savePrefs').textContent = changed() ? '保存并重新加载引擎' : '保存偏好';
    $('savePrefs').title = changed() ? '保存所有设置，并重新加载所选模型' : '保存所有偏好';
  }
  let loadingModel = '';
  const indicator = document.createElement('small');
  indicator.setAttribute('role','status');
  indicator.hidden = true;
  $('engineSettings').before(indicator);
  async function reloadEngine(request) {
    loadingModel = request.model;
    indicator.textContent = '模型加载中…';
    indicator.title = request.model;
    indicator.hidden = false;
    pause();
    try {
      const applied = await configure(request);
      if (applied.model !== request.model) throw Error('引擎未确认切换到所选模型，请检查当前配置');
      notify('已加载 ' + request.model);
    } catch (err) {
      const detail = '切换模型未完成 · ' + err.message;
      notify(detail);
      if ($('settings').open) $('prefStatus').textContent = detail;
    } finally {
      await reset();
      loadingModel = '';
      indicator.hidden = true;
      configured = policyReady = false;
      syncEngine();
    }
  }
  $('engineForm').addEventListener('input', updateSave);
  $('engineForm').addEventListener('change', updateSave);
  $('savePrefs').onclick = () => apply(false);
  async function apply(force) {
    if ($('savePrefs').disabled) return;
    const reload = force || changed();
    const form = $('engineForm');
    const status = $('prefStatus');
    if (reload) {
      page('compute');
      if (busy() || $('engineControls').disabled) {
        status.textContent = '请等引擎就绪、队列完成后再保存';
        return;
      }
      if (!form.reportValidity()) return;
    }
    const request = reload && engineValues();
    if (!$('refSeconds').validity.valid) {
      page('imports');
      $('refSeconds').reportValidity();
      return;
    }
    const values = {};
    for (const [key, id] of Object.entries(fields)) {
      const el = $(id);
      values[key] = el.type === 'checkbox' ? el.checked : el.value.trim();
      if (values[key] === '') return void ($('prefStatus').textContent = '请填写参考与导出中的字段');
    }
    values.retrySilent = retrySilent;
    values.refSeconds = +$('refSeconds').value;
    values.stream = $('playMode').value === 'live';
    values.autoplay = $('playMode').value !== 'off';
    values.batchListen = $('batchListen').checked;
    values.resident = $('residency').disabled ? preferences.resident : $('residency').value === 'resident';
    const invalid = keys.find(k => !$(k).validity.valid);
    if (invalid) {
      page('general');
      $(invalid).reportValidity();
      return;
    }
    const sampling = Object.fromEntries(keys.map(k => [k, +$(k).value]));
    values.copies = +values.copies;
    $('savePrefs').disabled = true;
    const ticket = opening;
    const gpu = $('uiGpu');
    const gpuChange = !$('gpuLabel').hidden && gpu.checked !== gpu.defaultChecked;
    const enabled = gpu.checked;
    const target = draft();
    status.textContent = '正在保存…';
    try {
      await save(values);
      if (gpuChange) await gpuSetting(enabled);
      target.sampling = sampling;
    } catch (err) {
      if ($('settings').open && ticket === opening) status.textContent = err.message;
      else notify(err.message);
      return;
    } finally {
      $('savePrefs').disabled = false;
    }
    if (ticket === opening) $('settings').close();
    if (reload) {
      notify('正在后台加载 ' + request.model);
      void reloadEngine(request);
    } else notify('偏好已保存');
  }
  function models(names, current) {
    $('modelFile').replaceChildren(...names.map((m) => new Option(m, m)));
    $('modelFile').value = names.includes(current) ? current : names[0];
    $('modelHint').textContent = '';
  }
  const picker = $('pickModel');
  const setupRow = picker.parentElement;
  const modelActions = $('folderModels').parentElement;
  const pickStatus = $('pickStatus');
  const syncPickStatus = () => { pickStatus.hidden = !pickStatus.textContent; };
  new MutationObserver(syncPickStatus).observe(pickStatus, { childList:true });
  syncPickStatus();
  picker.onclick = async () => {
    picker.disabled = true;
    $('pickStatus').textContent = '';
    try {
      const result = await configure({action:'pick_model'});
      if (result.cancelled) return;
      if (result.selected) {
        state().workspace.models = result.models;
        models(result.models, result.selected);
        updateSave();
        $('pickStatus').textContent = '点击保存并重新加载引擎以切换模型';
      } else {
        await reset();
      }
    } catch (e) { $('pickStatus').textContent = e.message; }
    finally { picker.disabled = false; }
  };
  $('folderModels').onclick = async () => {
    try { await configure({action:'open_models'}); }
    catch (e) { $('modelHint').textContent = e.message; }
  };
  $('scanModels').onclick = async () => {
    try {
      const result = await configure({action:'scan'});
      state().workspace.models = result.models;
      models(result.models, $('modelFile').value);
      updateSave();
      $('modelHint').textContent = '找到 ' + result.models.length + ' 个可用模型';
    } catch (e) { $('modelHint').textContent = e.message; }
  };
  $('engineSettings').onclick = () => {
    const ticket = ++opening;
    configured = false;
    $('pickStatus').textContent = '';
    baseline = null;
    updateSave();
    policyReady = false;
    $('gpuLabel').hidden = $('gpuHelp').hidden = true;
    gpuSetting().then(enabled => {
      if (ticket !== opening) return;
      $('uiGpu').checked = $('uiGpu').defaultChecked = enabled;
      $('gpuLabel').hidden = $('gpuHelp').hidden = false;
    }).catch(() => {}); // Older servers and non-Windows hosts lack a dedicated Edge launcher.
    for (const [key, id] of Object.entries(fields)) {
      const el = $(id);
      if (el.type === 'checkbox') el.checked = preferences[key];
      else el.value = preferences[key];
    }
    retrySilent = preferences.retrySilent;
    showRetryPolicy();
    $('refSeconds').value = preferences.refSeconds;
    refHint();
    $('playMode').value = preferences.stream ? 'live' : preferences.autoplay ? 'after' : 'off';
    $('batchListen').checked = preferences.batchListen;
    showSampling(draft().sampling);
    $('warmMode').onchange();
    $('naming').oninput();
    $('prefStatus').textContent = '';
    $('residency').value = state()?.residency?.idle_s == null ? 'resident' : 'idle';
    page('general');
    $('settings').showModal();
    syncEngine();
  };
  let configured = false, policyReady = false;
  function syncEngine() {
    if (!$('settings').open) return;
    const s = state(), w = s?.workspace;
    const ready = !loadingModel && !!s?.ready;
    const policy = $('residency');
    policy.disabled = !ready || !s.idle_control;
    if (!policyReady && !policy.disabled) {
      policy.value = s.residency?.idle_s == null ? 'resident' : 'idle';
      policyReady = true;
    }
    // Initial setup hides the engine form, so its file picker must remain reachable.
    const setup = !!s?.setup;
    setupRow.hidden = !setup;
    if (setup && picker.parentElement !== setupRow) setupRow.append(picker, pickStatus);
    if (!setup && picker.parentElement !== modelActions) {
      modelActions.prepend(picker);
      modelActions.after(pickStatus);
    }
    picker.hidden = !w && !s?.setup;
    $('engineForm').hidden = !!s?.setup;
    $('engineControls').disabled = !ready || !w;
    const hint = $('engineState');
    hint.textContent = loadingModel ? '后台正在加载 ' + loadingModel + '，可以关闭设置继续编辑。'
      : !s ? '正在连接本地引擎，连接后可更改配置。'
      : s.setup ? s.setup.message || (s.setup.downloading ? '正在下载模型' : '请选择模型文件')
      : !ready ? '引擎正在准备，完成后可更改配置。'
      : !w ? '当前服务由命令行管理。用工作台启动器打开可更改引擎配置。'
      : !s.idle_control ? '当前服务的显存策略由启动参数管理。' : '';
    hint.hidden = !hint.textContent;
    if (configured) return;
    if (!w) {
      const p = s?.placement;
      models([s?.model || '等待连接'], s?.model);
      $('modelHint').textContent = '';
      device.value = p?.device || '';
      budget.value = p?.requested_vram_mib ?? '';
      lanes.value = p?.sessions ?? '';
      $('positions').value = p?.positions ?? '';
      $('engineNote').textContent = '';
      return;
    }
    configured = ready;
    models(w.models, loadingModel || w.model);
    device.value = w.device;
    budget.value = [0, 4096, 6144].includes(w.vram) ? w.vram : -1;
    cap.value = w.vram || 4096;
    lanes.value = w.parallel;
    $('positions').value = w.positions;
    refHint();
    baseline = JSON.stringify(engineValues());
    updateSave();
    $('engineNote').textContent = '更改模型或推理配置后，保存时会重新加载引擎';
    explain();
  }
  $('engineForm').onsubmit = async (e) => {
    e.preventDefault();
    apply(true);
  };

  const keys = Object.keys(presets[1]);
  const fill = (params) => keys.forEach((k) => ($(k).value = params[k]));
  $('style').onchange = () => {
    if ($('style').selectedIndex < 3) fill(presets[$('style').selectedIndex]);
  };
  keys.forEach((k) => ($(k).oninput = () => ($('style').selectedIndex = 3)));
  const hint = $('detectRoles'),
    editor = $('text');
  hint.onclick = () => importDialogue(editor.value);
  let timer;
  function recognize() {
    hint.hidden = true;
    clearTimeout(timer);
    if (!editor.value.includes('\n')) return;
    timer = setTimeout(() => {
      const rows = parseLines(editor.value);
      const n = new Set(rows.map((r) => r.role).filter(Boolean)).size;
      if (!n || rows.length < 2) return;
      hint.textContent = '识别到 ' + n + ' 个角色、' + rows.length + ' 句　导入批量配音 ›';
      hint.hidden = false;
    }, 130);
  }
  editor.addEventListener('input', recognize);
  editor.addEventListener('draft-change', recognize);
  return syncEngine;
}

export function voicePicker({ bank, refDB, draft, edit, clipLabel, choose, request, notify, edited, button }) {
  const menu = $('voiceMenu'),
    list = $('voiceList'),
    search = $('voiceSearch');
  let limit = 30;
  function more() {
    const y = list.scrollTop;
    limit += 30;
    draw();
    list.scrollTop = y;
  }
  function draw() {
    const q = search.value.toLowerCase().trim();
    const rows = [];
    function group(title) {
      const h = document.createElement('small');
      h.textContent = title;
      rows.push(h);
    }
    function row(name, fn, title) {
      const r = document.createElement('div');
      r.className = 'row';
      const b = button(name, 'grow trunc', fn);
      b.title = title || name;
      r.append(b);
      rows.push(r);
      return r;
    }
    let n = 0;
    for (const item of bank.values()) {
      if (!item.name.toLowerCase().includes(q)) continue;
      if (!n++) group('声音预设');
      const r = row(
        item.name,
        () => {menu.hidePopover();choose(item)},
        item.refs.map((id) => refDB.has(id) ? clipLabel(refDB.get(id).dataset) : '参考已移除').join(' + '),
      );
      r.append(
        button('编辑', '', () => {menu.hidePopover();edit(item)}),
        button('删除', 'muted', async () => {
          if (!confirm('删除预设「' + item.name + '」？原录音会保留。')) return;
          try {
            await request({ action: 'forget_preset', id: item.id });
            bank.delete(item.id);
            draw();
            edited();
          } catch (e) {
            notify(e.message);
          }
        }),
      );
      if (n === limit) {
        rows.push(button('更多预设', '', more));
        break;
      }
    }
    if (!rows.length) rows.push(q ? '找不到这个预设' : '先在配音页选好录音，再点「存为预设」。');
    list.replaceChildren(...rows);
    list.scrollTop = 0;
  }
  menu.addEventListener('beforetoggle', (e) => {
    if (e.newState === 'closed') {
      list.replaceChildren();
      return;
    }
    const r = $('presetsBtn').getBoundingClientRect();
    menu.style.left = Math.max(8, Math.min(r.left, innerWidth - 388)) + 'px';
    menu.style.top = Math.max(8, Math.min(r.bottom + 4, innerHeight - 320)) + 'px';
    search.value = '';
    limit = 30;
    draw();
  });
  search.oninput = () => {
    limit = 30;
    draw();
  };
  $('savePreset').onclick = () => {
    $('presetError').textContent = '';
    $('presetName').value = '';
    $('keepSampling').checked = false;
    $('nameDialog').showModal();
    $('presetName').focus();
  };
  $('nameForm').onsubmit = async (e) => {
    e.preventDefault();
    const d = draft(),
      form = e.currentTarget;
    if (form.inert) return;
    const name = $('presetName').value.trim();
    if (!name) {
      $('presetError').textContent = '请填写名称';
      return;
    }
    form.inert = true;
    try {
      const item = await request({
        action: 'save_preset',
        name,
        refs: d.refs,
        sampling: $('keepSampling').checked ? d.sampling || presets[1] : null,
      });
      bank.set(item.id, item);
      if (d === draft() && item.refs.join() === d.refs.join()) {
        d.preset = item.id;
        edited();
      }
      $('nameDialog').close();
      notify('声音预设已保存');
    } catch (err) {
      $('presetError').textContent = err.message;
    } finally {
      form.inert = false;
    }
  };
}
