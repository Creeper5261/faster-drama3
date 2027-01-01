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
  $('sampling').textContent = ['变化较小', '表现变化', '变化较大'][preset(s)] || '自定义采样';
}

export function production({ preferences, save, pause, state, reset, busy, draft, refDB, bank, clipLabel, submit, notify, count }) {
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
        ? '批量时按空闲显存增加并行数，显存不足时顺序生成。'
        : lanes.value === '1'
          ? '优先单条生成速度。'
          : '固定并行会占用额外显存，可能降低单条速度。';
  }
  device.onchange = budget.onchange = lanes.onchange = explain;
  const fields = {stream:'stream', seed:'seedPolicy', copies:'defaultCopies', warm:'warmMode',
    startup:'startup', asr:'autoAsr', audioKey:'audioKey', textKey:'textKey', match:'match', naming:'naming'};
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
    const example = {speaker:'小雨', text:'你好', seed:17, line:'01', take:'1A'};
    $('exampleName').textContent = '预览　' + $('naming').value.replace(/\{(\w+)\}/g,
      (raw, k) => Object.hasOwn(example,k) ? example[k] : raw) + '.wav';
  };
  $('savePrefs').onclick = async () => {
    const values = {};
    for (const [key, id] of Object.entries(fields)) {
      const el = $(id);
      values[key] = el.type === 'checkbox' ? el.checked : el.value.trim();
      if (values[key] === '') return void ($('prefStatus').textContent = '请填写参考与导出中的字段');
    }
    values.resident = $('idleLabel').hidden ? preferences.resident : $('residency').value === 'resident';
    values.copies = +values.copies;
    $('savePrefs').disabled = true;
    try {
      await save(values);
      $('settings').close();
      notify('偏好已保存');
    } catch (err) {
      $('prefStatus').textContent = err.message;
    } finally {
      $('savePrefs').disabled = false;
    }
  };
  function models(names, current) {
    $('modelFile').replaceChildren(...names.map((m) => new Option(m, m)));
    $('modelFile').value = names.includes(current) ? current : names[0];
    $('modelHint').textContent = '放入官方 Q4_K 或 Q8_0 GGUF 后刷新列表。';
  }
  $('folderModels').onclick = async () => {
    try { await configure({action:'open_models'}); }
    catch (e) { $('modelHint').textContent = e.message; }
  };
  $('scanModels').onclick = async () => {
    try {
      const result = await configure({action:'scan'});
      state().workspace.models = result.models;
      models(result.models, $('modelFile').value);
      $('modelHint').textContent = '找到 ' + result.models.length + ' 个可用模型';
    } catch (e) { $('modelHint').textContent = e.message; }
  };
  $('parseArgs').onclick = () => {
    const text = $('cliArgs').value.trim().replace(/^fd3-server(?:\.exe)?\s+/, '');
    const tokens = text.split(/\s+/);
    const pairs = new Map();
    for (let i=0; i<tokens.length; i+=2) {
      const key = tokens[i], raw = tokens[i+1] || '';
      const vram = key === '--vram' || key === '--vram-mib';
      const n = Number.parseInt(raw,10) * (/[Gg]$/.test(raw) ? 1024 : 1);
      if (!(vram ? /^\d+[gGmM]?$/.test(raw) && n <= 131072 :
          /^\d+$/.test(raw) && (key === '--sessions' ? [1,2,4,8].includes(n) :
            key === '--positions' && n >= 1 && n <= 12288)))
        return void ($('argError').textContent = '不支持的参数或数值：' + key);
      pairs.set(vram ? 'cap' : key === '--sessions' ? 'lanes' : 'positions', n);
    }
    for (const [id, n] of pairs) {
      if (id === 'cap') budget.value = [0,4096,6144].includes(n) ? n : -1;
      $(id).value = n;
    }
    explain();
    page('compute');
    $('argError').textContent = '';
  };
  $('engineSettings').onclick = () => {
    for (const [key, id] of Object.entries(fields)) {
      const el = $(id);
      if (el.type === 'checkbox') el.checked = preferences[key];
      else el.value = preferences[key];
    }
    $('warmMode').onchange();
    $('naming').oninput();
    $('prefStatus').textContent = '';
    $('residency').value = state()?.residency?.idle_s == null ? 'resident' : 'idle';
    page('general');
    const w = state()?.workspace;
    $('engineForm').hidden = !w;
    $('parseArgs').disabled = !w;
    $('settings').showModal();
    if (!w) return;
    models(w.models, w.model);
    device.value = w.device;
    budget.value = [0, 4096, 6144].includes(w.vram) ? w.vram : -1;
    cap.value = w.vram || 4096;
    lanes.value = w.parallel;
    $('positions').value = w.positions;
    $('engineNote').textContent = '应用后将重新加载本地引擎';
    explain();
  };
  $('engineForm').onsubmit = async (e) => {
    e.preventDefault();
    const note = $('engineNote');
    if (busy()) return void (note.textContent = '请等队列完成再切换');
    const cpu = device.value === 'cpu';
    note.textContent = '正在加载…';
    const form = e.currentTarget;
    form.inert = true;
    pause();
    try {
      await configure({
        model: $('modelFile').value,
        device: device.value,
        positions: +$('positions').value,
        parallel: cpu ? 1 : +lanes.value,
        vram: cpu ? 0 : budget.value === '-1' ? +cap.value : +budget.value,
      });
      $('settings').close();
      notify('设置已应用');
    } catch (err) {
      note.textContent = err.message;
    } finally {
      form.inert = false;
      await reset();
    }
  };

  const keys = Object.keys(presets[1]);
  const fill = (params) => keys.forEach((k) => ($(k).value = params[k]));
  $('sampling').onclick = () => {
    const s = draft().sampling;
    $('style').selectedIndex = preset(s) < 0 ? 3 : preset(s);
    fill(s || presets[1]);
    $('variation').showModal();
  };
  $('style').onchange = () => {
    if ($('style').selectedIndex < 3) fill(presets[$('style').selectedIndex]);
  };
  keys.forEach((k) => ($(k).oninput = () => ($('style').selectedIndex = 3)));
  $('samplingForm').onsubmit = (e) => {
    e.preventDefault();
    draft().sampling = Object.fromEntries(keys.map((k) => [k, +$(k).value]));
    showSampling(draft().sampling);
    $('variation').close();
  };

  const box = $('scriptBox'),
    roles = $('roles'),
    choices = new Map();
  let parsed = [],
    lastSubmitted = null;
  const copies = $('copies');
  const selected = new Map(),
    namesakes = new Map();
  function summary() {
    const total = parsed.length * +copies.value;
    const missing = parsed.findIndex((r) => !r.text.replace(/\[[^\]]*\]|<[^>]*>/g, '').trim());
    const error = !parsed.length
      ? '请填写台词'
      : missing >= 0
        ? '第 ' + (missing + 1) + ' 句缺少台词'
        : !copies.validity.valid
          ? '每句生成数量须为 1 到 20 的整数'
          : total > 1000
            ? '每次最多提交 1000 条'
            : new Set(parsed.map((r) => r.role)).size > 32
              ? '每次最多 32 个角色'
              : '';
    $('scriptSummary').textContent =
      error || parsed.length + ' 句 × 每句 ' + copies.value + ' 版，共 ' + total + ' 条';
    const voices = [...choices.values()].map((l) => resolve(l.querySelector('select').value).refs.join());
    $('voiceWarning').hidden = !!error || new Set(voices).size === voices.length;
    $('voiceWarning').textContent = '有角色会使用同一个声音';
    $('scriptForm').querySelector('.primary').disabled = !!error;
  }
  function resolve(id) {
    if (id === '*') return { refs: draft().refs, preset: draft().preset };
    if (id.startsWith('@')) {
      const p = bank.get(id.slice(1));
      return { refs: p.refs, preset: p.id, sampling: p.sampling || draft().sampling };
    }
    return { refs: id ? [id] : [], preset: undefined };
  }
  function parse() {
    parsed = parseLines(box.value);
    const names = new Set(parsed.map((row) => row.role));
    const selectors = [];
    for (const name of names) {
      let label = choices.get(name);
      if (!label) {
        label = document.createElement('label');
        const select = document.createElement('select');
        const title = document.createElement('span');
        title.textContent = name || '未标角色';
        label.append(title, select);
        select.add(new Option('默认音色', ''));
        if (draft().refs.length) select.add(new Option('编辑器已选参考', '*', true, true));
        for (const p of bank.values()) select.add(new Option('预设 · ' + p.name, '@' + p.id));
        const id = selected.get(name) ?? namesakes.get(name);
        if (refDB.get(id)?.dataset.transcript) select.add(new Option(clipLabel(refDB.get(id).dataset), id));
        if (id !== undefined && [...select.options].some((o) => o.value === id)) select.value = id;
        // Only the active selector needs the complete recording catalog.
        select.onfocus = () => {
          const current = select.value;
          const options = [...select.options].filter(
            (o) => !o.value || o.value === '*' || o.value.startsWith('@'),
          );
          for (const [key, ref] of refDB) {
            const opt = new Option(clipLabel(ref.dataset), key);
            opt.disabled = !ref.dataset.transcript;
            options.push(opt);
          }
          select.replaceChildren(...options);
          select.value = current;
          select.onfocus = null;
        };
        select.onchange = () => {
          selected.set(name, select.value);
          summary();
        };
        choices.set(name, label);
      }
      selectors.push(label);
      if (selectors.length === 32) break;
    }
    for (const key of choices.keys()) if (!names.has(key)) choices.delete(key);
    roles.replaceChildren(...selectors);
    summary();
  }
  function openScript(force = false) {
    choices.clear();
    namesakes.clear();
    for (const [id, ref] of refDB) {
      if (ref.dataset.transcript) namesakes.set(ref.dataset.name, id);
    }
    for (const p of bank.values()) namesakes.set(p.name, '@' + p.id);
    if (
      force &&
      box.value.trim() &&
      box.value !== lastSubmitted &&
      box.value !== draft().text &&
      !confirm('用编辑器里的台词替换当前剧本？')
    )
      return;
    if (force || !box.value || lastSubmitted === box.value) {
      box.value = draft().text || box.value;
      copies.value = count();
    }
    lastSubmitted = null;
    parse();
    $('scriptDialog').showModal();
  }
  $('openScript').onclick = () => openScript();
  const hint = $('detectRoles'),
    editor = $('text');
  hint.onclick = () => openScript(true);
  let timer;
  function recognize() {
    hint.hidden = true;
    clearTimeout(timer);
    if (!editor.value.includes('\n')) return;
    timer = setTimeout(() => {
      const rows = parseLines(editor.value);
      const n = new Set(rows.map((r) => r.role).filter(Boolean)).size;
      if (!n || rows.length < 2) return;
      hint.textContent = '识别到 ' + n + ' 个角色、' + rows.length + ' 句　分配声音 ›';
      hint.hidden = false;
    }, 130);
  }
  editor.addEventListener('input', recognize);
  editor.addEventListener('draft-change', recognize);
  $('importText').onclick = () => $('txtFile').click();
  async function importFile(file) {
    if (!file) return;
    if (file.size > 2 * 1024 * 1024) {
      notify('请导入 2 MiB 以内的 TXT');
      return;
    }
    try {
      const data = await file.arrayBuffer();
      let text;
      try {
        text = new TextDecoder('utf-8', { fatal: true }).decode(data);
      } catch {
        text = new TextDecoder('gb18030', { fatal: true }).decode(data);
      }
      if (
        box.value.trim() &&
        box.value !== draft().text &&
        box.value !== lastSubmitted &&
        !confirm('用文件替换当前剧本？')
      )
        return;
      box.value = text;
      parse();
    } catch {
      notify('无法读取，请另存为 UTF-8 文本');
    }
  }
  $('txtFile').onchange = (e) => {
    importFile(e.target.files[0]);
    e.target.value = '';
  };
  document.addEventListener(
    'drop',
    (e) => {
      if (document.body.classList.contains('inBook')) return;
      const files = e.dataTransfer.files;
      if (files.length !== 1 || !files[0].name.toLowerCase().endsWith('.txt')) return;
      e.stopImmediatePropagation();
      e.preventDefault();
      if (!$('scriptDialog').open) {
        if (document.querySelector('dialog[open]')) return;
        openScript();
      }
      importFile(files[0]);
    },
    true,
  );
  box.oninput = parse;
  $('copies').oninput = summary;
  $('scriptForm').onsubmit = (e) => {
    e.preventDefault();
    try {
      if (!parsed.length) throw Error('请填写台词');
      if (parsed.length * +$('copies').value > 1000) throw Error('每次最多提交 1000 条');
      const items = parsed.map(({ role, text }, index) => {
        if (!choices.has(role)) throw Error('每次最多 32 个角色');
        const selected = choices.get(role).querySelector('select').value;
        return {
          text,
          role,
          scriptLine: index + 1,
          ...resolve(selected),
        };
      });
      submit(items, +$('copies').value);
      lastSubmitted = box.value;
      $('scriptDialog').close();
    } catch (err) {
      $('scriptSummary').textContent = err.message;
    }
  };
}

export function voicePicker({ bank, refDB, draft, use, shelf, request, notify, edited, button, ib }) {
  const menu = $('voiceMenu'),
    list = $('voiceList'),
    search = $('voiceSearch');
  let catalog = [],
    limit = 30;
  function choose(record) {
    menu.hidePopover();
    const d = draft();
    d.refs = [...record.refs];
    d.preset = record.id;
    if (record.sampling) {
      d.sampling = { ...record.sampling };
      showSampling(d.sampling);
    }
    edited();
  }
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
    if (!q)
      row('默认音色', () => {
        menu.hidePopover();
        $('clearVoice').click();
      });
    let n = 0;
    for (const item of bank.values()) {
      if (!item.name.toLowerCase().includes(q)) continue;
      if (!n++) group('声音预设');
      const r = row(
        item.name,
        () => choose(item),
        item.refs.map((id) => refDB.get(id)?.dataset.name).join(' + '),
      );
      r.append(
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
    n = 0;
    for (const opt of catalog) {
      if (q && !shelf.info(opt).key.includes(q)) continue;
      if (!n++) group('参考录音');
      const d = opt.dataset;
      const r = row(
        shelf.info(opt).label,
        () => {
          menu.hidePopover();
          use(opt);
        },
        d.transcript,
      );
      r.prepend(
        ib('play', '试听并编辑', () => {
          menu.hidePopover();
          shelf.listen(opt);
        }),
      );
      r.append(
        ib(
          'star',
          d.starred ? '取消收藏' : '收藏声音',
          async (e) => {
            await shelf.favorite(opt, e.currentTarget);
            draw();
          },
          'ghost keep' + (d.starred ? ' on' : ''),
        ),
      );
      if (n === limit) {
        rows.push(button('更多录音', '', more));
        break;
      }
    }
    if (!rows.length) rows.push('没有匹配的声音');
    list.replaceChildren(...rows);
    list.scrollTop = 0;
  }
  menu.addEventListener('beforetoggle', (e) => {
    if (e.newState === 'closed') {
      catalog = [];
      list.replaceChildren();
      return;
    }
    const r = $('voiceChoice').getBoundingClientRect();
    menu.style.left = Math.max(8, Math.min(r.left, innerWidth - 388)) + 'px';
    menu.style.top = Math.max(8, Math.min(r.bottom + 4, innerHeight - 320)) + 'px';
    search.value = '';
    limit = 30;
    const favorites = [],
      rest = [];
    for (const opt of refDB.values()) (opt.dataset.starred ? favorites : rest).push(opt);
    catalog = favorites.concat(rest);
    draw();
  });
  search.oninput = () => {
    limit = 30;
    draw();
  };
  $('voiceUpload').onclick = () => {
    menu.hidePopover();
    $('files').click();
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
