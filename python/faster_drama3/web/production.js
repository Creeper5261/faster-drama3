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

export function production({ state, reset, busy, draft, refDB, submit, notify, count }) {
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
  $('engineSettings').onclick = () => {
    const w = state()?.workspace;
    if (!w) return;
    $('modelFile').replaceChildren(...w.models.map((m) => new Option(m, m)));
    $('modelFile').value = w.model;
    $('modelHint').textContent =
      w.models.length === 1 ? '可将另一精度的官方 GGUF 放到同一目录，重启后选择。' : '';
    device.value = w.device;
    budget.value = [0, 4096, 6144].includes(w.vram) ? w.vram : -1;
    cap.value = w.vram || 4096;
    lanes.value = w.parallel;
    $('positions').value = w.positions;
    $('engineNote').textContent = '应用后将重新加载本地引擎';
    explain();
    $('settings').showModal();
  };
  $('engineForm').onsubmit = async (e) => {
    e.preventDefault();
    const note = $('engineNote');
    if (busy()) return void (note.textContent = '请等队列完成再切换');
    const cpu = device.value === 'cpu';
    note.textContent = '正在加载…';
    const form = e.currentTarget;
    form.inert = true;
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
    $('scriptSummary').textContent = error || parsed.length + ' 句 · 共 ' + total + ' 条';
    $('scriptForm').querySelector('.primary').disabled = !!error;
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
        const id = selected.get(name) ?? namesakes.get(name);
        if (refDB.get(id)?.dataset.transcript) select.add(new Option(refDB.get(id).dataset.name, id));
        if (id !== undefined && (id === '*' ? draft().refs.length : !id || refDB.get(id)?.dataset.transcript))
          select.value = id;
        // Only the active selector needs the complete recording catalog.
        select.onfocus = () => {
          const current = select.value;
          const options = [...select.options].filter((o) => !o.value || o.value === '*');
          for (const [key, ref] of refDB) {
            const opt = new Option(ref.dataset.name, key);
            opt.disabled = !ref.dataset.transcript;
            options.push(opt);
          }
          select.replaceChildren(...options);
          select.value = current;
          select.onfocus = null;
        };
        select.onchange = () => selected.set(name, select.value);
        choices.set(name, label);
      }
      selectors.push(label);
      if (selectors.length === 32) break;
    }
    for (const key of choices.keys()) if (!names.has(key)) choices.delete(key);
    roles.replaceChildren(...selectors);
    summary();
  }
  $('openScript').onclick = () => {
    choices.clear();
    namesakes.clear();
    for (const [id, ref] of refDB) {
      if (ref.dataset.transcript) namesakes.set(ref.dataset.name, id);
    }
    if (!box.value || lastSubmitted === box.value) {
      box.value = draft().text || box.value;
      copies.value = count();
    }
    lastSubmitted = null;
    parse();
    $('scriptDialog').showModal();
  };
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
          refs: selected === '*' ? draft().refs : selected ? [selected] : [],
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
