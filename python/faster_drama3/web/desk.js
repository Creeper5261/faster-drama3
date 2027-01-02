import { books } from './books.js';
import { configure, production, showSampling, voicePicker } from './production.js';
import { cuePalette } from './cue-tags.js';
import { uploader } from './upload.js';
let inspected;
import { recordings, clipLabel, folderName } from './recordings.js';
import { applyCue, cueEdit, directionEdit, cueEditor, library as referenceAPI } from './studio.js';
import { save, pcmLayout, wavHeader } from './wav.js';
import { Player } from './player.js';
import { SpeechEngine, waveform, LivePeaks } from './speech-engine.js';
import { SmartWarmup } from './voice-warmup.js';
import { logger } from './timing.js';
const logPerf = logger(notify);
import { openHistory } from './history.js';
function cached(key) {
  try { return localStorage.getItem('fd3.' + key); } catch { return null; }
}
function cache(values) {
  try {
    for (const [key,value] of Object.entries(values)) localStorage.setItem('fd3.' + key, String(value));
  } catch { /* Browser storage can be disabled. */ }
}
async function windowPrefs(values) {
  const r = await fetch('/window', {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify(values), keepalive:true});
  if (!r.ok) throw Error('无法保存本机偏好');
  return r.json();
}
let writes = Promise.resolve();
function remember(values) {
  cache(values);
  writes = writes.then(() => windowPrefs(values)).catch(() => notify('本机设置保存失败，请在当前浏览器中使用'));
  return writes;
}
let themeChanged = false;
const initialTheme = cached('theme');
document.body.classList.toggle('dark', initialTheme ? initialTheme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches);
const $ = (id) => document.getElementById(id);
for (const id of ['autoTune','resetTune']) {
  $(id).onclick = async () => {
    const reset = id === 'resetTune';
    $('autoTune').disabled = $('resetTune').disabled = true;
    const status = $('tuneStatus');
    status.textContent = reset ? '正在恢复默认配置…' : '正在测试推理速度和音频完整性…';
    try {
      const result = await configure({action:reset ? 'reset_tuning' : 'autotune'});
      status.textContent = reset ? '已恢复默认配置' :
        `已完成优化 · ${Math.round(result.seconds)} 秒 · ${result.default ? '保留默认配置' : '已应用新配置'}`;
      $('autoTune').textContent = reset ? '开始优化' : '重新优化';
    } catch (e) {
      status.textContent = e.message;
    } finally {
      $('autoTune').disabled = $('resetTune').disabled = false;
    }
  };
}
const icons = {
  pen: 'M4 16L16 4L20 8L8 20L3 21ZM13 7L17 11',
  more: 'M5 12h.1M12 12h.1M19 12h.1',
  folder: 'M3 6Q3 4 5 4H10L12 7H19Q21 7 21 9V18Q21 20 19 20H5Q3 20 3 18ZM3 10H21',
  audio: 'M3 10V14M8 5V19M13 8V16M18 4V20M22 10V14',
  play: 'M7 4L20 12 7 20Z',
  pause: 'M8 5V19M16 5V19',
  search: 'M20 20L15 15M17 10A7 7 0 1 1 3 10A7 7 0 1 1 17 10',
  refresh: 'M3 11a9 9 0 0 1 15.36-5.36L21 8M21 3v5h-5M21 13a9 9 0 0 1-15.36 5.36L3 16M3 21v-5h5',
  star: 'M12 2L15 9 22 10 17 15 18 22 12 18 6 22 7 15 2 10 9 9Z',
  gear: 'M10 2h4l.6 2.6 2.2 1.3 2.6-.8 2 3.5-2 1.9v3l2 1.9-2 3.5-2.6-.8-2.2 1.3L14 22h-4l-.6-2.6-2.2-1.3-2.6.8-2-3.5 2-1.9v-3l-2-1.9 2-3.5 2.6.8 2.2-1.3ZM15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0',
  sun: 'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4L19 5',
  moon: 'M20 15A9 9 0 0 1 9 3A9.2 9.2 0 1 0 20 15Z',
  down: 'M12 3V16M6 10L12 16 18 10M4 18V21H20V18',
};
const icon = (k) =>
  '<svg viewBox="0 0 24 24" aria-hidden="true" fill="' +
  (k === 'play' ? 'currentColor' : 'none') +
  '" stroke="currentColor" stroke-width="' +
  (k === 'pause' || k === 'more' ? 3 : 1.7) +
  '" stroke-linecap="round" stroke-linejoin="round"><path d="' +
  icons[k] +
  '"/></svg>';
document.querySelectorAll('[data-icon]').forEach((e) => (e.innerHTML = icon(e.dataset.icon)));

function themeIcon() {
  const dark = document.body.classList.contains('dark');
  $('theme').innerHTML = icon(dark ? 'sun' : 'moon');
  $('theme').title = dark ? '切换到浅色外观' : '切换到深色外观';
}
themeIcon();
$('theme').onclick = () => {
  themeChanged = true;
  remember({theme:document.body.classList.toggle('dark') ? 'dark' : 'light'});
  themeIcon();
};
const script = $('text');
const button = (label, cls, fn) => {
  let b = document.createElement('button');
  b.textContent = label;
  b.className = cls;
  b.onclick = fn;
  return b;
};
function notify(v) {
  clearTimeout(toastTimer);
  $('toast').textContent = v;
  $('toast').hidden = false;
  toastTimer = setTimeout(() => ($('toast').hidden = true), 2100);
}

let toastTimer;
const pad = (n) => String(n).padStart(3, '0');
const plain = (s) => s.replace(/\[[^\]]*\]|<[^>]*>/g, '').trim();
let aliasRevision = 0;
function actorName(t) {
  if (t.scriptLine || !t.refs.length) return t.actor;
  const names = t.refs.map((id,i) => t.refNames?.[i] || refDB.get(id)?.dataset.name);
  if (names.some(name => !name)) return t.actor;
  return [...new Set(names.map(name => name.includes('/') ? folderName({name}) : name))].join(' + ');
}
function key(t) {
  return [actorName(t), t.text, t.seed, t.requestedSeed ?? '', ...(t.transcripts || []), ...(t.refNames || t.refs.map(refName))].join(' ').toLowerCase();
}
function snapshot(t) {
  return {
    actor: t.actor,
    preset: t.preset,
    refs: [...t.refs],
    seed: t.seed,
    text: t.text,
    sampling: t.sampling,
  };
}
let current = 1,
  count = 1,
  scope = 1;
const lines = [{ id: 1, takes: [], draft: { actor: '默认音色', refs: [], text: '', seed: 17 } }];
const line = () => lines[current - 1],
  draft = () => line().draft;
let storage = null;
function persist(items, remove = false) {
  if (!storage) return;
  storage.write(items, remove).catch(() => {
    $('saveState').textContent = '保存失败，请及时下载';
  });
}
function loadTakes(items) {
  const groups = new Map();
  for (const t of items) {
    const p = plain(t.text);
    if (!groups.has(p)) groups.set(p, { id: groups.size + 1, takes: [], lastText: p });
    const g = groups.get(p);
    t.line = g.id;
    g.takes.push(t);
    if (['running', 'waiting'].includes(t.job)) t.job = 'failed';
  }
  if (groups.size) lines.splice(0, 1, ...groups.values());
  indexAll();
  if (all.length) {
    current = all[0].line;
    if (all[0].scriptLine) scope = 2;
    for (const g of lines) {
      g.draft = snapshot(g.takes[0]);
      if (preferences.seed === 'fixed') g.draft.seed = g.takes[0].fixedStart ?? g.takes[0].seed;
      else g.draft.seed = (Math.max(...g.takes.slice(0, 20).map((t) => t.seed)) + 1) >>> 0;
    }
  }
}
function addActor(actor) {
  if (!actors.has(actor)) {
    actors.add(actor);
    $('cast').add(new Option(actor, actor));
  }
}
const actors = new Set();
let all = [];
function indexLine(l) {
  l.saved = 0;
  l.ready = 0;
  for (const t of l.takes)
    if (!t.job) {
      l.ready++;
      if (t.star) l.saved++;
    }
  l.star = l.saved > 0;
}
function indexAll() {
  all = [];
  for (const l of lines) {
    l.takes.sort((a, b) => b.round - a.round || a.n - b.n);
    for (const t of l.takes) Object.defineProperty(t, 'key', { value: key(t), configurable: true });
    indexLine(l);
    all.push(...l.takes);
  }
  all.sort(
    (a, b) =>
      (b.time || 0) - (a.time || 0) ||
      (a.scriptLine || 0) - (b.scriptLine || 0) ||
      b.line - a.line ||
      b.round - a.round ||
      a.n - b.n,
  );
}

let library = false,
  managing = false,
  matched = [],
  expanded = new Set([current]);
const selected = new Set();
function listView(id, height, make) {
  const root = $(id),
    nodes = new Map();
  let scrolled = false;
  root.addEventListener(
    'scroll',
    () => {
      scrolled = root.scrollTop !== 0;
    },
    { passive: true },
  );
  const blocks = new Set(),
    pool = new Map();
  function getRow(entry) {
    const mode = aliasRevision + ':' + library + scope + managing + (entry.job || '');
    let row = pool.get(entry);
    if (!row || row.mode !== mode) {
      row = make(entry);
      row.mode = mode;
      // Keep a few viewports for quick backtracking without retaining every visited waveform.
      if (pool.size >= 96) pool.delete(pool.keys().next().value);
      pool.set(entry, row);
      row.entry = entry;
      row.classList.add('item');
    } else if (!entry.job) {
      {
        const keep = row.querySelector('.keep');
        if (keep.classList.contains('on') !== !!entry.star) {
          keep.classList.toggle('on', !!entry.star);
          keep.title = keep.ariaLabel = entry.star ? '取消收藏' : '收藏';
        }
      }
      if (row.classList.contains('playing') !== (playing === entry)) {
        row.classList.toggle('playing', playing === entry);
        row.querySelector('.play').innerHTML = icon(playing === entry ? 'pause' : 'play');
      }
      if (row.wave) {
        row.wave.anim?.cancel();
        row.wave.anim = null;
      }
      row.classList.remove('waiting');
    }
    return row;
  }
  // Keep measured space when a variable-height block scrolls out of view.
  const measured = new WeakMap();
  const sizes = new ResizeObserver(entries => {
    for (const {target, contentRect} of entries) {
      if (!target.childElementCount || !contentRect.height) continue;
      target.measured = contentRect.height;
      measured.set(target.items[0], {items:target.items, height:target.measured});
    }
  });
  function clear(block) {
    sizes.unobserve(block);
    block.style.height = block.measured + 'px';
    for (const node of block.children) {
      if (node.wave?.anim) {
        node.wave.anim.cancel();
        node.wave.anim = null;
      }
      nodes.delete(node.entry);
    }
    block.replaceChildren();
  }
  function mount(block) {
    if (block.childElementCount) return;
    const f = document.createDocumentFragment();
    for (const entry of block.items) {
      if (entry.kind) {
        entry.header = make(entry);
        entry.header.classList.add('item');
        entry.body = el('div', 'takes');
        const section = el('div', 'utterance');
        section.append(entry.header, entry.body);
        f.append(section);
        if (entry.open) open(entry, !block.start);
        continue;
      }
      const row = getRow(entry);
      nodes.set(entry, row);
      if (row.box) row.box.checked = selected.has(entry);
      {
        const prev = block.data[block.start + f.childElementCount - 1];
        row.classList.toggle('divider', !!prev && prev.round !== entry.round && prev.line === entry.line);
      }
      if (entry === playing && loading) row.classList.add('waiting');
      f.append(row);
    }
    if (!block.heads) {
      block.style.height = '';
      sizes.observe(block);
    }
    block.append(f);
    if (progress) updateProgress();
  }
  const watch = new IntersectionObserver(
    (entries) => {
      const start = performance.now();
      for (const e of entries) {
        const b = e.target;
        if (!blocks.has(b)) continue;
        if (b.heads) {
          if (e.isIntersecting) {
            mount(b);
            watch.unobserve(b);
          }
          continue;
        }
        if (e.isIntersecting) mount(b);
        else if (b.childElementCount && !b.contains(document.activeElement)) clear(b);
      }
      logPerf(id, start);
    },
    { root, rootMargin: '320px 0px' },
  );
  function chunks(dest, data, size, immediate) {
    for (let i = 0; i < data.length; i += 12) {
      const block = el('div', 'chunk');
      block.data = data;
      block.start = i;
      block.items = data.slice(i, i + 12);
      const cached = measured.get(data[i]);
      block.measured = cached && cached.items.length === block.items.length &&
        block.items.every((item,j) => item === cached.items[j]) ? cached.height : block.items.length * size;
      block.style.height = block.measured + 'px';
      blocks.add(block);
      dest.append(block);
      if (immediate && i === 0) mount(block);
      if (data.length > 12 || !immediate) watch.observe(block);
    }
  }
  function open(group, immediate) {
    const content = group.body;
    if (group.open) chunks(content, group.items, height, immediate);
    else {
      for (const b of content.children) {
        watch.unobserve(b);
        blocks.delete(b);
        clear(b);
      }
      content.replaceChildren();
    }
  }
  let headers = new Map();
  return {
    patch(t) {
      const old = nodes.get(t);
      if (!old) return;
      const next = getRow(t);
      if (next === old) return;
      next.classList.toggle('divider', old.classList.contains('divider'));
      old.replaceWith(next);
      nodes.set(t, next);
    },
    toggle(key) {
      const start = performance.now(),
        g = headers.get(key);
      if (!g) return;
      if (g.open) {
        const y = g.header.parentNode.offsetTop;
        if (root.scrollTop > y) root.scrollTop = y;
      }
      g.open = !g.open;
      if (g.open) expanded.add(key);
      else expanded.delete(key);
      g.header.firstChild.setAttribute('aria-expanded', g.open);
      open(g, true);
      logPerf(id, start);
    },
    set(data, reset = false, focus = null) {
      const start = performance.now();
      const rewind = reset && (scrolled || root.scrollTop > 0);
      watch.disconnect();
      sizes.disconnect();
      blocks.clear();
      nodes.clear();

      // A pooled child must not hold the old list (including sibling blocks) alive.
      for (const row of pool.values()) row.remove();
      for (const g of headers.values()) g.header?.remove();
      headers.clear();
      root.replaceChildren();
      const out = document.createDocumentFragment();
      if (!data.length) out.append(el('div', 'empty', library ? '暂无匹配的收藏' : all.length ? '暂无匹配项' : '生成后，在这里试听、收藏或下载录音'));
      else if (data[0].kind) {
        for (const g of data) headers.set(g.items[0].line, g);
        for (let i = 0, end; i < data.length; i = end) {
          end = i + 1;
          let px = 36 + (data[i].open ? height * data[i].items.length : 0);
          while (end < data.length && px < 396 && !data[end].open) {
            end++;
            px += 36;
          }
          const b = el('div', 'groupBlock');
          b.heads = true;
          b.start = i;
          b.items = data.slice(i, end);
          b.style.minHeight = b.items.length * 36 + 'px';
          blocks.add(b);
          out.append(b);
          if (!i || b.items.some((g) => g.open)) mount(b);
          else watch.observe(b);
        }
      } else chunks(out, data, height, true);
      root.append(out);
      if (focus) {
        const block = [...blocks].find(b => b.items.includes(focus));
        if (block) {
          mount(block);
          nodes.get(focus)?.scrollIntoView({block:'nearest'});
        }
      }
      else if (rewind) root.scrollTop = 0;
      logPerf(id, start);
    },
    get(entry) {
      return nodes.get(entry);
    },
    each(fn) {
      for (const [entry, n] of nodes) fn(n, entry);
    },
  };
}
const el = (tag, cls = '', s = '') => {
  let d = document.createElement(tag);
  d.className = cls;
  d.textContent = s;
  return d;
};
const ib = (name, title, fn, cls = 'ghost') => {
  let b = button('', cls, fn);
  b.innerHTML = icon(name);
  b.title = title;
  b.ariaLabel = title;
  if (name === 'more') b.setAttribute('aria-haspopup', 'menu');
  return b;
};
const words = (s) => s.trim().toLowerCase().split(/\s+/).filter(Boolean);
function showBook() {
  $('scriptOrder').hidden = !all.some((t) => t.scriptLine);
  if ($('scriptOrder').hidden && scope === 2) {
    scope = 1;
    Array.from($('scope').children).forEach((b, i) => b.classList.toggle('active', i === scope));
  }

  $('stats').textContent = lines.length + ' 句 · ' + refDB.size + ' 参考 · ' + all.length + ' 条结果';
}

let playing = null,
  player = null,
  playId = 0,
  loading = false;
function state(t) {
  const node = results.get(t);
  if (!node) return;
  const on = t === playing,
    b = node.querySelector('.play');
  node.classList.toggle('playing', on);
  node.classList.toggle('waiting', on && loading);
  b.innerHTML = icon(on ? 'pause' : 'play');
  if (node.wave) {
    node.wave.anim?.cancel();
    node.wave.anim = null;
  }
}
let autoPlaying = false;
function halt() {
  autoPlaying = false;
  previewAfter = null;
  playId++;
  const old = playing;
  playing = null;
  loading = false;
  progress = null;
  if (player) {
    player.onended = player.onloadedmetadata = player.onplaying = player.onwaiting = null;
    player.pause();
    if (player.src.startsWith('blob:')) URL.revokeObjectURL(player.src);
  }
  if (old) state(old);
}
async function play(t, ratio, automatic = false) {
  if (t === playing && ratio == null) {
    halt();
    return;
  }
  const stopOnly = live === t && stream.playing && ratio == null;
  stopLive();
  if (stopOnly) return;
  $('quick-play').pause();
  halt();
  playing = t;
  autoPlaying = automatic;
  loading = true;
  state(t);
  const id = playId,
    start = performance.now();
  const a = (player ??= new Audio());
  a.onended = halt;
  a.onwaiting = () => {
    if (id === playId) {
      loading = true;
      progress = null;
      state(t);
    }
  };
  a.onplaying = () => {
    if (id !== playId) return;
    logPerf('playback-start', start);
    loading = false;
    state(t);
    if (t.round) {
      progress = { duration: a.duration, pos: () => a.currentTime / a.duration };
      updateProgress();
    }
  };
  a.onloadedmetadata = () => {
    if (id === playId) {
      logPerf('playback-metadata', start);
      if (ratio) a.currentTime = ratio * a.duration;
    }
  };
  a.src = URL.createObjectURL(t.audio);
  const ready = a.play();
  logPerf('playback-submit', start);
  try {
    await ready;
  } catch {
    if (id === playId) {
      halt();
      notify('无法播放该格式，请试试 WAV 或 MP3');
    }
  }
}
let progress = null;
function updateProgress() {
  const w = results.get(playing)?.wave;
  if (!w || !progress || w.anim) return;
  const x = progress.pos();
  if (Number.isFinite(x) && Number.isFinite(progress.duration))
    w.anim = w.firstChild.lastChild.animate(
      [{clipPath:'inset(0 '+Math.max(0,100-x*100)+'% 0 0)'},{clipPath:'inset(0 0% 0 0)'}],
      { duration: Math.max(0, (1 - x) * progress.duration * 1000), fill: 'forwards' },
    );
}
const refDB = new Map(),
  bank = new Map();
const refName = (id) => refDB.get(id)?.dataset.name || '参考已移除';
const lang = (en, zh) => zh;
const engine = new SpeechEngine();
const stream = new Player();
let pendingStream = false;
let previewAfter = null;
let live = null,
  asr = false;
function readWav(file) {
  if (!file?.size || file.size > 16 * 1024 * 1024) {
    throw new Error('请选择不超过 16 MiB 的 WAV 文件。');
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',')[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

function addRef(item) {
  const opt = {value:'#'+item.id, dataset:{}};
  Object.assign(opt.dataset, {
    name: item.name,
    digest: item.source_sha256 || '',
    filename: item.filename || '',
    tags: item.tags || '',
    note: item.note || '',
    starred: item.starred ? '1' : '',
    transcript: item.transcript || '',
    failed: item.failed ? '1' : '',
    extra: item.extra || 0,
  });
  refDB.set(item.id, opt);
}
function inBook() {return !$('books').hidden}
function sync(entry, refs) {
  const ids = Array.isArray(refs) && !editingPreset ? refs : selectedRefs();
  const on = ids.includes(entry.opt.value.slice(1));
  const label = entry.querySelector('.clip-use');
  if (label) label.title = (editingPreset || ids.length >= 2 ? on ? '已选中，点右侧减号移除 ' : '追加参考 ' : '使用 ') + entry.opt.dataset.name;
  entry.classList.toggle('chosen', on);
  const b = entry.lastChild;
  b.setAttribute('aria-pressed', on);
  b.title = b.ariaLabel = on ? '移除参考' : '追加参考';
}
function edited() {
  choosing++;
  const [id, ...others] = draft().refs;
  const preset = bank.get(draft().preset);
  if (!preset || preset.refs.join() !== draft().refs.join()) delete draft().preset;
  const name =
    bank.get(draft().preset)?.name ||
    (others.length
      ? others.length + 1 + ' 段参考'
      : id
        ? clipLabel(refDB.get(id)?.dataset || { name: refName(id) })
        : '默认音色');
  $('voiceChoice').textContent = name + ' ▾';
  $('voiceChoice').title = $('voiceChoice').ariaLabel = id ? '查看、试听或移除已选参考' : '从左侧选录音，或选择声音预设';
  $('clearVoice').hidden = !id;
  $('savePreset').hidden = !id || draft().refs.some((k) => !refDB.get(k)?.dataset.transcript);
  $('saveMix').hidden = !others.length && !Number(refDB.get(id)?.dataset.extra);
  $('saveMix').textContent = others.length ? '保存组合' : '解除组合';
  document.querySelectorAll('.clip-row').forEach(sync);
  $('version').textContent = '';
  selectVoiceWarmup();
}
let editingPreset = null;
const undoRefs = [];
function selectionKey() {
  return editingPreset || (inBook() ? project.selectionKey : line());
}
function selectedRefs() {
  if (editingPreset) return editingPreset.refs;
  return inBook() ? project.refs : draft().refs;
}
function changeRefs(ids, preset, remember = true) {
  if (ids.length > 16) return notify('最多选取 16 条参考，已保留当前选择');
  if (remember && (!inBook() || editingPreset || project.selectionKey)) {
    const prev = inBook() ? project.selection : draft();
    undoRefs.push({key:selectionKey(), inherit:inBook() && !editingPreset && project.inherited, refs:[...selectedRefs()], preset:prev?.preset, sampling:prev?.sampling});
    if (undoRefs.length > 60) undoRefs.shift();
  }
  if (editingPreset) {
    editingPreset.refs = ids;
    renderPreset();
    return;
  }
  if (inBook()) return project.setRefs(ids, preset);
  const d = draft();
  d.refs = ids;
  d.preset = preset?.id;
  if (preset?.sampling) {
    d.sampling = {...preset.sampling};
    showSampling(d.sampling);
  }
  edited();
}
function appendRefs(ids) {
  const refs = selectedRefs();
  const merged = [...new Set([...refs,...ids])];
  if (merged.length !== refs.length) return changeRefs(merged);
}
function toggleRef(id) {
  const refs = selectedRefs();
  return refs.includes(id) ? changeRefs(refs.filter(k=>k!==id)) : appendRefs([id]);
}
$('clearVoice').onclick = $('bClear').onclick = () => changeRefs([]);
$('fileBtn').onclick = () => $('files').click();
let choosing = 0;
async function use(opt) {
  const id = opt.value.slice(1), refs = selectedRefs();
  if (!opt.dataset.transcript) return shelf.listen(opt, true);
  if (editingPreset || refs.length >= 2) return appendRefs([id]);
  const ticket = ++choosing;
  try {
    const clips = Number(opt.dataset.extra) ? (await referenceAPI({action:'read',id}, lang)).clips : [];
    if (ticket === choosing && refs === selectedRefs()) return changeRefs([id,...(clips || [])]);
  } catch(e) {notify(e.message)}
}

const chosen = $('chosenMenu');
function showChosen() {
  const ids = selectedRefs();
  chosen.replaceChildren();
  if (!ids.length) chosen.textContent = '使用默认音色。点左侧录音可选择参考，点 ＋ 可组合多条。';
  for (const [i,id] of ids.entries()) {
    const opt = refDB.get(id);
    const row = el('div','row');
    const details = el('div','grow');
    details.append(el('div','', (i+1)+' · '+(opt ? clipLabel(opt.dataset) : '参考已移除')),
      el('small','',opt?.dataset.filename || opt?.dataset.name.split('/').pop() || ''));
    if (opt) row.append(ib('play','试听这条参考',()=>{chosen.hidePopover();shelf.listen(opt)}));
    row.append(details,button('移除','',async()=>{
      await toggleRef(id);
      if (!selectedRefs().length) chosen.hidePopover();
      else showChosen();
    }));
    chosen.append(row);
  }
}
chosen.addEventListener('beforetoggle',e=>{
  if(e.newState !== 'open') return;
  const box = $(inBook()?'bVoice':'voiceChoice').getBoundingClientRect();
  chosen.style.left = Math.max(8, Math.min(box.left,innerWidth-448))+'px';
  chosen.style.top = Math.max(8, Math.min(box.bottom+5,innerHeight-340))+'px';
  showChosen();
});
const shelf = recordings($, lang, {
  db: refDB,
  files: $('files'),
  read: readWav,
  add: addRef,
  asr: () => asr,
  preferences: () => preferences,
  busy: () => false,
  finish: () => {},
  describe: selectVoiceWarmup,
  listening: (id) => {
    inspected = id;
    halt();
    stopLive();
  },
  metadata: () => refPalette.paint(),
  inspect: () => {
    refPalette.refreshPicker();
    $('use-clip').hidden = selectedRefs().length >= 2;
  },
  use,
  starChanged: (opt) => {
    if (draft().refs[0] === opt.value.slice(1)) edited();
  },
  toggle: toggleRef,
  sync,
  edited(value) {
    engine.refs.delete(value.slice(1));
    edited();
  },
  renamed() {
    edited();
    project.refreshVoice();
    if (inBook()) project.refreshTakes();
    aliasRevision++;
    const selected = $('cast').value;
    actors.clear();
    $('cast').length = 1;
    for (const t of all) {
      addActor(actorName(t));
      Object.defineProperty(t,'key',{value:key(t), configurable:true});
    }
    if (actors.has(selected)) $('cast').value = selected;
    showTakes();
  },
  async choose(value, action) {
    const id = value.slice(1);
    if(action==='use') await use(refDB.get(id));
    else await appendRefs([id]);
    $('inspect').close();
  },
});
const presetForm = $('presetEdit');
const samplingKeys = ['temperature','top_p','top_k'];
function renderPreset() {
  const ids = editingPreset.refs;
  $('presetRefs').replaceChildren(...ids.map(id=>{
    const opt = refDB.get(id), row = el('div','row');
    const remove = button('移除','',()=>toggleRef(id));
    remove.type = 'button';
    if (opt) {
      const listen = ib('play','试听参考',()=>shelf.listen(opt));
      listen.type = 'button';
      row.append(listen);
    }
    row.append(el('span','grow',opt ? clipLabel(opt.dataset) : '参考已移除'),remove);
    return row;
  }));
  const invalid = !ids.length || ids.some(id=>!refDB.get(id)?.dataset.transcript);
  $('updatePreset').disabled = invalid;
  $('presetStatus').textContent = invalid ? '请选择已填写原话的参考' : '保存后更新同名预设';
  document.querySelectorAll('.clip-row').forEach(sync);
}
function editPreset(item) {
  editingPreset = {...item,refs:[...item.refs]};
  document.body.classList.add('editPreset');
  $('nav').inert = $('presetsBtn').disabled = true;
  presetForm.hidden = false;
  $('presetTitle').textContent = '编辑预设 · '+item.name;
  $('presetParams').checked = !!item.sampling;
  $('presetFields').replaceChildren(...samplingKeys.map(key=>{
    const label = $(key).parentElement.cloneNode(true);
    const input = label.querySelector('input');
    input.id = 'edit_'+key;
    input.value = item.sampling?.[key] ?? draft().sampling?.[key] ?? $(key).value;
    return label;
  }));
  $('presetParams').onchange = () => {
    $('presetFields').hidden = !$('presetParams').checked;
    for (const key of samplingKeys) $('edit_'+key).disabled = $('presetFields').hidden;
  };
  $('presetParams').onchange();
  renderPreset();
}
function finishPreset() {
  for (let i=undoRefs.length-1;i>=0;i--) if (undoRefs[i].key===editingPreset) undoRefs.splice(i,1);
  editingPreset = null;
  document.body.classList.remove('editPreset');
  $('nav').inert = $('presetsBtn').disabled = false;
  presetForm.hidden = true;
  $('presetRefs').replaceChildren();
  document.querySelectorAll('.clip-row').forEach(sync);
}
$('cancelPreset').onclick = finishPreset;
presetForm.onsubmit = async e=>{
  e.preventDefault();
  if (presetForm.inert || !editingPreset) return;
  const {id,name,refs} = editingPreset;
  const sampling = $('presetParams').checked ? Object.fromEntries(samplingKeys.map(k=>[k,+$('edit_'+k).value])) : null;
  presetForm.inert = $('side').inert = true;
  try {
    const item = await referenceAPI({action:'save_preset',id,name,refs,sampling},lang);
    bank.set(id,item);
    finishPreset();
    if (!inBook() && draft().preset === id) changeRefs([...refs],item,false);
    notify('已更新预设「'+name+'」');
  } catch(err) { $('presetStatus').textContent = err.message; }
  finally { presetForm.inert = $('side').inert = false; }
};
voicePicker({
  edit:editPreset, clipLabel,
  bank,
  refDB,
  draft,
  choose(item) {
    if(selectedRefs().length>=2) return appendRefs(item.refs);
    return changeRefs([...item.refs],item);
  },
  request: (body) => referenceAPI(body, lang),
  notify,
  edited,
  button,
});
uploader(
  $,
  readWav,
  (item) => {
    addRef(item);
    if (!item.transcript) {
      shelf.render();
      notify('已保存，等待后台转写');
      return;
    }
    if (editingPreset || selectedRefs().length >= 2) appendRefs([item.id]);
    else changeRefs([item.id]);
    $('find-clip').value = '';
    shelf.render();
  },
  () => {
    halt();
    stopLive();
  },
  () => asr,
  shelf.queueActive,
);
$('saveMix').onclick = async () => {
  const [id, ...clips] = draft().refs;
  const opt = refDB.get(id);
  if (!opt) return;
  try {
    await referenceAPI({ action: 'combine', id, clips }, lang);
    opt.dataset.extra = clips.length;
    edited();
    notify(clips.length ? '组合已保存，点击首条录音使用组合' : '已解除组合');
  } catch (e) {
    notify(e.message);
  }
};
$('deleteRef').onclick = async () => {
  const id = inspected;
  const msg = $('clip-status');
  if ([...pending, ...active.keys()].some((t) => t.refs.includes(id))) {
    msg.textContent = '队列正在使用这条参考';
    return;
  }
  const affected = [...bank.values()].filter((p) => p.refs.includes(id));
  if (
    !confirm(
      '删除参考录音「' +
        refName(id) +
        '」？' +
        (affected.length ? '同时删除使用它的 ' + affected.length + ' 个声音预设。' : ''),
    )
  )
    return;
  try {
    await referenceAPI({ action: 'remove', id }, lang);
    refDB.delete(id);
    for (const p of affected) bank.delete(p.id);
    engine.refs.delete(id);
    for (const l of lines) l.draft.refs = l.draft.refs.filter((k) => k !== id);
    shelf.reset();
    shelf.render();
    edited();
  } catch (e) {
    msg.textContent = e.message;
  }
};
$('close-ref').onclick = () => $('inspect').close();
$('inspect').onclose = () => {
  $('clip-list').after($('clip-status'));
  $('quick-play').pause();
  $('clip-status').textContent = '';
};
let livePeaks, liveTick;
function paintLive() {
  clearTimeout(liveTick);
  if (!live || !livePeaks?.count) return;
  const row = results.get(live);
  if (!document.hidden && row?.isConnected) {
    if (live.job && row.track) {
      const track = row.track;
      if (row.samples !== livePeaks.count) {
        row.samples = livePeaks.count;
        track.hidden = false;
        const svg = waveform(livePeaks.peaks, track.firstChild);
        if (!track.firstChild) track.append(svg);
        svg.style.width = Math.min(100, stream.duration / 6 * 100) + '%';
        row.elapsed.textContent = stream.duration.toFixed(stream.duration < 0.1 ? 2 : 1) + ' s';
      }
      track.firstChild.lastChild.style.clipPath = 'inset(0 ' +
        (100 - 100 * stream.position / stream.duration) + '% 0 0)';
    } else if (!live.job && row.wave && stream.playing && !row.wave.anim) {
      const toggle = row.querySelector('.play');
      toggle.innerHTML = icon('pause');
      toggle.title = toggle.ariaLabel = '停止播放 ' + stamp(live);
      row.wave.anim = row.wave.firstChild.lastChild.animate(
        [{clipPath:'inset(0 '+(100 - 100 * stream.position / stream.duration)+'% 0 0)'},
         {clipPath:'inset(0 0% 0 0)'}],
        {duration:Math.max(0,(stream.duration-stream.position)*1000),fill:'forwards'});
    }
  }
  if (live.job || stream.playing) liveTick = setTimeout(paintLive, live.job ? 80 : 250);
  else stopLive();
}
function stopLive() {
  if (live) {
    const row = results.get(live);
    row?.wave?.anim?.cancel();
    if (row?.wave) {
      row.wave.anim = null;
      const toggle = row.querySelector('.play');
      toggle.innerHTML = icon('play');
      toggle.title = toggle.ariaLabel = '播放 ' + stamp(live);
    }
    if (row?.track) {
      row.track.hidden = true;
      row.elapsed.textContent = '';
    }
    clearTimeout(liveTick);
    livePeaks = null;
    live = null;
    stream.pause();
  }
}
let workspaceLoaded = false, bookBusy = false;
let voiceWarming = false;
let serviceState, statusTimer, currentProbe;
const preferences = {
  refSeconds: 8, retrySilent: true, autoplay: true, batchListen: true, resident: true, stream: false, seed: 'increment', copies: 1, warm: 'smart', startup: true, asr: true,
  audioKey: 'audio', textKey: 'text', match: 'path', naming: 'Drama3-{line}-{take}-{seed}',
};
function voiceKey(task) {
  return task.refs.length ? JSON.stringify(task.refs.map((id, i) => [id, task.transcripts[i]])) : 'default';
}
const autoVoice = new SmartWarmup({
  ready: () => workspaceLoaded && serviceState?.ready && !bookBusy && !voiceWarming && !pending.size &&
    !active.size && serviceState.placement?.device !== 'cpu' && !resizing && !batchLanes && serviceState.residency?.idle_s !== 0 &&
    (!serviceState.residency || serviceState.residency.phase === 'resident'),
  changed: paintService,
  async resolve(key) {
    if (key === 'default') return {};
    const pairs = JSON.parse(key);
    if (pairs.some(([id, text]) => refDB.get(id)?.dataset.transcript !== text)) return null;
    return {references: await engine.references({
      warm: true, refs: pairs.map(([id]) => id), transcripts: pairs.map(([, text]) => text),
    })};
  },
});
function selectVoiceWarmup() {
  const refs = draft().refs.map((id) => [id, refDB.get(id)?.dataset.transcript]);
  if (refs.some(([, text]) => !text)) autoVoice.select(null);
  else autoVoice.select(refs.length ? JSON.stringify(refs) : 'default');
}
let setupShown = false, folderOpened = false;
const setupDialog = $('modelSetup');
$('skipModel').onclick = () => setupDialog.close();
async function modelAction(action) {
  try {
    await configure({action});
    if (action === 'open_models') folderOpened = true;
    await status();
  } catch (e) { $('setupStatus').textContent = e.message; }
}
$('getModel').onclick = () => modelAction('download');
$('localModel').onclick = () => modelAction(folderOpened ? 'scan' : 'open_models');
function paintSetup(setup) {
  if (!setup) {
    if (serviceState && setupDialog.open) setupDialog.close();
    return;
  }
  const {received, total, downloading, message} = setup;
  const percent = (received / total * 100).toFixed(1) + '%';
  $('setupStatus').textContent = downloading
    ? received >= total ? '正在校验模型…' : '正在下载 ' + percent
    : message || (folderOpened ? '把 Drama 3 GGUF 放进打开的文件夹，再点「重新检测」。'
      : received ? '已下载 ' + percent : '下载 Drama 3 Q4_K 或使用已有 GGUF。');
  $('getModel').textContent = downloading ? '下载中' : received ? '继续下载' : '下载模型';
  $('localModel').textContent = folderOpened ? '重新检测' : '使用已有模型';
  $('localModel').disabled = $('getModel').disabled = downloading;
  if (!setupShown && !document.querySelector('dialog[open]')) {
    setupShown = true;
    setupDialog.showModal();
  }
}
function paintService() {
  autoVoice.resume();
  const s = serviceState;
  $('engineSettings').hidden = !workspaceLoaded;
  const starting = s?.warmup?.phase === 'warming';
  const warming = starting || voiceWarming;
  const disabled = bookBusy || !workspaceLoaded || !s?.ready || warming;
  const generate = $('generate');
  paintSetup(s?.setup);
  generate.disabled = disabled && !s?.setup;
  generate.textContent = warming || autoVoice.current ? '预热中' : count > 1 ? '生成 ' + count + ' 条' : '生成';
  generate.title = warming ? '正在准备引擎' : autoVoice.running ? '立即提交，优先生成当前台词' : '生成当前台词';
  generate.setAttribute('aria-busy', String(warming));
  if (s?.setup) {
    generate.textContent = s.setup.downloading ? '查看下载' : '选择模型';
    generate.title = '打开模型选择';
  }
  const auto = preferences.warm !== 'off' && s?.placement?.device !== 'cpu' && s?.residency?.idle_s !== 0;
  $('warmup').disabled = auto || disabled || s?.residency?.idle_s === 0;
  $('warmup').title = auto ? '已开启自动预热，空闲时准备所选参考。可在设置的推理引擎中更改。' : '提前准备当前参考，缩短首次生成等待时间';
  $('warmup').textContent = voiceWarming ? '预热中' : autoVoice.current ? '自动预热'
    : autoVoice.running ? '后台预热其他参考' : auto ? '自动预热' : '预热';
  const policy = $('residency');
  syncEngine();
  if (!$('settings').open) policy.value = s?.residency?.idle_s == null ? 'resident' : 'idle';
  const mode = $('mode');
  const phase = s?.residency?.phase;
  if (bookBusy) mode.textContent = '批量生成中';
  else if (autoVoice.pending && (pending.size || active.size)) mode.textContent = '生成中 · 等待预热';
  else if (autoVoice.running) mode.textContent = '正在准备参考音频';
  else if (warming) mode.textContent = '预热中';
  else if (s?.setup) mode.textContent = s.setup.downloading ? '下载中' : '待选择模型';
  else if (!s?.ready) mode.textContent = '引擎未连接';
  else if (phase === 'restoring') mode.textContent = '正在恢复显存';
  else if (phase === 'releasing') mode.textContent = '正在释放显存';
  else if (phase === 'suspended') mode.textContent = '显存已释放';
  else
    mode.textContent = s.active
      ? '生成中'
      : (s.placement?.device === 'cpu' ? 'CPU · ' : '引擎就绪 · ') + s.lanes + ' 路';
}
async function status() {
  clearTimeout(statusTimer);
  const probe = (currentProbe = engine.health());
  const state = await probe.catch(() => null);
  if (probe !== currentProbe) return;
  if (state && serviceState && (state.instance_id !== serviceState.instance_id ||
    state.residency?.releases !== serviceState.residency?.releases)) autoVoice.reset();
  else if (state && state.prefix_cache?.evictions !== serviceState?.prefix_cache?.evictions)
    autoVoice.recent.clear();
  if (state?.placement?.positions && engine.positions !== state.placement.positions) {
    engine.positions = state.placement.positions;
    autoVoice.recent.clear();
  }
  serviceState = state;
  if (state) asr = !!state.asr;
  paintService();
  const preparing = [...active.keys()].filter(t => awaitingAudio.has(t));
  for (const t of preparing) {
    const encoding = active.size === 1 && state?.active === 1 && state.voices?.encoding && t.refs.length;
    markEncoding(t, preparingRefs.has(t) || !!encoding);
  }
  if (!document.hidden) statusTimer = setTimeout(status,
    state?.warmup?.phase === 'warming' ? 250 : state?.setup || preparing.length ? 1200 : 6000);
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) clearTimeout(statusTimer);
  else status();
});
$('warmup').onclick = async () => {
  if (pending.size || active.size) return notify('请在队列空闲时预热');
  autoVoice.interrupt();
  voiceWarming = true;
  paintService();
  try {
    const task = prepare();
    await engine.run({ ...task, text: '你好，欢迎来试听。' }, AbortSignal.timeout(120000), null, true);
    autoVoice.remember(voiceKey(task));
    notify('预热完成');
  } catch (e) {
    notify(e.message);
  } finally {
    voiceWarming = false;
    paintService();
    status();
  }
};
function prepare(input = draft()) {
  const item = snapshot(input);
  item.transcripts = item.refs.map((id) => {
    const opt = refDB.get(id);
    if (!opt) throw Error('参考已移除，请重新选择');
    if (!opt.dataset.transcript) throw Error('参考还没有原话，请等转写完成或手动填写');
    return opt.dataset.transcript;
  });
  item.actor = item.refs.length
    ? [...new Set(item.refs.map((id) => { const data = refDB.get(id)?.dataset; return data?.name.includes('/') ? folderName(data) : refName(id); }))].join(' + ')
    : '默认音色';
  return item;
}
function bindFilter(field, refresh) {
  let composing = false,
    committed = null;
  field.addEventListener('compositionstart', () => {
    composing = true;
  });
  field.addEventListener('compositionend', () => {
    composing = false;
    committed = field.value;
    refresh(true);
    setTimeout(() => {
      committed = null;
    }, 0);
  });
  field.oninput = (e) => {
    if (!composing && !e.isComposing && field.value !== committed) refresh(true);
  };
}
function saveAudio(t) {
  const fields = {line:pad(t.line), take:t.round + '-' + t.n, seed:t.seed, speaker:actorName(t), text:t.text};
  const name = preferences.naming.replace(/\{(\w+)\}/g, (raw, k) => Object.hasOwn(fields, k) ? fields[k] : raw);
  save(t.audio, name.replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').slice(0,160) + '.wav');
}
function variant(t) {
  return String.fromCharCode(64 + t.n);
}
function referenceLabels(t) {
  return t.refs.map((id,i) => {
    const data = refDB.get(id)?.dataset;
    const name = t.refNames?.[i] || data?.name;
    const words = t.transcripts?.[i] || data?.transcript;
    return name ? clipLabel({name, transcript:words}) : words || '参考已移除';
  });
}
function takeInfo(t, context = '') {
  const info = el('div','takeinfo');
  const top = el('div','take-label');
  if (t.scriptLine || library) top.append(el('small','takeID',pad(t.scriptLine || t.line)));
  if (t.scriptLine && t.actor) top.append(el('span','takeActor',t.actor));
  const text = el('div','takeText');
  // Keep the exact input selectable, including whitespace and paired tags.
  for (const part of t.text.split(/(\[[^\]\n]+\]|<[^>\n]+>)/g)) {
    if (part) text.append(/^\[.*\]$|^<.*>$/.test(part) ? el('span','cueText',part) : part);
  }
  top.append(text);
  if (t.time) top.append(el('small','takeTime',stamp(t)));
  info.append(top);
  const labels = referenceLabels(t);
  const refs = el('div','takeRefs');
  refs.append(el('small','',labels.length && !t.transcripts ? '当前参考' : '参考'));
  const list = el('div','refLines');
  if (labels.length > 1) list.classList.add('multi');
  for (const [i,label] of labels.entries()) {
    const entry = el('small');
    if (labels.length > 1) entry.append(el('span','refIndex',String(i+1).padStart(2,'0')));
    entry.append(label);
    list.append(entry);
  }
  if (!labels.length) list.append(el('small','',t.voice || '默认音色'));
  refs.append(list);
  info.append(refs);
  const bottom = el('div','takeFacts');
  bottom.append(el('small','seed','种子 '+t.seed));
  if (t.requestedSeed != null) bottom.append(el('small','','原种子 '+t.requestedSeed+' 静音，已换种重试'));
  if (context) bottom.append(el('small','',context));
  info.append(bottom);
  return info;
}
function takeRow(t) {
  const row = el('div', playing === t ? 'playing' : '');
  const info = takeInfo(t);
  row.classList.add('take');
  if (t.job) return jobRow(t,info);
  const wrap = (row.wave = el('div', 'grow wave'));
  wrap.append(waveform(t.peaks));
  wrap.onclick = (e) => play(t, (e.clientX - wrap.getBoundingClientRect().left) / wrap.clientWidth);
  const keep = ib(
    'star',
    t.star ? '取消收藏' : '收藏',
    () => {
      t.star = !t.star;
      keep.classList.toggle('on', t.star);
      keep.title = keep.ariaLabel = t.star ? '取消收藏' : '收藏';
      changed(t);
    },
    'ghost keep' + (t.star ? ' on' : ''),
  );
  if (managing) {
    const box = (row.box = el('input'));
    box.type = 'checkbox';
    box.ariaLabel = '选择 ' + t.line + ' · ' + t.round + variant(t);
    box.onchange = () => {
      if (box.checked) selected.add(t);
      else selected.delete(t);
      selectionStatus();
    };
  }
  row.append(info);
  const controls = info.lastChild;
  if (row.box) controls.prepend(row.box);
  controls.append(
    ib(playing === t ? 'pause' : 'play', '播放 ' + stamp(t), () => play(t), 'play'),
    wrap,
    el('small', 'duration', t.duration.toFixed(1) + ' s'),
    keep,
    ib('down', '下载 WAV', () => saveAudio(t)),
    ib('more', '更多操作', (e) => more(t, e.currentTarget)),
  );
  return row;
}
const headerCache = new Map();
function paintGroupStar(id) {
  const h = headerCache.get(id);
  if (!h) return;
  const b = h.children[1],
    { ready, saved } = lines[id - 1],
    full = ready > 0 && saved === ready;
  const mode = full ? 'true' : saved ? 'mixed' : 'false';
  const label = !ready
    ? '还没有生成完成的录音'
    : (full ? '取消整句收藏' : '收藏整句') + ' · 已收藏 ' + saved + ' / ' + ready;
  if (b.title === label) return;
  b.disabled = !ready;
  b.title = b.ariaLabel = label;
  b.classList.toggle('on', full);
  b.setAttribute('aria-pressed', mode);
  b.lastChild.textContent = saved || '';
}
function starLine(id) {
  const l = lines[id - 1],
    on = l.saved < l.ready;
  const items = l.takes.filter((t) => !t.job && !!t.star !== on);
  function apply() {
    for (const t of items) {
      t.star = on;
      const b = results.get(t)?.querySelector('.keep');
      if (b) {
        b.classList.toggle('on', on);
        b.ariaLabel = b.title = on ? '取消收藏' : '收藏';
      }
    }
    indexLine(l);
    paintGroupStar(id);
    persist(items);
    notify((on ? '已收藏 ' : '已取消收藏 ') + items.length + ' 条');
  }
  if (on && !hasFilter()) return apply();
  const d = $('unstar');
  d.querySelector('h2').textContent = on ? '收藏整句？' : '取消整句收藏？';
  $('unstarText').textContent =
    '「' +
    plain(l.takes[0].text) +
    '」' +
    (on ? '将新增收藏 ' : '将取消收藏 ') +
    items.length +
    ' 条，包含所有轮次和角色。';
  $('unstarAll').textContent = on ? '收藏整句' : '取消全部收藏';
  $('unstarAll').classList.toggle('danger', !on);
  $('unstarAll').onclick = () => {
    d.close();
    apply();
  };
  d.showModal();
}
function renderResult(g) {
  if (!g.kind) return takeRow(g);
  const t = g.items[0],
    id = t.line;
  let outer = headerCache.get(id);
  if (!outer) {
    outer = el('div', 'foldrow');
    const b = button('', 'fold', () => results.toggle(id));
    b.append(el('span', 'chev'), el('span', 'trunc grow'), el('small', 'total'));
    const fav = ib('star', '收藏整句', () => starLine(id), 'groupStar');
    fav.append(el('span'));
    outer.append(
      b,
      fav,
      ib('more', '整句操作', (e) => lineMenu(id, e.currentTarget), 'lineMenu'),
    );
    headerCache.set(id, outer);
  }
  const b = outer.firstChild;
  if (b.ariaExpanded !== String(g.open)) b.setAttribute('aria-expanded', g.open);
  const title = plain(t.text),
    total = groupCount(id, g.items.length);
  outer.total = g.items.length;
  paintGroupStar(id);
  if (b.children[1].textContent !== title) b.children[1].textContent = title;
  if (b.lastChild.textContent !== total) b.lastChild.textContent = total;

  return outer;
}
const results = listView('results', 82, renderResult);
function changed(t) {
  indexLine(lines[t.line - 1]);
  paintGroupStar(t.line);
  if (library) showTakes();
  persist([t]);
}
function scriptOrder(a, b) {
  return (
    (b.scriptTime ?? b.time) - (a.scriptTime ?? a.time) ||
    a.scriptLine - b.scriptLine ||
    b.time - a.time ||
    a.n - b.n
  );
}
function showTakes(reset = false) {
  const q = words($('search').value),
    r = +$('round').value;
  const actor = $('cast').value;
  const fast = !library && scope === 1 && !actor && !q.length && !r;
  const data = fast
    ? all
    : (scope || library ? all : line().takes).filter(
        (t) =>
          (!library || t.star) &&
          (library || scope !== 2 || t.scriptLine) &&
          (!actor || actor === actorName(t)) &&
          (!r || r === t.round) &&
          (!q.length || (q.length === 1 ? t.key.includes(q[0]) : q.every((w) => t.key.includes(w)))),
      );
  if (!library && scope === 2) data.sort(scriptOrder);
  matched = data;
  if (managing) {
    if (selected.size) {
      const seen = new Set(data);
      for (const t of selected) if (!seen.has(t)) selected.delete(t);
    }
    selectionStatus();
  }
  if (library || scope === 2) {
    $('takeCount').textContent = data.length + ' 条';
    results.set(data, reset);
    return;
  }
  if (!scope) {
    $('takeCount').textContent = data.length + ' 条';
    results.set(data, reset);
    return;
  }
  const filtered = !!(actor || q.length || r),
    groups = new Map(),
    rows = [];
  if (fast) {
    for (const l of lines)
      if (l.takes.length) groups.set(l.id, { kind: 'head', items: l.takes, filtered: false });
  } else
    for (const t of data) {
      let g = groups.get(t.line);
      if (!g) groups.set(t.line, (g = { kind: 'head', items: [] }));
      g.items.push(t);
    }
  const keys = [...groups.keys()];
  if (fast)
    keys.sort((a, b) => (lines[b - 1].takes[0].time || 0) - (lines[a - 1].takes[0].time || 0) || b - a);
  if (!filtered && groups.has(current)) keys.unshift(...keys.splice(keys.indexOf(current), 1));
  if (reset) {
    expanded.clear();
    if (keys.length) expanded.add(keys[0]);
  }
  for (const id of keys) {
    const g = groups.get(id);
    g.open = expanded.has(id);
    rows.push(g);
  }
  $('takeCount').textContent = groups.size + ' 句 · ' + data.length + ' 条';
  results.set(rows, reset);
}
function filters() {
  Array.from($('scope').children).forEach((e, i) => e.classList.toggle('active', i === scope));
  $('cast').value = $('search').value = '';
  const max = (scope || library ? all : line().takes).reduce((m, t) => Math.max(m, t.round), 0);
  $('round').replaceChildren(new Option('全部轮次', '0'));
  for (let r = max; r >= 1; r--) $('round').add(new Option('第 ' + r + ' 轮', r));
  showTakes(true);
}
Array.from($('scope').children).forEach(
  (b, i) =>
    (b.onclick = () => {
      if (scope === i) return;
      scope = i;
      filters();
    }),
);
bindFilter($('search'), showTakes);
$('cast').onchange = $('round').onchange = () => showTakes(true);

function update() {
  draft().text = script.value;
  $('length').textContent = plain(script.value).length + ' 字';
}
function loadEditor() {
  const d = draft();
  $('heading').textContent = '配音台词';
  script.value = d.text;
  script.dispatchEvent(new Event('draft-change'));
  $('seed').value = d.seed;
  showSampling(d.sampling);
  edited();
  update();
}
function restore(t) {
  const same = current === t.line && !scope;
  current = t.line;
  line().draft = snapshot(t);
  loadEditor();
  if (!same) {
    scope = 0;
    filters();
    results.set(line().takes, false, t);
  }
  showBook(false, true);
  $('version').textContent = '已填入 ' + stamp(t);
}
$('seed').oninput = () => {
  draft().seed = Number($('seed').value) >>> 0;
};
$('random').onclick = () => {
  $('seed').value = Math.floor(Math.random() * 99999);
  $('seed').oninput();
};
$('addLine').onclick = () => {
  script.value = '';
  script.dispatchEvent(new Event('draft-change'));
  update();
  script.focus();
};
const pending = new Set(),
  active = new Map(),
  byLine = new Map();
let newest = null;
function groupCount(id, n) {
  const busy = byLine.get(id) || 0;
  if (!busy) return n + ' 条';
  return taskCounts(busy,id);
}
function taskCounts(total, lineId) {
  let warm = 0, generating = 0;
  for (const t of active.keys()) {
    if (lineId != null && t.line !== lineId) continue;
    if (encodingRefs.has(t)) warm++;
    else generating++;
  }
  const label = (n, text) => n > 0 ? (total === 1 ? text : n + ' 条' + text) : '';
  return [label(warm,'预热中'), label(generating,'生成中'), label(total-warm-generating,'排队中')]
    .filter(Boolean).join(' · ');
}
function warnPending(e) {
  e.preventDefault();
  e.returnValue = true;
}
const unfinished = new Set();
$('resume').onclick = () => {
  if (!serviceState?.ready || $('generate').disabled) return notify('请等引擎就绪');
  const tasks = all
    .filter((t) => unfinished.has(t))
    .sort((a, b) => a.time - b.time || (a.scriptLine || 0) - (b.scriptLine || 0) || a.n - b.n);
  if (tasks.some((t) => t.model && t.model !== serviceState.placement?.expert_format))
    return notify('有未完成记录使用了其他模型，请切回原模型后逐条重试');
  for (const task of tasks) enqueue(task);
  persist(tasks);
  showTakes();
  pump();
};
function queueLabel() {
  $('resume').hidden = !unfinished.size;
  $('resume').textContent = '继续未完成 · ' + unfinished.size;
  if (active.size || pending.size) window.addEventListener('beforeunload', warnPending);
  else window.removeEventListener('beforeunload', warnPending);
  $('jobs').textContent = taskCounts(active.size + pending.size);
}
function refreshTask(t) {
  results.patch(t);
  const h = headerCache.get(t.line);
  if (h?.isConnected) h.querySelector('.total').textContent = groupCount(t.line, h.total);
  persist([t]);
}
function dropTasks(items) {
  for (const t of items) {
    if (!pending.delete(t) && !active.has(t)) continue;
    active.get(t)?.abort();
    active.delete(t);
    if (live === t) stopLive();
    if (previewAfter === t) previewAfter = null;
    t.job = 'cancelled';
    const n = byLine.get(t.line) - 1;
    if (n) byLine.set(t.line, n);
    else byLine.delete(t.line);
  }
  pump();
}
function allowSeedRetry() {
  return preferences.seed !== 'fixed' && preferences.retrySilent;
}
function enqueue(t) {
  t.retrySilent = allowSeedRetry();
  unfinished.delete(t);
  delete t.error;
  t.job = 'waiting';
  autoVoice.interrupt();
  pending.add(t);
  byLine.set(t.line, (byLine.get(t.line) || 0) + 1);
}
function complete(t, state) {
  if (!pending.delete(t) && !active.has(t)) return;
  if (state) {
    active.get(t)?.abort();
    if (live === t) stopLive();
  }
  active.delete(t);
  const left = byLine.get(t.line) - 1;
  if (left) byLine.set(t.line, left);
  else byLine.delete(t.line);
  if (state) {
    t.job = state;
    unfinished.add(t);
  } else {
    delete t.job;
    lines[t.line - 1].ready++;
    paintGroupStar(t.line);
  }
  refreshTask(t);
  if (live === t) paintLive();
  if (previewAfter === t) {
    previewAfter = null;
    if (!state && preferences.autoplay && !playing && !stream.playing && $('quick-play').paused)
      void play(t, 0, true);
  }
  pump();
}
let resizing = false,
  batchLanes = 0;
async function resize(target) {
  resizing = true;
  queueLabel();
  try {
    const p = await configure({ batch: target });
    batchLanes = target > 1 ? Math.max(1, p.placement.sessions - p.retired) : 0;
    if (target > 1 && batchLanes === 1 && pending.size) notify('当前为单路，' + pending.size + ' 条依次生成');
  } catch (error) {
    batchLanes = target > 1 ? 1 : 0;
    notify(error.message);
  } finally {
    resizing = false;
    status();
    pump();
  }
}
const awaitingAudio = new WeakSet();
const preparingRefs = new WeakSet();
const encodingRefs = new WeakSet();
function markEncoding(t, encoding) {
  if (encodingRefs.has(t) === encoding) return;
  if (encoding) encodingRefs.add(t);
  else encodingRefs.delete(t);
  const label = results.get(t)?.querySelector('.status.running');
  if (label) label.textContent = encoding ? '预热中' : '生成中';
  const h = headerCache.get(t.line);
  if (h?.isConnected) h.querySelector('.total').textContent = groupCount(t.line,h.total);
  queueLabel();
}
function pump() {
  if (pendingStream || resizing) return;
  if (!active.size) {
    if (!pending.size && batchLanes) return resize(1);
    const first = pending.values().next().value;
    // On a partially resident model, two decoders compete for host bandwidth.
    // Give the audible take the whole lane, then fork once for the rest.
    const priority = first && (first === live || first === previewAfter) &&
      serviceState?.placement?.slots < 256;
    if (pending.size > 1 && !priority && !batchLanes && serviceState?.workspace?.elastic)
      return resize(Math.min(8, pending.size));
  }
  const limit = batchLanes || (serviceState?.workspace?.elastic ? 1 : (serviceState?.lanes ?? 1));
  while (active.size < limit && pending.size) {
    const t = pending.values().next().value;
    pending.delete(t);
    t.job = 'running';
    const controller = new AbortController();
    awaitingAudio.add(t);
    if (t.refs.length) preparingRefs.add(t);
    if (t.refs.length && !autoVoice.recent.has(voiceKey(t))) encodingRefs.add(t);
    else encodingRefs.delete(t);
    const probe = setTimeout(() => {
      if (active.get(t) === controller && awaitingAudio.has(t) && !document.hidden) status();
    }, 1200);
    active.set(t, controller);
    refreshTask(t);
    engine
      .run({...t, retrySilent:t.retrySilent && allowSeedRetry(), live: live === t,
        prepared: () => { if (active.get(t) === controller) preparingRefs.delete(t); },
      }, controller.signal, (chunk) => {
        if (live === t) stream.push(chunk);
        if (awaitingAudio.has(t) && active.get(t) === controller) {
          clearTimeout(probe);
          awaitingAudio.delete(t);
          markEncoding(t, false);
        }
        if (live === t) {
          livePeaks.push(chunk);
          if (livePeaks.count === chunk.length) paintLive();
        }
      })
      .finally(() => clearTimeout(probe))
      .then((result) => {
        if (active.get(t) !== controller) return;
        autoVoice.remember(voiceKey(t));
        Object.assign(t, result);
        if (live === t) {
          t.playback = stream.metrics;
          if (t.playback.underruns) console.warn('Stream underrun', t.uid, t.playback);
        }
        if (result.requestedSeed != null) {
          Object.defineProperty(t,'key',{value:key(t), configurable:true});
          if (preferences.seed === 'increment' && t.line === current && draft().seed === t.seed) {
            draft().seed = (t.seed + 1) >>> 0;
            $('seed').value = draft().seed;
          }
        }
        complete(t, null);
      })
      .catch((error) => {
        if (active.get(t) !== controller) return;
        t.error = error.message;
        complete(t, 'failed');
        notify(t.error);
      });
  }
  queueLabel();
  paintService();
}
function jobRow(t, info) {
  const row = el('div', 'take');
  const busy = ['waiting', 'running'].includes(t.job);
  const msg = { waiting: '排队中', running: encodingRefs.has(t) ? '预热中' : '生成中', cancelled: '已取消', failed: t.error || '未完成' };
  const act = button(busy ? '取消' : '重试', busy ? 'cancel' : 'retry', () => {
    if (busy) complete(t, 'cancelled');
    else if (t.model && t.model !== serviceState?.placement?.expert_format)
      notify('请先切回 ' + t.model + ' 模型');
    else if (!serviceState?.ready || $('generate').disabled) notify('请等引擎就绪后再重试');
    else {
      enqueue(t);
      refreshTask(t);
      pump();
    }
  });
  row.append(info);
  if (live === t && t.job === 'running') {
    row.track = el('div', 'wave growing');
    row.track.hidden = true;
    row.elapsed = el('small', 'duration');
    info.lastChild.append(row.track, row.elapsed);
  }
  info.lastChild.append(el('small', 'status ' + t.job, msg[t.job]), act);
  if (t.error && !busy) row.title = t.error;
  if (!busy) info.lastChild.append(ib('more', '更多操作', (e) => more(t, e.currentTarget)));
  return row;
}
function hasFilter() {
  return !!($('search').value.trim() || $('cast').value || +$('round').value);
}
function jumpToLatest() {
  if (!newest || !all.includes(newest)) {
    $('jump').hidden = true;
    return;
  }
  if (managing) manage(false);
  if (current !== newest.line) {
    current = newest.line;
    loadEditor();
  }
  scope = newest.scriptLine ? 2 : 1;
  filters();
  $('jump').hidden = true;
}
$('jump').onclick = jumpToLatest;

function stamp(t) {
  const d = new Date(t.time);
  const p = n => String(n).padStart(2,'0');
  return p(d.getMonth()+1)+'/'+p(d.getDate())+' '+p(d.getHours())+':'+p(d.getMinutes())+':'+p(d.getSeconds())+(t.n ? ' · 第'+t.n+'条' : '');
}
function counts(custom = ![1,3,5].includes(count)) {
  $('countUnit').hidden = $('customCount').hidden = !custom;
  $('counts').replaceChildren(
    ...[1, 3, 5].map((n) =>
      button(n + ' 条', !custom && count === n ? 'active' : '', () => {
        count = n;
        counts();
        paintService();
      }),
    ),
    button('自定义',custom?'active':'',()=>{
      count = +$('customCount').value;
      counts(true);
      $('customCount').focus();
      paintService();
    }),
  );
}
$('customCount').oninput = () => {
  if ($('customCount').value && $('customCount').validity.valid) {
    count = +$('customCount').value;
    paintService();
  }
};
function submit(items, copies, source = null) {
  if (!serviceState?.ready || $('generate').disabled) throw Error('请等引擎就绪后再生成');
  if (!source && !$('seed').reportValidity()) throw Error('请检查种子');
  const stay = (playing && !autoPlaying) || managing || hasFilter() || $('results').scrollTop > 0;
  const scriptMode = !source && !!items[0].scriptLine;
  const base = source || draft();
  const time = Date.now();
  const batch = [];
  const groups = new Map(lines.map((l) => [plain(l.takes[0]?.text || l.lastText || ''), l]));
  const prepared = items.map((item) => {
    if (!plain(item.text)) throw Error('请填写第 ' + (item.scriptLine || 1) + ' 句台词');
    const d = prepare({ ...base, ...item });
    if (item.role) d.actor = item.role;
    if (source?.model && source.model !== serviceState.placement?.expert_format)
      throw Error('请先切回 ' + source.model + ' 模型，或填回编辑器使用当前模型');
    if (source && source.transcripts?.some((s, i) => s !== d.transcripts[i]))
      throw Error('参考原话已修改，请填回编辑器后重新生成');
    return d;
  });
  if (autoPlaying) halt();
  let seed = source && preferences.seed !== 'fixed' ? crypto.getRandomValues(new Uint32Array(1))[0] : base.seed;
  let maxRound = 0;
  for (const [index, d] of prepared.entries()) {
    addActor(actorName({...d,scriptLine:items[index].scriptLine}));
    const p = plain(d.text);
    let target = groups.get(p);
    if (!target) {
      if (!line().takes.length && !line().lastText && !scriptMode) target = line();
      else {
        target = { id: lines.length + 1, draft: d, takes: [] };
        lines.push(target);
      }
      groups.set(p, target);
    }
    target.lastText = p;
    const round = Math.max(target.maxRound || 0, target.takes[0]?.round || 0) + 1;
    target.maxRound = round;
    maxRound = Math.max(maxRound, round);
    const takes = Array.from({ length: copies }, (_, i) => {
      const t = {
        ...snapshot(d),
        seed: seed++ >>> 0,
        seedStep: copies,
        ...(preferences.seed === 'fixed' && {fixedStart:base.seed}),
        line: target.id,
        round,
        n: i + 1,
        scriptLine: items[index].scriptLine,
        scriptTime: items[index].scriptLine ? (source?.scriptTime ?? source?.time ?? time) : undefined,
        uid: crypto.randomUUID(),
        time,
        transcripts: d.transcripts,
        refNames: d.refs.map(refName),
        model: serviceState.placement?.expert_format,
      };
      Object.defineProperty(t, 'key', { value: key(t), configurable: true });
      enqueue(t);
      return t;
    });
    target.takes.unshift(...takes);
    batch.push(...takes);
    if (!source && (!scriptMode || target.id !== current)) target.draft = { ...d, seed: seed >>> 0 };
    if (target.ready == null) indexLine(target);
  }
  if (!source && !scriptMode) current = batch[0].line;
  if (!source) {
    draft().seed = preferences.seed === 'random' ? crypto.getRandomValues(new Uint32Array(1))[0]
      : preferences.seed === 'fixed' ? base.seed : seed >>> 0;
    $('seed').value = draft().seed;
  }
  if (stay && matched === all) matched = all.slice();
  all.unshift(...batch);
  if (!stay && scope === 2 && !scriptMode && !source) {
    scope = 1;
    Array.from($('scope').children).forEach((e, i) => e.classList.toggle('active', i === scope));
  }
  newest = batch[0];
  const rounds = $('round');
  for (let r = +(rounds.options[1]?.value || 0) + 1; r <= maxRound; r++)
    rounds.add(new Option('第 ' + r + ' 轮', r), 1);
  if (stay) $('jump').hidden = false;
  else {
    $('jump').hidden = true;
    if (scriptMode || source) {
      scope = scriptMode || source?.scriptLine ? 2 : 1;
      Array.from($('scope').children).forEach((e, i) => e.classList.toggle('active', i === scope));
    }
    expanded.clear();
    expanded.add(newest.line);
    showTakes(false);
  }
  showBook();
  persist(batch);
  if (live && !live.job && preferences.stream) stopLive();
  previewAfter = preferences.autoplay && !preferences.stream ? batch[0] : null;
  if (
    !pendingStream &&
    preferences.stream &&
    !playing &&
    !stream.playing &&
    !active.size &&
    pending.values().next().value === batch[0] &&
    $('quick-play').paused
  ) {
    pendingStream = true;
    stopLive();
    live = batch[0];
    livePeaks = new LivePeaks();
    stream
      .begin(44100)
      .catch(() => {
        stopLive();
        notify('播放不可用，生成完成后可试听');
      })
      .finally(() => {
        pendingStream = false;
        pump();
      });
  } else pump();
  $('version').textContent = '已提交 ' + batch.length + ' 条';
}

$('generate').onclick = () => {
  if (serviceState?.setup) return setupDialog.showModal();
  update();
  try {
    if (!$('customCount').hidden && !$('customCount').reportValidity()) return;
    submit([draft()], count);
  } catch (e) {
    notify(e.message);
  }
};

const syncEngine = production({
  importDialogue(text) {
    if ($('booksTab').disabled) return notify('正在加载批量配音');
    $('booksTab').click();
    project.importDialogue(text);
  },
  state: () => serviceState,
  draft, selectedRefs,
  notify,
  preferences,
  async save(values) {
    if (serviceState?.idle_control && (serviceState.residency?.idle_s == null) !== values.resident) {
      const response = await fetch('/preview/residency', {
        method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({resident:values.resident}),
      });
      if (!response.ok) throw Error('显存策略切换失败');
      await status();
    }
    const {autoplay, batchListen, refSeconds, ...shared} = values;
    await referenceAPI({action:'preferences', values:shared}, lang);
    await remember({autoplay,batchListen,refSeconds});
    $('bAuto').checked = batchListen;
    engine.seconds = refSeconds;
    if (values.warm !== preferences.warm || refSeconds !== preferences.refSeconds) {
      autoVoice.reset(values.warm);
      selectVoiceWarmup();
    }
    if (values.copies !== preferences.copies) count = values.copies;
    Object.assign(preferences, values);
    counts();
    shelf.translate();
    paintService();
  },
  busy: () => bookBusy || pending.size || active.size || voiceWarming || resizing,
  pause: () => { autoVoice.reset(); voiceWarming = true; paintService(); },
  async reset() {
    await status();
    voiceWarming = false;
    selectVoiceWarmup();
    paintService();
  },
});
function insert(tag) {
  const script = $(inBook() ? 'bText' : 'text');
  if (script.disabled || !script.getClientRects().length) return notify('请先选中可编辑的台词');
  const a = script.selectionStart,
    b = script.selectionEnd;
  const partial = a === b && script.value.slice(0, a).match(/(\[|<)[^\[\]<>\n]*$/)?.[1] === tag[0];
  const edit =
    tag.startsWith('[') && !partial
      ? directionEdit(script.value, a, b, tag.slice(1, -1))
      : cueEdit(script.value, a, b, tag);
  applyCue(script, edit);
}
const refPalette = cuePalette($('refpanel'), null, notify, {
  db: refDB,
  filter: (value) => shelf.filterTag(value),
  changed: (updates, full) => {
    if (full) for (const [id, opt] of refDB) if (!updates[id] && opt.dataset.tags) opt.dataset.tags = '';
    for (const [id, tags] of Object.entries(updates)) {
      const opt = refDB.get(id);
      if (opt) opt.dataset.tags = tags;
    }
    shelf.render();
  },
});
const palette = cuePalette($('moods'), insert, notify);
cueEditor(script, $('completion'), $('eg'), lang, palette, insert);
cueEditor($('bText'), $('bSuggest'), null, lang, palette);
script.addEventListener('input', update);
document.addEventListener('keydown', (e) => {
  if (!$('options').hidden || document.querySelector('dialog[open]')) return;
  if (e.isComposing || e.defaultPrevented || presetForm.inert) return;
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase()==='z' &&
      !e.target.closest('textarea,input,[contenteditable]')) {
    const key = selectionKey();
    const index = undoRefs.findLastIndex(op=>op.deletion ? !editingPreset && !inBook() : !library && op.key===key);
    if (index < 0) return;
    e.preventDefault();
    const [op] = undoRefs.splice(index,1);
    if (op.deletion) return $('undo').click();
    if (op.refs.some(id=>!refDB.has(id))) return notify('原参考已删除，无法恢复');
    if (!inBook() && !editingPreset) {
      draft().sampling = op.sampling;
      showSampling(op.sampling);
    }
    changeRefs(op.refs,{id:op.preset,sampling:op.sampling,inherit:op.inherit},false);
    return;
  }
  if (editingPreset) {
    if (e.key==='Escape' && !document.querySelector(':popover-open')) finishPreset();
    return;
  }
  if (document.body.classList.contains('inBook')) {
    if (e.key === 'Escape') project.close();
    return;
  }
  if (!library && (e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    $('generate').click();
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    $('search').focus();
    $('search').select();
  }
  if (e.key === 'Escape') {
    halt();
    stopLive();
  }
});

function selectionStatus() {
  const n = selected.size;
  $('pickedCount').textContent = '已勾选 ' + n + ' 条';
  $('checkAll').checked = n > 0 && n === matched.filter((t) => !t.job).length;
  $('checkAll').indeterminate = n > 0 && n < matched.length;
  $('mergeAudio').disabled = n < 2;
  $('pack').disabled = $('remove').disabled = !n;
}
function manage(on) {
  managing = on;
  selected.clear();
  $('bulk').hidden = !on;
  $('manage').textContent = on ? '完成' : '批量管理';
  selectionStatus();
}
const project = books({
  defaults:()=>preferences.copies,
  syncRefs(ids) {
    if(inBook() && !editingPreset) document.querySelectorAll('.clip-row').forEach(el=>sync(el,ids));
  },
  advanceSeed(size) {
    if(preferences.seed==='fixed') return;
    draft().seed = preferences.seed==='random' ? crypto.getRandomValues(new Uint32Array(1))[0] : (draft().seed+size)>>>0;
    $('seed').value=draft().seed;
  },
  takeInfo, referenceLabels,
  draft, refDB, bank, label:clipLabel, encode:readWav, state:()=>serviceState,
  begin(){
    if (!serviceState?.ready || voiceWarming || pending.size || active.size || resizing || batchLanes)
      throw Error('请等待引擎空闲');
    bookBusy = true;
    autoVoice.interrupt();
    paintService();
  },
  async resize(batch){
    if (!serviceState.workspace?.elastic) return serviceState.lanes;
    try {
      const p=await configure({batch});
      return Math.max(1,p.placement.sessions-p.retired);
    } catch(e){
      notify(e.message);
      return 1;
    }
  },
  allowSeedRetry,
  streamEnabled:()=>preferences.stream,
  async generate(data,onChunk,step){
    const task=prepare({...draft(),...data});
    task.speakers=data.speakers;
    task.live = !!onChunk;
    task.seedStep = step;
    task.retrySilent = data.retrySilent !== false && allowSeedRetry();
    const result=await engine.run(task, new AbortController().signal,onChunk);
    if (!task.speakers) autoVoice.remember(voiceKey(task));
    return {...result, metadata:{...(result.requestedSeed != null && {requestedSeed:result.requestedSeed, seed:result.seed}),sampling:task.sampling,transcripts:task.transcripts,
      refNames:task.refs.map(refName),model:serviceState.placement?.expert_format,time:Date.now()}};
  },
  end(){bookBusy=false;paintService();status();},
});
$('booksTab').onclick=()=>{
  halt();stopLive();
  document.body.classList.remove('library');
  document.body.classList.add('inBook');
  $('books').hidden=false;
  for(const name of ['studio','savedTab','booksTab'])$(name).classList.toggle('active',name==='booksTab');
  project.open();
  document.querySelectorAll('.clip-row').forEach(sync);
};
function page(fav) {
  project.close();
  document.body.classList.remove('inBook');
  $('books').hidden=true;

  document.querySelectorAll('.clip-row').forEach(sync);
  $('booksTab').classList.remove('active');
  halt();
  library = fav;
  document.body.classList.toggle('library', fav);
  $('studio').classList.toggle('active', !fav);
  $('savedTab').classList.toggle('active', fav);
  $('recordsTitle').textContent = fav ? '收藏的配音' : '生成记录';
  manage(fav);
  filters();
}
$('studio').onclick = () => page(false);
$('savedTab').onclick = () => page(true);
$('manage').onclick = () => {
  manage(!managing);
  showTakes();
};
$('checkAll').onchange = () => {
  selected.clear();
  if ($('checkAll').checked) for (const t of matched) if (!t.job) selected.add(t);
  results.each((n, t) => {
    if (n.box) n.box.checked = selected.has(t);
  });
  selectionStatus();
};
let menuAnchor, menuEvents;
function closeMenu(focus = false) {
  if (!menuAnchor) return;
  menuEvents.abort();
  $('options').hidden = true;
  menuAnchor.setAttribute('aria-expanded', 'false');
  if (focus) menuAnchor.focus({ preventScroll: true });
  menuAnchor = null;
}
function showMenu(anchor, caption, fill, restoreItem, remove, deleteItem, take) {
  const same = menuAnchor === anchor;
  closeMenu();
  if (same) return;
  menuAnchor = anchor;
  anchor.setAttribute('aria-expanded', 'true');
  const d = $('options'),
    r = anchor.getBoundingClientRect();
  $('which').hidden = !caption;
  $('which').textContent = caption;
  $('fill').textContent = fill;
  $('trash').textContent = remove;
  $('fill').onclick = () => {
    closeMenu(true);
    restoreItem();
  };
  const retryCount = count;
  $('again').replaceChildren(
    take?.scriptLine ? '只重做第 ' + take.scriptLine + ' 句 · 再试 ' : '沿用原参数再试 ',
    el('span', 'retryCount', String(retryCount)), ' 条',
  );
  $('again').title = preferences.seed === 'fixed' ? '从这条录音的原种子开始，按设置条数生成' : '条数跟随配音区的「一次生成」，沿用原参考和采样参数，换一组种子';
  $('again').hidden = !take;
  $('again').onclick = () => {
    closeMenu();
    if (library) page(false);
    if (!$('customCount').hidden && !$('customCount').reportValidity()) return;
    try {
      submit([{ ...take, role: take.actor }], retryCount, take);
    } catch (e) {
      notify(e.message);
    }
  };
  $('trash').onclick = () => {
    closeMenu(true);
    deleteItem();
  };
  d.hidden = false;
  const w = d.offsetWidth,
    h = d.offsetHeight;
  d.style.left = Math.max(8, Math.min(innerWidth - w - 8, r.right - w)) + 'px';
  d.style.top = Math.max(8, r.bottom + h + 12 > innerHeight ? r.top - h - 4 : r.bottom + 4) + 'px';
  menuEvents = new AbortController();
  const opts = { capture: true, signal: menuEvents.signal };
  const dismiss = () => closeMenu();
  document.addEventListener(
    'pointerdown',
    (e) => {
      if (!anchor.contains(e.target) && !d.contains(e.target)) dismiss();
    },
    opts,
  );
  document.addEventListener('scroll', dismiss, opts);
  window.addEventListener('resize', dismiss, opts);
  document.addEventListener(
    'keydown',
    (e) => {
      if (e.key === 'Tab') {
        closeMenu(true);
        return;
      }
      if (!['Escape', 'ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) return;
      e.stopPropagation();
      e.preventDefault();
      if (e.key === 'Escape') return closeMenu(true);
      const buttons = [...d.querySelectorAll('button:not([hidden])')];
      const offset = buttons.indexOf(document.activeElement) + (e.key === 'ArrowDown' ? 1 : -1);
      const index =
        e.key === 'Home'
          ? 0
          : e.key === 'End'
            ? buttons.length - 1
            : (offset + buttons.length) % buttons.length;
      buttons[index].focus({ preventScroll: true });
    },
    opts,
  );
  $('fill').focus({ preventScroll: true });
}
function lineMenu(id, anchor) {
  const items = lines[id - 1].takes,
    t = items[0];
  showMenu(
    anchor,
    '',
    '填回最新一条',
    () => {
      current = id;
      line().draft = snapshot(t);
      loadEditor();
      script.focus();
      notify('已填入最新一条的台词、参考和种子');
    },
    '删除整句（' + items.length + ' 条）',
    () => confirmRemoval(items.slice(), false, true),
  );
}
function more(t, anchor) {
  showMenu(
    anchor,
    '种子 ' +
      t.seed +
      (t.sampling
        ? ' · 温度 ' + t.sampling.temperature + ' · P ' + t.sampling.top_p + ' · K ' + t.sampling.top_k
        : ' · 默认采样'),
    '填回编辑器',
    () => {
      if (library) page(false);
      restore(t);
    },
    '删除这条录音',
    () => confirmRemoval([t], false),
    t,
  );
}
let removed = [];
function confirmRemoval(items, clean, whole = false) {
  if (!whole) items = items.filter((t) => !active.has(t) && !pending.has(t));
  if (!items.length) return notify('没有可清理的记录');
  const dialog = $('confirmDelete'),
    special = items.filter((t) => t.star).length;
  $('question').textContent = (clean ? '清理' : '删除') + ' ' + items.length + ' 条生成记录？';
  $('details').textContent = clean
    ? '范围为当前筛选结果，包含折叠的台词。保留所有收藏。'
    : '其中收藏 ' + special + ' 条。删除后也会从生成记录中移除。';
  if (whole) {
    const running = items.filter((t) => active.has(t) || pending.has(t)).length;
    $('question').textContent = '删除整句的 ' + items.length + ' 条记录？';
    $('details').textContent =
      '「' +
      plain(items[0].text) +
      '」的所有轮次和角色，包括筛选外的记录。含 ' +
      special +
      ' 条收藏。' +
      (running ? '将取消 ' + running + ' 个未完成任务。撤销后可重试。' : '');
  }
  $('commitDelete').onclick = () => {
    dialog.close();
    const gone = new Set(items);
    if (gone.has(playing)) halt();
    for (const t of items) unfinished.delete(t);
    if (whole) dropTasks(items);
    queueLabel();
    if (gone.has(newest)) {
      $('jump').hidden = true;
      newest = null;
    }
    removed = items;
    for (const id of new Set(items.map((t) => t.line))) {
      const l = lines[id - 1];
      l.maxRound = Math.max(l.maxRound || 0, l.takes[0].round);
      l.lastText = plain(l.takes[0].text);
      l.takes = l.takes.filter((t) => !gone.has(t));
      indexLine(l);
    }
    all = all.filter((t) => !gone.has(t));
    selected.clear();
    showBook();
    showTakes(true);
    persist(items, true);
    const old = undoRefs.findIndex(op=>op.deletion);
    if (old>=0) undoRefs.splice(old,1);
    undoRefs.push({deletion:true});
    $('undo').hidden = false;
    notify('已删除 ' + items.length + ' 条 · 刷新前可撤销本次删除');
  };
  dialog.showModal();
}
$('cancelDelete').onclick = () => $('confirmDelete').close();
$('cleanup').onclick = () =>
  confirmRemoval(
    matched.filter((t) => !t.star),
    true,
  );
$('remove').onclick = () => confirmRemoval([...selected], false);
$('undo').onclick = () => {
  const old = undoRefs.findIndex(op=>op.deletion);
  if (old>=0) undoRefs.splice(old,1);
  for (const t of removed) {
    lines[t.line - 1].takes.push(t);
    if (t.job) unfinished.add(t);
  }
  queueLabel();
  persist(removed);
  removed = [];
  indexAll();
  $('undo').hidden = true;
  selected.clear();
  showBook();
  filters();
};

async function archive(items) {
  const enc = new TextEncoder(),
    parts = [],
    dirs = [],
    manifest = [];
  let offset = 0;
  const table = Uint32Array.from({ length: 256 }, (_, i) => {
    for (let k = 0; k < 8; k++) i = (i >>> 1) ^ (i & 1 ? 0xedb88320 : 0);
    return i;
  });
  function payload(bytes) {
    let c = -1;
    for (const v of bytes) c = table[(c ^ v) & 255] ^ (c >>> 8);
    return { blob: new Blob([bytes]), crc: ~c };
  }
  function add(name, { blob, crc }) {
    const filename = enc.encode(name),
      head = new Uint8Array(30),
      dir = new Uint8Array(46);
    const h = new DataView(head.buffer),
      c = new DataView(dir.buffer);
    h.setUint32(0, 0x04034b50, true);
    h.setUint16(4, 20, true);
    h.setUint16(12, 33, true);
    h.setUint32(14, crc, true);
    h.setUint32(18, blob.size, true);
    h.setUint32(22, blob.size, true);
    h.setUint16(26, filename.length, true);
    c.setUint32(0, 0x02014b50, true);
    c.setUint16(4, 20, true);
    dir.set(head.subarray(4), 6);
    c.setUint32(42, offset, true);
    parts.push(head, filename, blob);
    dirs.push(dir, filename);
    offset += 30 + filename.length + blob.size;
  }
  for (let i = 0; i < items.length; i++) {
    const t = items[i],
      file =
        (t.scriptLine ? pad(t.scriptLine) + '-' : '') +
        pad(t.line) +
        '-' +
        t.round +
        variant(t) +
        '-' +
        t.seed +
        '.wav';
    add(file, payload(new Uint8Array(await t.audio.arrayBuffer())));
    if (items.length >= 65535 || offset > 4200000000) throw Error('请分批导出');
    manifest.push({
      file,
      actor: actorName(t),
      text: t.text,
      seed: t.seed,
      round: t.round,
      variant: variant(t),
      references: t.refNames || t.refs.map(refName),
      sampling: t.sampling,
      model: t.model,
      scriptLine: t.scriptLine,
      scriptTime: t.scriptTime,
    });
    if (i % 8 === 0) await new Promise((r) => setTimeout(r, 0));
  }
  add('takes.json', payload(enc.encode(JSON.stringify(manifest, null, 2))));
  const end = new DataView(new ArrayBuffer(22)),
    dir = new Blob(dirs);
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, items.length + 1, true);
  end.setUint16(10, items.length + 1, true);
  end.setUint32(12, dir.size, true);
  end.setUint32(16, offset, true);
  return new Blob([...parts, dir, end], { type: 'application/zip' });
}
function exportOrder() {
  const records = matched.filter((t) => selected.has(t));
  if (records.every((t) => t.scriptLine)) records.sort(scriptOrder);
  return records;
}
$('mergeAudio').onclick = async (e) => {
  const b = e.currentTarget;
  if (b.disabled) return;
  const records = exportOrder();
  b.disabled = true;
  try {
    const seen = new Set(),
      chunks = [];
    let count = 0,
      rate;
    for (const t of records) {
      if (t.scriptLine) {
        const id = (t.scriptTime ?? t.time) + '/' + t.scriptLine;
        if (seen.has(id)) throw Error('第 ' + t.scriptLine + ' 句选了多个版本，请只选一个');
        seen.add(id);
      }
      const layout = await pcmLayout(t.audio);
      if (!layout || layout.channels !== 1 || (rate && rate !== layout.rate))
        throw Error('音频格式不一致，请分批合并');
      rate = layout.rate;
      count += layout.count;
      if (count * 2 > 0xffffffff - 36) throw Error('超过 WAV 长度限制，请分批合并');
      chunks.push(t.audio.slice(layout.offset, layout.offset + 2 * layout.count));
    }
    save(new Blob([wavHeader(count, rate), ...chunks], { type: 'audio/wav' }), 'Drama3-合并.wav');
  } catch (err) {
    notify(err.message);
  } finally {
    selectionStatus();
  }
};
$('pack').onclick = async () => {
  const b = $('pack');
  if (b.classList.contains('busy')) return;
  b.classList.add('busy');
  try {
    const records = exportOrder();
    const payload = await archive(records),
      a = el('a');
    a.href = URL.createObjectURL(payload);
    a.download = 'fd3-takes.zip';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  } catch {
    notify('导出失败，请分批重试');
  } finally {
    b.classList.remove('busy');
  }
};

async function init() {
  const loading = windowPrefs({}).catch(() => ({}));
  loading.then(({theme}) => {
    if (theme && !themeChanged) {
      cache({theme});
      document.body.classList.toggle('dark', theme === 'dark');
      themeIcon();
    }
  });
  const [prefs,catalog,folders,presets] = await Promise.all([
    ...['preferences','catalog','folder_aliases','presets'].map(action =>
      referenceAPI({action},lang).catch(e=>{notify(e.message);return {}})),
    status(),
  ]);
  Object.assign(preferences,prefs.values);
  count = preferences.copies;
  autoVoice.reset(preferences.warm);
  const ui = await loading;
  const seconds = Number(ui.refSeconds ?? cached('refSeconds'));
  engine.seconds = preferences.refSeconds = seconds >= 1 && seconds <= 8.9 ? seconds : 8;
  preferences.autoplay = preferences.stream || (ui.autoplay ?? (cached('autoplay') !== 'false'));
  $('bAuto').checked = preferences.batchListen = ui.batchListen ?? (cached('batchListen') !== 'false');
  if (prefs.values?.stream == null) preferences.stream = preferences.autoplay;
  cache({autoplay:preferences.autoplay,batchListen:preferences.batchListen,refSeconds:preferences.refSeconds});
  $('bAuto').addEventListener('change', () => {
    preferences.batchListen = $('bAuto').checked;
    remember({batchListen:preferences.batchListen});
  });
  shelf.setPaused(catalog.paused);
  shelf.setAliases(folders.aliases || {});
  for (const item of catalog.items || []) addRef(item);
  for (const p of presets.items || []) bank.set(p.id,p);
  shelf.translate();
  await Promise.all([refPalette.load(), palette.load()]).catch((e) => notify(e.message));
  try {
    storage = await openHistory();
    loadTakes(storage.records);
    storage.records = null;
    $('saveState').textContent = '本地记录';
    $('saveState').title = '生成记录保存在此浏览器的当前地址，端口变化后请从旧地址导出';
  } catch (e) {
    console.error(e);
    $('saveState').classList.add('error');
    $('saveState').textContent = '仅本页保留';
  }
  for (const t of all) {
    addActor(actorName(t));
    if (t.job) unfinished.add(t);
  }
  queueLabel();
  counts();
  showBook();
  loadEditor();
  filters();
  workspaceLoaded = true;
  $('booksTab').disabled = $('presetsBtn').disabled = false;
  paintService();
}
init();

const explanations = {
  studio:'返回单句配音，批量任务继续运行',booksTab:'导入文稿、分配角色并按顺序试听',savedTab:'只查看收藏的配音，可批量下载',
  engineSettings:'设置生成数量、种子、预热、参考转写和下载文件名',theme:'切换深色或浅色外观',
  'pick-folder':'导入整个目录的录音和同名文本，可在下方按目录筛选',fileBtn:'导入单条录音，保存后归入未归类',
  'pick-notes':'先选 JSONL 对照表，再上传录音目录，自动匹配每条原话','stars-only':'切换全部参考和收藏的参考，保留搜索条件',
  'stop-folder':'导完当前文件后停止所有待导入批次，保留已导入的录音',detectRoles:'将编辑框中的多角色台词带入批量配音预览',
  addLine:'清空编辑框，保留之前的生成记录',saveMix:'保存当前组合，下次选择首条参考时一起载入',
  clearVoice:'移除当前配音的参考，保留原始录音',savePreset:'保存当前的参考组合，可选择一起保存采样参数',
  random:'换一个随机种子',generate:'用当前台词和声音生成所选条数，结果显示在下方',
  resume:'重新提交未完成的配音',jump:'滚动到最新结果',scriptOrder:'按剧本中台词出现的顺序整理勾选的录音',
  mergeAudio:'把勾选的录音按顺序合为一个 WAV 文件',pack:'把勾选的录音分别打包为 ZIP',remove:'删除勾选的生成记录',undo:'撤销上一次删除',
  cleanup:'清理未收藏的生成记录',manage:'切换批量勾选模式，下载或删除多条生成记录',
  bNew:'选择文件或粘贴台词，新建独立配音项目',bChoose:'打开文稿、表格或字幕，自动识别格式并预览',
  bParse:'按当前分段方式和字段映射重新解析',bCreate:'将预览中的所有台词保存到本地，再分配角色声音',
  bVoices:'按角色分配声音，选择是否覆盖逐句设置',bSaveCast:'保存角色声音和覆盖选择，用于后续生成',
  bExport:'导出已选录音、合并音频与字幕，跳过未生成的句子',bDownload:'下载 ZIP，句间停顿会计入合并音频和字幕时间',
  bClear:'将当前句切换为默认音色',
  bPrev:'转到筛选结果的上一句，未保存修改临时保留',bNext:'转到筛选结果的下一句，未保存修改临时保留',
  bEdit:'保存当前句修改，原录音保留为修改前版本',bOne:'只生成当前句，条数由左侧数量决定',
  bListen:'从当前句开始按顺序播放已选录音',
  bAuto:'批量完成后按台词顺序连听本次生成的录音，每句听第一条',
  bRun:'按选定范围生成，每句取所选条数。暂停后可继续',bPause:'本轮生成完成后暂停，保留进度',bCancel:'结束本次队列，保留已完成的录音',
  fill:'将这条录音的台词和设置填回编辑器',again:'用这条录音的原设置重新生成',trash:'删除这条录音',unstarAll:'取消这组录音的收藏',
  folderModels:'打开存放模型的本地目录',scanModels:'重新检查模型目录里可用的模型',savePrefs:'保存偏好和当前配音采样参数，模型切换需另点重新加载引擎',
  'update-clip':'保存这条参考的原话、标签和备注，标签用于搜索和筛选','use-clip':'选中两条以上时只追加，保留已有组合','append-clip':'把这条录音加到当前参考组合',
  singleAsr:'识别这条参考录音中的原话，完成后可校对',
  transcribe:'自动识别上传录音的原话',saveClip:'把录音和原话保存到本地参考列表',
  warmMode:'智能模式在空闲时准备最近选过的参考。只预热当前参考会取消上一个选择的预热。',
  seedPolicy:'一次生成多条时种子依次递增，这里决定下一次从哪个种子开始',customCount:'每次生成 1 到 20 条，共用当前参考，种子依次递增',
  bFmt:'自动识别或手动指定文件格式',directory:'按录音所在目录筛选，单独上传的录音在未归类中',
  audioKey:'标注文件每行中存放音频路径的字段名',textKey:'标注文件每行中存放录音原话的字段名',
  positions:'一次推理能容纳的提示、参考和生成音频的总位置数，长稿会分段'
};
for(const [id, help] of Object.entries(explanations)) {
  const el = $(id);
  if(el) el.title=help;
}
// Delegation also covers virtual rows and lazily created menus.
function explainControl(e) {
  const b=e.target.closest('button,summary,select,input[type=checkbox]');
  if(!b) return;
  if (b.title) return;
  const text = b.textContent.trim();
  const help = {
    '添加标签':'创建新标签，保存后在对应分组显示','管理标签':b.closest('#refpanel')?'整理参考音频的分类标签，用于搜索和筛选':'管理可插入台词的语气、动作和局部效果',
    '保存':'保存本窗口的修改','关闭':'关闭当前窗口','取消':'放弃本次操作并返回','删除':'删除当前选项','编辑':'修改当前选项的名称或内容',
    '生成与播放':'设置试听、生成条数、种子和采样参数','推理引擎':'管理显存、预热、并行和模型','参考与导出':'设置自动转写、标注匹配与下载文件名',
    '重新加载引擎':'重新加载所选模型并应用显存、并行与上下文设置','只看本句':'只显示当前台词的生成结果','按台词分组':'把相同台词的多次生成放在一起',
    '自定义':'输入每次生成的条数，范围 1 到 20','☆ 选用':'将这条设为本句的连听和导出录音','★ 已选':'连听和导出使用这条录音','下载':'下载这一条 WAV 文件',
    '▶ 试听':'只播放这一条录音','恢复默认':'恢复内置分组和标签，保存后生效'
  };
  b.title=help[text] || (b.closest('#counts')?'用相同台词一次生成 '+text+'，每条种子递增':
    b.closest('#bOptions')?'为当前角色选择这条参考':
    b.closest('#bList')?'切到这句台词，查看录音并编辑':
    b.closest('#moods')?'在当前台词中插入「'+text+'」':
    b.matches('summary')?'展开或收起'+text:
    b.matches('.fold')?'展开或收起这句台词的全部录音':
    b.getAttribute('aria-label') || (b.matches('select')?'选择'+(b.closest('label')?.firstChild.textContent || '选项'):text));
}
document.addEventListener('pointerover',explainControl);
document.addEventListener('focusin',explainControl);
