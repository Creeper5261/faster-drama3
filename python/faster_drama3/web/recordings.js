import { library, audition, sourceDigest } from './studio.js';
import { decodeMono } from './workbench.js';
import { wavFile, pcmLayout, floats } from './wav.js';

// Never hand an hour-long recording to decodeAudioData. Read a bounded
// PCM prefix, or check compressed media duration before decoding.
export async function importSource(file, seconds) {
  const layout = await pcmLayout(file);
  if (layout && layout.count > 30 * layout.rate) {
    const {offset,channels,rate} = layout;
    if (rate > 192000 || channels > 8) throw Error('请先转换为普通单声道或立体声 WAV');
    const end = offset + Math.floor(rate * seconds) * channels * 2;
    const samples = floats(await file.slice(offset,end).arrayBuffer(),channels);
    return wavFile(samples,rate);
  }
  if (!layout) {
    const a = new Audio();
    const url = URL.createObjectURL(file);
    try {
      await new Promise((resolve,reject) => {
        const timer = setTimeout(() => reject(Error('读取音频时长超时')), 5000);
        a.onloadedmetadata = () => {clearTimeout(timer); resolve();};
        a.onerror = () => {clearTimeout(timer); reject(Error('无法读取音频时长，请转换为 WAV'));};
        a.preload = 'metadata';
        a.src = url;
      });
      if (!Number.isFinite(a.duration) || a.duration > 30)
        throw Error('超过 30 秒请先转为 16 位 PCM WAV，可自动截取开头');
    } finally { URL.revokeObjectURL(url); }
  }
  return file;
}

export function folderEntries(files) {
  const audio = [],
    notes = new Map();
  for (const file of files) {
    const path = file.webkitRelativePath || file.name;
    const name = path.replace(/\.[^./]+$/, '');
    if (/\.(txt|lab)$/i.test(path)) notes.set(name, file);
    if (/\.(wav|flac|mp3|m4a|ogg|opus|aac|webm)$/i.test(path)) audio.push({ name, file });
  }
  return audio.map((entry) => ({ ...entry, note: notes.get(entry.name) }));
}

export function annotations(source, {audioKey = 'audio', textKey = 'text'} = {}) {
  const notes = new Map();
  for (const line of source.split(/\r?\n/)) {
    if (!line.trim()) continue;
    const { [audioKey]: audio, [textKey]: text } = JSON.parse(line);
    if (typeof audio !== 'string' || typeof text !== 'string' || !text.trim()) continue;
    const key = audio.replaceAll('\\', '/').replace(/\.[^./]+$/, '');
    if (notes.has(key) && notes.get(key) !== text.trim()) throw new Error('duplicate');
    notes.set(key, text.trim());
  }
  return notes;
}

export function matchNotes(notes, entries, mode = 'path') {
  if (mode === 'stem') {
    const index = new Map(), result = new Map();
    for (const [path,text] of notes) {
      const stem = path.split('/').pop();
      index.set(stem, index.has(stem) ? null : text);
    }
    const seen = new Map();
    for (const {name} of entries) {
      const stem = name.split('/').pop();
      if (!index.get(stem)) continue;
      if (seen.has(stem)) result.delete(seen.get(stem));
      else result.set(name, index.get(stem));
      seen.set(stem,name);
    }
    return result;
  }
  const names = new Set(entries.map((e) => e.name)),
    result = new Map();
  for (const [path, text] of notes) {
    const parts = path.split('/');
    for (let i = 0; i < parts.length - 1; i++) {
      const name = parts.slice(i).join('/');
      if (!names.has(name)) continue;
      result.set(name, result.has(name) ? null : text);
      break;
    }
  }
  return result;
}

export function directoryOf({ name = '' }) {
  return name.includes('/') ? name.slice(0, name.lastIndexOf('/')) : '未归类';
}
const aliases = new Map();
export function folderName(data) {
  const path = directoryOf(data);
  return data.name.includes('/') ? aliases.get(path) || path : path;
}
export function clipLabel(data) {
  const words = data.transcript?.replace(/^\s*<\|speaker:\d+\|>\s*/, '').trim() || data.filename || data.name.split('/').pop();
  return folderName(data) + ' · ' + words;
}

export function parseCue(text) {
  const [, role, mood, words] = text
    .trim()
    .match(/^(?:<\|speaker:([0-9]|1[0-5])\|>\s*)?(?:\[([^\[\]\n]+)\]\s*)?([\s\S]*)$/);
  return { role: role || '0', mood: mood || '', words };
}

export function cue(role, mood) {
  return '<|speaker:' + role + '|>' + (mood ? ' [' + mood + ']' : '') + ' ';
}

export function recordings($, t, hooks) {
  const pick = $('pick-folder'),
    folder = $('folder'),
    stop = $('stop-folder');
  const progress = $('import-progress'),
    skipped = $('skipped'),
    list = $('clip-list');
  const player = $('quick-play'),
    panel = $('inspect'),
    message = $('clip-status');
  const role = $('role'),
    mood = $('mood'),
    words = $('words'),
    search = $('find-clip');
  const options = () => hooks.db ? [...hooks.db.values()] : [...$('favorites').children];
  let active, stopped, pending, original;
  if (role) for (let i = 0; i < 16; i++) role.add(new Option(String(i), String(i)));

  let notes = new Map(),
    timer;
  $('pick-notes').onclick = () => $('notes').click();
  $('notes').onchange = async () => {
    const file = $('notes').files[0];
    if (!file) return;
    $('notes').value = '';
    try {
      if (file.size > 64 * 1024 * 1024) throw new Error();
      notes = annotations(await file.text(), hooks.preferences?.());
      if (!notes.size) throw new Error();
      $('notes-status').textContent = notes.size + t(' labels · choose folder', ' 条标注，再选文件夹');
    } catch {
      notes.clear();
      $('notes-status').textContent = t(
        'Expected JSONL with audio and text',
        '请检查 JSONL 字段与设置是否一致（最多 64 MiB）',
      );
    }
  };
  const pause = $('pause-asr');
  let paused = false, revision = 0;
  pause.onclick = async () => {
    pause.disabled = true;
    revision++;
    try {
      const state = await library({action:'transcription', paused:!paused}, t);
      paused = state.paused;
      render();
    } catch (err) {
      $('queue-info').textContent = err.message;
    } finally {
      revision++;
      pause.disabled = false;
    }
  };
  async function refresh() {
    const version = revision;
    clearTimeout(timer);
    timer = null;
    try {
      const byID = hooks.db || new Map(options().map(o => [o.value.slice(1),o]));
      const ids = [];
      for (const [id,opt] of byID) if (!opt.dataset.transcript && !opt.dataset.failed) ids.push(id);
      const items = [];
      for (let i=0;i<ids.length;i+=500) {
        const batch = await library({action:'progress',ids:ids.slice(i,i+500)}, t);
        if (version === revision && !pause.disabled && paused !== !!batch.paused) {
          paused = !!batch.paused;
          render();
        }
        items.push(...batch.items);
      }
      if (!items.length && ids.length) {
        if (!timer && hooks.asr() && (hooks.preferences?.().asr!==false || panel.open)) timer=setTimeout(refresh,1800);
        return;
      }
      for (const item of items) {
        const opt = byID.get(item.id);
        if (!opt || opt.dataset.transcript) continue;
        opt.dataset.failed = item.failed ? '1' : '';
        if (item.transcript) {
          opt.dataset.transcript = item.transcript;
          hooks.describe(opt, Number(opt.dataset.extra));
          if (active === opt && !original && !words.value && !panel.hidden) {
            original = words.value = item.transcript;
            message.textContent = '';
          }
        }
      }
      render();
    } catch (err) {
      message.textContent = err.message;
      timer = setTimeout(refresh, 5000);
    }
  }
  const tags = $('clip-tags'),
    note = $('clip-note'),
    stars = $('stars-only');
  const cache = new WeakMap();
  let starredOnly = false,
    visible = [],
    frame = 0,
    start = -1;
  const height = 54;
  const space = document.createElement('div');
  space.className = 'clip-space';
  const empty = document.createElement('small');
  list.append(space, empty);

  function info(opt) {
    const data = opt.dataset,
      previous = cache.get(opt);
    if (
      previous &&
      previous.raw === data.transcript && previous.folder === folderName(data) &&
      previous.tags === data.tags &&
      previous.note === data.note
    )
      return previous;
    const { words, mood } = parseCue(data.transcript);
    const label = hooks.use ? clipLabel(data) : [data.filename || data.name, mood, data.tags].filter(Boolean).join(' · ');
    const key = [folderName(data), data.name, data.filename, data.transcript, data.tags, data.note].join(' ').toLowerCase();
    const result = {
      words,
      label,
      key,
      folder: folderName(data), raw: data.transcript,
      tags: data.tags,
      note: data.note,
      parts: data.tags.split(/[,，;；、\s]+/).filter(Boolean),
    };
    cache.set(opt, result);
    return result;
  }
  function paintStar(button, opt) {
    const on = !!opt.dataset.starred;
    button.setAttribute('aria-pressed', String(on));
    button.title = button.ariaLabel = on ? t('Remove favorite', '取消收藏') : t('Favorite', '收藏参考');
  }
  async function favorite(opt, button) {
    button.disabled = true;
    try {
      const starred = !opt.dataset.starred;
      await library({ action: 'metadata', id: opt.value.slice(1), starred }, t);
      opt.dataset.starred = starred ? '1' : '';
      if (starredOnly || !button.isConnected || !button.classList.contains("clip-star")) render();
      else if (button.closest(".clip-row")?.opt === opt) paintStar(button, opt);
      hooks.starChanged?.(opt);
    } catch (err) {
      message.textContent = err.message;
    } finally {
      button.disabled = false;
    }
  }
  function row(opt) {
    const entry = document.createElement('div'),
      play = document.createElement('button');
    const star = document.createElement('button'),
      label = document.createElement('span');
    const { words, label: title } = info(opt);
    entry.className = 'clip-row';
    entry.opt = opt;
    play.type = star.type = 'button';
    play.className = 'clip-play';
    play.title = [opt.dataset.name, title, words, opt.dataset.note].filter(Boolean).join('\n');
    play.setAttribute('aria-pressed', String(playing === opt));
    const pending = opt.dataset.failed
      ? t('Click to retry', '未识别，点击重试')
      : t('Click to prioritize', '点击优先转写');
    label.textContent = words || pending;
    play.append(title, label);
    play.onclick = () => listen(entry.opt);
    star.className = 'clip-star';
    paintStar(star, opt);
    star.onclick = () => favorite(entry.opt, star);
    if (hooks.toggle) {
      const add = document.createElement('button');
      add.type = 'button';
      add.className = 'attach';
      add.onclick = () => hooks.toggle(entry.opt.value.slice(1));
      if (hooks.use) {
        const use = document.createElement('button');
        use.className = 'clip-use';
        use.title = '使用 ' + opt.dataset.name;
        label.textContent = [opt.dataset.filename || opt.dataset.name.split('/').pop(), opt.dataset.tags, !words && pending].filter(Boolean).join(' · ');
        use.append(...play.childNodes);
        use.onclick = () => entry.opt.dataset.transcript ? hooks.use(entry.opt) : listen(entry.opt, true);
        play.ariaLabel = '试听并编辑 ' + opt.dataset.name;
        const edit = document.createElement('button');
        edit.className = 'clip-edit';
        edit.textContent = '编辑';
        edit.title = '校对原话、填写语气，或添加筛选标签和备注';
        edit.onclick = () => listen(entry.opt, true);
        entry.append(play, use, edit, star, add);
      } else entry.append(play, star, add);
      hooks.sync(entry);
    } else entry.append(play, star);
    return entry;
  }
  const spare = [];
  function bind(entry,opt) {
    entry.opt = opt;
    const [play,use,,star] = entry.children;
    const {label,words} = info(opt), data = opt.dataset;
    const pending = data.failed ? '未识别，点击重试' : '待转写';
    play.title = [data.name,label,data.filename,data.note].filter(Boolean).join('\n');
    play.ariaLabel = '试听 '+label;
    play.setAttribute('aria-pressed',String(playing === opt));
    use.firstChild.textContent = label;
    use.lastChild.textContent = [data.filename || data.name.split('/').pop(),data.tags,!words && pending].filter(Boolean).join(' · ');
    paintStar(star,opt);
    hooks.sync(entry);
    paintPlayback(entry);
    return entry;
  }
  function draw() {
    frame = 0;
    const top = Math.max(0, Math.floor(list.scrollTop / height) - 5);
    if (top === start) return;
    const force = start < 0;
    start = top;
    const end = Math.min(visible.length, top + Math.ceil(list.clientHeight / height) + 10);
    const mounted = new Map([...space.children].map((el) => [el.opt, el]));
    let prev = null;
    for (let i = top; i < end; i++) {
      const opt = visible[i];
      if (mounted.has(opt)) {
        prev = mounted.get(opt);
        if (force && hooks.db) {
          bind(prev,opt);
          prev.style.top = i*height+'px';
        }
        mounted.delete(opt);
        continue;
      }
      const el = spare.length ? bind(spare.pop(),opt) : row(opt);
      el.style.top = i * height + 'px';
      space.insertBefore(el, prev ? prev.nextSibling : space.firstChild);
      prev = el;
    }
    for (const el of mounted.values()) {
      el.remove();
      if (hooks.db && spare.length<48) spare.push(el);
    }
  }
  function schedule() {
    if (!frame) frame = requestAnimationFrame(draw);
  }
  // Only animate the mounted playing row. Rebind from the media clock after scrolling.
  let playing = null, preview = null;
  function paintPlayback(row) {
    const current = preview && row.opt === preview && !player.ended && player.src;
    row.classList.toggle('auditioning', !!current && !!playing);
    if (current && Number.isFinite(player.duration) && player.duration > 0) {
      row.style.setProperty('--clip-duration', Math.max(0, player.duration - player.currentTime) + 's');
      row.style.setProperty('--clip-start', String(player.currentTime / player.duration));
      row.classList.add('audition-progress');
    } else row.classList.remove('audition-progress');
  }
  function playback() {
    playing = !player.paused && !player.ended ? preview : null;
    nativeList?.playing(playing);
    for (const row of space.querySelectorAll('.clip-row')) {
      if (!nativeList) row.firstChild.setAttribute('aria-pressed', String(row.opt === playing));
      if (row.opt === preview || row.classList.contains('audition-progress')) paintPlayback(row);
    }
  }
  const nativeList = hooks.db && list.mountRows?.(space, {info, listen, favorite, hooks: {
    ...hooks, sync(row) { hooks.sync(row); paintPlayback(row); }
  }});
  if (hooks.db) {
    for (const event of ['playing','pause','ended','emptied','seeked']) player.addEventListener(event, playback);
  }
  if (!nativeList) {
    list.addEventListener('scroll', schedule, { passive: true });
    new ResizeObserver(() => {
      start = -1;
      schedule();
    }).observe(list);
  }
  let tagFilter = '';
  function byTag(opt) {
    if (!tagFilter) return true;
    const parts = info(opt).parts;
    return tagFilter === '-' ? !parts.length : parts.includes(tagFilter.slice(1));
  }
  const directory = $('directory');
  if (directory) directory.onchange = filter;
  let lastFolders = '';
  function setAliases(values) {
    aliases.clear();
    for(const [path,alias] of Object.entries(values)) aliases.set(path,alias);
    lastFolders = '';
  }
  if(directory) {
    const folders = $('aliasFolder'), name = $('aliasName');
    folders.onchange = () => {name.value = aliases.get(folders.value) || ''};
    $('renameFolder').onclick = () => {
      const paths = [...directory.options].map(o=>o.value).filter(n=>n && n!=='未归类');
      folders.replaceChildren(...paths.map(path=>new Option(path,path)));
      if(paths.includes(directory.value)) folders.value = directory.value;
      folders.onchange();
      $('aliasStatus').textContent = '';
      $('folderDialog').showModal();
      name.focus();
    };
    $('aliasForm').onsubmit = async e => {
      e.preventDefault();
      const form = e.currentTarget;
      if(form.inert || !folders.value) return;
      form.inert = true;
      try {
        const data = await library({action:'folder_aliases',folder:folders.value,alias:name.value.trim()},t);
        setAliases(data.aliases);
        render();
        hooks.renamed();
        $('folderDialog').close();
      } catch(err) { $('aliasStatus').textContent = err.message; }
      finally {form.inert = false}
    };
  }
  let all = [], waiting = [];
  function render(filterOnly = false) {
    const q = search.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    if (filterOnly !== true) all = options();
    if (directory && filterOnly !== true) {
      const names = [...new Set(all.map(o => directoryOf(o.dataset)))].sort();
      const key = JSON.stringify(names);
      if (key !== lastFolders) {
        const old = directory.value;
        directory.replaceChildren(new Option('全部目录',''), ...names.map(n => new Option(aliases.get(n) || n,n)));
        directory.value = names.includes(old) ? old : '';
        $('renameFolder').disabled = !names.some(n=>n!=='未归类');
        lastFolders = key;
      }
    }
    const dir = directory?.value;
    visible = all.filter(
      (opt) => (!dir || directoryOf(opt.dataset) === dir) && (!starredOnly || opt.dataset.starred) && byTag(opt) && q.every((w) => info(opt).key.includes(w)),
    );
    $('total').textContent =
      (visible.length === all.length ? '' : visible.length + ' / ') + all.length + t(' clips', ' 条');
    if (filterOnly !== true) waiting = all.filter((o) => !o.dataset.transcript && !o.dataset.failed);
    const auto = hooks.asr() && hooks.preferences?.().asr !== false;
    pause.hidden = !paused && (!auto || !waiting.length);
    pause.textContent = paused ? t('Resume transcription','继续转写') : t('Pause transcription','暂停转写');
    pause.title = paused ? t('Resume the queue','继续处理所有待转写的录音')
      : t('Pause after the current recording','当前录音转写完后暂停，仍可继续导入录音');
    $('queue-info').textContent = paused ? t('Paused · remaining ','转写已暂停 · 剩余 ') + waiting.length
      : waiting.length ? (auto ? t('Transcribing · ', '后台转写中 · 剩余 ') : '待填写原话 · ') + waiting.length : '';
    if (hooks.asr() && waiting.length && !timer && (hooks.preferences?.().asr !== false || (panel.open && !original && $('singleAsr')?.hidden && !active?.dataset.failed))) timer = setTimeout(refresh, 1800);
    empty.textContent = visible.length
      ? ''
      : all.length
        ? t('No matches', '未找到录音')
        : t('Import a folder to listen.', '上传后点击 ▶ 试听，点击名称选用。');
    if (nativeList) return nativeList.update(visible, playing);
    space.style.height = visible.length * height + 'px';
    if (!hooks.db) space.replaceChildren();
    start = -1;
    schedule();
  }
  function filter() {
    list.scrollTop = 0;
    render(true);
  }
  let searchFrame = 0;
  function scheduleSearch(e) {
    if (e.isComposing || searchFrame) return;
    searchFrame = requestAnimationFrame(()=>{searchFrame=0;filter()});
  }
  search.oninput = scheduleSearch;
  search.addEventListener('compositionend', scheduleSearch);
  stars.onclick = () => {
    starredOnly = !starredOnly;
    stars.setAttribute('aria-pressed', String(starredOnly));
    filter();
  };
  function reset() {
    active = preview = null;
    pending?.abort();
    audition(player, null);
    if (hooks.db) playback();
    if (panel.close) panel.close();
    else panel.hidden = true;
    message.textContent = '';
  }
  const direction = () =>
    mood.value
      .trim()
      .replace(/^\[|\]$/g, '')
      .trim();
  function tag() {
    if (role) return cue(role.value, direction());
    const prefix = original?.match(/^\s*<\|speaker:\d+\|>\s*/)?.[0] || '';
    return prefix + (direction() ? '[' + direction() + '] ' : '');
  }
  function update() {
    if (!role) return;
    $('insert-cue').textContent =
      t('Insert speaker ', '插入说话人 ') + role.value + (direction() ? ' · ' + direction() : '');
    $('insert-cue').title = tag();
  }
  if (role) role.onchange = mood.oninput = update;
  async function listen(opt, editing = false) {
    const inline = hooks.db && !editing;
    if (inline && preview === opt && player.src) {
      if (!player.paused) return player.pause();
      hooks.listening?.(opt.value.slice(1));
      return player.play().catch(() => {});
    }
    reset();
    active = opt;
    hooks.listening?.(opt.value.slice(1));
    tags.value = opt.dataset.tags;
    hooks.inspect?.();
    note.value = opt.dataset.note;
    pending = new AbortController();
    const { signal } = pending;
    try {
      const audio = await library({ action: 'audio', id: opt.value.slice(1) }, t, signal);
      if (signal.aborted) return;
      original = opt.dataset.transcript;
      const manual = $('singleAsr');
      if (manual) manual.hidden = paused || !!original || !hooks.asr() || hooks.preferences?.().asr !== false;
      const prioritize = () => {
        if (manual) manual.hidden = true;
        message.textContent = t(
          'Next in line. You can enter the words now.',
          '已优先转写，也可以直接填写原话。',
        );
        library({ action: 'priority', id: opt.value.slice(1) }, t, signal)
          .then(() => {
            opt.dataset.failed = '';
            if (!timer) timer = setTimeout(refresh, 600);
            render();
          })
          .catch((err) => {
            if (!signal.aborted) message.textContent = err.message;
          });
      };
      if (manual) manual.onclick = prioritize;
      if (!paused && !original && hooks.asr() && hooks.preferences?.().asr !== false) prioritize();
      const parsed = parseCue(original);
      if (role) role.value = parsed.role;
      mood.value = parsed.mood;
      words.value = parsed.words;
      update();
      $('clip-name').textContent = clipLabel(opt.dataset);
      $('clip-name').title = opt.dataset.name;
      if (inline) {
        preview = opt;
        audition(player, audio);
        await player.play().catch(() => {});
        return;
      }
      if (panel.showModal) {
        panel.append(message);
        panel.showModal();
      } else panel.hidden = false;
      audition(player, audio);
      if (editing) return words.focus();
      await player.play().catch(() => {});
    } catch (err) {
      if (!signal.aborted) message.textContent = err.message;
    }
  }
  async function apply(action) {
    if (!active || list.inert) return;
    if (hooks.busy()) {
      message.textContent = t('Wait for the current task to finish.', '请等当前任务结束后再试。');
      return;
    }
    const opt = active,
      id = opt.value.slice(1);
    const parsed = parseCue(original);
    const changed = (role ? tag() !== cue(parsed.role, parsed.mood) : direction() !== parsed.mood) || words.value !== parsed.words;
    message.textContent = '';
    try {
      list.inert = panel.inert = true;
      const values = { tags: tags.value.trim(), note: note.value.trim() };
      if (values.tags !== opt.dataset.tags || values.note !== opt.dataset.note) {
        await library({ action: 'metadata', id, previous: [opt.dataset.tags, opt.dataset.note], ...values }, t);
        Object.assign(opt.dataset, values);
        cache.delete(opt);
        hooks.metadata?.();
        render();
      }
      if (!changed && action === 'save') {
        message.textContent = t('Saved', '已保存');
        return;
      }
      if (!words.value.trim())
        throw new Error(t('Enter words or wait for transcription.', '请填写原话或等待转写完成。'));
      if (changed) {
        if (!words.value.trim() || /<\|/.test(words.value) || /[\[\]<>]/.test(direction())) {
          throw new Error(t('Check the spoken words and cue.', '请填写原话，角色和语气请用下方控件设置。'));
        }
        const transcript = tag() + words.value.trim();
        await library({ action: 'edit', id, transcript }, t);
        original = opt.dataset.transcript = transcript;
        hooks.describe(opt, Number(opt.dataset.extra));
        $('clip-name').textContent = clipLabel(opt.dataset);
        render();
        hooks.edited(opt.value, transcript);
      }
      if (action === 'save') message.textContent = t('Saved', '已保存');
      else {
        player.pause();
        await hooks.choose(opt.value, action, tag());
      }
    } catch (err) {
      message.textContent = err.message;
    } finally {
      list.inert = panel.inert = false;
    }
  }
  for (const [id, action] of [
    ['update-clip', 'save'],
    ['use-clip', 'use'],
    ['append-clip', 'append'],
    ['insert-cue', 'insert'],
  ]) {
    if ($(id)) $(id).onclick = () => apply(action);
  }

  for (const input of [mood, search, tags, note])
    input.onkeydown = (event) => {
      if (event.key === 'Enter' && !event.isComposing) event.preventDefault();
    };
  pick.onclick = () => folder.click();
  const batches = [];
  const retry = $('retry-files'), failures = new Map();
  let importing = false, wake;
  retry.onclick = () => {
    batches.push({ entries: [...failures.keys()] });
    runImports();
  };
  stop.onclick = () => {
    wake?.();
    batches.length = 0;
    stopped = true;
    stop.disabled = true;
    progress.textContent = t('Finishing current file…','完成当前文件后停止导入…');
  };
  async function upload({ target }) {
    const entries = folderEntries(target.files);
    target.value = '';
    if (!entries.length) {
      progress.textContent = t('No audio found.', '目录中没有支持的音频。');
      return;
    }
    const matched = matchNotes(notes, entries, hooks.preferences?.().match);
    notes.clear();
    $('notes-status').textContent = '';
    for (const entry of entries) entry.annotation = matched.get(entry.name);
    batches.push({entries});
    wake?.();
    return runImports();
  }
  async function runImports() {
    if (importing) return;
    importing = true;
    stop.hidden = false;
    retry.hidden = true;
    let done = 0, clipped = 0, existing = 0;
    const deferred = [];
    try {
      // One delay per retry pass. Fresh uploads always go before failed files.
      while (batches.length || deferred.length) {
        if (stopped) deferred.length = 0;
        if (!batches.length && !deferred.length) break;
        stopped = stop.disabled = false;
        if (!batches.length) {
          const round = deferred.reduce((min, e) => Math.min(min, e.round), 3);
          progress.textContent = t('Waiting to retry ', '等待重试 ') + deferred.length;
          await new Promise(resolve => {
            const timer = setTimeout(resolve, 400 * 2 ** (round - 1));
            wake = () => { clearTimeout(timer); resolve(); };
          });
          wake = null;
          if (stopped || batches.length) continue;
          const entries = deferred.splice(0);
          await processBatch({entries, retrying:true});
        } else {
          await processBatch(batches.shift());
        }
        render();
        hooks.finish();
      }
    } finally {
      importing = false;
      stop.hidden = true;
      for (const row of failures.values()) row.querySelector('small')?.remove();
      retry.hidden = skipped.hidden = !failures.size;
      retry.textContent = t('Retry failed', '重试失败项') + ' (' + failures.size + ')';
      retry.title = t('Retry only the listed files', '只重新处理失败的文件，刷新页面后需重新选择文件');
      progress.textContent =
        (stopped ? t('Import stopped · ', '导入已停止 · ') : '') +
        t('Saved ', '新增 ') + done + t(' · Existing ', ' · 已有 ') + existing +
        t(' · Failed ', ' · 失败 ') + failures.size + (clipped ? ' · 截取开头 ' + clipped + ' 条' : '');
    }

    async function processBatch({entries, retrying = false}) {
      const names = new Map(options().map(o => [o.dataset.name, o]));
      let count = 0;
      for (const entry of entries) {
        if (stopped) break;
        if (retrying && batches.length) {
          for (let i=count; i<entries.length; i++) deferred.push(entries[i]);
          break;
        }
        const {file, name, note} = entry;
        if (!retrying) entry.round = 0;
        const phase = retrying ? t('Retry ', '重试 ') + entry.round + '/3 · ' : t('Importing ', '导入 ');
        progress.textContent = phase + (++count) + ' / ' + entries.length +
          (batches.length ? t(' · Queued batches: ', ' · 待导入批次 ') + batches.length : '') + ' · ' + name;
        failures.get(entry)?.remove();
        failures.delete(entry);
        skipped.hidden = !failures.size;
        try {
          const source = await importSource(file,hooks.preferences?.().refSeconds || 8);
          if (name.length > 64 || !source.size || source.size > 128 * 1024 * 1024) {
            throw new Error(
              t('Check filename or size', '请检查名称长度（最多 64 字）或文件大小（最多 128 MiB）'),
            );
          }
          if (note?.size > 32768) throw new Error(t('Transcript too long', '原文过长'));
          const transcript = source === file ? (await note?.text())?.trim() || entry.annotation : null;
          if (transcript?.includes('\uFFFD')) throw new Error(t('Use UTF-8 text', '请使用 UTF-8 文本'));
          const digest = await sourceDigest(source);
          const previous = names.get(name.trim());
          const data = previous?.dataset;
          if (data?.digest === digest && !data.failed && (data.transcript || !transcript)) {
            existing++;
            continue;
          }
          if (!transcript && !hooks.asr())
            throw new Error(t('Add a matching .txt file', '请添加同名 .txt 或启用转写'));
          const samples = await decodeMono(source, 30, t);
          const audio = await hooks.read(wavFile(samples, 44100));
          const item = await library(
            {
              name,
              audio,
              filename: file.name,
              source_sha256: digest,
              ...(transcript ? { action: 'save', transcript } : { action: 'enqueue' }),
            },
            t,
          );
          if (previous && previous.value === '#' + item.id) {
            data.digest = digest;
            data.failed = '';
            data.transcript ||= item.transcript || transcript || '';
            hooks.describe(previous, Number(data.extra));
          } else {
            hooks.add({ ...item, source_sha256: digest, transcript: item.transcript || transcript || '' });
            if (hooks.db) names.set(item.name, hooks.db.get(item.id));
          }
          if (item.existing) existing++;
          else {
            done++;
            if (source !== file) clipped++;
          }
          if (count <= 5 || count % 25 === 0) render();
        } catch (err) {
          const later = err.retryable && entry.round < 3 && !stopped;
          if (later) {
            entry.round++;
            deferred.push(entry);
          }
          const row = document.createElement('li');
          failures.set(entry, row);
          row.textContent =
            name +
            ' · ' +
            (err.name === 'EncodingError'
              ? t('Cannot decode audio. Try a WAV file.', '无法解码，请检查文件或转换为 WAV。')
              : err.message);
          if (later) {
            const hint = document.createElement('small');
            hint.textContent = t(' · queued for retry', ' · 稍后重试');
            row.append(hint);
          }
          skipped.hidden = false;
          skipped.querySelector('ul').append(row);
        }
      }
    }
  }
  folder.onchange = upload;
  if (hooks.files) hooks.files.onchange = upload;
  return {
    queueActive: () => paused || (waiting.length > 0 && hooks.preferences?.().asr !== false),
    setPaused(value) { paused = !!value; },
    reset,
    listen,
    info,
    favorite,
    setAliases,
    filterTag(value) {
      tagFilter = value;
      filter();
    },
    render,
    translate() {
      search.placeholder = t('File, transcript, tags or notes', '搜索文件名、原话、标签、备注');
      stars.textContent = t('Favorites', hooks.use ? '收藏的声音' : '只看收藏');
      tags.ariaLabel = tags.placeholder = t('Tags, e.g. lively', '如 笑声 室内');
      note.ariaLabel = note.placeholder = t('Private note', '备注（仅自己看）');
      mood.placeholder = t('Model cue, e.g. calm', '模型语气，如 俏皮');
      $('cue-tip').textContent = !role ? '原话和语气用于配音。筛选标签和备注只用来找录音。' : t(
        'Use the same number for the same speaker. Using a clip also saves edits.',
        '同一角色用同一编号。标签和备注仅用于查找，不参与生成。',
      );
      words.ariaLabel = t('Spoken words', '录音原话');
      $('folder-tip').textContent =
        t('Up to 30 s each. Matching .txt or .lab first. ', '每段最长 30 秒，优先读取同名 .txt 或 .lab。') +
        (hooks.preferences?.().asr === false ? '后台转写已关闭，可手动填写原话。' : hooks.asr()
          ? t('Once uploaded, clips transcribe in the background.', '上传后后台转写，点击录音优先处理。')
          : t('Transcription off.', '未启用转写。'));
      update();
      render();
    },
  };
}
