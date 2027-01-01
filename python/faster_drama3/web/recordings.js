import { library, audition } from './studio.js';
import { decodeMono } from './workbench.js';
import { wavFile } from './wav.js';

export function folderEntries(files) {
  const audio = [], notes = new Map();
  for (const file of files) {
    const path = file.webkitRelativePath || file.name;
    const name = path.replace(/\.[^./]+$/, '');
    if (/\.(txt|lab)$/i.test(path)) notes.set(name, file);
    if (/\.(wav|flac|mp3|m4a|ogg|opus|aac|webm)$/i.test(path)) audio.push({name, file});
  }
  return audio.map(entry => ({...entry, note: notes.get(entry.name)}));
}

export function annotations(source) {
  const notes = new Map();
  for (const line of source.split(/\r?\n/)) {
    if (!line.trim()) continue;
    const {audio, text} = JSON.parse(line);
    if (typeof audio !== 'string' || typeof text !== 'string' || !text.trim()) continue;
    const key = audio.replaceAll('\\', '/').replace(/\.[^./]+$/, '');
    if (notes.has(key) && notes.get(key) !== text.trim()) throw new Error('duplicate');
    notes.set(key, text.trim());
  }
  return notes;
}

export function matchNotes(notes, entries) {
  const names = new Set(entries.map(e => e.name)), result = new Map();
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

export function clipLabel({name, transcript}) {
  if (!transcript || !/\/[0-9a-f]{16,}$/i.test(name)) return name;
  const words = transcript.trim();
  return name.slice(0, name.lastIndexOf('/')) + ' · ' + words.slice(0, 22) + (words.length > 22 ? '…' : '');
}

export function parseCue(text) {
  const [, role, mood, words] = text.trim().match(/^(?:<\|speaker:([0-9]|1[0-5])\|>\s*)?(?:\[([^\[\]\n]+)\]\s*)?([\s\S]*)$/);
  return {role: role || '0', mood: mood || '', words};
}

export function cue(role, mood) {
  return '<|speaker:' + role + '|>' + (mood ? ' [' + mood + ']' : '') + ' ';
}

export function recordings($, t, hooks) {
  const pick = $('pick-folder'), folder = $('folder'), stop = $('stop-folder');
  const progress = $('import-progress'), skipped = $('skipped'), list = $('clip-list');
  const player = $('quick-play'), panel = $('inspect'), message = $('clip-status');
  const role = $('role'), mood = $('mood'), words = $('words'), search = $('find-clip');
  const options = () => [...$('favorites').children];
  let active, stopped, pending, original;
  for (let i = 0; i < 16; i++) role.add(new Option(String(i), String(i)));

  let notes = new Map(), timer;
  $('pick-notes').onclick = () => $('notes').click();
  $('notes').onchange = async () => {
    const file = $('notes').files[0];
    if (!file) return;
    $('notes').value = '';
    try {
      if (file.size > 64 * 1024 * 1024) throw new Error();
      notes = annotations(await file.text());
      if (!notes.size) throw new Error();
      $('notes-status').textContent = notes.size + t(' labels · choose folder', ' 条标注，再选文件夹');
    } catch {
      notes.clear();
      $('notes-status').textContent = t('Expected JSONL with audio and text', '请选含 audio 和 text 的 JSONL（最多 64 MiB）');
    }
  };
  async function refresh() {
    clearTimeout(timer);
    timer = null;
    try {
      const {items} = await library({action:'catalog'}, t);
      const byID = new Map(options().map(o => [o.value.slice(1),o]));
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
  function render() {
    const q = search.value.trim().toLowerCase();
    const scroll = list.scrollTop;
    list.replaceChildren();
    const all = options();
    $('total').textContent = all.length + t(' clips', ' 条');
    const waiting = all.filter(o => !o.dataset.transcript && !o.dataset.failed);
    $('queue-info').textContent = waiting.length ? t('Transcribing · ', '后台转写中 · 剩余 ') + waiting.length : '';
    if (hooks.asr() && waiting.length && !timer) timer = setTimeout(refresh, 1800);
    for (const opt of all) {
      const {name, transcript, failed} = opt.dataset;
      if (!(name + ' ' + transcript).toLowerCase().includes(q)) continue;
      const button = document.createElement('button');
      button.type = 'button';
      const label = document.createElement('span');
      label.textContent = name;
      const pendingLabel = failed ? t('Click to retry', '未识别，点击重试') : t('Click to prioritize', '点击优先转写');
      button.append('▶  ' + (transcript ? transcript.slice(0, 36) : pendingLabel), label);
      button.setAttribute('aria-pressed', String(active === opt));
      button.onclick = () => listen(opt);
      list.append(button);
    }
    list.scrollTop = scroll;
    if (!list.childElementCount) list.textContent = all.length ? t('No matches', '未找到录音') : t('Upload a folder to preview clips here.', '上传文件夹后，点击录音即可试听。');
  }
  search.oninput = render;
  function reset() {
    active = null;
    pending?.abort();
    audition(player, null);
    panel.hidden = true;
    message.textContent = '';
  }
  const direction = () => mood.value.trim().replace(/^\[|\]$/g, '').trim();
  function tag() {
    return cue(role.value, direction());
  }
  function update() {
    $('insert-cue').textContent = t('Insert speaker ', '插入说话人 ') + role.value +
      (direction() ? ' · ' + direction() : '');
    $('insert-cue').title = tag();
  }
  role.onchange = mood.oninput = update;
  async function listen(opt) {
    reset();
    active = opt;
    render();
    pending = new AbortController();
    const {signal} = pending;
    try {
      const data = await library({action:'read', id:opt.value.slice(1)}, t, signal);
      if (signal.aborted) return;
      original = data.transcript;
      if (!original && hooks.asr()) {
        message.textContent = t('Next in line. You can enter the words now.', '已优先转写，也可以直接填写原话。');
        library({action:'priority', id:opt.value.slice(1)}, t, signal).then(() => {
          opt.dataset.failed = '';
          render();
        }).catch(err => { if (!signal.aborted) message.textContent = err.message; });
      }
      const parsed = parseCue(original);
      role.value = parsed.role;
      mood.value = parsed.mood;
      words.value = parsed.words;
      update();
      $('clip-name').textContent = clipLabel(opt.dataset);
      $('clip-name').title = opt.dataset.name;
      panel.hidden = false;
      audition(player, new Blob([Uint8Array.from(atob(data.audio), c => c.charCodeAt(0))], {type:'audio/wav'}));
      await player.play().catch(() => {});
    } catch (err) { if (!signal.aborted) message.textContent = err.message; }
  }
  async function apply(action) {
    if (!active || list.inert) return;
    if (hooks.busy()) {
      message.textContent = t('Wait for the current task to finish.', '请等当前任务结束后再试。');
      return;
    }
    const opt = active, id = opt.value.slice(1);
    const parsed = parseCue(original);
    const changed = tag() !== cue(parsed.role, parsed.mood) || words.value !== parsed.words;
    message.textContent = '';
    try {
      list.inert = panel.inert = true;
      if (!words.value.trim()) throw new Error(t('Enter words or wait for transcription.', '请填写原话或等待转写完成。'));
      if (changed) {
        if (!words.value.trim() || /<\|/.test(words.value) || /[\[\]<>]/.test(direction())) {
          throw new Error(t('Check the spoken words and cue.', '请填写原话，角色和语气请用下方控件设置。'));
        }
        const transcript = tag() + words.value.trim();
        await library({action:'edit', id, transcript}, t);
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
    } catch (err) { message.textContent = err.message; }
    finally { list.inert = panel.inert = false; }
  }
  for (const [id, action] of [['update-clip','save'],['use-clip','use'],['append-clip','append'],['insert-cue','insert']]) {
    $(id).onclick = () => apply(action);
  }

  for (const input of [mood, search]) input.onkeydown = event => {
    if (event.key === 'Enter' && !event.isComposing) event.preventDefault();
  };
  pick.onclick = () => folder.click();
  stop.onclick = () => { stopped = true; };
  folder.onchange = async () => {
    const entries = folderEntries(folder.files);
    folder.value = '';
    if (!entries.length) {
      progress.textContent = t('No audio found.', '目录中没有支持的音频。');
      return;
    }
    stopped = false;
    $('pick-notes').disabled = pick.disabled = true;
    stop.hidden = false;
    skipped.hidden = true;
    skipped.querySelector('ul').replaceChildren();
    let done = 0, failed = 0;
    const names = new Set(options().map(o => o.dataset.name));
    const matched = matchNotes(notes, entries);
    notes.clear();
    $('notes-status').textContent = '';
    for (const {file, name, note} of entries) {
      progress.textContent = (done + failed) + ' / ' + entries.length + ' · ' + name;

      if (stopped) break;
      const duplicate = names.has(name);
      try {
        if (duplicate) throw new Error(t('Name already saved', '已存在同名参考'));
        if (name.length > 64 || !file.size || file.size > 128 * 1024 * 1024) {
          throw new Error(t('Check filename or size', '请检查名称长度（最多 64 字）或文件大小（最多 128 MiB）'));
        }
        if (note?.size > 32768) throw new Error(t('Transcript too long', '原文过长'));
        const transcript = (await note?.text())?.trim() || matched.get(name);
        if (transcript?.includes('\uFFFD')) throw new Error(t('Use UTF-8 text', '请使用 UTF-8 文本'));
        if (!transcript && !hooks.asr()) throw new Error(t('Add a matching .txt file', '请添加同名 .txt 或启用转写'));
        const samples = await decodeMono(file, 30, t);
        const audio = await hooks.read(wavFile(samples, 44100));
        const item = await library(transcript ? {action:'save', name, audio, transcript}
          : {action:'enqueue', name, audio}, t);
        hooks.add({...item, transcript: transcript || ''});
        names.add(name);
        done++;
        if (done <= 5 || done % 25 === 0) render();
      } catch (err) {
        failed++;
        const row = document.createElement('li');
        row.textContent = name + ' · ' + (err.name === 'EncodingError'
          ? t('Cannot decode audio. Try a WAV file.', '无法解码，请检查文件或转换为 WAV。') : err.message);
        skipped.hidden = false;
        skipped.querySelector('ul').append(row);
      }

    }
    render();
    hooks.finish();
    $('pick-notes').disabled = pick.disabled = false;
    stop.hidden = true;
    progress.textContent = (stopped ? t('Stopped · ', '已停止 · ') : '') +
      t('Saved ', '已保存 ') + done + t(' · Skipped ', ' · 跳过 ') + failed;
  };
  return {
    reset, render,
    translate() {
      search.placeholder = t('Search by transcript or name', '搜索台词、文件夹或录音名称');
      mood.placeholder = t('Cue, e.g. calm', '语气，例如 俏皮（选填）');
      $('cue-tip').textContent = t('Use the same number for the same speaker. Using a clip also saves edits.',
        '同一角色用同一编号，其他角色换编号。使用参考时会保存修改。');
      words.ariaLabel = t('Spoken words', '录音原话');
      $('folder-tip').textContent = t('Up to 30 s each. Matching .txt or .lab first. ', '每段最长 30 秒，优先读取同名 .txt 或 .lab。') +
        (hooks.asr() ? t('Once uploaded, clips transcribe in the background.', '上传后后台转写，点击录音优先处理。') : t('Transcription off.', '未启用转写。'));
      update();
      render();
    }
  };
}
