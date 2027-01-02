import { Player } from './player.js';
import { LivePeaks, waveform } from './speech-engine.js';
import { save, pcmLayout } from './wav.js';

const $ = (id) => document.getElementById('b' + id);
const formats = ['txt', 'md', 'csv', 'tsv', 'json', 'jsonl', 'srt', 'vtt', 'ass'];
const pad = (n) => String(n + 1).padStart(3, '0');
const role = (r) => r.role || '旁白';
function node(tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
}
async function api(action, body = {}, blob = false) {
  const r = await fetch('/preview/books', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action, ...body }),
  });
  if (!r.ok) throw Error((await r.json()).error.message);
  return blob ? r.blob() : r.json();
}
export function books(h) {
  let book = null,
    rows = [],
    opts = {},
    current = 0,
    visible = [],
    roles = [],
    done = 0;
  let file,
    worker,
    preview,
    renderId = 0,
    generation = false,
    stop = false,
    playId = 0,
    url,
    loading = false;
  const list = $('List'),
    space = list.firstElementChild,
    player = $('Player');
  const message = (v) => ($('Status').textContent = v);
  const report = (e) => message(e.message);
  const guard =
    (fn) =>
    async (...args) => {
      try {
        await fn(...args);
      } catch (e) {
        report(e);
      }
    };
  function click(id, fn) {
    $(id).onclick = guard(fn);
  }
  function showImport() {
    if (generation) return message('请先暂停生成');
    $('Import').showModal();
  }
  function clearSource() {
    invalidate();
    $('Fmt').options[0].text = '自动识别';
    file = null;
    for (const id of ['Name', 'Path', 'FieldName', 'FieldRole', 'FieldMood', 'FieldText', 'Paste'])
      $(id).value = '';
    $('Paste').placeholder = $('Paste').defaultPlaceholder;
    $('Fmt').value = 'auto';
    $('Split').value = 'line';
    $('Split').disabled = false;
    $('Single').checked = false;
    $('Fields').open = false;
    $('Fields').hidden = true;
    $('Summary').textContent = '';
  }
  let typing;
  $('Paste').defaultPlaceholder = $('Paste').placeholder;
  clearSource();
  function drop(f) {
    if (!f) return;
    const ext = f.name.split('.').pop().toLowerCase().replace(/^cvs$/, 'csv');
    if (!formats.includes(ext)) return message('不支持此格式，请使用文本、表格或字幕');
    if (!$('Import').open) showImport();
    if (!$('Import').open) return;
    clearSource();
    file = f;
    $('Name').value = f.name.replace(/\.[^.]+$/, '');
    $('Paste').value = '';
    $('Paste').placeholder = '已选择 ' + f.name + '，粘贴文本可替换文件';
    parse();
  }
  for (const fmt of formats) $('Fmt').add(new Option(fmt.toUpperCase(), fmt));
  click('New', showImport);
  click('Choose', () => $('File').click());
  $('File').onchange = () => {
    drop($('File').files[0]);
    $('File').value = '';
  };
  document.addEventListener(
    'drop',
    (e) => {
      const f = e.dataTransfer.files[0];
      if (!f || !/\.(?:txt|md|csv|cvs|tsv|jsonl?|srt|vtt|ass)$/i.test(f.name)) return;
      if (document.querySelector('dialog[open]') && !$('Import').open) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      if (!document.body.classList.contains('inBook')) document.getElementById('booksTab').click();
      drop(f);
    },
    true,
  );
  function invalidate() {
    clearTimeout(typing);
    worker?.terminate();
    worker = null;
    preview = null;
    $('Create').disabled = true;
    $('Preview').replaceChildren();
    $('Summary').textContent = '点击更新预览';
  }
  function parse() {
    invalidate();
    const format = $('Fmt').value;
    const timed = ['srt', 'vtt', 'ass'].includes(format);
    $('Split').disabled = timed;
    $('Fields').hidden = !['json', 'jsonl', 'tsv', 'csv'].includes(format);
    const config = {
      split: $('Split').value,
      single: $('Single').checked,
      path: $('Path').value.trim(),
      limit: Math.max(30, Math.floor((h.state()?.placement?.positions || 512) / 5)),
    };
    for (const k of ['Text', 'Role', 'Name', 'Mood']) config[k.toLowerCase()] = $('Field' + k).value.trim();
    $('Summary').textContent = '正在解析…';
    const parser = worker = new Worker('/book-parser.js', { type: 'module' });
    parser.onerror = () => {
      if (worker !== parser) return;
      $('Summary').textContent = '无法加载解析器，请刷新页面';
    };
    parser.onmessage = ({ data }) => {
      if (worker !== parser) return;
      parser.terminate();
      if (data.error) {
        $('Fields').hidden = false;
        $('Summary').textContent = data.error;
        return;
      }
      $('Fields').hidden = !['json','jsonl','tsv','csv'].includes(data.format);
      $('Split').disabled = ['srt','vtt','ass'].includes(data.format);
      $('Fmt').options[0].text = format === 'auto' ? '自动识别 · ' + data.format.toUpperCase() : '自动识别';
      preview = data.rows;
      const names = new Set(preview.map(role));
      $('Summary').textContent =
        preview.length + ' 句 · ' + names.size + ' 个角色' + (preview.length > 20 ? ' · 预览前 20 句' : '');
      $('Preview').replaceChildren(
        ...preview
          .slice(0, 20)
          .map((r, i) => node('div', pad(i) + '　' + role(r) + '　' + r.text.slice(0, 220))),
      );
      $('Create').disabled = loading;
    };
    worker.postMessage({ file, text: $('Paste').value, format, opts: config });
  }
  $('Import').onclose = () => {
    clearTimeout(typing);
    worker?.terminate();
    worker = null;
  };

  $('Paste').oninput = () => {
    if (file) {
      const text = $('Paste').value;
      clearSource();
      $('Paste').value = text;
    }
    invalidate();
  };
  $('Paste').addEventListener('input', () => {clearTimeout(typing);typing = setTimeout(parse,250)});
  for (const id of ['Fmt', 'Split', 'Single']) $(id).onchange = parse;
  $('Fields').oninput = invalidate;
  click('Parse', parse);
  const voiceName = (v) => v?.refs?.length && !v.preset && v.label !== '配音页当前参考'
    ? h.referenceLabels(v).join(' + ') : v?.label || '默认音色';
  function choices() {
    const result = [{ label: '默认音色', refs: [] }];
    if (h.draft().refs.length)
      result.push({ label: '配音页当前参考', refs: [...h.draft().refs], sampling: h.draft().sampling });
    for (const p of h.bank.values())
      result.push({ label: '预设 · ' + p.name, preset:p.id, refs: p.refs, sampling: p.sampling });
    for (const [id, opt] of h.refDB)
      if (opt.dataset.transcript) result.push({ label: h.label(opt.dataset), refs: [id] });
    return result;
  }
  function setVoiceLabel(button, name) {
    button.replaceChildren(node('span',name));
    button.classList.add('voiceLabel');
  }
  function selector(el, v, update) {
    setVoiceLabel(el,voiceName(v));
    el.title = '更换这个角色后续生成的声音，已有录音保留';
    el.onclick = () => {
      const picker = $('Picker'), find = $('Find'), groups = new Map();
      find.value = '';
      for (const item of choices()) {
        const group = item.label.includes(' · ') ? item.label.split(' · ')[0] : '';
        if (!groups.has(group)) groups.set(group,[]);
        groups.get(group).push(item);
      }
      function render() {
        const q = find.value.trim().toLowerCase();
        const root = $('Options');
        root.replaceChildren();
        for (const [name, group] of groups) {
          const items = q ? group.filter(item => (item.label + ' ' + (h.refDB.get(item.refs[0])?.dataset.filename || '')).toLowerCase().includes(q)) : group;
          if (!items.length) continue;
          const section = name ? node('details','') : node('div','');
          if (name) section.append(node('summary',name+' · '+items.length));
          const body = node('div','');
          section.append(body);
          root.append(section);
          let offset = 0;
          function more() {
            for (const item of items.slice(offset,offset+40)) {
              const btn = node('button',item.label);
              if (item.refs.length === 1) {
                const data=h.refDB.get(item.refs[0])?.dataset;
                if(data) btn.append(node('small',data.filename || data.name.split('/').pop()));
              }
              btn.onclick = guard(async () => {
                picker.close();
                await update(item);
                setVoiceLabel(el,voiceName(item));
              });
              body.append(btn);
            }
            offset += 40;
            if(offset < items.length) {
              const next = node('button','显示更多');
              next.onclick = () => {next.remove();more()};
              body.append(next);
            }
          }
          if(!name) more();
          else {
            section.ontoggle = () => {if(section.open && !offset) more()};
            if(q && root.childElementCount <= 3) section.open = true;
          }
        }
        if(!root.children.length) root.textContent = '没有匹配的声音';
      }
      find.oninput = render;
      render();
      picker.showModal();
      find.focus();
    };
  }
  function assign() {
    const cast = new Map(opts.cast);
    const overwrite = $('Overwrite');
    const count = Object.keys(opts.manual || {}).length;
    overwrite.checked = true;
    $('Overrides').textContent = count ? '（' + count + ' 句）' : '';
    overwrite.onchange = () => {
      $('Policy').textContent = overwrite.checked
        ? '保存后，全稿每句都按角色分配的声音生成。已有录音保留。'
        : '手动换声的句子沿用各自的声音，其余句子按角色分配。';
    };
    overwrite.onchange();
    function warnShared() {
      const seen = new Map();
      for (const [name, voice] of cast) {
        const key = JSON.stringify(voice.refs);
        if (seen.has(key)) {
          $('CastMsg').textContent = '「'+seen.get(key)+'」和「'+name+'」使用同一个声音，可分别选择录音。';
          return;
        }
        seen.set(key, name);
      }
      $('CastMsg').textContent = '';
    }
    warnShared();
    $('Cast').replaceChildren(
      ...roles.map((name) => {
        const label = node('label', name);
        const sel = node('button','');
        sel.className = 'trunc';
        selector(sel, cast.get(name), (v) => { cast.set(name, v); warnShared(); });
        label.append(sel);
        return label;
      }),
    );
    $('Assign').showModal();
    $('SaveCast').onclick = async () => {
      try {
        if ($('SaveCast').disabled) return;
        $('SaveCast').disabled = true;
        $('Assign').inert = true;
        await persist({ ...opts, cast: [...cast], manual: overwrite.checked ? {} : opts.manual });
        $('Assign').close();
        view();
      } catch (e) {
        $('CastMsg').textContent = e.message;
      } finally {
        $('Assign').inert = false;
        $('SaveCast').disabled = false;
      }
    };
  }
  click('Voices', assign);
  click('Create', async () => {
    if (!preview) return;
    if (loading) throw Error('正在加载上次配音项目，请稍后再试');
    $('Create').disabled = true;
    try {
      const names = [...new Set(preview.map(role))];
      if (names.length > 500) throw Error('识别到超过 500 个角色，请检查格式或选择单人旁白');
      const auto = new Map(
        [...h.bank.values()].map((p) => [
          p.name,
          { label: '预设 · ' + p.name, preset:p.id, refs: p.refs, sampling: p.sampling },
        ]),
      );
      const named = new Map();
      for (const [id, opt] of h.refDB)
        if (opt.dataset.transcript) {
          const key = opt.dataset.name;
          named.set(key, named.has(key) ? null : { label: h.label(opt.dataset), refs: [id] });
        }
      const cast = names.map((name) => [
        name,
        auto.get(name) ||
          named.get(name) ||
          (names.length === 1 && h.draft().refs.length
            ? { label: '配音页当前参考', refs: [...h.draft().refs], sampling: h.draft().sampling }
            : { label: '默认音色', refs: [] }),
      ]);
      let name = $('Name').value.trim() || '配音项目 ' + new Date().toLocaleString();
      const used = new Set([...$('Project').options].map((o) => o.text));
      const base = name;
      for (let i = 2; used.has(name); i++) name = base + ' (' + i + ')';
      const settings = { cast, index: 0 };
      const { id } = await api('create', { name, settings, rows: preview });
      $('Import').close();
      clearSource();
      await projects(id);
      if (names.length > 1) assign();
      else message('已导入 ' + rows.length + ' 句，可从左侧选择声音');
    } catch (e) {
      $('Summary').textContent = e.message;
    } finally {
      $('Create').disabled = !preview;
    }
  });
  async function persist(next = opts) {
    await api('settings', { book, settings: next });
    opts = next;
  }
  const drafts = new Map();
  const draftKey = () => book + ':' + current;
  function trackDraft() {
    if ($('Text').value === rows[current].text) drafts.delete(draftKey());
    else drafts.set(draftKey(), $('Text').value);
    $('Edit').textContent = drafts.has(draftKey()) ? '保存修改 · 未保存' : '保存修改';
    const draftMark = list.querySelector('.active small');
    if (draftMark)
      draftMark.textContent =
        draftMark.textContent.replace(/　未保存$/, '') + (drafts.has(draftKey()) ? '　未保存' : '');
  };
  $('Text').addEventListener('input',trackDraft);
  window.addEventListener('beforeunload', (e) => {
    if (drafts.size) {
      e.preventDefault();
      e.returnValue = true;
    }
  });
  async function projects(id) {
    loading = true;
    lock();
    try {
      const { items } = await api('list');
      $('Project').replaceChildren(...items.map((x) => new Option(x.name, x.id)));
      if (items.length) await load(id || items[0].id);
    } finally {
      loading = false;
      lock();
    }
  }
  async function load(id) {
    clearTimeout(searchTimer);
    loading = true;
    lock();
    stopAudio();
    try {
      const data = await api('load', { book: id });
      book = id;
      rows = data.rows;
      opts = data.settings;
      $('Project').value = id;
      $('Title').textContent = $('Project').selectedOptions[0].text;
      roles = [...new Set(rows.map(role))];
      $('Role').replaceChildren(new Option('全部角色', ''), ...roles.map((r) => new Option(r, r)));
      $('Search').value = '';
      $('Missing').checked = false;
      done = rows.reduce((n, r) => n + Number(!!r.pick), 0);
      current = opts.index || 0;
      $('Copies').value = opts.job?.copies || h.defaults();
      $('Scope').value = opts.job?.scope || 'all';
      $('Scope').onchange();
      $('Empty').hidden = true;
      $('Controls').hidden = false;
      message(opts.job ? '上次任务未完成，点击继续生成' : '');
      filter();
      go(current);
    } finally {
      loading = false;
      lock();
    }
  }
  $('Project').onchange = guard(() => load(+$('Project').value));
  let frame,
    first = -1,
    searchTimer;
  function paint(force = false) {
    const start = Math.max(0, Math.floor(list.scrollTop / 56) - 4);
    if (!force && first === start) return;
    first = start;
    const end = Math.min(visible.length, start + Math.ceil(list.clientHeight / 56) + 9);
    const els = [];
    for (let i = start; i < end; i++) {
      const n = visible[i],
        r = rows[n],
        btn = node('button', '');
      btn.classList.toggle('active', current === n);
      btn.style.top = i * 56 + 'px';
      btn.append(
        node(
          'small',
          pad(n) +
            '　' +
            role(r) +
            (r.chapter ? ' · ' + r.chapter : '') +
            (r.pick ? '　★' : '') +
            (drafts.has(book + ':' + n) ? '　未保存' : ''),
        ),
        node('span', r.text),
      );
      btn.onclick = () => go(n);
      els.push(btn);
    }
    space.replaceChildren(...els);
  }
  list.onscroll = () => {
    if (!frame)
      frame = requestAnimationFrame(() => {
        frame = 0;
        paint();
      });
  };
  new ResizeObserver(() => paint(true)).observe(list);
  function counter() {
    $('Count').textContent =
      '已选 ' + done + ' / ' + rows.length + ' 句 · 当前显示 ' + visible.length + ' 句';
  }
  function filter() {
    const q = $('Search').value.trim().toLowerCase(),
      name = $('Role').value;
    visible = [];
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      if ((name && role(r) !== name) || ($('Missing').checked && r.pick)) continue;
      if (q && !(pad(i) + ' ' + role(r) + ' ' + (r.chapter || '') + ' ' + r.text).toLowerCase().includes(q))
        continue;
      visible.push(i);
    }
    space.style.height = visible.length * 56 + 'px';
    list.scrollTop = 0;
    paint(true);
    counter();
    const empty = visible.length === 0;
    $('Empty').hidden = !empty || generation || !!opts.job;
    if (empty) {
      $('Empty').textContent = '没有匹配的台词，请调整搜索或筛选条件';
      stopAudio();
    }
    $('Controls').hidden = empty && !generation && !opts.job;
    lock();
    if (visible.length && !visible.includes(current)) go(visible[0]);
    else nav();
  }
  $('Search').oninput = () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(filter, 100);
  };
  $('Role').onchange = $('Missing').onchange = filter;
  function nav() {
    const i = visible.indexOf(current);
    $('Prev').disabled = i <= 0;
    $('Next').disabled = i < 0 || i === visible.length - 1;
  }
  function go(n, playing = false) {
    if (!rows[n]) return;
    if (!playing) stopAudio();
    current = n;
    opts.index = n;
    const i = visible.indexOf(n);
    if (i >= 0 && (i * 56 < list.scrollTop || (i + 1) * 56 > list.scrollTop + list.clientHeight))
      list.scrollTop = i * 56;
    paint(true);
    nav();
    view();
  }
  click('Prev', () => go(visible[visible.indexOf(current) - 1]));
  click('Next', () => go(visible[visible.indexOf(current) + 1]));
  function voice(n) {
    return opts.manual?.[n] ?? opts.cast.find(([key]) => key === role(rows[n]))[1];
  }
  function syncRefs() {
    h.syncRefs(rows[current] ? voice(current).refs : []);
  }
  let saving = Promise.resolve(), writes = 0;
  function refreshVoice() {
    if (!rows[current]) return;
    const v = voice(current);
    const refs = v.refs;
    const label = refs.length > 1 ? refs.length + ' 段参考' :
      refs.length ? (h.refDB.has(refs[0]) ? h.label(h.refDB.get(refs[0]).dataset) : '参考已移除') : '默认音色';
    setVoiceLabel($('Voice'),label);
    $('Manual').hidden = !opts.manual?.[current];
    $('Voice').title = '查看本句参考，点左侧录音单独为这一句换声';
    $('Clear').hidden = !refs.length;
    syncRefs();
  }
  async function setRefs(ids, preset) {
    if (!book || loading || opts.job || generation || !visible.length) return message('请先选择可编辑的台词');
    if(ids.length>16) return message('最多选择 16 条参考');
    const n = current;
    const label = ids.map(id=>h.refDB.has(id) ? h.label(h.refDB.get(id).dataset) : '参考已移除').join(' + ') || '默认音色';
    const prior = opts.manual;
    opts.manual = {...prior, [n]:{label,refs:ids,sampling:preset?.sampling,preset:preset?.id}};
    if (preset?.inherit) delete opts.manual[n];
    const settings = {...opts};
    refreshVoice();
    writes++;
    lock();
    const pending = saving.then(()=>api('settings',{book,settings}));
    saving = pending.catch(()=>{});
    try {
      await pending;
      message('第 '+(n+1)+' 句'+(preset?.inherit?'已恢复角色声音':'已单独设置声音'));
    } catch(err) {
      if (opts.manual === settings.manual) {opts.manual = prior;refreshVoice()}
      throw err;
    } finally {
      writes--;
      lock();
    }
  }
  function view() {
    const r = rows[current],
      name = role(r);
    $('Position').textContent = pad(current) + ' / ' + rows.length + '　' + (r.chapter || '');
    $('Actor').textContent = name;
    refreshVoice();
    $('Text').value = drafts.get(draftKey()) ?? r.text;
    trackDraft();
    $('Time').textContent =
      r.end != null ? (r.start / 1000).toFixed(2) + ' – ' + (r.end / 1000).toFixed(2) + ' 秒' : '';
    $('To').min = current + 1;
    $('To').max = rows.length;
    $('To').value = Math.min(current + 3, rows.length);
    if (opts.job?.end != null) $('To').value = opts.job.end + 1;
    takes().catch(report);
  }
  click('Edit', async () => {
    const n = current,
      text = $('Text').value.trim();
    if (!text) throw Error('请输入台词');
    const r = rows[n];
    if (text === r.text) {
      drafts.delete(draftKey());
      view();
      return message('台词没有变化');
    }
    const row = { ...r, text };
    delete row.pick;
    const key = draftKey();
    await api('edit', { book, n, row });
    drafts.delete(key);
    if (r.pick) done--;
    rows[n] = row;
    filter();
    view();
    message('已保存，旧版保留供试听');
  });
  function audio(n, take) {
    return api('audio', { book, n, take }, true);
  }
  const collapse = node('button', '');
  collapse.setAttribute('aria-label','收起左栏');
  collapse.id = 'bSidebar';
  collapse.setAttribute('aria-controls','side');
  collapse.setAttribute('aria-expanded','true');
  collapse.title = '收起表达控制和参考音频，扩大台词本';
  document.getElementById('books').append(collapse);
  collapse.onclick = () => {
    const wide = document.getElementById('books').classList.toggle('wide');
    collapse.setAttribute('aria-expanded',String(!wide));
    collapse.setAttribute('aria-label', wide ? '展开左栏' : '收起左栏');
    collapse.title = wide ? '显示表达控制和参考音频' : '收起表达控制和参考音频，扩大台词本';
    paint(true);
  };

  const live = new Player();
  player.controls = false;
  player.hidden = true;
  const growing = node('div','');
  growing.className = 'wave growing';
  growing.hidden = true;
  player.before(growing);
  let playingTake, liveTake, streaming, timer;
  function progress() {
    clearTimeout(timer);
    if (!document.hidden) {
      if (streaming && streaming.n === current && streaming.peaks.count) {
        growing.hidden = false;
        if (streaming.drawn !== streaming.peaks.count) {
          streaming.drawn = streaming.peaks.count;
          const svg = waveform(streaming.peaks.peaks, growing.firstChild);
          if (!growing.firstChild) growing.append(svg);
          svg.style.width = Math.min(100,live.duration / 6 * 100) + '%';
        }
      } else growing.hidden = true;
      for (const bar of $('Takes').children) {
        const active = bar.take === playingTake;
        const running = active && (bar.take === liveTake ? live.playing : !player.paused);
        if (bar.toggle && bar.running !== running) {
          bar.running = running;
          bar.toggle.textContent = running ? 'Ⅱ' : '▶';
          bar.toggle.title = bar.toggle.ariaLabel = running ? '暂停试听' : '试听这条录音';
        }
        if (!active && !bar.progress) continue;
        bar.progress = active;
        const ratio = !active ? 0 : bar.take === liveTake ? live.position/live.duration : player.currentTime/player.duration;
        fill(bar.track, ratio);
      }
      if (!growing.hidden) fill(growing,live.position/live.duration);
    }
    if (live.playing || !player.paused) timer = setTimeout(progress,80);
  }
  function fill(track, ratio) {
    if (track?.firstChild) track.firstChild.lastChild.style.clipPath =
      'inset(0 ' + (100 - 100 * (ratio || 0)) + '% 0 0)';
  }
  for (const event of ['play','pause','seeked','ended']) player.addEventListener(event,progress);

  // Books saved before peak metadata was added. Read only visible takes.
  const cache = new Map();
  const lazy = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) if (isIntersecting && target.isConnected) {
      lazy.unobserve(target);
      target.load().catch(report);
    }
  });
  function takeWave(bar, n, t) {
    const track = node('div',''), toggle = node('button','▶');
    track.className = 'wave';
    track.title = '点击波形从这里试听';
    bar.take = t.id;
    bar.track = track;
    bar.toggle = toggle;
    const key = book + '/' + t.id;
    const draw = peaks => {
      track.replaceChildren(waveform(peaks));
      if (bar.isConnected) progress();
    };
    if (t.peaks?.length || cache.has(key)) draw(t.peaks || cache.get(key));
    else {
      track.load = async () => {
        const blob = await audio(n,t.id);
        if (!track.isConnected) return;
        const layout = await pcmLayout(blob);
        if (!layout) return;
        const bins = new LivePeaks();
        bins.push(new Int16Array(await blob.slice(layout.offset).arrayBuffer(),0,layout.count));
        if (cache.size >= 128) cache.delete(cache.keys().next().value);
        cache.set(key,bins.peaks);
        draw(bins.peaks);
      };
      lazy.observe(track);
    }
    toggle.onclick = guard(async () => {
      if (playingTake === t.id && url) {
        if (player.paused) await player.play();
        else player.pause();
        return;
      }
      stopAudio();
      await play(n,t.id,playId);
    });
    track.onclick = guard(async e => {
      const at = Math.max(0,Math.min(1,e.offsetX/track.clientWidth))*t.seconds;
      if (playingTake === t.id && url) {
        player.currentTime = at;
        await player.play();
      } else {
        stopAudio();
        await play(n,t.id,playId,at);
      }
    });
    return [toggle,track];
  }
  // The first candidate of each line plays in script order. When synthesis
  // gets ahead, queue IDs from the project instead of keeping more PCM in RAM.
  function startMonitor() {
    const id = playId;
    const stream = h.streamEnabled();
    const queue = [];
    let finished = false, fetching = false;
    const active = () => id === playId;
    const drain = async () => {
      if (!active() || fetching || streaming || live.playing || (url && !player.ended)) return;
      if (!queue.length) {
        if (finished) stopAudio();
        return;
      }
      fetching = true;
      const [n,take] = queue.shift();
      try { await play(n,take,id); }
      catch (e) { if (active()) { stopAudio(); report(e); } }
      finally { fetching = false; }
    };
    live.onchange = () => { progress(); drain(); };
    player.onended = drain;
    $('Listen').textContent = '停止试听';
    $('Listen').title = '停止连听，继续生成并保存录音';
    return {
      async prepare(n) {
        if (!stream || !active() || fetching || queue.length || live.playing || (url && !player.ended)) return false;
        try { await live.begin(44100); } catch { return false; }
        if (!active()) return false;
        streaming = {n, peaks:new LivePeaks()};
        return true;
      },
      chunk(data) {
        if (!active() || !streaming) return;
        if (!streaming.peaks.count) {
          playingTake = liveTake = null;
          if (current !== streaming.n) go(streaming.n,true);
        }
        streaming.peaks.push(data);
        live.push(data,false);
      },
      stored(take) {
        if (!active() || !streaming) return false;
        const heard = streaming.peaks.count > 0;
        streaming = null;
        if (heard) playingTake = liveTake = take;
        progress();
        return heard;
      },
      enqueue(n,take) { if (active()) { queue.push([n,take]); drain(); } },
      finish() { finished = true; drain(); },
    };
  }
  function stopAudio() {
    live.onchange = () => {};
    live.pause();
    streaming = playingTake = liveTake = null;
    playId++;
    player.onended = null;
    player.pause();
    progress();
    if (url) URL.revokeObjectURL(url);
    url = null;
    player.removeAttribute('src');
    $('Listen').textContent = '连续试听';
    $('Listen').title = '从当前句开始，按所选试听模式顺序播放';
  }
  async function play(n, take, id, at = 0) {
    const blob = await audio(n, take);
    if (id !== playId) return;
    if (url) URL.revokeObjectURL(url);
    player.src = url = URL.createObjectURL(blob);
    if (at) player.currentTime = at;
    playingTake = take;
    liveTake = null;
    try { await player.play(); }
    catch (e) { if (id === playId) throw e; }
    if (id === playId && current !== n) go(n,true);
  }
  $('ListenMode').onchange = stopAudio;
  click('Listen', () => listen());
  async function listen(selected) {
    const was = $('Listen').textContent === '停止试听';
    stopAudio();
    if (was && !selected) return;
    const remaining = selected || visible.slice(Math.max(0, visible.indexOf(current)));
    const latest = $('ListenMode').value === 'latest';
    const seq = remaining.filter((i) => rows[i].pick);
    if (seq.length < remaining.length)
      message('连续试听将跳过 ' + (remaining.length - seq.length) + ' 句未选录音的台词');
    if (!seq.length) throw Error('从本句往后没有已选版本');
    const id = playId;
    $('Listen').textContent = '停止试听';
    $('Listen').title = '停止整段连听，停留在当前句';
    let cursor = 0;
    const next = async () => {
      if (id !== playId) return;
      if (cursor === seq.length) return stopAudio();
      const n = seq[cursor++];
      try {
        let take = rows[n].pick;
        if (latest) {
          // Resolve one sentence at a time. Old books have no round metadata.
          const data = await api('takes', { book, n });
          if (id !== playId) return;
          const newest = data.takes.find(t => !t.continuous && t.text === rows[n].text);
          if (newest) {
            const first = newest.round && data.takes.find(t => t.round === newest.round && t.first);
            take = (first || newest).id;
          }
        }
        await play(n, take, id);
      } catch (e) {
        if (id === playId) {
          stopAudio();
          report(e);
        }
      }
    };
    player.onended = next;
    await next();
  }
  async function takes() {
    const ticket = ++renderId,
      n = current,
      row = rows[n];
    lazy.disconnect();
    $('Takes').replaceChildren();
    const data = await api('takes', { book, n });
    if (ticket !== renderId) return;
    if (!data.takes.length) $('Takes').textContent = '生成后在这里试听和选择版本。';
    for (const t of data.takes) {
      const bar = node('div', '');
      bar.className = 'row';
      const old = t.continuous
        ? !t.lines || t.lines.some((text, i) => text !== rows[n + i]?.text)
        : t.text !== row.text;
      const over = row.end != null && t.seconds * 1000 > row.end - row.start && !t.continuous;
      const context = t.continuous ? (old ? '修改前 · ' : '') + '连续对话至第 ' + t.end + ' 句'
        : old ? '修改前' : '';
      const label = h.takeInfo(t, [context, t.seconds.toFixed(2) + ' 秒', over && '超出字幕时长'].filter(Boolean).join(' · '));
      const controls = label.lastChild;
      const download = node('button', '下载');
      download.onclick = guard(async () => save(await audio(n, t.id), pad(n) + '-' + t.seed + '.wav'));
      bar.append(label);
      controls.append(...takeWave(bar,n,t), download);
      if (!t.continuous && !old) {
        const pick = node('button', row.pick === t.id ? '★ 已选' : '☆ 选用');
        pick.classList.toggle('active', row.pick === t.id);
        pick.onclick = guard(async () => {
          await api('pick', { book, n, take: t.id });
          if (!row.pick) done++;
          row.pick = t.id;
          lock();
          counter();
          paint(true);
          await takes();
        });
        controls.append(pick);
      }
      $('Takes').append(bar);
    }
    progress();
  }
  function lock() {
    const busy = generation || loading || writes > 0,
      job = opts.job;
    $('New').disabled = loading || generation || writes > 0;
    if ($('Import').open && preview) $('Create').disabled = loading;
    $('Clear').disabled = busy || !!job;
    $('Project').disabled = busy;
    for (const id of ['Voices', 'Voice', 'Text', 'Edit', 'Copies', 'Scope', 'To', 'One'])
      $(id).disabled = busy || !book || !!job;
    $('Listen').disabled = !book || loading || !visible.length;
    $('Export').disabled = !book || loading;
    $('Run').disabled = busy || !book;
    $('Controls').hidden = !visible.length && !busy && !job;
    if (book) $('Empty').hidden = !!visible.length || busy || !!job;
    if (job) {
      $('Scope').value = job.scope || 'all';
      $('Copies').value = job.copies;
    }
    // A completed book is still a valid batch. Only explicit gap filling skips picks.
    const missing = $('Scope').querySelector('option[value=missing]');
    missing.disabled = done === rows.length;
    missing.textContent = '仅补未生成（' + (rows.length - done) + ' 句）';
    if (!job && missing.disabled && $('Scope').value === 'missing') $('Scope').value = 'all';
    $('Run').textContent = generation ? '生成中' : job ? '继续生成' : '批量生成';
    $('Pause').hidden = !generation;
    $('Cancel').hidden = generation || !job;
    $('Progress').textContent = job ? job.pos + ' / ' + job.total + ' 条' : '';
  }
  $('Scope').onchange = () => {
    const c = $('Scope').value === 'continuous';
    $('ToLabel').hidden = !c;
    $('Auto').parentElement.hidden = c;
    $('Hint').textContent = c
      ? '按原稿顺序合成一段，需给不同角色分配不同录音。成品保存在起始句，可单独下载。'
      : '每次生成都会追加新录音，保留原录音和已选版本。';
  };
  function taskFor(n, end) {
    const r = rows[n],
      v = voice(n);
    if (end == null) return { ...v, text: r.text, voice: voiceName(v) };
    if (end < n || end >= rows.length) throw Error('结束行号超出范围');
    const speakers = [],
      refs = [],
      map = new Map(),
      parts = [];
    for (let i = n; i <= end; i++) {
      if (drafts.has(book + ':' + i)) throw Error('请先保存第 ' + (i + 1) + ' 句修改');
      const row = rows[i],
        name = role(row),
        sel = voice(i),
        identity = JSON.stringify([name, sel.refs]);
      if (!map.has(identity)) {
        if (!sel.refs.length) throw Error('请先给「' + name + '」分配参考录音');
        map.set(identity, map.size);
        for (const key of sel.refs) {
          if (refs.includes(key)) throw Error('请为不同角色分配不同录音');
          refs.push(key);
          speakers.push(map.get(identity));
        }
      }
      parts.push('<|speaker:' + map.get(identity) + '|>' + row.text.replace(/<\|speaker:\d+\|>/g, ''));
    }
    if (refs.length > 16) throw Error('参考超过 16 条，请缩短范围');
    return {
      refs,
      speakers,
      text: parts.join('\n'),
      voice: '连续对话',
      continuous: true,
      end: end + 1,
      lines: rows.slice(n, end + 1).map((r) => r.text),
    };
  }
  function plan(one) {
    const scope = one ? 'one' : $('Scope').value;
    const copies = +$('Copies').value;
    let ids = [],
      end = null;
    if (scope === 'one' || scope === 'continuous') ids = [current];
    else if (scope === 'filtered') ids = visible.slice();
    else
      rows.forEach((r, i) => {
        if (
          scope === 'all' ||
          (scope === 'missing' && !r.pick) ||
          (scope === 'role' && role(r) === role(rows[current]))
        )
          ids.push(i);
      });
    if (!ids.length) throw Error('当前范围没有要生成的台词');
    if (scope === 'continuous') {
      if (!$('To').value || !$('To').reportValidity()) throw Error('请检查结束行号');
      end = +$('To').value - 1;
      taskFor(current, end);
    }
    return {
      scope: scope === 'one' ? $('Scope').value : scope,
      token: crypto.randomUUID(),
      ids,
      end,
      copies,
      pos: 0,
      total: ids.length * copies,
      seed: h.draft().seed,
      retrySilent: h.allowSeedRetry(),
    };
  }
  async function run(one) {
    if (generation) return;
    if (!opts.job && $('Text').value.trim() !== rows[current].text) throw Error('请先保存台词修改');
    const job = opts.job || plan(one);
    if (job.end != null && job.pos === 0) taskFor(job.ids[0], job.end);
    const dirty = !opts.job && drafts.size ? job.ids.find((n) => drafts.has(book + ':' + n)) : undefined;
    if (dirty !== undefined) {
      $('Search').value = '';
      $('Role').value = '';
      $('Missing').checked = false;
      filter();
      go(dirty);
      throw Error('请先保存第 ' + (dirty + 1) + ' 句的修改');
    }
    if (!opts.job && job.total > 20 && !confirm('将生成 ' + job.total + ' 条录音，可以中途暂停。继续吗？'))
      return;
    stopAudio();
    h.begin();
    generation = true;
    stop = false;
    if (!opts.job) h.advanceSeed(job.total);
    opts.job = job;
    lock();
    message('正在生成');
    let lanes = 1;
    const generated = new Set();
    const monitor = $('Auto').checked || (h.streamEnabled() && job.end != null) ? startMonitor() : null;
    const shown = monitor && visible.length < rows.length ? new Set(visible) : null;
    if (shown && job.ids.some(n => !shown.has(n))) {
      $('Search').value = $('Role').value = '';
      $('Missing').checked = false;
      filter();
    }
    try {
      await persist();
      if (job.total - job.pos > 1) lanes = await h.resize(Math.min(8, job.total - job.pos));
      while (job.pos < job.total && !stop) {
        const size = Math.min(lanes, job.total - job.pos);
        const tasks = Array.from({ length: size }, (_, i) => job.pos + i);
        // Only the first lane can be heard immediately. Later lanes finish
        // in arbitrary order and join playback after their take is stored.
        const first = job.pos % job.copies === 0;
        const streamIndex = first && await monitor?.prepare(job.ids[job.pos / job.copies]) ? job.pos : -1;
        const results = await Promise.allSettled(
          tasks.map(async (index) => {
            const n = job.ids[Math.floor(index / job.copies)],
              task = taskFor(n, job.end);
            const seed = (job.seed + index) >>> 0;
            const result = await h.generate({ ...task, seed, retrySilent: job.retrySilent }, index === streamIndex ? monitor.chunk : null, job.total);
            return { n, audio: await h.encode(result.audio), info: {
              ...task, seed, round: job.token, first: index % job.copies === 0,
              peaks: Array.from(result.peaks), ...result.metadata,
            } };
          }),
        );
        for (const result of results) {
          if (result.status === 'rejected') throw result.reason;
          const { n, info, audio } = result.value;
          const { id } = await api('store', { book, n, info, audio, token: job.token, pos: job.pos + 1 });
          if (!generated.has(n)) {
            generated.add(n);
            if (monitor && (job.pos !== streamIndex || !monitor.stored(id))) monitor.enqueue(n,id);
          }
          if (!info.continuous && !rows[n].pick) {
            rows[n].pick = id;
            done++;
          }
          job.pos++;
        }
        if (results.some(r => r.value.n === current)) await takes();
        $('Progress').textContent = job.pos + ' / ' + job.total + ' 条';
        counter();
        paint(true);
      }
      if (job.pos === job.total) {
        opts.job = null;
        const autoplay = $('Auto').checked && !document.getElementById('books').hidden && job.end == null;
        if (autoplay && $('Missing').checked) {
          $('Missing').checked = false;
          filter();
        }
        message(
          '已完成 ' +
            job.total +
            ' 条' +
            (job.end != null ? '，在第 ' + (job.ids[0] + 1) + ' 句试听连续对话' : ''),
        );
      } else message('已暂停，进度已保存');
    } catch (e) {
      if (monitor) stopAudio();
      message('第 ' + (job.ids[Math.floor(job.pos / job.copies)] + 1) + ' 句已暂停 · ' + e.message);
    } finally {
      monitor?.finish();
      try {
        await persist();
      } finally {
        try {
          if (lanes > 1) await h.resize(1);
        } finally {
          generation = false;
          lock();
          if ($('Missing').checked) filter();
          h.end();
        }
      }
    }
  }
  $('Auto').addEventListener('change', () => { if (!$('Auto').checked) stopAudio(); });
  click('One', () => run(true));
  click('Run', () => run(false));
  click('Pause', () => {
    stop = true;
    message('当前生成完成后暂停');
  });
  click('Cancel', async () => {
    await persist({ ...opts, job: null });
    lock();
    message('任务已结束，保留已生成的录音');
  });
  click('Export', () => {
    $('Range').textContent =
      '已选 ' + done + ' / ' + rows.length + ' 句' + (done < rows.length ? '，跳过未生成的台词' : '');
    $('ExportMsg').textContent = '';
    $('Download').disabled = !done;
    $('Output').showModal();
  });
  click('Download', async () => {
    if (!$('Gap').reportValidity()) return;
    $('Download').disabled = true;
    $('ExportMsg').textContent = '正在打包…';
    try {
      const data = await api('export', { book, gap: +$('Gap').value, folders: $('Folders').checked }, true);
      save(data, $('Title').textContent + '.zip');
      $('Output').close();
    } catch (e) {
      $('ExportMsg').textContent = e.message;
    } finally {
      $('Download').disabled = false;
    }
  });
  return {
    open: guard(async () => {
      if (!book && !loading) await projects();
      paint(true);
    }),
    importDialogue(text) {
      if (generation) return message('请先暂停生成');
      if ((file || $('Paste').value.trim()) && !confirm('用当前台词替换导入预览？')) return;
      clearSource();
      $('Paste').value = text;
      showImport();
      parse();
    },
    close: stopAudio,
    refreshVoice, refreshTakes:()=>takes().catch(report),
    setRefs:guard(setRefs),
    get inherited(){return !opts.manual?.[current]},
    get selectionKey(){return rows[current] && book+':'+current},
    get selection(){return rows[current] && voice(current)},
    get refs(){return rows[current] ? voice(current).refs : []},
    get running() {
      return generation;
    },
  };
}
