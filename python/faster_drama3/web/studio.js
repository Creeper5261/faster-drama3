// Plain text directions stay editable and use the same prompt as the CLI.
const groups = [
  [['Mood', '情绪'], ['happy', '开心'], ['playful', '俏皮'], ['angry', '生气'], ['hurt', '委屈'],
    ['surprised', '惊讶'], ['nervous', '紧张'], ['dejected', '低落'], ['excited', '兴奋']],
  [['Delivery', '语气'], ['whispering', '小声'], ['smiling', '笑着说'], ['gentle', '温柔'],
    ['serious', '认真'], ['speaking quickly', '语速加快'], ['slowly', '慢慢地说'], ['choked up', '哽咽']],
  [['Sounds', '动作'], ['laughs', '笑'], ['sighs', '叹气'], ['chuckles', '轻笑'], ['gasps', '倒吸一口气'],
    ['pause', '停顿'], ['clears throat', '清嗓'], ['hesitates', '犹豫']],
];

export function directionEdit(value, start, end, tag) {
  const token = '[' + tag + ']';
  const delivery = groups.slice(0, 2).find(g => g.slice(1).flat().includes(tag));
  if (delivery && start === end && start === value.length && start && !value.endsWith(']')) {
    // Typing a complete line and then choosing a mood is the common case.
    start = end = value.lastIndexOf('\n') + 1;
    start += value.slice(start).match(/^<\|speaker:\d+\|>\s*/)?.[0].length || 0;
    end = start;
    const existing = value.slice(start).match(/^\[([^\]]+)\]/);
    if (existing && delivery.slice(1).flat().includes(existing[1])) end += existing[0].length;
  }
  // Clicking another mood immediately after a shortcut changes that mood.
  // Preserve free-form directions, other kinds of cues and the selected words.
  const previous = value.slice(0, start).match(/\[([^\[\]\n]+)\]$/);
  const group = delivery;
  if (start === end && previous && group?.slice(1).flat().includes(previous[1])) {
    return {start: previous.index, end, token};
  }
  if (/^\[[^\[\]\n]+\]$/.test(value.slice(start, end))) {
    return {start, end, token};
  }
  return {start, end: start, token};
}

// Browser editing keeps a tag insertion in the same undo stack as typed text.
export function applyCue(text, {start,end,token,cursor}) {
  text.focus({preventScroll:true});
  text.setSelectionRange(start,end);
  if (!document.execCommand?.('insertText',false,token)) {
    text.setRangeText(token,start,end,'end');
    text.dispatchEvent(new Event('input',{bubbles:true}));
  }
  if (cursor !== undefined) text.setSelectionRange(cursor,cursor);
}

export function directions(text, row, more, t) {
  const button = pair => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = t(...pair);
    b.onclick = () => {
      const {start, end, token} = directionEdit(text.value, text.selectionStart, text.selectionEnd, groups[2].includes(pair) ? pair[0] : b.textContent);
      text.focus({preventScroll: true});
      text.setRangeText(token, start, end, 'end');
      text.dispatchEvent(new Event('input', {bubbles: true}));
    };
    return b;
  };
  const common = [groups[0][1], groups[0][2], groups[0][3], groups[1][1], groups[1][2], groups[2][2]];
  row.replaceChildren(...common.map(button));
  more.replaceChildren();
  for (const [category, ...tags] of groups) {
    const line = document.createElement('div');
    line.className = 'directions';
    const label = document.createElement('span');
    label.textContent = t(...category);
    line.append(label, ...tags.map(button));
    more.append(line);
  }
}

export async function sourceDigest(source) {
  const hash = await crypto.subtle.digest('SHA-256', await source.arrayBuffer());
  return Array.from(new Uint8Array(hash), n => n.toString(16).padStart(2,'0')).join('');
}

export async function library(body, t, signal) {
  const headers = {'Content-Type': 'application/json'};
  const trace = body.source_sha256 && crypto.randomUUID();
  if (trace) headers['X-FD3-Import'] = trace;
  let response, data;
  try {
    response = await fetch('/preview/references', {
      method: 'POST', headers, body: JSON.stringify(body), signal,
    });
    if (body.action==='audio' && response.ok) return response.blob();
    data = await response.json();
  } catch (err) {
    if (!trace || signal?.aborted) throw err;
    const stage = response ? 'response' : 'fetch';
    console.warn('Import', trace, stage, response?.status, err.name);
    throw Object.assign(Error(t('Connection interrupted', '连接中断') + ' · ' + trace.slice(0,8)), {retryable:true});
  }
  if (trace && !response.ok) {
    console.warn('Import', trace, 'http', response.status, data?.error?.code);
    if ([408,429,500,502,503,504].includes(response.status))
      throw Object.assign(Error('HTTP ' + response.status + ' · ' + trace.slice(0,8)), {retryable:true});
  }
  if (response.ok) return data;
  if (data.error.code==='tag_conflict') throw Error('标签已在其他页面修改，请取消后重新打开')
  if (data.error.param==='tags') throw Error('有录音的标签超过 160 字，请缩短名称')
  if (data.error.code==='audio_conflict') throw Error(t('Different audio. Rename the file.', '同名录音内容不同，请改名后上传。'))
  if (response.status === 409) throw new Error(t('Choose another voice name.', '已有同名音色，请换一个名字。'));
  if (response.status === 404) throw new Error(t('Voice not found. Reload the page.', '音色已移除，请刷新页面。'));
  if (data.error.param === 'audio') throw new Error(t('Use a speech WAV up to 30 seconds.', '请选择 30 秒以内的人声 WAV。'));
  if (data.error.param === 'name') throw new Error(t('Check the voice name.', '请检查音色名称。'));
  throw new Error(t('Could not access saved voices. Check the library folder.', '无法访问常用音色，请检查音色目录的读写权限。'));
}

export function audition(audio, blob) {
  audio.pause();
  if (audio.src) URL.revokeObjectURL(audio.src);
  audio.removeAttribute('src');
  if (blob) audio.src = URL.createObjectURL(blob);
  else audio.load();
}

// Examples follow Fish Audio's Drama 3 "How to direct" panel. Wording is free-form.
const effects = [
  ['<whisper>', 'Whisper', '耳语', 'Keep it quiet', '小声说', 'Tell me, ', '悄悄告诉你，', 'it was me', '是我干的'],
  ['<slow>', 'Slow down', '放慢', 'Say it slowly', '拉慢语速', 'Take it ', '别着急，', 'step by step', '慢慢来'],
  ['<emphasis>', 'Emphasize', '强调', 'Stress these words', '加重语气', 'I said ', '我说的是', 'today', '今天'],
];
const scoped = effects.map(e => e[0]);
const speaker = i => '<|speaker:' + i + '|>';

export function cueName(tag, t) {
  const effect = effects.find(e => e[0] === tag);
  if (effect) return t(effect[1], effect[2]);
  const turn = tag.match(/^<\|speaker:(\d+)\|>$/);
  if (turn) return t('Speaker ', '说话人 ') + turn[1];
  const sound = groups[2].slice(1).find(([name]) => tag === '[' + name + ']');
  return sound ? t(...sound) : '';
}

export function suggestions(value, caret, t) {
  const match = value.slice(0, caret).match(/(\[|<)([^\[\]<>\n]*)$/);
  if (!match) return [];
  const query = match[2].toLowerCase();
  const options = match[1] === '<'
    ? [...scoped, ...Array.from({length: 16}, (_, i) => speaker(i))]
    : [...new Set(['laughs', 'sighs', ...groups.flatMap(g => g.slice(1).map(pair => t(...pair))),
      ...groups.flatMap(g => g.slice(1).map(pair => pair[0]))])].map(s => '[' + s + ']');
  return options.filter(s => s.slice(1, -1).includes(query) || cueName(s, t).toLowerCase().includes(query)).slice(0, 7);
}

export function cueEdit(value, start, end, tag) {
  const close = tag.startsWith('<') ? '>' : ']';
  const prefix = value.slice(0, start).match(/(\[|<)[^\[\]<>\n]*$/);
  const inside = start === end && prefix?.[1] === tag[0];
  if (inside) {
    start = prefix.index;
    const rest = value.slice(end).match(/^[^\[\]<>\n]*[\]>]/);
    if (rest?.[0].endsWith(close)) end += rest[0].length;
    const old = value.slice(start,end)
    if (scoped.includes(old) && value.slice(end).includes('</'+old.slice(1))) {
      return {start,end,token:old,cursor:end}
    }
  }
  const cursor = start + tag.length;
  if (!scoped.includes(tag)) return {start, end: inside ? end : start, token: tag, cursor};
  const words = inside ? '' : value.slice(start, end);
  return {start, end, token: tag + words + '</' + tag.slice(1), cursor: cursor + words.length};
}

// Keep the textarea as the text and undo owner. Pair markers by nesting,
// never by the first matching string elsewhere in the line.
export function cueElements(value) {
  const tags = [], stack = [];
  for (const m of value.matchAll(/\[[^\[\]\n]+\]|<\|speaker:\d+\|>|<(\/?)([A-Za-z][\w:-]*)>/g)) {
    const tag = {start:m.index, end:m.index + m[0].length};
    tags.push(tag);
    if (!m[2]) continue;
    if (!m[1]) stack.push({name:m[2], tag});
    else if (stack.at(-1)?.name === m[2]) {
      const open = stack.pop().tag;
      open.partner = tag;
      tag.partner = open;
    }
  }
  return tags;
}

export function removeCue(value, tag) {
  const other = tag.partner;
  if (!other) return {start:tag.start, end:tag.end, token:'', cursor:tag.start};
  const [open,close] = tag.start < other.start ? [tag,other] : [other,tag];
  const token = value.slice(open.end, close.start);
  return {start:open.start, end:close.end, token,
    cursor:open.start + (tag === open ? 0 : token.length)};
}

// Only measure layout when showing completions or resolving a click exactly
// at the boundary of a tag (including two adjacent tags).
function textMirror(text) {
  const css = getComputedStyle(text);
  const mirror = document.createElement('div');
  Object.assign(mirror.style, {
    position:'fixed', top:'0', left:'0', visibility:'hidden', pointerEvents:'none',
    boxSizing:'border-box', width:text.clientWidth + 'px', padding:css.padding,
    font:css.font, lineHeight:css.lineHeight, letterSpacing:css.letterSpacing,
    whiteSpace:css.whiteSpace, overflowWrap:css.overflowWrap, wordBreak:css.wordBreak,
    tabSize:css.tabSize, textAlign:css.textAlign, direction:css.direction,
  });
  return mirror;
}

function clickedCue(text, event, tags) {
  const i = text.selectionStart;
  const inside = tags.find(tag => tag.start < i && i < tag.end);
  if (inside) return inside;
  const adjacent = tags.filter(tag => tag.start === i || tag.end === i);
  if (!adjacent.length) return;
  const box = text.getBoundingClientRect();
  const x = event.clientX - box.left - text.clientLeft + text.scrollLeft;
  const y = event.clientY - box.top - text.clientTop + text.scrollTop;
  const mirror = textMirror(text);
  mirror.textContent = text.value;
  document.body.append(mirror);
  try {
    const range = document.createRange();
    return adjacent.find(tag => {
      range.setStart(mirror.firstChild, tag.start);
      range.setEnd(mirror.firstChild, tag.end);
      return [...range.getClientRects()].some(r => x >= r.left && x < r.right && y >= r.top && y <= r.bottom);
    });
  } finally {
    mirror.remove();
  }
}

function caretOffset(text) {
  const mirror = textMirror(text);
  const tail = document.createElement('span');
  tail.textContent = text.value.slice(text.selectionStart) || '\u200b';
  mirror.append(text.value.slice(0, text.selectionStart), tail);
  document.body.append(mirror);
  const first = tail.getClientRects()[0];
  const offset = {x:first.left, y:first.top, height:first.height};
  mirror.remove();
  return offset;
}

export function cueEditor(text, menu, guide, t, palette, onExample) {
  const meanings = document.getElementById('meanings');
  function explain() {
    if (!guide) return;
    const tags = new Set(text.value.match(/<[^<>\n]+>|\[[^\[\]\n]+\]/g) || []);
    const labels = [];
    for (const tag of tags) {
      const label = cueName(tag, t);
      if (label) labels.push(tag + ' ' + label);
    }
    meanings.textContent = labels.join('  ·  ');
    meanings.hidden = !labels.length;
  }
  explain();
  let active = 0;
  const floating = menu.id === 'completion' || menu.id === 'bSuggest';
  let caret, events, observer;
  function position() {
    const box = text.getBoundingClientRect();
    const x = box.left + text.clientLeft + caret.x - text.scrollLeft;
    const y = box.top + text.clientTop + caret.y - text.scrollTop;
    const below = y + caret.height + 6;
    const space = innerHeight - below - 8;
    const above = space < 150 && y - 14 > space;
    menu.style.maxHeight = Math.min(150, Math.max(0, above ? y - 14 : space)) + 'px';
    menu.style.left = Math.max(8, Math.min(x, innerWidth - menu.offsetWidth - 8)) + 'px';
    menu.style.top = (above ? y - 6 - menu.offsetHeight : below) + 'px';
    menu.style.visibility = y + caret.height <= Math.max(0,box.top) || y >= Math.min(innerHeight,box.bottom)
      ? 'hidden' : '';
  }
  function hide() {
    events?.abort();
    observer?.disconnect();
    menu.hidden = true;
    menu.replaceChildren();
  }
  function insert(tag) {
    const edit = cueEdit(text.value, text.selectionStart, text.selectionEnd, tag);
    applyCue(text,edit);
    hide();
  }
  function render() {
    explain();
    hide();
    if (text.selectionStart !== text.selectionEnd) return;
    let options = suggestions(text.value, text.selectionStart, t);
    const match = text.value.slice(0, text.selectionStart).match(/(\[|<)([^\[\]<>\n]*)$/);
    const items=match && palette?.();
    if (items && match) {
      const query = match[2].toLowerCase();
      options = [...new Set(items.filter(({name, token}) => token.startsWith(match[1]) &&
        (name.toLowerCase().includes(query) || token.slice(1, -1).toLowerCase().includes(query)))
        .map(item => item.token).concat(options))].slice(0, 7);
    }
    if (!options.length) return;
    active = 0;
    for (const tag of options) {
      const b = document.createElement('button');
      b.type = 'button';
      const label = items?.find(item => item.token === tag)?.name || cueName(tag, t);
      b.textContent = label && '[' + label + ']' !== tag ? label + '  ' + tag : tag;
      b.onmousedown = e => e.preventDefault();
      b.onclick = () => insert(tag);
      menu.append(b);
    }
    menu.firstChild.className = 'current';
    menu.hidden = false;
    menu.scrollTop = 0;
    if (floating) {
      caret = caretOffset(text);
      position();
      events = new AbortController();
      const { signal } = events;
      window.addEventListener('scroll', e => {
        if (e.target !== menu && (e.target === document || e.target.contains?.(text))) position();
      }, {capture:true, passive:true, signal});
      window.addEventListener('resize', position, {signal});
      const width = text.clientWidth;
      observer = new ResizeObserver(() => {
        if (signal.aborted) return;
        if (text.clientWidth !== width) caret = caretOffset(text);
        position();
      });
      observer.observe(text);
    }
  }
  let raw;
  function editingMarker() {
    if (!raw) return false;
    raw.end += text.value.length - raw.length;
    raw.length = text.value.length;
    if (text.selectionStart < raw.start || text.selectionEnd > raw.end) raw = null;
    return !!raw;
  }
  text.oninput = e => {
    if (e.isComposing) return;
    if (editingMarker()) {
      hide();
      explain();
      return;
    }
    const i = text.selectionStart;
    if (e.inputType === 'insertText' && (e.data === '[' || e.data === '<')) {
      const close = e.data === '[' ? ']' : '>';
      if (text.value[i] !== close) text.setRangeText(close, i, i, 'start');
    }
    render();
  };
  text.oncompositionend = () => raw ? explain() : render();
  text.onclick = e => {
    if (e.detail === 1 && editingMarker() && text.selectionStart > raw.start && text.selectionEnd < raw.end) {
      hide();
      return;
    }
    const marker = e.detail === 2 && cueElements(text.value).find(tag =>
      tag.start < text.selectionEnd && text.selectionStart < tag.end);
    raw = marker && {start:marker.start, end:marker.end, length:text.value.length};
    if (e.detail === 1 && !e.shiftKey) {
      const select = () => {
        if (document.activeElement !== text || raw || text.selectionStart !== text.selectionEnd) return;
        const tag = clickedCue(text, e, cueElements(text.value));
        if (!tag) return;
        text.setSelectionRange(tag.start, tag.end);
        hide();
        return true;
      };
      // Edge collapses an existing selection after dispatching click. Leave
      // drag selections intact and recheck only after that native action.
      if (text.selectionStart !== text.selectionEnd) setTimeout(select, 0);
      else if (select()) return;
    }
    if (raw) hide();
    else render();
  };
  text.onblur = e => {
    raw = false;
    if (!menu.contains(e.relatedTarget)) hide();
  };
  function erase(backward) {
    if (editingMarker() || text.readOnly || text.disabled) return false;
    const {selectionStart:a, selectionEnd:b, value} = text;
    if (a === b && !(backward ? ']>'.includes(value[a-1]) : '[<'.includes(value[a]))) return false;
    const tag = cueElements(value).find(t => a !== b ? t.start === a && t.end === b :
      backward ? t.end === a : t.start === a);
    if (!tag) return false;
    applyCue(text, removeCue(value, tag));
    hide();
    return true;
  }
  text.addEventListener('beforeinput', e => {
    if (e.isComposing || !e.cancelable) return;
    if (['deleteContentBackward','deleteContentForward','deleteByCut'].includes(e.inputType) &&
        erase(e.inputType === 'deleteContentBackward')) e.preventDefault();
  });
  text.onkeydown = e => {
    if (e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return;
    if (editingMarker()) {
      if (e.key === 'Escape') raw = false;
      return;
    }
    const i = text.selectionStart;
    if (!e.shiftKey && (e.key === 'Backspace' || e.key === 'Delete') && erase(e.key === 'Backspace')) {
      e.preventDefault();
      return;
    }
    if (!e.shiftKey && i === text.selectionEnd && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      const left = e.key === 'ArrowLeft';
      const atTag = left ? ']>'.includes(text.value[i-1]) : '[<'.includes(text.value[i]);
      const tag = atTag && cueElements(text.value).find(t => left ? t.end === i : t.start === i);
      if (tag) {
        e.preventDefault();
        const to = left ? tag.start : tag.end;
        text.setSelectionRange(to,to);
        hide();
        return;
      }
    }
    const pair = text.value.slice(i - 1, i + 1);
    if (i === text.selectionEnd && (e.key === ']' || e.key === '>') && text.value[i] === e.key) {
      e.preventDefault();
      const opening = scoped.find(tag => text.value.slice(0, i + 1).endsWith(tag));
      if (e.key === '>' && opening && !text.value.slice(i + 1).includes('</' + opening.slice(1))) {
        insert(opening);
      } else {
        text.setSelectionRange(i + 1, i + 1);
        hide();
      }
    } else if (e.key === 'Backspace' && i === text.selectionEnd && (pair === '[]' || pair === '<>')) {
      e.preventDefault();
      text.setRangeText('', i - 1, i + 1, 'end');
      text.dispatchEvent(new Event('input',{bubbles:true}));
      hide();
    } else if (!menu.hidden) {
      const list = menu.children;
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        list[active].className = '';
        active = (active + (e.key === 'ArrowDown' ? 1 : -1) + list.length) % list.length;
        list[active].className = 'current';
        list[active].scrollIntoView({block:'nearest'});
      } else if (e.key === 'Enter' || (e.key === 'Tab' && !e.shiftKey)) {
        e.preventDefault();
        list[active].click();
      } else if (['Escape','ArrowLeft','ArrowRight','Home','End'].includes(e.key)) hide();
    }
  };
  hide();
  if (!guide) return;
  const rows = [
    ...effects.map(([tag,en,zh,a,b,c,d,e,f]) => [t(en,zh), tag, t(c,d), t(e,f), t(a,b)]),
    [t('Free text', '自由写'), t('[just woke up, barely awake]', '[刚睡醒，迷迷糊糊地问]'), '', t('What time is it?', '几点了？')],
    [t('Free text', '自由写'), t('[suddenly realizes they’re late, almost shouting]', '[突然发现要迟到了，急得喊出来]'), '', t('What time is it?', '几点了？')],
    [t('Pause', '停顿'), '[pause]', t('Wait.', '等一下。'), t('Now!', '好了！')],
    [t('Laugh', '笑声'), '[laughs]', '', t('Really?', '真的吗？')],
    [t('Dialogue', '换人'), speaker(1), '', t('Second voice', '换成说话人 1')],
  ];
  guide.replaceChildren();
  for (const [label, tag, before, words, hint] of rows) {
    const row = guide.insertRow();
    if (palette?.cueKind) row.dataset.cue = palette.cueKind(tag);
    const name = document.createElement('button');
    name.type = 'button';
    name.textContent = label + t(':', '：');
    name.onclick = () => (onExample || insert)(tag);
    row.insertCell().append(name);
    const b = document.createElement('button');
    b.type = 'button';
    const opening = document.createElement('strong');
    opening.textContent = tag;
    b.append(before, opening, words);
    if (scoped.includes(tag)) {
      const closing = document.createElement('strong');
      closing.textContent = '</' + tag.slice(1);
      b.append(closing);
    }
    b.title = hint || tag;
    b.onclick = name.onclick;
    row.insertCell().append(b);
  }
}
