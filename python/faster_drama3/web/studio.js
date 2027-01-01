// Plain text directions stay editable and use the same prompt as the CLI.
const groups = [
  [['Mood', '情绪'], ['happy', '开心'], ['playful', '俏皮'], ['angry', '生气'], ['hurt', '委屈'],
    ['surprised', '惊讶'], ['nervous', '紧张'], ['dejected', '低落'], ['excited', '兴奋']],
  [['Delivery', '语气'], ['whispering', '小声'], ['smiling', '笑着说'], ['gentle', '温柔'],
    ['serious', '认真'], ['speaking quickly', '语速加快'], ['slowly', '慢慢地说'], ['choked up', '哽咽']],
  [['Sounds', '动作'], ['laughs', '笑'], ['sighs', '叹气'], ['chuckles', '轻笑'], ['gasps', '倒吸一口气']],
];

export function directionEdit(value, start, end, tag) {
  const token = '[' + tag + ']';
  const delivery = groups.slice(0, 2).find(g => g.slice(1).flat().includes(tag));
  if (delivery && start === end && start === value.length && start && !value.endsWith(']')) {
    // Typing a complete line and then choosing a mood is the common case.
    start = end = value.lastIndexOf('\n') + 1;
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

export function directions(text, row, more, t) {
  const button = pair => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = t(...pair);
    b.onclick = () => {
      const {start, end, token} = directionEdit(text.value, text.selectionStart, text.selectionEnd, b.textContent);
      text.focus({preventScroll: true});
      text.setRangeText(token, start, end, 'end');
      text.dispatchEvent(new Event('input', {bubbles: true}));
    };
    return b;
  };
  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'quiet';
  toggle.setAttribute('aria-controls', more.id);
  function caption() {
    toggle.setAttribute('aria-expanded', String(!more.hidden));
    toggle.textContent = more.hidden ? t('More tags ▾', '更多标签 ▾') : t('Less ▴', '收起 ▴');
  }
  toggle.onclick = () => { more.hidden = !more.hidden; caption(); };
  caption();
  const common = [groups[0][1], groups[0][2], groups[0][3], groups[1][1], groups[1][2], groups[2][2]];
  row.replaceChildren(...common.map(button), toggle);
  more.replaceChildren();
  for (const [category, ...tags] of groups) {
    const line = document.createElement('div');
    line.className = 'directions';
    const label = document.createElement('span');
    label.textContent = t(...category);
    line.append(label, ...tags.filter(pair => !common.includes(pair)).map(button));
    more.append(line);
  }
}

export async function library(body, t, signal) {
  const response = await fetch('/preview/references', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body), signal,
  });
  const data = await response.json();
  if (response.ok) return data;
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
const whisper = '<whisper>';
const speaker = i => '<|speaker:' + i + '|>';

export function suggestions(value, caret, t) {
  const match = value.slice(0, caret).match(/(\[|<)([^\[\]<>\n]*)$/);
  if (!match) return [];
  const query = match[2].toLowerCase();
  const options = match[1] === '<'
    ? [whisper, ...Array.from({length: 16}, (_, i) => speaker(i))]
    : [...new Set(['laughs', 'sighs', ...groups.flatMap(g => g.slice(1).map(pair => t(...pair))),
      ...groups.flatMap(g => g.slice(1).map(pair => pair[0]))])].map(s => '[' + s + ']');
  return options.filter(s => s.slice(1, -1).includes(query)).slice(0, 7);
}

export function cueEdit(value, start, end, tag) {
  const close = tag.startsWith('<') ? '>' : ']';
  const prefix = value.slice(0, start).match(/(\[|<)[^\[\]<>\n]*$/);
  const inside = start === end && prefix?.[1] === tag[0];
  if (inside) {
    start = prefix.index;
    const rest = value.slice(end).match(/^[^\[\]<>\n]*[\]>]/);
    if (rest?.[0].endsWith(close)) end += rest[0].length;
  }
  const cursor = start + tag.length;
  if (tag !== whisper) return {start, end: inside ? end : start, token: tag, cursor};
  const words = inside ? '' : value.slice(start, end);
  return {start, end, token: tag + words + '</whisper>', cursor: cursor + words.length};
}

export function cueEditor(text, menu, guide, t) {
  let active = 0;
  function hide() {
    menu.hidden = true;
    menu.replaceChildren();
  }
  function insert(tag) {
    const edit = cueEdit(text.value, text.selectionStart, text.selectionEnd, tag);
    text.setRangeText(edit.token, edit.start, edit.end, 'end');
    text.setSelectionRange(edit.cursor, edit.cursor);
    text.focus({preventScroll: true});
    hide();
  }
  function render() {
    hide();
    if (text.selectionStart !== text.selectionEnd) return;
    const options = suggestions(text.value, text.selectionStart, t);
    if (!options.length) return;
    active = 0;
    for (const tag of options) {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = tag;
      b.onmousedown = e => e.preventDefault();
      b.onclick = () => insert(tag);
      menu.append(b);
    }
    menu.firstChild.className = 'current';
    menu.hidden = false;
  }
  text.oninput = e => {
    if (e.isComposing) return;
    const i = text.selectionStart;
    if (e.inputType === 'insertText' && (e.data === '[' || e.data === '<')) {
      const close = e.data === '[' ? ']' : '>';
      if (text.value[i] !== close) text.setRangeText(close, i, i, 'start');
    }
    render();
  };
  text.oncompositionend = render;
  text.onclick = render;
  text.onblur = e => { if (!menu.contains(e.relatedTarget)) hide(); };
  text.onkeydown = e => {
    if (e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return;
    const i = text.selectionStart;
    const pair = text.value.slice(i - 1, i + 1);
    if (i === text.selectionEnd && (e.key === ']' || e.key === '>') && text.value[i] === e.key) {
      e.preventDefault();
      if (e.key === '>' && text.value.slice(0, i + 1).endsWith(whisper) &&
          !text.value.slice(i + 1).includes('</whisper>')) {
        insert(whisper);
      } else {
        text.setSelectionRange(i + 1, i + 1);
        hide();
      }
    } else if (e.key === 'Backspace' && i === text.selectionEnd && (pair === '[]' || pair === '<>')) {
      e.preventDefault();
      text.setRangeText('', i - 1, i + 1, 'end');
      hide();
    } else if (!menu.hidden) {
      const list = menu.children;
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        list[active].className = '';
        active = (active + (e.key === 'ArrowDown' ? 1 : -1) + list.length) % list.length;
        list[active].className = 'current';
      } else if (e.key === 'Enter' || (e.key === 'Tab' && !e.shiftKey)) {
        e.preventDefault();
        list[active].click();
      } else if (['Escape','ArrowLeft','ArrowRight','Home','End'].includes(e.key)) hide();
    }
  };
  hide();
  const rows = [
    [t('Line style', '整句语气'), t('[quietly, a little nervous]', '[轻声，有点紧张]'), t('Before a line. Describe it freely.', '放在句首，可以自己写。')],
    [t('Event', '动作'), '[sighs]', t('Sigh here. Try [laughs] for laughter.', '在这里叹气。笑声可用 [laughs]。')],
    [t('Whisper', '局部耳语'), whisper, t('Select words first to wrap them.', '先选中台词，再点击包住这几个字。')],
    [t('Speaker', '说话人'), speaker(0), t('Start a turn (0–15). This panel combines clips of one voice.', '换人时放在句首，编号 0–15。追加参考用于同一音色。')],
  ];
  guide.replaceChildren();
  for (const [label, tag, note] of rows) {
    const row = guide.insertRow();
    row.insertCell().textContent = label;
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = tag === whisper ? tag + t('hello', '你好') + '</whisper>' : tag;
    b.onclick = () => insert(tag);
    row.insertCell().append(b);
    row.insertCell().textContent = note;
  }
}
