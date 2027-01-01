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
  // Clicking another mood immediately after a shortcut changes that mood.
  // Preserve free-form directions, other kinds of cues and the selected words.
  const previous = value.slice(0, start).match(/\[([^\[\]\n]+)\]$/);
  const group = groups.slice(0, 2).find(g => g.slice(1).flat().includes(tag));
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
