function table(text, sep) {
  const rows = [];
  let row = [],
    value = '',
    quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '"' && quoted && text[i + 1] === '"') {
      value += '"';
      i++;
    } else if (c === '"' && (quoted || !value)) quoted = !quoted;
    else if (!quoted && (c === sep || c === '\n')) {
      row.push(value.trim());
      value = '';
      if (c === '\n') {
        rows.push(row);
        row = [];
      }
    } else value += c;
  }
  if (quoted) throw Error('表格中有未闭合的双引号');
  if (row.length || value) rows.push([...row, value.trim()]);
  const header = rows.shift();
  if (!header?.length || new Set(header).size !== header.length) throw Error('请检查表头是否缺失或重复');
  return rows
    .filter((r) => r.some(Boolean))
    .map((r, i) => {
      if (r.length !== header.length) throw Error('第 ' + (i + 2) + ' 行列数与表头不一致');
      return Object.fromEntries(header.map((k, j) => [k, r[j]]));
    });
}
const get = (obj, path) =>
  path.split('.').reduce((v, k) => (v != null && Object.hasOwn(v, k) ? v[k] : undefined), obj);
const aliases = {
  text: [
    '台词',
    '文本',
    '内容',
    '字幕',
    '原文',
    'text',
    'content',
    'dialogue',
    'line',
    'sentence',
    'message',
  ],
  role: [
    '角色',
    '姓名',
    '说话人',
    '人物',
    '角色名',
    'speaker',
    'role',
    'character',
    'name',
    'actor',
    'voice',
  ],
  mood: ['情绪', '语气', '标签', 'emotion', 'style', 'mood'],
  name: ['文件名', '编号', 'filename', 'file', 'voice_id', 'id'],
};
function structured(records, opts) {
  if (!Array.isArray(records)) throw Error('请填写台词数组路径，例如 data.dialogues');
  return records.map((record, i) => {
    if (typeof record === 'string') return { role: '', text: record };
    if (!record || typeof record !== 'object') throw Error('第 ' + (i + 1) + ' 条格式错误');
    const keys = Object.keys(record);
    const field = (k) => {
      const v = opts[k]
        ? get(record, opts[k])
        : record[keys.find((s) => aliases[k].includes(s.trim().toLowerCase()))];
      return typeof v === 'string' || typeof v === 'number' ? String(v).trim() : '';
    };
    const text = field('text'),
      mood = field('mood');
    if (i === 0)
      for (const key of ['role', 'mood', 'name']) {
        if (opts[key] && !records.some((r) => get(r, opts[key]) != null))
          throw Error('找不到字段 ' + opts[key]);
      }
    if (!text) throw Error('第 ' + (i + 1) + ' 条缺少台词，请检查字段映射');
    return {
      role: field('role'),
      text: (mood ? '[' + mood.replace(/^\[|\]$/g, '') + ']' : '') + text,
      name: field('name'),
    };
  });
}
function ms(code) {
  const parts = code.trim().replace(',', '.').split(':').map(Number);
  const n = Math.round(parts.reduce((t, x) => 60 * t + x, 0) * 1000);
  if (parts.length < 2 || !Number.isFinite(n) || n < 0) throw Error('字幕时间格式错误');
  return n;
}
function dialogue(value, force) {
  if (force) return { role: '', text: value };
  const m =
    value.match(/^【([^】\n]+)】\s*(.*)$/s) ||
    value.match(/^([^:：<>\[\]，。！？,!?。\n]{1,32})\s*[：:](?!\d|\/\/)\s*(.+)$/s);
  return m ? { role: m[1].trim(), text: m[2].trim() } : { role: '', text: value };
}
function subtitles(src, ext, force) {
  const rows = [];
  function add(start, end, value, actor = '') {
    const v = value.match(/^<v\s+([^>]+)>/i);
    const row = dialogue(
      value.replace(/<\/?(?:v(?: [^>]*)?|b|i|u|c(?:\.[^>]+)?)>/gi, '').trim(),
      force || actor || v,
    );
    if (!force && (actor || v)) row.role = actor || v[1];
    const entities = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };
    row.text = row.text.replace(/&(amp|lt|gt|quot|apos|nbsp|#\d+|#x[\da-f]+);/gi, (_, key) =>
      key.startsWith('#')
        ? String.fromCodePoint(Number(key.slice(1).replace(/^x/i, '0x')))
        : entities[key.toLowerCase()],
    );
    if (row.text) rows.push({ ...row, start: ms(start), end: ms(end) });
  }
  if (ext === 'ass') {
    let fields = 'layer,start,end,style,name,marginl,marginr,marginv,effect,text'.split(',');
    for (const line of src.split('\n')) {
      if (/^Format:.*Start.*End/i.test(line))
        fields = line
          .slice(7)
          .toLowerCase()
          .split(',')
          .map((s) => s.trim());
      if (!/^Dialogue:/i.test(line)) continue;
      const values = line.slice(9).split(',');
      const field = (k) => values[fields.indexOf(k)]?.trim() || '';
      add(
        field('start'),
        field('end'),
        values
          .slice(fields.indexOf('text'))
          .join(',')
          .replace(/\{\\[^}]*\}/g, '')
          .replace(/\\[Nn]/g, ' '),
        field('name') || field('actor'),
      );
    }
  } else {
    for (const block of src.split(/\n[ \t]*\n+/)) {
      const m = block.match(/^([\d:.,]+)\s*-->\s*([\d:.,]+)[^\n]*\n([\s\S]+)/m);
      if (!m && block.trim() && !/^(WEBVTT|NOTE|STYLE|REGION)\b/.test(block))
        throw Error('字幕第 ' + (rows.length + 1) + ' 段缺少有效时间轴');
      if (m) add(m[1], m[2], m[3].replace(/\n/g, ' '));
    }
  }
  if (!rows.length || rows.some((r) => r.end <= r.start)) throw Error('未找到有效字幕，请检查时间轴');
  return rows;
}
function split(text, mode, limit) {
  if (mode !== 'sentence' && mode !== 'smart') return [text];
  const out = [];
  let s = '',
    depth = 0,
    tag = false;
  for (const c of text) {
    s += c;
    if (c === '[' || c === '<') tag = true;
    if (c === ']' || c === '>') {
      tag = false;
      if (/<(slow|emphasis|whisper)>$/.test(s)) depth++;
      if (/<\/(slow|emphasis|whisper)>$/.test(s)) depth = Math.max(0, depth - 1);
    }
    if (tag || depth) continue;
    const end = /[。！？!?]/.test(c) || (c === '.' && !/\d\.$/.test(s));
    if (
      mode === 'sentence'
        ? end
        : (end && s.length >= limit / 2) ||
          (s.length >= limit && /[，,；;、 ]/.test(c)) ||
          s.length >= limit * 1.5
    ) {
      if (s.trim()) out.push(s.trim());
      s = '';
    }
  }
  if (s.trim()) out.push(s.trim());
  return out;
}
export function detectFormat(source, filename = '') {
  const ext = filename.toLowerCase().split('.').pop().replace(/^cvs$/, 'csv');
  const sample = source.slice(0, 8192).trim();
  if (/^WEBVTT\b/.test(sample)) return 'vtt';
  if (/^\[Events\]|^Dialogue:\s*\d+,/im.test(sample)) return 'ass';
  if (/^\d+:\d\d(?::\d\d)?[.,]\d+\s*-->/m.test(sample)) return 'srt';
  if (/^[{[]/.test(sample) && (/^\{\s*"|^\[\s*["{]/.test(sample))) {
    if (/^\{.*\}\s*\n\s*\{/.test(sample)) return 'jsonl';
    return ext === 'jsonl' ? ext : 'json';
  }
  if (['csv','tsv','json','jsonl','md','vtt','srt','ass'].includes(ext)) return ext;
  const header = sample.split('\n',1)[0];
  if (header.includes('\t')) return 'tsv';
  if (header.includes(',') && /(?:^|,)\s*["']?(?:text|line|台词|内容|文本|dialogue|speaker|角色)["']?\s*(?:,|$)/i.test(header)) return 'csv';
  return /^#{1,6}\s|^\*\*[^*]+\*\*[：:]/m.test(sample) ? 'md' : 'txt';
}

export function parseBook(source, format = 'txt', opts = {}) {
  const src = source
    .replace(/^\uFEFF/, '')
    .replace(/\r\n?/g, '\n')
    .trim();
  const force = opts.single,
    mode = opts.split || 'line';
  let rows = [];
  if (['srt', 'vtt', 'ass'].includes(format)) rows = subtitles(src, format, force);
  else if (['json', 'jsonl', 'csv', 'tsv', 'cvs'].includes(format)) {
    let data;
    if (format === 'json') {
      const obj = JSON.parse(src);
      data = opts.path
        ? get(obj, opts.path)
        : Array.isArray(obj)
          ? obj
          : Object.values(obj).find(Array.isArray) || [obj];
    } else if (format === 'jsonl')
      data = src.split('\n').flatMap((s, i) => {
        if (!s.trim()) return [];
        try {
          return [JSON.parse(s)];
        } catch {
          throw Error('第 ' + (i + 1) + ' 行 JSON 无效');
        }
      });
    else data = table(src, format === 'tsv' ? '\t' : ',');
    rows = structured(data, opts);
  } else {
    const lines = src.split('\n');
    let join = false;
    let chapter = '';
    for (let i = 0; i < lines.length; i++) {
      let value = lines[i].trim();
      if (!value) {
        if (mode !== 'whole') join = false;
        continue;
      }
      if (format === 'md') {
        if (/^#+\s/.test(value)) {
          join = false;
          chapter = value.replace(/^#+\s+/, '');
          continue;
        }
        value = value
          .replace(/^([-*+>]\s+)/, '')
          .replace(/\*\*|__|\x60/g, '')
          .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1');
      }
      const next = lines[i + 1]?.trim();
      if (!force && /^[\p{L}\d_· ]{1,24}$/u.test(value) && /^「.*」$/.test(next || '')) {
        rows.push({ role: value, text: next.slice(1, -1), chapter });
        i++;
        join = false;
      } else {
        const r = dialogue(value, force);
        if (join && !r.role && !rows.at(-1).role) rows.at(-1).text += '\n' + r.text;
        else rows.push({ ...r, chapter });
        join = mode === 'paragraph' || mode === 'whole';
      }
    }
  }
  const result = [];
  for (const row of rows) {
    if (!row.text.trim()) throw Error('存在空台词，请检查原稿');
    if (force) row.role = '';
    const texts = row.start != null ? [row.text] : split(row.text, mode, opts.limit || 100);
    for (const text of texts) result.push({ ...row, text });
  }
  if (!result.length) throw Error('没有可导入的台词');
  return result;
}
if (typeof self !== 'undefined' && typeof document === 'undefined')
  self.onmessage = async ({ data }) => {
    try {
      const { file, format, opts } = data;
      let text = data.text;
      if (file) {
        const bytes = await file.arrayBuffer();
        const a = new Uint8Array(bytes, 0, Math.min(2, bytes.byteLength));
        try {
          text = new TextDecoder(a[0] === 255 && a[1] === 254 ? 'utf-16le' : 'utf-8', { fatal: true }).decode(
            bytes,
          );
        } catch {
          text = new TextDecoder('gb18030', { fatal: true }).decode(bytes);
        }
      }
      const detected = format === 'auto' ? detectFormat(text, file?.name) : format;
      self.postMessage({ format: detected, rows: parseBook(text, detected, opts) });
    } catch (e) {
      self.postMessage({ error: e.message });
    }
  };
