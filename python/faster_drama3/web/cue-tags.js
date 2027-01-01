// A personal palette of prompt shortcuts, independent of clip metadata.
import { library } from './studio.js';
const lang = (_, zh) => zh;
const split = (s) => s.split(/[,，;；、\s]+/).filter(Boolean);
const effects = ['<emphasis>', '<slow>', '<whisper>'];
const fresh = () => [
  {
    name: '情绪',
    items: ['开心', '俏皮', '委屈', '紧张', '低落', '生气'].map((name) => ({ name, token: '[' + name + ']' })),
  },
  {
    name: '动作',
    items: [
      ['笑声', '[laughs]'],
      ['停顿', '[pause]'],
      ['叹气', '[sighs]'],
      ['清嗓', '[clears throat]'],
      ['犹豫', '[hesitates]'],
      ['轻笑', '[chuckles]'],
    ].map(([name, token]) => ({ name, token })),
  },
  { name: '局部', items: ['强调', '放慢', '耳语'].map((name, i) => ({ name, token: effects[i] })) },
];

const normal = (s) => s.trim().normalize('NFKC').toLowerCase().replace(/\s+/g, ' ');
export function cueToken(value) {
  const token = value.trim().replaceAll('［', '[').replaceAll('］', ']');
  if (effects.includes(token)) return token;
  const content = (token.match(/^\[([^\n]+)\]$/)?.[1] ?? token).trim();
  if (!content || content.length > 100 || /[\[\]<>\n\r]/.test(content)) return '';
  return '[' + content + ']';
}

function validate(groups, ref) {
  if (!Array.isArray(groups) || !groups.length) throw Error('请保留一个分组');
  const identity = ref ? (s) => s : normal;
  const names = new Set(),
    labels = new Set(),
    tokens = new Set();
  for (const { name, items } of groups) {
    if (!name.trim() || name.length > 24 || !Array.isArray(items)) throw Error('请填写分组名称');
    if (names.has(normal(name))) throw Error('已经有同名分组');
    names.add(normal(name));
    for (const item of items) {
      if (!item.name.trim() || item.name.length > (ref ? 160 : 24)) throw Error('请填写 1 至 24 个字的标签名');
      if (!item.token || (!ref && cueToken(item.token) !== item.token)) throw Error('标签格式不正确');
      if (tokens.has(identity(item.token))) throw Error('已有这个标签，可以直接修改分组');
      if (labels.has(identity(item.name))) throw Error('已用过这个显示名称，请换一个');
      labels.add(identity(item.name));
      tokens.add(identity(item.token));
    }
  }
  return groups;
}

function el(tag, cls = '', text = '') {
  const node = document.createElement(tag);
  if (tag === 'dialog') node.setAttribute('closedby', 'any');
  node.className = cls;
  node.textContent = text;
  return node;
}

function action(name, run, cls = '', title = '') {
  const b = el('button', cls, name);
  b.type = 'button';
  b.onclick = run;
  if (title) {
    b.title = title;
    b.setAttribute('aria-label', title);
  }
  return b;
}

export function cuePalette(panel, insert, notify, refs = null) {
  const ref = !!refs,
    kind = ref ? 'reference' : 'expression';
  let groups = ref ? [{ name: '未分组', items: [] }] : fresh(),
    current = '',
    active = 0,
    before,
    draft,
    previous,
    version = 0,
    saving = false;
  const tabs = el('div', 'cueTabs'),
    list = el('div', 'cueChips');
  const open = action('管理标签', manage, 'cueManage', ref ? '管理参考标签' : '管理表达标签');
  open.disabled = true;
  panel.closest('section').querySelector('.head').append(open);
  const filter = el('select'),
    picker = el('div', 'referencePicker');
  if (ref) {
    filter.ariaLabel = '按参考标签筛选';
    document.getElementById('clipFilters').append(filter);
    filter.onchange = () => refs.filter(filter.value);
    const input = document.getElementById('clip-tags');
    input.parentElement.before(picker);
    input.oninput = refreshPicker;
  } else panel.replaceChildren(tabs, list);
  function refreshPicker() {
    const input = document.getElementById('clip-tags');
    const selected = new Set(split(input.value));
    picker.replaceChildren();
    for (const g of groups) {
      if (!g.items.length) continue;
      const row = el('div', 'cueChips');
      row.append(el('small', '', g.name));
      for (const { name } of g.items) {
        const b = action(name, () => {
          if (selected.has(name)) selected.delete(name);
          else selected.add(name);
          const value = [...selected].join(' ');
          if (value.length > 160) {
            selected.delete(name);
            document.getElementById('clip-status').textContent = '标签总长度不能超过 160 个字';
            return;
          }
          input.value = value;
          b.setAttribute('aria-pressed', selected.has(name));
        });
        b.setAttribute('aria-pressed', selected.has(name));
        row.append(b);
      }
      picker.append(row);
    }
  }
  function merge() {
    if (!ref) return;
    const known = new Set(groups.flatMap((g) => g.items.map((i) => i.name)));
    for (const opt of refs.db.values())
      for (const name of split(opt.dataset.tags)) {
        if (known.has(name)) continue;
        known.add(name);
        let group = groups.find((g) => g.name === '未分组');
        if (!group) {
          group = { name: '未分组', items: [] };
          groups.push(group);
        }
        group.items.push({ name, token: name });
      }
  }
  function paintReference() {
    merge();
    const value = filter.value;
    filter.replaceChildren(new Option('全部标签', ''), new Option('未打标签', '-'));
    for (const group of groups) {
      const opt = el('optgroup');
      opt.label = group.name;
      for (const item of group.items) opt.append(new Option(item.name, '+' + item.name));
      if (opt.children.length) filter.append(opt);
    }
    filter.value = value;
    if (filter.selectedIndex < 0) filter.selectedIndex = 0;
    if (value !== filter.value) refs.filter(filter.value);
    refreshPicker();
  }
  async function load() {
    const result = await library({ action: 'palette', kind }, lang);
    if (modal.open) return;
    version = result.version;
    groups = result.groups ? validate(result.groups, ref) : ref ? [{ name: '未分组', items: [] }] : fresh();
    if (ref) refs.changed(result.tags, true);
    paint();
    open.disabled = false;
  }
  function paint() {
    if (ref) return paintReference();
    if (!groups.some((g) => g.name === current)) current = '';
    tabs.replaceChildren();
    list.replaceChildren();
    for (const name of ['', ...groups.map((g) => g.name)]) {
      const b = action(name || '全部', () => {
        current = name;
        paint();
        tabs.children[groups.findIndex((g) => g.name === name) + 1].focus({ preventScroll: true });
      });
      b.setAttribute('aria-pressed', name === current);
      tabs.append(b);
    }
    for (const group of groups) {
      if (current && current !== group.name) continue;
      for (const item of group.items) {
        const b = action(item.name, () => insert(item.token));
        b.dataset.cue = cueKind(item.token);
        b.title = item.token + (effects.includes(item.token) ? ' 选中文字后插入' : '');
        list.append(b);
      }
    }
    if (!list.childElementCount)
      list.append(
        action('＋ 添加标签', () => {
          manage();
          editTag();
        }),
      );
  }

  const modal = el('dialog', 'cueManager');
  modal.setAttribute('aria-labelledby', kind + 'Title');
  // All user content is assigned via textContent or form control values.
  modal.innerHTML =
    '<div class="cueHeading"><h2 id="cueTitle">管理标签</h2><button type="button" aria-label="关闭">×</button></div>' +
    '<div class="cuePane"><nav aria-label="标签分组"></nav><div class="cueMain">' +
    '<div class="cueActions"></div><div class="cueRows"></div></div></div>' +
    '<div class="cueFooter"><button type="button">恢复默认</button><span role="status"></span>' +
    '<button type="button" hidden>撤销</button><button type="button">取消</button><button class="cuePrimary" type="button">保存</button></div>';
  modal.querySelector('h2').id = kind + 'Title';
  modal.querySelector('h2').textContent = ref ? '管理参考标签' : '管理表达标签';
  document.body.append(modal);
  const [close, reset, undo, cancel, save] = modal.querySelectorAll('button');
  reset.hidden = ref;
  const nav = modal.querySelector('nav'),
    toolbar = modal.querySelector('.cueActions');
  const rows = modal.querySelector('.cueRows'),
    status = modal.querySelector('[role=status]');
  const form = el('dialog', 'cueForm');
  form.setAttribute('aria-labelledby', kind + 'EditTitle');
  document.body.append(form);

  let usage = new Map();
  function manage() {
    usage.clear();
    if (ref)
      for (const opt of refs.db.values())
        for (const name of new Set(split(opt.dataset.tags))) usage.set(name, (usage.get(name) || 0) + 1);
    merge();
    draft = structuredClone(groups);
    if (ref) for (const g of draft) for (const item of g.items) item.original = item.name;
    before = JSON.stringify(draft);
    previous = null;
    active = Math.max(
      0,
      draft.findIndex((g) => g.name === current),
    );
    render();
    modal.showModal();
  }

  function change(edit, message = '尚未保存') {
    const next = structuredClone(draft);
    const target = edit(next);
    validate(next, ref);
    previous = { data: draft, active };
    draft = next;
    active = target ?? active;
    render(message);
  }

  function render(message = '') {
    status.textContent = message || (before !== JSON.stringify(draft) ? '尚未保存' : '');
    undo.hidden = !previous;
    const group = draft[active];
    nav.replaceChildren();
    draft.forEach((g, i) => {
      const tab = action(g.name, () => {
        active = i;
        render();
      });
      tab.setAttribute('aria-pressed', i === active);
      tab.append(el('small', '', String(g.items.length)));
      nav.append(tab);
    });
    nav.append(action('＋ 新建分组', () => editGroup(false), 'cueAdd'));
    const remove = action('删除分组', deleteGroup, 'cueDanger');
    remove.disabled = draft.length === 1;
    if (remove.disabled) remove.title = '请保留一个分组';
    toolbar.replaceChildren(
      action('重命名', () => editGroup(true)),
      remove,
      action('＋ 添加标签', () => editTag(), 'cuePrimary'),
    );
    rows.replaceChildren();
    group.items.forEach(({ name, token }, i) => {
      const row = el('div', 'cueRow'),
        detail = action(name, () => editTag(i), 'cueDetail');
      if (ref) {
        const nameAtOpen = group.items[i].original;
        const count = usage.get(nameAtOpen) || 0;
        detail.append(el('small', '', count + ' 条录音'));
      } else detail.append(el('code', '', token));
      row.append(
        detail,
        action('编辑', () => editTag(i), '', '编辑 ' + name),
        action(
          '删除',
          () =>
            change(
              (next) => {
                next[active].items.splice(i, 1);
              },
              '已移除「' + name + '」',
            ),
          'cueDanger',
          '删除 ' + name,
        ),
      );
      rows.append(row);
    });
    if (!group.items.length) rows.append(action('这里还没有标签，点击添加', () => editTag(), 'cueEmpty'));
    nav.children[active]?.scrollIntoView({ block: 'nearest' });
    if (message) rows.scrollTop = 0;
  }

  function dialog(title, confirm, accept, danger = false) {
    const body = el('form'),
      h = el('h2', '', title),
      footer = el('div', 'cueFooter');
    h.id = kind + 'EditTitle';
    const error = el('small', 'cueError');
    error.setAttribute('role', 'alert');
    const submit = el('button', danger ? 'cueDanger' : 'cuePrimary', confirm);
    submit.type = 'submit';
    footer.append(
      error,
      action('取消', () => form.close()),
      submit,
    );
    body.append(h, footer);
    form.replaceChildren(body);
    body.onsubmit = (e) => {
      e.preventDefault();
      try {
        accept();
        form.close();
      } catch (err) {
        error.textContent = err.message;
      }
    };
    return (child) => footer.before(child);
  }

  function field(append, label, value, placeholder = '', length = 24) {
    const row = el('label', '', label),
      input = el('input');
    input.value = value;
    input.placeholder = placeholder;
    input.maxLength = length;
    input.autocomplete = 'off';
    row.append(input);
    append(row);
    return input;
  }

  function editGroup(edit) {
    const add = dialog(edit ? '重命名分组' : '新建分组', edit ? '确定' : '新建', () => {
      const name = input.value.trim();
      if (name === '全部') throw Error('请换一个分组名称');
      change((next) => {
        if (edit) next[active].name = name;
        else return next.push({ name, items: [] }) - 1;
      });
    });
    const input = field(add, '分组名称', edit ? draft[active].name : '', '例如，角色习惯');
    form.showModal();
    input.select();
  }

  function deleteGroup() {
    const group = draft[active];
    const target = active === 0 ? 1 : 0;
    const add = dialog(
      '删除「' + group.name + '」？',
      '删除分组',
      () =>
        change((next) => {
          next[target].items.push(...next[active].items);
          next.splice(active, 1);
          return 0;
        }, '已移除分组，标签已保留'),
      true,
    );
    add(
      el(
        'p',
        '',
        group.items.length
          ? '其中的 ' + group.items.length + ' 个标签将移至「' + draft[target].name + '」。'
          : '这是一个空分组。',
      ),
    );
    form.showModal();
  }

  function editTag(i) {
    const item = draft[active].items[i];
    const add = dialog(item ? '编辑标签' : '添加标签', item ? '确定' : '添加', () => {
      if (ref) {
        const name = content.value.trim();
        if (!name || /[,，;；、\s]/.test(name)) throw Error('标签请用一个词，不能含空格或分隔符');
        const to = Number(select.value);
        change((next) => {
          if (item) next[active].items.splice(i, 1);
          const dest = next[to].items;
          dest.splice(item && to === active ? i : dest.length, 0, {
            name,
            token: name,
            original: item?.original,
          });
          return to;
        });
        return;
      }
      const token = cueToken(content.value);
      if (!token) throw Error('请填写一条语气或动作，例如 [轻声地说]');
      const name = label.value.trim() || Array.from(token.slice(1, -1)).slice(0, 24).join('');
      const to = Number(select.value);
      change((next) => {
        if (item) next[active].items.splice(i, 1);
        const dest = next[to].items;
        dest.splice(item && to === active ? i : dest.length, 0, { name, token });
        return to;
      });
    });
    const content = ref
      ? field(add, '标签名称', item?.name || '', '例如，室内录音', 160)
      : field(add, '标签内容', item?.token || '', '如 轻声地说 或 [laughs]', 102);
    let label;
    if (!ref) {
      const hint = el('small', 'cueHint');
      const show = () => {
        const token = cueToken(content.value);
        hint.textContent = token
          ? '插入预览　' + (effects.includes(token) ? token + '选中文字</' + token.slice(1) : token)
          : '方括号里可以自由描述语气和动作';
      };
      content.oninput = show;
      show();
      add(hint);
      label = field(add, '显示名称', item?.name || '', '可选，默认使用标签内容');
    }
    const group = el('label', '', '分组'),
      select = el('select');
    draft.forEach((g, k) => select.add(new Option(g.name, String(k), false, k === active)));
    group.append(select);
    add(group);
    form.showModal();
    content.select();
  }

  undo.onclick = () => {
    draft = previous.data;
    active = previous.active;
    previous = null;
    render('已撤销');
  };
  reset.onclick = () => {
    const add = dialog(
      '恢复默认标签？',
      '恢复默认',
      () =>
        change((next) => {
          next.splice(0, next.length, ...fresh());
          return 0;
        }, '已恢复默认列表'),
      true,
    );
    add(el('p', '', '自定义分组和标签将被替换，台词和录音保持不变。'));
    form.showModal();
  };
  function dismiss() {
    if (JSON.stringify(draft) === before) {
      modal.close();
      return;
    }
    const add = dialog('放弃未保存的修改？', '放弃修改', () => modal.close(), true);
    add(el('p', '', '要保留这次修改，请返回并点击保存。'));
    form.showModal();
  }
  close.onclick = cancel.onclick = dismiss;
  modal.oncancel = (e) => {
    e.preventDefault();
    if (!saving) dismiss();
  };
  async function commit(changes, affected = {}) {
    if (saving) return;
    saving = true;
    modal.inert = true;
    try {
      const clean = draft.map((g) => ({
        name: g.name,
        items: g.items.map(({ name, token }) => ({ name, token })),
      }));
      const result = await library(
        { action: 'palette', kind, version, groups: clean, changes, affected },
        lang,
      );
      version = result.version;
      groups = clean;
      if (ref) refs.changed(result.updated);
      current = groups[active].name;
      paint();
      modal.close();
      notify('标签已保存');
    } catch (e) {
      status.textContent = e.message;
    } finally {
      saving = false;
      modal.inert = false;
    }
  }
  save.onclick = () => {
    const changes = Object.create(null);
    if (ref) {
      const mapping = new Map(draft.flatMap((g) => g.items.map((i) => [i.original, i.name])));
      for (const g of groups)
        for (const { name } of g.items) {
          const next =
            mapping.get(name) ?? (draft.some((g) => g.items.some((i) => i.name === name)) ? name : '');
          if (name !== next) changes[name] = next;
        }
      const affected = Object.fromEntries(
        [...refs.db]
          .filter(([, o]) => split(o.dataset.tags).some((k) => Object.hasOwn(changes, k)))
          .map(([id, o]) => [id, o.dataset.tags]),
      );
      const count = Object.keys(affected).length;
      if (count) {
        const add = dialog('更新 ' + count + ' 条录音的标签？', '更新标签', () => commit(changes, affected));
        for (const [old, name] of Object.entries(changes))
          add(el('p', '', name ? old + ' → ' + name : '移除标签「' + old + '」'));
        add(el('small', '', '录音、原话和备注会保留。'));
        form.showModal();
        return;
      }
    }
    commit(changes);
  };
  modal.addEventListener('close', () => {
    if (!saving) load().catch((e) => notify(e.message));
  });
  paint();
  return Object.assign(() => groups.flatMap((g) => g.items), { load, paint, refreshPicker, cueKind });
}

const actions = new Set(fresh()[1].items.map(item => item.token));
function cueKind(token) {
  if (token.startsWith('<|')) return 'speaker';
  if (token.startsWith('<')) return 'local';
  return actions.has(token) ? 'action' : 'tone';
}
