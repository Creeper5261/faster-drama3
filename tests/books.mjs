import assert from 'node:assert/strict';
import test from 'node:test';
import { parseBook, detectFormat } from '../python/faster_drama3/web/book-parser.js';

test('plain text, paragraphs and markdown preserve distinct speakers and local cues', () => {
  for (const split of ['whole', 'paragraph', 'smart', 'line']) {
    const rows = parseBook('# 开头\n**甲**：你好。\n【乙】[开心]你好！\n\n明天\n「出发吧」', 'md', { split });
    assert.deepEqual(
      rows.map((r) => r.role),
      ['甲', '乙', '明天'],
    );
    assert.equal(rows[1].text, '[开心]你好！');
    assert.equal(rows[0].chapter, '开头');
  }
  assert.equal(parseBook('12:30 开始')[0].role, '');
  assert.equal(parseBook('旁白：别读。', 'txt', { single: true })[0].text, '旁白：别读。');
  assert.equal(parseBook('第一句\n第二句\n\n第三句', 'txt', { split: 'paragraph' }).length, 2);
  assert.equal(parseBook('甲：<slow>不要。走！</slow>好。再见。', 'txt', { split: 'sentence' }).length, 2);
  assert.ok(parseBook('你好。'.repeat(200), 'txt', { split: 'smart' }).length > 2);
});
test('tables, quoting and JSON field paths', () => {
  const r = parseBook('\ufeff姓名,内容,情绪\r\n甲,"早,上\n""好""",开心', 'csv');
  assert.equal(r[0].text, '[开心]早,上\n"好"');
  assert.equal(parseBook('actor\ttext\nAlice\thello', 'tsv')[0].role, 'Alice');
  assert.equal(
    parseBook('{"lines":[{"a":{"b":"台词"}}]}', 'json', { path: 'lines', text: 'a.b' })[0].text,
    '台词',
  );
  assert.equal(parseBook('{"text":"x"}\n{"text":"x"}', 'jsonl').length, 2);
  assert.throws(() => parseBook('{"text":"x"}\n{', 'jsonl'), /第 2 行/);
  assert.throws(() => parseBook('角色,台词\n甲,abc', 'csv', { role: '姓名' }), /字段/);
});
test('subtitle timing, speaker parsing, entities and invalid blocks', () => {
  assert.equal(
    parseBook('WEBVTT\n\n00:00.000 --> 00:02.000 align:start\n<v Alice>Bob &amp; <b>Co</b></v>', 'vtt')[0]
      .text,
    'Bob & Co',
  );
  const ass = parseBook(
    '[Events]\nFormat: Start, End, Name, Text\nDialogue: 0:00:01.10,0:00:02.12,甲,{\\i1}你好,\\N世界',
    'ass',
  )[0];
  assert.deepEqual(ass, { role: '甲', text: '你好, 世界', start: 1100, end: 2120 });
  const srt = '1\n00:00:01,010 --> 00:00:02,200\n你好';
  assert.equal(parseBook(srt, 'srt')[0].start, 1010);
  assert.throws(() => parseBook(srt + '\n\n2\nbroken\n世界', 'srt'), /第 2 段/);
});

test('auto-detect pasted scripts without treating emotion tags as JSON', () => {
  assert.equal(detectFormat('[开心]你好。'), 'txt');
  assert.equal(detectFormat('角色,台词\n小林,你好。'), 'csv');
  assert.equal(detectFormat('{"text":"hi"}\n{"text":"bye"}'), 'jsonl');
  assert.equal(detectFormat('1\n00:00:01,000 --> 00:00:02,000\nHi'), 'srt');
  assert.equal(detectFormat('# Chapter\nHi'), 'md');
  assert.equal(detectFormat('a,b','notes.cvs'), 'csv');
});
