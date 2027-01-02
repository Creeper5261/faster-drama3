// Run with node --test tests/preview.mjs (Node 22.7+). No package installation.
import assert from 'node:assert/strict';
import test from 'node:test';
import { Player } from '../python/faster_drama3/web/player.js';
import { parseLines } from '../python/faster_drama3/web/production.js';
import { samples } from '../python/faster_drama3/web/pcm.js';
import { wavFile, referenceFrames, wavHeader } from '../python/faster_drama3/web/wav.js';
import { cueEdit, directionEdit, suggestions, cueElements, removeCue } from '../python/faster_drama3/web/studio.js';

test('script lines preserve cues, timestamps and speaker tokens', () => {
  assert.deepEqual(parseLines('甲：[笑]到了。\n\n乙: 走吧。\r\n12:30 到站\n<|speaker:1|> 好'), [
    {role:'甲',text:'[笑]到了。'}, {role:'乙',text:'走吧。'},
    {role:'',text:'12:30 到站'}, {role:'',text:'<|speaker:1|> 好'},
  ]);
});

test('directions preserve words, change the last mood and keep delivery cues', () => {
  function edit(text, from, to, cue) {
    const {start, end, token} = directionEdit(text, from, to, cue);
    return text.slice(0, start) + token + text.slice(end);
  }
  assert.equal(edit('今天吃什么？', 6, 6, '俏皮'), '[俏皮]今天吃什么？');
  assert.equal(edit('你好', 2, 2, '叹气'), '你好[叹气]');
  assert.equal(edit('[生气]你好', 6, 6, '俏皮'), '[俏皮]你好');
  assert.equal(edit('你好', 0, 0, '开心'), '[开心]你好');
  assert.equal(edit('你好，朋友', 3, 5, '小声'), '你好，[小声]朋友');
  assert.equal(edit('[开心]你好', 4, 4, '俏皮'), '[俏皮]你好');
  assert.equal(edit('[开心]你好', 4, 4, '小声'), '[开心][小声]你好');
  assert.equal(edit('[自定义]你好', 5, 5, '俏皮'), '[自定义][俏皮]你好');
  assert.equal(edit('[happy]Hey', 0, 7, 'gentle'), '[gentle]Hey');
  assert.equal(edit('Hello. Hi.', 7, 7, 'sighs'), 'Hello. [sighs]Hi.');
});

async function decode(parts) {
  const stream = new ReadableStream({
    start(controller) {
      for (const data of parts) controller.enqueue(data);
      controller.close();
    },
  });
  const output = [];
  for await (const pcm of samples(stream)) output.push(...pcm);
  return output;
}

test('PCM and downloaded WAV preserve samples across arbitrary HTTP boundaries', async () => {
  const values = [-32768, -257, -1, 0, 1, 257, 32767];
  const result = await wavFile(Int16Array.from(values), 44100).arrayBuffer();
  const wav = new DataView(result);
  assert.equal(wav.getUint32(24, true), 44100);
  assert.equal(wav.getUint32(40, true), values.length * 2);
  const bytes = new Uint8Array(result, 44);
  for (let i = 0; i <= bytes.length; i++) {
    assert.deepEqual(await decode([bytes.subarray(0, i), bytes.subarray(i)]), values);
  }
  assert.deepEqual(await decode(Array.from(bytes, b => Uint8Array.of(b))), values);
});

test('reject an incomplete last sample', async () => {
  await assert.rejects(decode([Uint8Array.of(0, 0, 1)]), /Incomplete PCM/);
});

test('complete point, scoped and speaker tags without losing dialogue', () => {
  const en = s => s;
  assert.ok(suggestions('[lau]', 4, en).includes('[laughs]'));
  assert.deepEqual(suggestions('<|speaker:15>', 12, en), ['<|speaker:15|>']);
  assert.deepEqual(suggestions('好。', 2, en), []);
  function insert(value, start, end, tag) {
    const edit = cueEdit(value, start, end, tag);
    return [value.slice(0, edit.start) + edit.token + value.slice(edit.end), edit.cursor];
  }
  assert.deepEqual(insert('[si]你好', 3, 3, '[sighs]'), ['[sighs]你好', 7]);
  assert.deepEqual(insert('<wh>你好', 3, 3, '<whisper>'), ['<whisper></whisper>你好', 9]);
  assert.deepEqual(insert('请保密。', 1, 3, '<whisper>'), ['请<whisper>保密</whisper>。', 12]);
  assert.deepEqual(insert('听我说', 0, 3, '[laughs]'), ['[laughs]听我说', 8]);
  assert.deepEqual(insert('a<wh', 4, 4, '<whisper>'), ['a<whisper></whisper>', 10]);
});

import { clipBounds, runTakes } from '../python/faster_drama3/web/workbench.js';

test('parallel takes respect capacity, ordered seed wrap and partial errors', async () => {
  const slots = [];
  let active = 0, peak = 0;
  await runTakes(5, 2, 4294967294, new AbortController().signal, async seed => {
    peak = Math.max(peak, ++active);
    await Promise.resolve();
    active--;
    if (seed === 0) throw Error('failed');
    return seed;
  }, (i, seed, phase) => { slots[i] = [seed, phase]; });
  assert.equal(peak, 2);
  assert.deepEqual(slots, [[4294967294, 'done'], [4294967295, 'done'], [0, 'failed'], [1, 'done'], [2, 'done']]);
});

test('stopping a single lane prevents dispatch of queued takes', async () => {
  const c = new AbortController();
  const jobs = [];
  await runTakes(5, 1, 17, c.signal, async seed => {
    jobs.push(seed);
    if (seed === 18) c.abort();
  }, () => {});
  assert.deepEqual(jobs, [17, 18]);
});

test('trim ranges stay inside the source and server limit', () => {
  assert.deepEqual(clipBounds(.25, 1.5, 88200, 44100), [11025, 66150]);
  for (const pair of [[2,1], [-1,2], [1,1], [0,31], [NaN,1], [35,41]]) {
    assert.equal(clipBounds(...pair, 4000, 100), null);
  }
});

import { folderEntries, parseCue, cue } from '../python/faster_drama3/web/recordings.js';

test('import pairs notes within each folder and ignores unrelated files', () => {
  const files = ['A/1.mp3','B/1.WAV','A/1.txt','B/1.lab','A/2.flac','A/readme.md']
    .map(webkitRelativePath => ({webkitRelativePath}));
  const items = folderEntries(files);
  assert.deepEqual(items.map(i => i.name), ['A/1','B/1','A/2']);
  assert.deepEqual(items.map(i => i.note), [files[2], files[3], undefined]);
});

test('reference cues preserve inline events and default to speaker zero', () => {
  assert.deepEqual(parseCue('[轻快] 早上好！'), {role:'0', mood:'轻快', words:'早上好！'});
  assert.deepEqual(parseCue(cue('15','好奇') + '怎么啦？[laughs]'),
    {role:'15', mood:'好奇', words:'怎么啦？[laughs]'});
  assert.equal(cue('1',''), '<|speaker:1|> ');
});

test('localized scoped cues wrap only selected words', () => {
  const zh = (_, cn) => cn;
  for (const [word, tag] of [['耳语','whisper'],['放慢','slow'],['强调','emphasis']]) {
    const open = '<' + tag + '>';
    assert.ok(suggestions('<' + word, 3, zh).includes(open));
    const edit = cueEdit('我说今天', 2, 4, open);
    assert.equal(edit.token, open + '今天</' + tag + '>');
  }
});

import { annotations, matchNotes } from '../python/faster_drama3/web/recordings.js';
test('JSONL transcripts match by folder, never by ambiguous basename', () => {
  const records = [{audio:'audio/A/1.wav',text:'hello'}, {audio:'audio/B/1.wav',text:'world'}];
  const notes = annotations(records.map(r => JSON.stringify(r)).join('\n'));
  assert.deepEqual([...matchNotes(notes,[{name:'A/1'}])], [['A/1','hello']]);
  assert.equal(matchNotes(notes,[{name:'1'}]).size, 0);
});
test('mood comes after the speaker marker', () => {
  const text = '<|speaker:1|> 你好';
  const edit = directionEdit(text,text.length,text.length,'开心');
  assert.equal(text.slice(0,edit.start) + edit.token + text.slice(edit.end), '<|speaker:1|> [开心]你好');
});
import { cueToken } from '../python/faster_drama3/web/cue-tags.js';
test('custom shortcuts and scoped editing protect surrounding text', () => {
  assert.equal(cueToken('［轻轻地］'), '[轻轻地]');
  assert.equal(cueToken('紧张'), '[紧张]');
  assert.equal(cueToken('<|speaker:1|>'), '');
  assert.equal(cueToken('[开心][紧张]'), '');
  const text = '<slow>今天</slow>';
  const edit = cueEdit(text, 3, 3, '<slow>');
  assert.equal(text.slice(0,edit.start) + edit.token + text.slice(edit.end), text);
});

test('user-defined fields and unambiguous filename matching', () => {
  const notes = annotations('{"wav":"a/1.wav","words":"hello"}', {audioKey:'wav',textKey:'words'});
  const entries = [{name:'b/1'}];
  assert.deepEqual([...matchNotes(notes, entries, 'stem')], [['b/1','hello']]);
  assert.equal(matchNotes(notes, [...entries,{name:'c/1'}], 'stem').size, 0);
  notes.set('c/1','other');
  assert.equal(matchNotes(notes, entries, 'stem').size, 0);
});

test('reference budget follows seconds, context and the number of clips', () => {
  assert.equal(referenceFrames(8,512,1),172);
  assert.equal(referenceFrames(8,512,2),128);
  assert.equal(referenceFrames(8,256,2),64);
  assert.equal(referenceFrames(30,4096,1),192);
});

test('generation and warmup share server-prepared clips until budget changes', async t => {
  const {SpeechEngine} = await import('../python/faster_drama3/web/speech-engine.js');
  const engine = new SpeechEngine();
  const requests = [];
  t.mock.method(globalThis,'fetch',async (path,options) => {
    assert.equal(path,'/preview/references');
    requests.push(JSON.parse(options.body));
    return Response.json({audio:'clip',original:'full',transcript:'short'});
  });
  const task = {refs:['long'], transcripts:['full']};
  const [first,second] = await Promise.all([engine.references(task),engine.references(task)]);
  assert.deepEqual(first,second);
  assert.deepEqual(first,[{audio:'clip',transcript:'short'}]);
  assert.deepEqual(requests,[{action:'prepare',id:'long',seconds:8,count:1}]);
  engine.seconds=4;
  await engine.references(task);
  assert.equal(requests[1].seconds,4);
  await assert.rejects(engine.references({...task,transcripts:['edited']}),/原话已修改/);
});

test('live takes require checked completion and reject a broken stream after first audio', async t => {
  const {SpeechEngine} = await import('../python/faster_drama3/web/speech-engine.js');
  const engine = new SpeechEngine();
  const task = {refs:[],live:true,text:'test'};
  const headers = {'X-Sample-Rate':'44100'};
  let received = 0;
  t.mock.method(globalThis,'fetch',async (path,options) => {
    assert.equal(options.headers['X-FD3-Complete'],'1');
    assert.equal(options.headers['X-FD3-Progressive'],'1');
    return new Response(new ReadableStream({
      start(c){ c.enqueue(new Uint8Array(8)); },
      pull(c){ c.error(Error('connection lost')); },
    }),{headers});
  });
  const run = () => engine.run(task,new AbortController().signal,()=>received++);
  await assert.rejects(run(),/更新配音服务/);
  headers['X-FD3-Complete']='1';
  await assert.rejects(run(),/中途结束/);
  assert.equal(received,1);
});

test('live waveform keeps bounded peaks across arbitrary PCM boundaries', async () => {
  const {LivePeaks} = await import('../python/faster_drama3/web/speech-engine.js');
  const live = new LivePeaks();
  const pcm = Int16Array.from({length:1200001}, (_,i)=>i%31771);
  pcm[13] = -32768;
  pcm[pcm.length-1] = 32222;
  for (let i=0; i<pcm.length; i+=3991) live.push(pcm.subarray(i,i+3991));
  assert.equal(live.count,pcm.length);
  assert.ok(live.peaks.length <= 256);
  assert.equal(live.peaks.length,Math.ceil(pcm.length/live.width));
  for (const [i,peak] of live.peaks.entries()) {
    const part = pcm.subarray(i*live.width,(i+1)*live.width);
    assert.equal(peak,part.reduce((p,v)=>Math.max(p,Math.abs(v)),0));
  }
});

test('hour-long PCM import reads only the header and selected prefix', async () => {
  const {importSource} = await import('../python/faster_drama3/web/recordings.js');
  const frames = 3600 * 44100;
  const reads = [];
  const file = {
    size: 44 + frames*2,
    slice(start,end) {
      reads.push([start,end]);
      assert.ok(end <= 44 + 8*44100*2);
      return new Blob(start ? [new Uint8Array(end-start)] : [wavHeader(frames,44100)]);
    },
  };
  const clip = await importSource(file,8);
  assert.equal(clip.size,44+8*44100*2);
  assert.deepEqual(reads,[[0,65536],[44,44+8*44100*2]]);
});

test('stream consumes initial lead before recovering from an actual underrun', async t => {
  const starts = [];
  let clock;
  const original = globalThis.AudioContext;
  t.after(() => { if (original) globalThis.AudioContext = original; else delete globalThis.AudioContext; });
  globalThis.AudioContext = class {
    constructor() { clock = this; this.currentTime = 0; }
    resume() {}
    createBuffer(_, n, rate) { return {duration:n/rate, getChannelData:()=>new Float32Array(n)}; }
    createBufferSource() { return {connect(){}, stop(){}, start(at){starts.push(Math.round(at*1000))}}; }
  };
  const player = new Player();
  await player.begin(44100);
  const chunk = new Int16Array(8820);
  player.push(chunk);
  clock.currentTime = .18;
  player.push(chunk);
  assert.deepEqual(starts, [6,206]);
  assert.deepEqual(player.metrics, {underruns:0,gapMs:0,minAheadMs:26});
  clock.currentTime = .51;
  player.push(chunk);
  assert.deepEqual(starts,[6,206,516]);
  assert.equal(player.position,.4);
  assert.deepEqual(player.metrics, {underruns:1,gapMs:110,minAheadMs:-104});
  await player.begin(44100);
  assert.deepEqual(player.metrics, {underruns:0,gapMs:0,minAheadMs:null});
});


test('cue removal unwraps only the selected pair and preserves adjacent directions', () => {
  const value = '[小声][轻笑]<slow>甲<slow>乙</slow>丙</slow><|speaker:1|>丁';
  const tags = cueElements(value);
  const erase = i => {
    const {start,end,token} = removeCue(value,tags[i]);
    return value.slice(0,start)+token+value.slice(end);
  };
  assert.equal(erase(0),value.slice(4));
  assert.equal(erase(2),'[小声][轻笑]甲<slow>乙</slow>丙<|speaker:1|>丁');
  assert.equal(erase(2),erase(5));
  assert.equal(erase(4),'[小声][轻笑]<slow>甲乙丙</slow><|speaker:1|>丁');
  assert.equal(erase(6),value.replace('<|speaker:1|>',''));
  assert.equal(cueElements('<slow>你好')[0].partner,undefined);
  assert.equal(cueElements('你好[未完成').length,0);
});

test('expired preview handles retry once with the original WAV and stream the first sample', async t => {
  const {SpeechEngine} = await import('../python/faster_drama3/web/speech-engine.js');
  const refs = [];
  const original = globalThis.fetch;
  t.after(() => {globalThis.fetch = original});
  let release;
  const gate = new Promise(resolve => {release = resolve});
  globalThis.fetch = async (url, options) => {
    if (url === '/preview/references') {
      return Response.json({audio:'wav',original:'source',transcript:'clip'}, {headers:{'X-FD3-Clip':'@old'}});
    }
    refs.push(JSON.parse(options.body).references);
    if (refs.length === 1) return Response.json({error:{code:'clip_expired'}},{status:409});
    return new Response(new ReadableStream({
      async start(c) {
        c.enqueue(new Uint8Array([7,0]));
        await gate;
        c.close();
      }
    }), {headers:{'X-FD3-Complete':'1','X-Sample-Rate':'44100'}});
  };
  const engine = new SpeechEngine();
  await engine.run({text:'a',seed:17,live:true,refs:['id'],transcripts:['source'],speakers:[2]},
    new AbortController().signal, chunk => {assert.equal(chunk[0],7);release()}, true);
  assert.deepEqual(refs, ['@old','wav'].map(audio => [{audio,transcript:'<|speaker:2|>clip'}]));
  assert.equal(engine.refs.size,0);
});

test('foreground preparation bypasses a blocked warm request and retains its own result', async t => {
  const {SpeechEngine} = await import('../python/faster_drama3/web/speech-engine.js');
  const engine = new SpeechEngine();
  let rejectWarm, calls = 0;
  t.mock.method(globalThis,'fetch', async (_,opts) => {
    calls++;
    if (JSON.parse(opts.body).warm) return new Promise(resolve => {rejectWarm = resolve});
    return Response.json({audio:'wav', transcript:'clip', original:'source'});
  });
  const task = {refs:['one'],transcripts:['source']};
  const warm = engine.references({...task,warm:true});
  const ready = await engine.references(task);
  rejectWarm(Response.json({error:{code:'busy'}},{status:503}));
  await assert.rejects(warm);
  assert.deepEqual(await engine.references(task),ready);
  assert.equal(calls,2);
});
