import { samples } from './pcm.js';
import { wavHeader, parseLayout, floats, wavFile, referenceFrames } from './wav.js';
import { decodeMono } from './workbench.js';
import { library } from './studio.js';
const rate = 44100;
const t = (en, zh) => zh;
// Preserve library originals. Limit the actual conditioning audio, including
// older imports, before either speculative or foreground encoding.
const frameSamples = 2048;

let asrQueue = Promise.resolve();
function transcribeClip(audio) {
  const work = asrQueue.then(async () => {
    for (let attempt=0; ; attempt++) {
      const r = await fetch('/preview/transcribe', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({audio}), signal:AbortSignal.timeout(30000)
      });
      const data = await r.json();
      if (r.ok && data.text) return data.text;
      if (data.error?.code !== 'busy' || attempt >= 5)
        throw Error('截取的参考未能转写，请选择 8 秒以内的清晰人声');
      await new Promise(resolve=>setTimeout(resolve,200));
    }
  });
  asrQueue = work.catch(()=>{});
  return work;
}

async function prepareClip(ref, frames) {
  const limit = frames * frameSamples;
  // Read the WAV header first. Short references keep their exact bytes and text.
  const decode = n => {
    const raw = atob(ref.audio.slice(0,n));
    const bytes = new Uint8Array(raw.length);
    for (let i=0;i<raw.length;i++) bytes[i]=raw.charCodeAt(i);
    return bytes;
  };
  const head = decode(4096);
  const size = ref.audio.length * 3 / 4 - (ref.audio.endsWith('==') ? 2 : ref.audio.endsWith('=') ? 1 : 0);
  const layout = parseLayout(new DataView(head.buffer), size);
  if (layout && Math.ceil(layout.count * rate / layout.rate) <= limit)
    return {audio:ref.audio, transcript:ref.transcript};
  const bytes = decode(layout?.rate === rate
    ? 4*Math.ceil((layout.offset+2*layout.channels*limit)/3) : ref.audio.length);
  const samples = layout?.rate === rate
    ? floats(bytes.buffer.slice(layout.offset, layout.offset+2*layout.channels*Math.min(layout.count,limit)),layout.channels)
    : await decodeMono(new Blob([bytes]), 31, t);
  if (!layout && samples.length <= limit) return {audio:ref.audio, transcript:ref.transcript};
  // Prefer a quiet boundary near the end to avoid cutting a syllable in half.
  let end = Math.min(limit,samples.length), best = Infinity;
  for (let i=end; i>limit*.75; i-=441) {
    let energy = 0;
    for(let j=i-1323;j<i;j++) energy += samples[j]*samples[j];
    if (energy < best) { best=energy; end=i; }
    if (energy < .003) break;
  }
  const clip = new Uint8Array(await wavFile(samples.subarray(0,end),rate).arrayBuffer());
  let raw = '';
  for(let i=0;i<clip.length;i+=16384) raw+=String.fromCharCode(...clip.subarray(i,i+16384));
  const audio = btoa(raw);
  return {audio, transcript:await transcribeClip(audio)};
}

async function requestAudio(body, signal, complete) {
  const response = await fetch('/v1/audio/speech', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-FD3-Context':'1', ...(complete && {'X-FD3-Complete':'1'}) },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) {
    const problem = (await response.json()).error;
    if (problem.code === 'busy') throw Error('引擎排队超时，请稍后重试');
    if (problem.code === 'cancelled') throw Error('生成已中断，请重试');
    if (problem.code === 'context_length_exceeded') {
      throw new Error(
        t('Shorten the script or use fewer references.', '上下文不够，请缩短台词或减少参考录音。'),
      );
    }
    if (problem.code === 'invalid_request' && !problem.param) {
      throw new Error(
        t(
          'Try a shorter text or reference and check the WAV format.',
          '请缩短文本或参考录音，并确认上传的是有效 WAV。',
        ),
      );
    }
    throw new Error(problem.message);
  }
  if (Number(response.headers.get('X-Sample-Rate')) !== rate) throw new Error('Unexpected sample rate');
  return response;
}

export class SpeechEngine {
  refs = new Map();
  seconds = 8;
  positions = 512;
  async health() {
    const r = await fetch('/health', { signal: AbortSignal.timeout(4000) });
    const state = await r.json();
    if (!r.ok && !(r.status === 503 && state.warmup?.phase === 'warming')) throw Error('引擎未就绪');
    state.lanes = Math.max(1, (state.placement?.sessions || 1) - (state.retired || 0));
    return state;
  }
  // A batch shares the same in-flight fetch. Cancelling one take must not abort the others.
  ref(id) {
    if (!this.refs.has(id)) {
      const promise = library({ action: 'read', id }, t, AbortSignal.timeout(15000)).then(
        ({ audio, transcript }) => {
          if (!transcript) throw Error('参考录音尚未转写，请补全原话后重试');
          return { audio, transcript };
        },
      );
      this.refs.set(id, promise);
      promise.catch(() => {
        if (this.refs.get(id) === promise) this.refs.delete(id);
      });
      if (this.refs.size > 16) this.refs.delete(this.refs.keys().next().value);
    }
    return this.refs.get(id);
  }
  async references(task) {
    const refs = await Promise.all(task.refs.map((id) => this.ref(id)));
    if (refs.some((r, i) => r.transcript !== task.transcripts[i])) throw Error('参考原话已修改，请重新提交');
    const frames = referenceFrames(this.seconds, this.positions, refs.length);
    if (frames < 1) throw Error('上下文太短，请增加上下文长度或减少参考');
    return Promise.all(refs.map(ref => {
      if (ref.frames !== frames) {
        ref.frames = frames;
        const pending = ref.clip = prepareClip(ref, frames);
        pending.catch(() => { if (ref.clip === pending) ref.frames = null; });
      }
      return ref.clip;
    }));
  }
  async run(task, signal, onChunk, warm = false) {
    const body = {
      input: task.text,
      wait_ms: 60000,
      model: 'drama-3',
      voice: 'default',
      seed: task.seed,
      ...(!warm && task.sampling),
      response_format: 'pcm',
      sample_rate: rate,
    };
    if (warm) body.max_frames = 8;
    if (task.refs.length) body.references = await this.references(task);
    if (task.speakers) body.references = body.references.map((ref,i) => ({
      ...ref, transcript: '<|speaker:' + task.speakers[i] + '|>' + ref.transcript.replace(/^\s*<\|speaker:\d+\|>\s*/, ''),
    }));
    signal.throwIfAborted();
    const r = await requestAudio(body, signal, task.complete || (!warm && task.buffered));
    let count = 0;
    const chunks = [];
    for await (const chunk of samples(r.body)) {
      signal.throwIfAborted();
      chunks.push(chunk);
      count += chunk.length;
      onChunk?.(chunk);
    }
    if (!count) throw Error('没有收到音频');
    if (warm) return;
    const [total, used] = (r.headers.get('X-FD3-Context') || '').split(',').map(Number);
    const hint = document.getElementById('contextUse');
    if (hint && total > used) {
      const frames = Math.min(total - used, 4096);
      hint.textContent = '上次生成的首段共 ' + total + ' 个位置，提示和参考占 ' + used +
        '，剩余 ' + (total - used) + '。按帧数上限约可生成 ' + (frames * 2048 / rate).toFixed(1) + ' 秒。';
    }
    const peaks = new Uint16Array(200);
    let i = 0;
    for (const chunk of chunks)
      for (let k = 0; k < chunk.length; k++) {
        if (i && !(i & 262143)) {
          await (globalThis.scheduler?.yield?.() ?? new Promise(resolve=>setTimeout(resolve,0)));
          signal.throwIfAborted();
        }
        const j = Math.floor((i++ * peaks.length) / count);
        peaks[j] = Math.max(peaks[j], Math.abs(chunk[k]));
      }
    return {
      audio: new Blob([wavHeader(count, rate), ...chunks], { type: 'audio/wav' }),
      duration: count / rate,
      peaks,
    };
  }
}
export function waveform(peaks) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns,'svg');
  svg.setAttribute('viewBox','0 0 '+peaks.length*4+' 48');
  svg.setAttribute('preserveAspectRatio','none');
  svg.setAttribute('aria-hidden','true');
  const max = Math.max(1,...peaks);
  let d = '';
  peaks.forEach((v,i)=>{
    const h = Math.ceil(22*Math.pow(v/max,0.7))+1;
    d += 'M'+(4*i+1.5)+' '+(24-h)+'v'+(2*h);
  });
  const path = document.createElementNS(ns,'path');
  path.setAttribute('d',d);
  path.setAttribute('stroke-width','3');
  svg.append(path,path.cloneNode());
  return svg;
}
