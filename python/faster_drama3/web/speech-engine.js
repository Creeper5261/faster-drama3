import { samples, requestAudio } from './pcm.js';
import { wavHeader } from './wav.js';
const rate = 44100;
const t = (en, zh) => zh;

async function prepareReference(id, seconds, count, warm) {
  const response = await fetch('/preview/references', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({action:'prepare',id,seconds,count,...(warm && {warm:true})}),
    signal:AbortSignal.timeout(60000),
  });
  const data = await response.json();
  if (response.ok) return data;
  if (data.error?.code === 'busy') throw Error('引擎正在启动，请稍后重试');
  throw Error('参考准备失败，请检查录音和转写，或改用较短的参考');
}

// Slow first packets can reflect either cold setup or slow decoding. Measure
// the following PCM before spending more than the initial scheduling margin.
export function startBuffer(firstMs, elapsedMs, delivered, following) {
  if (firstMs <= 700 || delivered >= 2 || elapsedMs >= 2200) return true;
  if (following < .35) return false;
  const cost = elapsedMs / 1000 / following;
  // Reserve up to two seconds for a sustained shortfall, release fast streams early.
  return delivered >= Math.min(2, .45 + Math.max(0, cost - .85) * 7);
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
  ref(id, count, warm) {
    const key = [this.seconds, this.positions, count].join('/');
    const hit = this.refs.get(id);
    if (hit?.key === key) return hit.promise;
    const promise = prepareReference(id, this.seconds, count, warm);
    this.refs.set(id, {key, promise});
    promise.catch(() => {
      if (this.refs.get(id)?.promise === promise) this.refs.delete(id);
    });
    if (this.refs.size > 16) this.refs.delete(this.refs.keys().next().value);
    return promise;
  }
  async references(task) {
    const refs = await Promise.all(task.refs.map(id => this.ref(id, task.refs.length, task.warm)));
    if (refs.some((r,i) => r.original !== task.transcripts[i])) throw Error('参考原话已修改，请重新提交');
    return refs.map(({audio,transcript}) => ({audio,transcript}));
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
    if (task.refs.length) {
      body.references = await this.references(task);
      task.prepared?.();
    }
    if (task.speakers) body.references = body.references.map((ref,i) => ({
      ...ref, transcript: '<|speaker:' + task.speakers[i] + '|>' + ref.transcript.replace(/^\s*<\|speaker:\d+\|>\s*/, ''),
    }));
    signal.throwIfAborted();
    const requestedAt = performance.now();
    const r = await requestAudio(body, signal, t, task.live, task.seedStep, task.retrySilent);
    let count = 0, sent = 0, firstAt = 0, firstSamples = 0;
    const chunks = [];
    const flush = () => {
      while (sent < chunks.length) onChunk(chunks[sent++]);
    };
    try {
      for await (const chunk of samples(r.body)) {
        signal.throwIfAborted();
        chunks.push(chunk);
        count += chunk.length;
        if (!onChunk) continue;
        if (task.live && !sent) {
          const now = performance.now();
          if (chunks.length === 1) {
            firstAt = now;
            firstSamples = count;
          }
          if (!startBuffer(firstAt - requestedAt, now - firstAt, count / rate, (count - firstSamples) / rate)) continue;
        }
        flush();
      }
    } catch (error) {
      signal.throwIfAborted();
      if (count) throw Error('音频中途结束，已丢弃残段。请检查连接或拆短台词后重试', {cause:error});
      throw error;
    }
    if (!count) throw Error('没有收到音频');
    if (onChunk) flush();
    if (warm) return;
    const [total, used] = (r.headers.get('X-FD3-Context') || '').split(',').map(Number);
    const hint = document.getElementById('contextUse');
    if (hint && total > used) {
      const frames = Math.min(total - used, 4096);
      hint.textContent = '上次生成的首段共 ' + total + ' 个位置，提示和参考占 ' + used +
        '，剩余 ' + (total - used) + '。按帧数上限约可生成 ' + (frames * 2048 / rate).toFixed(1) + ' 秒。';
    }
    const retry = r.headers.get('X-FD3-Retry-Seed');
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
      ...(retry !== null && {requestedSeed:task.seed,seed:Number(retry)}),
      audio: new Blob([wavHeader(count, rate), ...chunks], { type: 'audio/wav' }),
      duration: count / rate,
      peaks,
    };
  }
}
// Grow the visible duration in fixed sample bins. Merge adjacent peaks
// when the row fills, without rescanning previously decoded PCM.
export class LivePeaks {
  bins = new Uint16Array(256);
  count = 0;
  width = 1024;
  push(chunk) {
    for (let i=0; i<chunk.length;) {
      if (this.count === this.width * this.bins.length) {
        for (let j=0; j<128; j++) this.bins[j] = Math.max(this.bins[j*2], this.bins[j*2+1]);
        this.bins.fill(0,128);
        this.width *= 2;
      }
      const bin = Math.floor(this.count / this.width);
      const n = Math.min(chunk.length-i, this.width-this.count%this.width);
      this.count += n;
      const end = i+n;
      let peak = this.bins[bin];
      while (i<end) peak = Math.max(peak, Math.abs(chunk[i++]));
      this.bins[bin] = peak;
    }
  }
  get peaks() { return this.bins.subarray(0, Math.ceil(this.count / this.width)); }
}

export function waveform(peaks, existing) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = existing || document.createElementNS(ns,'svg');
  svg.setAttribute('viewBox','0 0 '+peaks.length*4+' 48');
  svg.setAttribute('preserveAspectRatio','none');
  svg.setAttribute('aria-hidden','true');
  const max = Math.max(1,...peaks);
  let d = '';
  peaks.forEach((v,i)=>{
    const h = Math.ceil(22*Math.pow(v/max,0.7))+1;
    d += 'M'+(4*i+1.5)+' '+(24-h)+'v'+(2*h);
  });
  const path = svg.firstChild || document.createElementNS(ns,'path');
  path.setAttribute('d',d);
  path.setAttribute('stroke-width','3');
  if (existing) svg.lastChild.setAttribute('d',d);
  else svg.append(path,path.cloneNode());
  return svg;
}
