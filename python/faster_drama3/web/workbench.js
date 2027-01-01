import { save, wavFile } from './wav.js';
import { audition } from './studio.js';

// Stable slots, even if a shorter take overtakes the first one.
export async function runTakes(count, lanes, seed, signal, generate, update) {
  let next = 0;
  async function worker() {
    while (next < count && !signal.aborted) {
      const index = next++;
      const number = (seed + index) >>> 0;
      update(index, number, 'running');
      try {
        const audio = await generate(number);
        if (!signal.aborted) update(index, number, 'done', audio);
      } catch (error) {
        if (!signal.aborted) update(index, number, 'failed', error);
      }
    }
  }
  await Promise.all(Array.from({length: Math.min(count, Math.max(1, lanes))}, worker));
}

export function releaseRows(list) {
  for (const audio of list.querySelectorAll('audio')) audition(audio, null);
  list.replaceChildren();
}

export async function batch(body, count, lanes, signal, request, t, reuse, label, keep) {
  const list = document.getElementById('variants');
  releaseRows(list);
  document.getElementById('batch').hidden = false;
  document.getElementById('batch-label').textContent = label + ' · ' + body.input;
  const progress = document.getElementById('batch-progress');
  let done = 0;
  const paint = () => {
    progress.textContent = done + ' / ' + count + ' · ' + lanes + t(' lanes', ' 路');
  };
  paint();
  const slots = Array.from({length: count}, (_, i) => {
    const row = document.createElement('div');
    row.className = 'take';
    const name = document.createElement('button');
    name.type = 'button';
    name.className = 'quiet copy';
    const seed = (body.seed + i) >>> 0;
    name.textContent = String.fromCharCode(65 + i) + '  ·  Seed ' + seed;
    name.title = t('Reuse text and seed', '复用文本和种子');
    name.textContent += t(' · Reuse', ' · 复用');
    name.onclick = () => reuse(body.input, seed);
    const state = document.createElement('span');
    state.textContent = t('Queued', '等待中');
    row.append(name, state);
    list.append(row);
    return {row, state};
  });
  await runTakes(count, lanes, body.seed, signal, async seed => {
    const response = await request({...body, seed, response_format: 'wav'}, signal);
    const audio = await response.blob();
    if (audio.size <= 44) throw new Error(t('Empty audio', '未收到音频'));
    return audio;
  }, (i, seed, phase, value) => {
    const {row, state} = slots[i];
    if (phase === 'running') state.textContent = t('Generating…', '生成中…');
    if (phase === 'failed') {
      state.className = 'failed';
      state.textContent = value.message;
    }
    if (phase !== 'done') return;
    const audio = document.createElement('audio');
    audio.controls = true;
    audio.ariaLabel = 'Seed ' + seed;
    audition(audio, value);
    const download = document.createElement('button');
    download.type = 'button';
    download.textContent = t('Download WAV', '下载 WAV');
    download.onclick = () => save(value, 'drama-3-' + seed + '.wav');
    state.replaceWith(audio);
    const pin = document.createElement('button');
    pin.type = 'button';
    pin.className = 'quiet';
    pin.textContent = t('Keep', '保留这条');
    pin.onclick = () => {
      if (keep({prompt: body.input, label, seed, audio: value})) {
        pin.textContent = t('Kept', '已保留');
        setTimeout(() => { pin.textContent = t('Keep', '保留这条'); }, 1800);
      }
    };
    const actions = document.createElement('div');
    actions.className = 'line';
    actions.append(pin, download);
    row.append(actions);
    done++;
    paint();
  });
  if (signal.aborted) {
    for (const {state} of slots) if (!state.className) state.textContent = t('Stopped', '已停止');
  }
}

// The browser decodes the source. Only the chosen mono PCM interval crosses HTTP.
export function clipBounds(start, end, length, rate) {
  const first = Math.round(start * rate), last = Math.round(end * rate);
  if (!(first >= 0 && last <= length && last > first && last - first <= rate * 30)) return null;
  return [first, last];
}

export function trimmer($, t, changed) {
  const from = $('from'), to = $('to'), graph = $('trim-graph');
  let samples, file, bars, frame;
  const rate = 44100;
  const bounds = () => clipBounds(from.valueAsNumber, to.valueAsNumber, samples.length, rate);
  function draw() {
    const ctx = graph.getContext('2d');
    const {width, height} = graph;
    const scale = width * rate / samples.length;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = '#ff844030';
    ctx.fillRect(from.value * scale, 0, (to.value - from.value) * scale, height);
    if (!bars) {
      bars = new Float32Array(width);
      const step = samples.length / width;
      for (let i=0;i<width;i+=2)
        for(let j=0;j<48;j++) bars[i] = Math.max(bars[i],Math.abs(samples[Math.floor((i+j/24)*step)]));
    }
    for (let i=0;i<width;i+=2) {
      const peak = bars[i];
      ctx.fillStyle = i >= from.value * scale && i < to.value * scale ? '#e77440' : '#858991';
      const h = Math.min(height, 2 + peak * height);
      ctx.fillRect(i, (height - h) / 2, 1.6, h);
    }
  }
  function refresh() {
    const range = bounds();
    const duration = (samples.length / rate).toFixed(2);
    const selected = range ? ((range[1] - range[0]) / rate).toFixed(2) : '—';
    $('trim-time').textContent = selected + ' / ' + duration + ' s';
    to.setCustomValidity(range ? '' : t('Choose up to 30 seconds within the file.', '请在录音范围内选择不超过 30 秒的片段。'));
    changed(range ? wavFile(samples.subarray(...range), rate) : null);
    draw();
  }
  from.oninput = to.oninput = () => {
    if (!frame) frame=requestAnimationFrame(()=>{frame=0;refresh()});
  };
  graph.onclick = e => {
    if (from.matches(":disabled")) return;
    const at = e.offsetX / graph.clientWidth * samples.length / rate;
    const distance = Math.min(5, to.value - from.value > 0 ? to.value - from.value : 5);
    from.value = Math.max(0, Math.min(at, samples.length / rate - distance)).toFixed(2);
    to.value = Math.min(Number(from.value) + distance, Math.floor(samples.length / 441) / 100).toFixed(2);
    refresh();
  };
  function reset() {
    cancelAnimationFrame(frame);
    frame=0;
    bars = samples = file = null;
    $('trim').hidden = true;
    from.disabled = to.disabled = true;
    to.setCustomValidity('');
  }
  reset();
  return {
    reset,
    async load(source) {
      reset();
      file = source;
      if (!source || !source.size || source.size > 128 * 1024 * 1024) {
        throw new Error(t('Choose one non-empty file up to 128 MiB.', '请选择一个非空且不超过 128 MiB 的文件。'));
      }
      const decoded = await decodeMono(source, 600, t);
      if (source !== file) return;
      samples = decoded;
      const end = Math.floor(samples.length / 441) / 100;
      from.max = to.max = end;
      from.value = 0;
      to.value = end > 30 ? 5 : end;
      from.disabled = to.disabled = false;
      $('trim').hidden = false;
      refresh();
    }
  };
}

export async function decodeMono(source, maxSeconds, t) {
  const decoder = new OfflineAudioContext(1, 1, 44100);
  const audio = await decoder.decodeAudioData(await source.arrayBuffer());
  if (audio.duration < .01 || audio.duration > maxSeconds) {
    throw new Error(t('Choose a clip up to ' + maxSeconds + ' s.', '请选择 ' + maxSeconds + ' 秒内的片段。'));
  }
  const samples = new Float32Array(audio.length);
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const channel = audio.getChannelData(c);
    for (let start=0;start<channel.length;start+=524288) {
      if (start) await (globalThis.scheduler?.yield?.() ?? new Promise(resolve=>setTimeout(resolve,0)));
      const end=Math.min(channel.length,start+524288);
      for(let i=start;i<end;i++) samples[i] += channel[i] / audio.numberOfChannels;
    }
  }
  return samples;
}
