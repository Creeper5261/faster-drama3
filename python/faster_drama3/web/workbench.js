import { save } from './wav.js';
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

export async function batch(body, count, lanes, signal, request, t, reuse) {
  const list = document.getElementById('variants');
  releaseRows(list);
  document.getElementById('batch').hidden = false;
  document.getElementById('batch-label').textContent = body.input;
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
    row.append(download);
    done++;
    paint();
  });
  if (signal.aborted) {
    for (const {state} of slots) if (!state.className) state.textContent = t('Stopped', '已停止');
  }
}
