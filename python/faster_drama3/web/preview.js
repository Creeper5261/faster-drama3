// Adapted from speech.cpp's Speak panel (see LICENSE-speech.txt).
import { batch, releaseRows, trimmer } from './workbench.js';
import { recordings, clipLabel } from './recordings.js';
import { Player } from './player.js';
import { save } from './wav.js';
import { Waveform } from './waveform.js';
import { samples } from './pcm.js';
import { audition, cueEditor, directions, library } from './studio.js';
import { VoiceWarmup } from './voice-warmup.js';

const $ = (id) => document.getElementById(id);
const form = $('speak-form');
const text = $('speak-text');
const voice = $('voice');
const wav = $('wav');
const transcript = $('transcript');
const original = $('original');
const voiceName = $('voice-name');
const status = $('speak-status');
const policy = $('residency');
const engine = $('engine-status');
const player = new Player();
const waveform = new Waveform($('speech-wave'), $('speech-seek'), (seconds) => {
  player.seek(seconds);
  paint();
});
const rate = 44100;
let controller, frame, result;
let health, job, refreshTimer, probe, noticeTimer;
let asr = false;
let canSave = false;
let saved = null;
let draft = '';
const takes = [], pinned = [];
let nextBatch;

const labels = {
  import: '上传音频', from: '起点（秒）', to: '终点（秒）',
  library: '参考音频', notes: '导入台词文件 (.jsonl)', folder: '上传文件夹', stopFolder: '本条完成后停止',
  skipped: '查看跳过原因', role: '说话人', updateClip: '保存修改', useClip: '设为主参考', appendClip: '追加到组合',
  moreRefs: '追加参考', combine: '记住组合',
  pinned: '已保留', keepHint: '仅本页有效，刷新前请下载', nextBatch: '换种子再抽一批',
  one: '单条', three: '抽 3 条', five: '抽 5 条',
  text: '配音台词', example: '换个例句', voice: '音色', default: '默认音色', custom: '使用参考音频…',
  seed: '随机种子', random: '随机', wav: '拖入音频或视频 · 建议选取 3–5 秒人声', transcribe: '本地转写',
  generate: '生成并播放', stop: '停止', save: '下载 WAV',
  warmup: '预热', resident: '常驻显存', idle: '空闲 60 秒释放',
  source: '原音', remember: '保存音色', remove: '移除音色', again: '换种子生成',
  guide: '标签示例', recent: '之前的试听', clear: '清空',
};
const examples = [
  ['How about a movie this weekend?', '周末一起去看电影吧！'],
  ['[whispering] Wait for him to open the door. [excited] Happy birthday!',
   '[小声] 等他推门再喊。[兴奋] 三，二，一，生日快乐！'],
  ['Next stop, Central Station. Please take your belongings with you.',
   '下一站，人民广场。下车时，请带好您的随身物品。'],
  ['[laughing] You said five minutes. That was an hour ago!',
   '[笑着说] 你一个小时前就说，还有五分钟。'],
];
const english = new Map();
let zh = navigator.language.startsWith('zh');
let example = 0;
const t = (en, cn) => zh ? cn : en;

function loadPrompt(value) {
  text.value = value;
  text.setSelectionRange(0, 0);
  text.dispatchEvent(new Event('input'));
}

function translate() {
  document.documentElement.lang = t('en', 'zh-CN');
  $('language').textContent = t('中文', 'English');
  for (const el of document.querySelectorAll('[data-label]')) {
    if (!english.has(el)) english.set(el, el.textContent);
    el.textContent = t(english.get(el), labels[el.dataset.label]);
  }
  if (examples[example][Number(!zh)] === text.value) loadPrompt(examples[example][Number(zh)]);
  shelf.translate();
  countLabel();
  renderMix();
  cueEditor(text, $('completions'), $('tag-table'), t);
  directions(text, $('directions'), $('more-directions'), t);
  for (const opt of $('favorites').children) describe(opt, Number(opt.dataset.extra));
  $('favorites').label = t('Saved voices', '常用音色');
  $('registered').label = t('Server voices', '服务音色');
  voiceName.ariaLabel = t('Voice name', '音色名称');
  voiceName.placeholder = t('Voice name, e.g. Alex · Calm', '音色名称，例如 小夏 · 日常');
  labelTranscript();
  renderTakes();
  transcript.placeholder = asr ? t('Leave blank to transcribe locally.', '留空时自动在本机转写。')
    : t('Enter the words spoken in the recording.', '请填写录音里的原话。');
  $('speech-seek').ariaLabel = t('Position in the speech', '播放位置');
  $('warmup').title = t('Silently warm up the selected voice', '静默预热当前音色');
  policy.ariaLabel = policy.title = t('VRAM policy for this server', '本服务的显存策略');
  renderEngine();
  paint();
  if (result) showStats();
}

async function savedReferences(signal) {
  const references = [saved];
  for (const id of selected) {
    const {audio, transcript} = await library({action: 'read', id}, t, signal);
    if (!transcript) throw new Error(t('Waiting for transcript: ', '录音还在转写：') + clipName(id));
    references.push({audio, transcript});
  }
  if (JSON.stringify(references).length > 31 * 1024 * 1024) {
    throw new Error(t('Shorten the references.', '参考组合过长，请减少录音或缩短片段。'));
  }
  return references;
}

const autoVoice = new VoiceWarmup({
  ready: () => health?.ready && !job,
  changed: renderEngine,
  failed: error => showError(new Error(t('Voice warmup failed. ', '音色预热失败。') + error.message)),
  async resolve(signal) {
    if (health.residency?.idle_s === 0) return null;
    if (saved) return {references: await savedReferences(signal)};
    if (voice.value) return {voice: voice.value};
    const audio = await readWav(clip);
    signal.throwIfAborted();
    if (!transcript.value.trim() && asr) {
      try {
        await transcribe(audio, signal);
      } finally {
        if (!signal.aborted) status.textContent = '';
      }
    }
    return {references: [{audio, transcript: transcript.value}]};
  },
});

function selectVoiceWarmup(delay) {
  const words = transcript.value.trim();
  const custom = clip && (words || asr) ? JSON.stringify([recording, words]) : null;
  const key = saved ? JSON.stringify([voice.value, saved.transcript, selected]) : voice.value || custom;
  autoVoice.select(key, delay);
}

function renderEngine() {
  autoVoice.resume();
  const phase = health?.residency?.phase;
  const warming = autoVoice.pending || health?.warmup?.phase === 'warming';
  const idle = health?.residency?.idle_s;
  const cuda = health?.placement?.device === 'cuda';
  const fixed = $('fixed-policy');
  policy.hidden = !cuda || !health.idle_control;
  policy.disabled = !!job || warming;
  if (job !== 'policy') policy.value = idle == null ? 'resident' : 'idle';
  fixed.hidden = !cuda || health.idle_control;
  fixed.textContent = idle == null ? t('Keep in VRAM', '常驻显存')
    : idle === 0 ? t('Release after use', '用完即释放')
    : t('Release after ' + idle + ' s idle', '空闲 ' + idle + ' 秒释放');
  const offline = health === null || health?.ready === false;
  const missing = !voice.value && !clip;
  $('warmup').disabled = !health?.ready || warming || idle === 0 || !!job || missing;
  $('transcribe').disabled = !clip || autoVoice.pending;
  $('speak-start').disabled = !!job || warming || !health?.ready || missing;
  $('speak-start').setAttribute('aria-busy', String(warming));
  countLabel();
  $('import').disabled = $('count').disabled = !!job;
  for (const id of ['use-clip', 'append-clip', 'insert-cue', 'update-clip']) $(id).disabled = !!job;
  $('next-batch').disabled = $('reroll').disabled = !!job || warming || !health?.ready || missing;
  let state = 'busy', label;
  if (health === undefined) label = t('Connecting…', '连接中…');
  else if (warming) label = t('Warming up…', '预热中');
  else if (offline) {
    state = 'offline';
    label = t('Engine offline', '引擎未连接');
  } else if (job === 'warmup') label = t('Warming up…', '预热中…');
  else if (phase === 'restoring' || (job === 'policy' && policy.value === 'resident' && phase === 'suspended')) {
    label = t('Loading GPU…', '恢复显存中…');
  } else if (phase === 'releasing') label = t('Releasing VRAM…', '释放显存中…');
  else if (phase === 'suspended') {
    state = 'idle';
    label = t('VRAM released', '显存已释放');
  } else if (health.active || job === 'speak') label = t('Engine busy', '引擎工作中');
  else {
    state = 'ready';
    label = t('Engine ready', '引擎就绪');
  }
  engine.dataset.state = state;
  if (engine.textContent !== label) engine.textContent = label;
}

async function refreshEngine() {
  clearTimeout(refreshTimer);
  probe?.abort();
  const pending = probe = new AbortController();
  const timeout = setTimeout(() => pending.abort(), 4000);
  try {
    const response = await fetch('/health', {signal: pending.signal});
    const next = await response.json();
    if (pending === probe) health = next;
  } catch {
    if (pending === probe) health = null;
  } finally {
    clearTimeout(timeout);
    if (pending === probe) {
      renderEngine();
      if (!document.hidden) refreshTimer = setTimeout(refreshEngine,
        health?.warmup?.phase === 'warming' ? 250 : 5000);
    }
  }
}

policy.onchange = async () => {
  const resident = policy.value === 'resident';
  status.textContent = '';
  job = 'policy';
  renderEngine();
  $('speak-error').hidden = true;
  try {
    const response = await fetch('/preview/residency', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({resident}),
    });
    if (!response.ok) throw new Error();
  } catch {
    showError(new Error(t('Could not change the VRAM policy.', '显存策略切换失败，请检查服务状态。')));
  } finally {
    job = null;
    await refreshEngine();
  }
};

function clock(seconds) {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

function paint() {
  waveform.update(player.chunks, player.duration, player.position);
  $('speech-time').textContent = `${clock(player.position)} / ${clock(player.duration)}`;
  $('speech-play').ariaLabel = player.playing ? t('Pause', '暂停') : t('Play', '播放');
  $('speech-play').classList.toggle('playing', player.playing);
}

function animate() {
  cancelAnimationFrame(frame);
  paint();
  if (player.playing) frame = requestAnimationFrame(animate);
}

function showStats() {
  const { first, elapsed, seed, label } = result;
  $('speech-meta').textContent = [label,
    t('First audio', '首包') + ' ' + Math.round(first) + ' ms',
    t('Generated in', '生成耗时') + ' ' + (elapsed / 1000).toFixed(2) + ' s',
    (player.duration * 1000 / elapsed).toFixed(2) + '×',
    'Seed ' + seed,
  ].join(' · ');
}

function stopOtherAudio(except) {
  for (const audio of document.querySelectorAll('audio')) if (audio !== except) audio.pause();
}

// Only this tab's completed takes are kept. The library never receives them.
function renderTakes() {
  renderRows($('kept'), pinned);
  $('pinned').hidden = !pinned.length;
  renderRows($('takes'), takes);
  $('recent').hidden = !takes.length;
}

function renderRows(list, items) {
  releaseRows(list);
  for (const take of items) {
    const row = document.createElement('div');
    row.className = 'take';
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.className = 'quiet copy';
    copy.title = t('Reuse text and seed', '复用文本和种子');
    const caption = document.createElement('span');
    caption.textContent = take.prompt;
    const meta = document.createElement('small');
    meta.textContent = take.label + ' · Seed ' + take.seed;
    copy.append(caption, meta);
    copy.onclick = () => reuse(take.prompt, take.seed);
    const audio = document.createElement('audio');
    audio.controls = true;
    audio.preload = 'metadata';
    audio.ariaLabel = take.prompt;
    audition(audio, take.audio);
    const download = document.createElement('button');
    download.className = 'quiet';
    download.textContent = t('Download WAV', '下载 WAV');
    download.onclick = () => save(take.audio, 'drama-3-' + take.seed + '.wav');
    row.append(copy, audio, download);
    if (items === pinned) {
      const remove = document.createElement('button');
      remove.className = 'quiet';
      remove.textContent = t('Unpin', '取消保留');
      remove.onclick = () => {
        pinned.splice(pinned.indexOf(take), 1);
        renderTakes();
      };
      const actions = document.createElement('div');
      actions.className = 'line';
      actions.append(download, remove);
      row.append(actions);
    }
    list.append(row);
  }
}

function readWav(file) {
  if (!file?.size || file.size > 16 * 1024 * 1024) {
    throw new Error(t('Choose a WAV up to 16 MiB.', '请选择不超过 16 MiB 的 WAV 文件。'));
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',')[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

function showError(error) {
  $('speak-error').textContent = error.message;
  $('speak-error').hidden = false;
}

async function transcribe(audio, signal) {
  status.textContent = health?.asr?.loaded ? t('Transcribing locally…', '正在本机转写…')
    : t('Loading local transcription…', '正在加载转写模型…');
  const value = await recognize(audio, signal);
  if (!signal.aborted) {
    transcript.value = value;
    if (job === 'transcribe') selectVoiceWarmup();
  }
}

async function recognize(audio, signal) {
  const response = await fetch('/preview/transcribe', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({audio}), signal,
  });
  const data = await response.json();
  if (!response.ok) {
    if (data.error.code === 'asr_unavailable' || data.error.code === 'asr_load_failed') {
      throw new Error(t('Transcriber unavailable. Check the ASR install or enter the transcript.',
        '转写模型未能加载，请检查依赖和网络，或手动填写录音原文。'));
    }
    if (data.error.code === 'busy') throw new Error(t('Transcriber busy. Try again.', '转写正在使用中，请稍后重试。'));
    if (data.error.code === 'no_speech') throw new Error(t('No speech detected. Check the recording.',
      '没有识别到人声，请检查录音。'));
    throw new Error(t('Could not transcribe. Enter the words or try a speech WAV up to 30 seconds.',
      '转写失败。请手动填写原文，或换一段 30 秒内的清晰人声 WAV。'));
  }
  return data.text;
}

function reuse(prompt, seed) {
  $('count').value = '1';
  countLabel();
  loadPrompt(prompt);
  $('seed').value = seed;
  text.focus();
}

function countLabel() {
  $('count').ariaLabel = t('Takes', '生成数量');
  $('speak-start').textContent = autoVoice.pending || health?.warmup?.phase === 'warming' ? t('Warming up…', '预热中')
    : $('count').value === '1' ? t('Generate & play', '生成并播放') : t('Generate takes', '批量生成');
}
$('count').onchange = countLabel;

async function requestAudio(body, signal) {
  const response = await fetch('/v1/audio/speech', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body), signal,
  });
  if (!response.ok) {
    const problem = (await response.json()).error;
    if (problem.code === 'context_length_exceeded') {
      throw new Error(t('Shorten the script or use fewer references.', '上下文不够，请缩短台词或减少参考录音。'));
    }
    if (problem.code === 'invalid_request' && !problem.param) {
      throw new Error(t('Try a shorter text or reference and check the WAV format.',
        '请缩短文本或参考录音，并确认上传的是有效 WAV。'));
    }
    throw new Error(problem.message);
  }
  if (Number(response.headers.get('X-Sample-Rate')) !== rate) throw new Error('Unexpected sample rate');
  return response;
}

async function preview(action) {
  if (job || (action !== 'transcribe' && (autoVoice.pending || !health?.ready))) return;
  clearTimeout(noticeTimer);
  const speak = action === 'speak';
  const count = Number($('count').value);
  const multiple = speak && count > 1;
  const warmup = action === 'warmup';
  const label = saved ? [clipLabel(voice.selectedOptions[0].dataset), ...selected.map(clipName)].join(' + ')
    : voice.value ? voice.selectedOptions[0].textContent : wav.files[0]?.name;
  const body = {
    input: warmup ? t('This is a short warm-up.', '你好，欢迎来试听。') : text.value,
    model: 'drama-3', voice: voice.value || 'default', seed: $('seed').valueAsNumber,
    response_format: warmup ? 'wav' : 'pcm', sample_rate: rate,
  };
  if (warmup) body.max_frames = 8;
  if (speak && !body.input.trim()) {
    return showError(new Error(t('Enter some text.', '请输入要朗读的文字。')));
  }
  controller = new AbortController();
  const {signal} = controller;
  job = action;
  renderEngine();
  $('speak-start').hidden = $('warmup').hidden = $('speak-error').hidden = true;
  $('speak-stop').hidden = false;
  voice.disabled = $('reference').disabled = true;
  status.textContent = t('Preparing…', '准备中…');
  const began = performance.now();
  const tick = setInterval(() => {
    if (speak && !multiple && $('speech-result').hidden && !status.textContent.includes(t('transcri', '转写'))) {
      status.textContent = t('Preparing audio · ', '准备语音 · ') + Math.floor((performance.now() - began) / 1000) + ' s';
    }
  }, 1000);
  try {
    if (speak) {
      stopOtherAudio();
      if (result) {
        takes.unshift({...result, audio: player.wav()});
        takes.length = Math.min(5, takes.length);
        renderTakes();
      }
      result = null;
      $('reroll').hidden = true;
      $('speech-result').hidden = true;
      $('speech-meta').textContent = '';
      // Unlock Web Audio inside the user gesture, before awaiting a file or HTTP.
      player.pause();
      if (!multiple) {
        await player.begin(rate);
        paint();
      }
    }
    if (saved) {
      body.voice = 'default';
      body.references = await savedReferences(signal);
    } else if (!voice.value) {
      const audio = await readWav(clip);
      if (signal.aborted) return;
      if (asr && (action === 'transcribe' || !transcript.value.trim())) {
        await transcribe(audio, signal);
        if (action === 'transcribe' || signal.aborted) return;
        status.textContent = t('Preparing…', '准备中…');
      }
      if (!transcript.value.trim()) throw new Error(t('Enter the transcript.', '请填写录音里的原话。'));
      if (action === 'remember') {
        const item = await library({action: 'save', name: voiceName.value, filename: wav.files[0]?.name || '', audio, transcript: transcript.value}, t, signal);
        addFavorite({...item, transcript: transcript.value}, true);
        saved = {audio, transcript: transcript.value};
        selected = remembered = [];
        clip = null;
        trim.reset();
        wav.value = voiceName.value = draft = '';
        return;
      }
      body.references = [{transcript: transcript.value, audio}];
    }
    if (warmup) status.textContent = t('Warming up this voice…', '正在预热当前音色…');
    const start = performance.now();
    if (multiple) {
      const lanes = Math.max(1, Math.min(count, (health?.placement?.sessions || 1) - (health?.retired || 0)));
      status.textContent = t('Generating takes…', '正在抽卡…');
      $('next-batch').hidden = true;
      await batch(body, count, lanes, signal, requestAudio, t, reuse, label, take => {
        if (pinned.some(item => item.audio === take.audio)) return true;
        pinned.unshift(take);
        renderTakes();
        return true;
      });
      nextBatch = {count, seed: (body.seed + count) >>> 0};
      $('next-batch').hidden = false;
      return;
    }
    const response = await requestAudio(body, signal);
    if (warmup) {
      // Consume the complete bounded response without touching the last take.
      const audio = await response.arrayBuffer();
      if (audio.byteLength <= 44) throw new Error(t('No warm-up audio received.', '预热未返回音频。'));
      if (!signal.aborted) {
        status.textContent = t('Warm-up complete', '预热完成');
        noticeTimer = setTimeout(() => { status.textContent = ''; }, 3500);
      }
      return;
    }
    let first;
    for await (const chunk of samples(response.body)) {
      if (signal.aborted) return;
      if (first === undefined) {
        first = performance.now() - start;
        $('speech-result').hidden = false;
        $('speech-play').disabled = $('speech-seek').disabled = $('speech-save').disabled = true;
        status.textContent = t('Streaming…', '正在生成…');
      }
      player.push(chunk);
    }
    if (signal.aborted) return;
    if (first === undefined) throw new Error(t('No speech received.', '没有收到音频。'));
    result = { first, elapsed: performance.now() - start, seed: body.seed, prompt: body.input, label };
    $('reroll').hidden = false;
    $('speech-play').disabled = $('speech-seek').disabled = $('speech-save').disabled = false;
    showStats();
    animate();
  } catch (error) {
    if (!signal.aborted) {
      showError(error instanceof TypeError ? new Error(t('Connection lost. Check fd3-server.',
        '连接中断，请检查 fd3-server 是否在运行。')) : error);
    }
  } finally {
    if (speak && !multiple && !result) {
      player.pause();
      $('speech-result').hidden = true;
    }
    clearInterval(tick);
    controller = null;
    job = null;
    voice.disabled = false;
    showVoice();
    if (!warmup || signal.aborted || !$('speak-error').hidden) status.textContent = '';
    $('speak-start').hidden = $('warmup').hidden = false;
    $('speak-stop').hidden = true;
    refreshEngine();
  }
}

let selected = [], remembered = [];

function clipName(id) {
  const option = [...$('favorites').children].find(o => o.value === '#' + id);
  return option ? clipLabel(option.dataset) : t('Missing', '已失效');
}

function describe(option, n) {
  option.dataset.extra = n;
  option.title = option.dataset.name;
  option.textContent = clipLabel(option.dataset) + (n ? t(' (' + (n + 1) + ' clips)', '（组合 ' + (n + 1) + ' 段）') : '');
}

function renderMix() {
  const options = [...$('favorites').children].filter(opt => opt.value !== voice.value);
  $('mix').hidden = !saved || (!options.length && !selected.length);
  if (!saved) return;
  const extra = $('extra');
  extra.replaceChildren(new Option(t('Choose another recording…', '选择其他录音…'), ''));
  for (const opt of options) {
    const id = opt.value.slice(1);
    if (!selected.includes(id)) extra.append(new Option(clipLabel(opt.dataset), id));
  }
  extra.disabled = selected.length >= 15 || extra.options.length === 1;
  releaseRows($('chosen'));
  selected.forEach((id, index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = (index + 2) + ' · ' + clipName(id) + ' ×';
    button.title = t('Remove from selection', '从本次组合移出');
    button.onclick = () => {
      selected = selected.filter(i => i !== id);
      renderMix();
      selectVoiceWarmup();
    };
    const line = document.createElement('div');
    line.className = 'line';
    const listen = document.createElement('button');
    listen.type = 'button';
    listen.className = 'quiet';
    listen.textContent = t('Listen', '试听');
    listen.onclick = async () => {
      listen.disabled = true;
      try {
        const {audio} = await library({action: 'read', id}, t);
        if (!line.isConnected) return;
        const player = document.createElement('audio');
        player.controls = true;
        audition(player, new Blob([Uint8Array.from(atob(audio), c => c.charCodeAt(0))], {type:'audio/wav'}));
        listen.replaceWith(player);
        await player.play().catch(() => {});
      } catch (err) { showError(err); listen.disabled = false; }
    };
    line.append(button, listen);
    $('chosen').append(line);
  });
  $('combine').disabled = selected.join() === remembered.join();
}

$('extra').onchange = () => {
  if ($('extra').value) selected = [...selected, $('extra').value];
  renderMix();
  selectVoiceWarmup();
};
$('combine').onclick = async () => {
  if (job) return;
  job = 'combine';
  voice.disabled = $('reference').disabled = true;
  renderEngine();
  try {
    await library({action: 'combine', id: voice.value.slice(1), clips: selected}, t);
    remembered = selected;
    describe(voice.selectedOptions[0], selected.length);
    status.textContent = selected.length ? t('Saved. Choose this voice to reuse the selection.', '已保存，下次选此音色会自动带上追加录音。')
      : t('Selection cleared', '已取消组合');
  } catch (err) { showError(err); }
  finally {
    job = null;
    voice.disabled = $('reference').disabled = false;
    renderMix();
    renderEngine();
  }
};

function labelTranscript() {
  $('transcript-label').textContent = saved ? t('Transcript', '录音原文')
    : asr ? t('Transcript (optional)', '录音原文（选填）') : t('Transcript (required)', '录音原文（必填）');
}

function showVoice() {
  const custom = !voice.value;
  $('from').disabled = $('to').disabled = !custom || $('trim').hidden;
  $('reference').disabled = $('reference').hidden = !custom && !saved;
  $('upload').hidden = wav.disabled = !custom;
  $('favorite').hidden = !canSave || !custom;
  $('remove-voice').hidden = !saved;
  $('audition').hidden = !saved && !clip;
  $('transcribe').hidden = !asr || !custom;
  $('transcribe').disabled = !clip;
  $('save-voice').disabled = !clip;
  renderMix();
  transcript.readOnly = !!saved;
  transcript.required = custom && !asr;
  labelTranscript();
}

function addFavorite(item, select = false) {
  const option = new Option(item.name, '#' + item.id);
  option.dataset.name = item.name;
  option.dataset.filename = item.filename || '';
  option.dataset.tags = item.tags || '';
  option.dataset.note = item.note || '';
  option.dataset.starred = item.starred ? '1' : '';
  option.dataset.transcript = item.transcript || '';
  option.dataset.failed = item.failed ? '1' : '';
  describe(option, item.extra || 0);
  $('favorites').hidden = false;
  if (select) $('favorites').prepend(option);
  else $('favorites').append(option);
  option.selected = select;
  if (select) shelf.render();
}

async function changeVoice(remove = false) {
  if (job) return;
  status.textContent = '';
  $('speak-error').hidden = true;
  if (!saved) draft = transcript.value;
  job = 'library';
  autoVoice.select(null);
  voice.disabled = $('reference').disabled = true;
  renderEngine();
  try {
    if (remove) {
      await library({action: 'remove', id: voice.value.slice(1)}, t);
      voice.selectedOptions[0].remove();
      shelf.reset();
      shelf.render();
      $('favorites').hidden = !$('favorites').childElementCount;
      voice.value = 'default';
    }
    saved = null;
    if (voice.value.startsWith('#')) {
      const data = await library({action: 'read', id: voice.value.slice(1)}, t);
      const bytes = Uint8Array.from(atob(data.audio), c => c.charCodeAt(0));
      const {clips = [], ...ref} = data;
      if (!ref.transcript) {
        await library({action:'priority', id:voice.value.slice(1)}, t);
        throw new Error(t('Transcribing. Try again shortly.', '正在优先转写，请稍后再选择这条录音。'));
      }
      saved = ref;
      selected = remembered = clips;
      describe(voice.selectedOptions[0], clips.length);
      audition(original, new Blob([bytes], {type: 'audio/wav'}));
    } else audition(original, clip);
    transcript.value = saved ? saved.transcript : draft;
  } catch (error) {
    if (!remove) {
      voice.value = 'default';
      transcript.value = draft;
      audition(original, clip);
    }
    showError(error);
  } finally {
    job = null;
    voice.disabled = false;
    showVoice();
    selectVoiceWarmup();
    renderEngine();
  }
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  preview('speak');
});
$('warmup').onclick = () => {
  if ($('seed').reportValidity() && wav.reportValidity() && transcript.reportValidity()) preview('warmup');
};
$('transcribe').onclick = () => preview('transcribe');
let clip, recording = 0;
transcript.addEventListener('input', () => {
  if (!job && autoVoice.pending) status.textContent = '';
  selectVoiceWarmup(500);
});
const trim = trimmer($, t, blob => {
  clip = blob;
  recording++;
  transcript.value = draft = '';
  selectVoiceWarmup();
  audition(original, clip);
  showVoice();
  renderEngine();
});
$('import').onclick = () => {
  if (job) return;
  voice.value = '';
  changeVoice();
  wav.click();
};
document.addEventListener('dragover', e => {
  if (e.dataTransfer.types.includes('Files')) e.preventDefault();
});
document.addEventListener('drop', e => {
  if (!e.dataTransfer.types.includes('Files')) return;
  e.preventDefault();
  if (job) return;
  if (e.dataTransfer.files.length !== 1) return showError(new Error(t('Drop one clip at a time.', '请一次拖入一个文件。')));
  voice.value = '';
  changeVoice();
  wav.files = e.dataTransfer.files;
  wav.onchange();
});
wav.onchange = async () => {
  if (job || !wav.files.length) return;
  job = 'decode';
  autoVoice.select(null);
  renderEngine();
  voice.disabled = $('reference').disabled = true;
  status.textContent = t('Reading audio…', '正在读取音轨…');
  clip = null;
  audition(original, null);
  transcript.value = draft = voiceName.value = '';
  $('speak-error').hidden = true;
  try {
    await trim.load(wav.files[0]);
  } catch (error) {
    wav.value = '';
    showError(error.name === 'Error' ? error : new Error(t('No playable track. Try WAV or MP3.', '浏览器无法解码这条音轨，请换 WAV 或 MP3。')));
  } finally {
    job = null;
    voice.disabled = false;
    status.textContent = '';
    showVoice();
    renderEngine();
  }
};
text.addEventListener('keydown', (event) => {
  if (!event.isComposing && event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    form.requestSubmit();
  }
});
$('speak-stop').onclick = () => {
  controller?.abort();
  if (job === 'speak') player.pause();
};
$('speech-play').onclick = () => {
  stopOtherAudio();
  if (player.playing) player.pause();
  else player.play();
};
document.addEventListener('play', event => {
  stopOtherAudio(event.target);
  if (player.playing) player.pause();
}, true);
$('clear-takes').onclick = () => { takes.length = 0; renderTakes(); };
$('speech-save').onclick = () => save(player.wav(), 'drama-3.wav');
player.onchange = animate;
$('random').onclick = () => { $('seed').value = crypto.getRandomValues(new Uint32Array(1))[0]; };
$('next-batch').onclick = () => {
  if (job || !nextBatch) return;
  $('count').value = nextBatch.count;
  countLabel();
  $('seed').value = nextBatch.seed;
  form.requestSubmit();
};
$('reroll').onclick = () => {
  if (job || !form.reportValidity()) return;
  $('random').click();
  form.requestSubmit();
};
$('language').onclick = () => { zh = !zh; translate(); };
$('example').onclick = () => {
  example = (example + 1) % examples.length;
  loadPrompt(examples[example][Number(zh)]);
};
voice.onchange = () => changeVoice();
$('remove-voice').onclick = () => {
  const name = voice.selectedOptions[0].textContent;
  if (confirm(t('Remove the saved recording and transcript for ', '移除这条音色的本地录音和原文？ ') + name + t('?', ''))) changeVoice(true);
};
$('save-voice').onclick = () => {
  if (!voiceName.value.trim()) {
    voiceName.focus();
    return showError(new Error(t('Name this voice first.', '请先给音色起个名字。')));
  }
  if (wav.reportValidity() && transcript.reportValidity()) preview('remember');
};
voiceName.onkeydown = event => {
  if (event.key === 'Enter' && !event.isComposing) {
    event.preventDefault();
    $('save-voice').click();
  }
};
loadPrompt(examples[example][Number(zh)]);
const shelf = recordings($, t, {
  read: readWav, asr: () => asr, busy: () => !!job,
  add: addFavorite, finish: renderMix, describe,
  edited(value, words) {
    if (saved && voice.value === value) {
      saved.transcript = transcript.value = words;
      selectVoiceWarmup();
    } else if (saved && selected.includes(value.slice(1))) {
      autoVoice.select(null);
      selectVoiceWarmup();
    }
  },
  async choose(value, action, tag) {
    if (job) throw new Error(t('Try again when idle.', '请等当前任务结束后再试。'));
    const id = value.slice(1);
    if (action === 'use' || (!saved && action === 'insert')) {
      voice.value = value;
      await changeVoice();
      if (!saved) throw new Error(t('Select the recording again.', '请重新选择录音。'));
    } else {
      if (!saved) throw new Error(t('Choose a main reference first.', '请先设为主参考，再追加其他录音。'));
      if (voice.value !== value && !selected.includes(id)) {
        if (selected.length >= 15) throw new Error(t('Up to 16 clips.', '最多选取 16 段。'));
        selected = [...selected, id];
        renderMix();
        selectVoiceWarmup();
      }
    }
    if (action === 'insert') {
      text.setRangeText(tag, text.selectionStart, text.selectionStart, 'end');
      text.dispatchEvent(new Event('input'));
      text.focus();
    }
    $('clip-status').textContent = t('Selected: ', '当前组合：') +
      [clipLabel(voice.selectedOptions[0].dataset), ...selected.map(clipName)].join(' + ');
  },
});
translate();
showVoice();
refreshEngine();
document.addEventListener('visibilitychange', () => {
  if (document.hidden) clearTimeout(refreshTimer);
  else refreshEngine();
});
fetch('/v1/audio/voices').then(async (response) => {
  const {voices} = await response.json();
  asr = response.headers.has('X-FD3-ASR');
  canSave = response.headers.has('X-FD3-References');
  translate();
  showVoice();
  for (const {id} of voices) if (id !== 'default') {
    $('registered').hidden = false;
    $('registered').append(new Option(id, id));
  }
  if (canSave) {
    try {
      const {items} = await library({action: 'catalog'}, t);
      for (const item of items) addFavorite(item);
      $('pick-folder').hidden = $('library').hidden = false;
      shelf.render();
      renderMix();
    } catch (error) { showError(error); }
  }
}).catch(() => showError(new Error(t('Could not list voices. Reload to retry.', '无法获取音色列表，请刷新重试。'))));
