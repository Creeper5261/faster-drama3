// Adapted from speech.cpp's Speak panel (see LICENSE-speech.txt).
import { Player } from './player.js';
import { save } from './wav.js';
import { Waveform } from './waveform.js';
import { samples } from './pcm.js';

const $ = (id) => document.getElementById(id);
const form = $('speak-form');
const text = $('speak-text');
const voice = $('voice');
const wav = $('wav');
const transcript = $('transcript');
const status = $('speak-status');
const player = new Player();
const waveform = new Waveform($('speech-wave'), $('speech-seek'), (seconds) => {
  player.seek(seconds);
  paint();
});
const rate = 44100;
let controller, frame, result;
let asr = false;

const labels = {
  text: '试听文本', example: '换个例句', voice: '音色', default: '默认音色', custom: '使用参考音频…',
  seed: '随机种子', random: '随机', wav: '参考录音 · 建议 3–5 秒人声，WAV 最大 16 MiB', transcribe: '本地转写',
  generate: '生成并播放', stop: '停止', save: '下载 WAV',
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

function translate() {
  document.documentElement.lang = t('en', 'zh-CN');
  $('language').textContent = t('中文', 'English');
  for (const el of document.querySelectorAll('[data-label]')) {
    if (!english.has(el)) english.set(el, el.textContent);
    el.textContent = t(english.get(el), labels[el.dataset.label]);
  }
  if (examples[example].includes(text.value)) text.value = examples[example][Number(zh)];
  $('transcript-label').textContent = asr ? t('Transcript (optional)', '录音原文（选填）')
    : t('Transcript (required)', '录音原文（必填）');
  transcript.placeholder = asr ? t('Leave blank to transcribe locally.', '留空时自动在本机转写。')
    : t('Enter the words spoken in the recording.', '请填写录音里的原话。');
  $('speech-seek').ariaLabel = t('Position in the speech', '播放位置');
  paint();
  if (result) showStats();
}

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
  const { first, elapsed, seed } = result;
  $('speech-meta').textContent = [
    t('First audio', '首包') + ' ' + Math.round(first) + ' ms',
    t('Generated in', '生成耗时') + ' ' + (elapsed / 1000).toFixed(2) + ' s',
    (player.duration * 1000 / elapsed).toFixed(2) + '×',
    'Seed ' + seed,
  ].join(' · ');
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
  status.textContent = t('Transcribing locally…', '正在本机转写…');
  const response = await fetch('/preview/transcribe', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({audio}), signal,
  });
  const data = await response.json();
  if (!response.ok) {
    if (data.error.code === 'busy') throw new Error(t('Transcriber busy. Try again.', '转写正在使用中，请稍后重试。'));
    if (data.error.code === 'no_speech') throw new Error(t('No speech detected. Check the recording.',
      '没有识别到人声，请检查录音。'));
    throw new Error(t('Could not transcribe. Enter the words or try a speech WAV up to 30 seconds.',
      '转写失败。请手动填写原文，或换一段 30 秒内的清晰人声 WAV。'));
  }
  if (!signal.aborted) transcript.value = data.text;
}

async function preview(transcribeOnly) {
  if (controller) return;
  const body = {
    input: text.value, model: 'drama-3', voice: voice.value || 'default',
    seed: $('seed').valueAsNumber, response_format: 'pcm', sample_rate: rate,
  };
  if (!transcribeOnly && !body.input.trim()) {
    return showError(new Error(t('Enter some text.', '请输入要朗读的文字。')));
  }
  controller = new AbortController();
  const {signal} = controller;
  $('speak-start').hidden = $('speak-error').hidden = true;
  $('speak-stop').hidden = false;
  voice.disabled = $('reference').disabled = true;
  status.textContent = t('Preparing…', '准备中…');
  try {
    if (!transcribeOnly) {
      result = null;
      $('speech-result').hidden = true;
      $('speech-meta').textContent = '';
      // Unlock Web Audio inside the user gesture, before awaiting a file or HTTP.
      await player.begin(rate);
      paint();
    }
    if (!voice.value) {
      const audio = await readWav(wav.files[0]);
      if (asr && (transcribeOnly || !transcript.value.trim())) {
        await transcribe(audio, signal);
        if (transcribeOnly || signal.aborted) return;
        status.textContent = t('Preparing…', '准备中…');
      }
      if (!transcript.value.trim()) throw new Error(t('Enter the transcript.', '请填写录音里的原话。'));
      body.references = [{transcript: transcript.value, audio}];
    }
    const start = performance.now();
    const response = await fetch('/v1/audio/speech', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body), signal,
    });
    if (!response.ok) {
      const problem = (await response.json()).error;
      if (problem.code === 'invalid_request' && !problem.param) {
        throw new Error(t('Try a shorter text or reference and check the WAV format.',
          '请缩短文本或参考录音，并确认上传的是有效 WAV。'));
      }
      throw new Error(problem.message);
    }
    if (Number(response.headers.get('X-Sample-Rate')) !== rate) throw new Error('Unexpected sample rate');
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
    result = { first, elapsed: performance.now() - start, seed: body.seed };
    $('speech-play').disabled = $('speech-seek').disabled = $('speech-save').disabled = false;
    showStats();
    animate();
  } catch (error) {
    if (!signal.aborted) {
      showError(error instanceof TypeError ? new Error(t('Connection lost. Check fd3-server.',
        '连接中断，请检查 fd3-server 是否在运行。')) : error);
    }
  } finally {
    if (!transcribeOnly && !result) {
      player.pause();
      $('speech-result').hidden = true;
    }
    controller = null;
    voice.disabled = false;
    selectVoice();
    status.textContent = '';
    $('speak-start').hidden = false;
    $('speak-stop').hidden = true;
  }
}

function selectVoice() {
  $('reference').disabled = $('reference').hidden = !!voice.value;
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  preview(false);
});
$('transcribe').onclick = () => preview(true);
let hadRecording = false;
wav.onchange = () => {
  if (hadRecording) transcript.value = '';
  hadRecording = !!wav.files.length;
  $('transcribe').disabled = !hadRecording;
  $('speak-error').hidden = true;
};
text.addEventListener('keydown', (event) => {
  if (!event.isComposing && event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    form.requestSubmit();
  }
});
$('speak-stop').onclick = () => {
  controller?.abort();
  player.pause();
};
$('speech-play').onclick = () => player.playing ? player.pause() : player.play();
$('speech-save').onclick = () => save(player.wav(), 'drama-3.wav');
player.onchange = animate;
$('random').onclick = () => { $('seed').value = crypto.getRandomValues(new Uint32Array(1))[0]; };
$('language').onclick = () => { zh = !zh; translate(); };
$('example').onclick = () => {
  example = (example + 1) % examples.length;
  text.value = examples[example][Number(zh)];
};
voice.onchange = selectVoice;
text.value = examples[example][Number(zh)];
translate();
selectVoice();
$('speak-start').disabled = false;
fetch('/v1/audio/voices').then(async (response) => {
  const {voices} = await response.json();
  asr = response.headers.has('X-FD3-ASR');
  $('transcribe').hidden = transcript.required = !asr;
  translate();
  for (const {id} of voices) if (id !== 'default') voice.add(new Option(id, id));
}).catch(() => showError(new Error(t('Could not list voices. Reload to retry.', '无法获取音色列表，请刷新重试。'))));
