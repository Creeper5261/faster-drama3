import { trimmer } from './workbench.js';
import { audition, library } from './studio.js';
const t = (en, zh) => zh;
async function recognize(audio, signal) {
  const response = await fetch('/preview/transcribe', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ audio }),
    signal,
  });
  const data = await response.json();
  if (!response.ok) {
    if (data.error.code === 'asr_unavailable' || data.error.code === 'asr_load_failed') {
      throw new Error(
        t(
          'Transcriber unavailable. Check the ASR install or enter the transcript.',
          '转写模型未能加载，请检查依赖和网络，或手动填写录音原文。',
        ),
      );
    }
    if (data.error.code === 'busy')
      throw new Error(t('Transcriber busy. Try again.', '转写正在使用中，请稍后重试。'));
    if (data.error.code === 'no_speech')
      throw new Error(t('No speech detected. Check the recording.', '没有识别到人声，请检查录音。'));
    throw new Error(
      t(
        'Could not transcribe. Enter the words or try a speech WAV up to 30 seconds.',
        '转写失败。请手动填写原文，或换一段 30 秒内的清晰人声 WAV。',
      ),
    );
  }
  return data.text;
}

export function uploader($, read, add, stop, asr) {
  const dialog = $('upload'),
    player = $('audition'),
    message = $('uploadError'),
    text = $('transcript');
  let clip, file, request;
  const trim = trimmer($, t, (b) => {
    clip = b;
    text.value = '';
    audition(player, b);
    message.textContent = b ? '' : '请选择不超过 30 秒的片段';
  });
  dialog.onclose = () => {
    request?.abort();
    player.pause();
    audition(player, null);
    trim.reset();
    clip = file = null;
  };
  $('cancelUpload').onclick = () => dialog.close();
  async function open(f) {
    stop();
    file = f;
    dialog.showModal();
    $('clipTitle').value = f.name.replace(/\.[^.]+$/, '').slice(0, 64);
    message.textContent = '读取中…';
    $('transcribe').hidden = !asr();
    text.placeholder = asr() ? '录音原话，留空时自动转写' : '请填写录音原话';
    try {
      await trim.load(f);
    } catch (e) {
      message.textContent = e.message;
    }
  }
  async function apply(save) {
    if (!clip || request) return;
    const owner = (request = new AbortController());
    const source = clip;
    $('saveClip').disabled = $('transcribe').disabled = true;
    try {
      const audio = await read(clip);
      if (!save || !text.value.trim()) {
        if (!asr()) throw Error('请填写录音原话');
        message.textContent = '正在本地转写…';
        const value = await recognize(audio, owner.signal);
        if (source !== clip) return;
        text.value = value;
      }
      message.textContent = '';
      if (!save || source !== clip) return;
      const transcript = text.value.trim();
      const item = await library(
        { action: 'save', name: $('clipTitle').value, filename: file.name, audio, transcript },
        t,
        owner.signal,
      );
      add({ ...item, transcript });
      dialog.close();
    } catch (e) {
      if (!owner.signal.aborted) message.textContent = e.message;
    } finally {
      request = null;
      $('saveClip').disabled = $('transcribe').disabled = false;
    }
  }
  $('transcribe').onclick = () => apply(false);
  $('saveClip').onclick = () => apply(true);
  $('files').addEventListener(
    'change',
    (e) => {
      if (e.target.files.length !== 1) return;
      const f = e.target.files[0];
      e.stopImmediatePropagation();
      e.target.value = '';
      open(f);
    },
    true,
  );
  document.addEventListener('dragover', (e) => {
    if (e.dataTransfer.types.includes('Files')) e.preventDefault();
  });
  document.addEventListener('drop', (e) => {
    if (!e.dataTransfer.files.length) return;
    e.preventDefault();
    if (e.dataTransfer.files.length === 1 && !document.querySelector('dialog[open]'))
      open(e.dataTransfer.files[0]);
  });
}
