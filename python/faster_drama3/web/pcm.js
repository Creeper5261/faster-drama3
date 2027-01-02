export async function requestAudio(body, signal, t, progressive = false, step = 1, retrySilent = true) {
  const complete = body.max_frames == null;
  const response = await fetch('/v1/audio/speech', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-FD3-Context':'1', ...(complete && {'X-FD3-Complete':'1','X-FD3-Guard':retrySilent ? '1' : 'stop','X-FD3-Seed-Step':String(step)}),
      ...(complete && progressive && {'X-FD3-Progressive':'1'}) },
    body: JSON.stringify(complete ? {timeout_ms:600000, ...body} : body),
    signal,
  });
  if (!response.ok) {
    const problem = (await response.json()).error;
    if (problem.code === 'clip_expired') throw Object.assign(Error(problem.message), {code:problem.code});
    if (problem.code === 'busy') throw Error(t('Queue timed out. Try again.', '引擎排队超时，请稍后重试'));
    if (problem.code === 'cancelled') throw Error(t('Generation interrupted. Try again.', '生成已中断，请重试'));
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
  if (complete && response.headers.get('X-FD3-Complete') !== '1') {
    await response.body.cancel();
    throw Error(t('Update the speech server for complete takes.', '请更新配音服务以支持完整生成'));
  }
  if (Number(response.headers.get('X-Sample-Rate')) !== body.sample_rate) throw new Error('Unexpected sample rate');
  return response;
}

const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

// FD3 returns little-endian mono PCM. Fetch can split even a single sample
// across reads; do not treat network chunks as complete audio frames.
export async function* samples(body) {
  const reader = body.getReader();
  let low;
  try {
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      // Aligned little-endian response chunks can back the live player
      // and the final Blob directly. Retain the split-sample path below.
      if (low === undefined && !(value.byteOffset & 1) && !(value.length & 1) && littleEndian) {
        if (value.length) yield new Int16Array(value.buffer, value.byteOffset, value.length / 2);
        continue;
      }
      const prefix = low === undefined ? 0 : 1;
      const count = Math.floor((value.length + prefix) / 2);
      const pcm = new Int16Array(count);
      const view = new DataView(value.buffer, value.byteOffset, value.byteLength);
      if (prefix && count) pcm[0] = low | (value[0] << 8);
      for (let i = prefix; i < count; i++) pcm[i] = view.getInt16(2 * i - prefix, true);
      if (value.length) low = (value.length + prefix) % 2 ? value[value.length - 1] : undefined;
      if (count) yield pcm;
    }
    if (low !== undefined) throw new Error('Incomplete PCM sample');
  } finally {
    reader.releaseLock();
  }
}
