// FD3 returns little-endian mono PCM. Fetch can split even a single sample
// across reads; do not treat network chunks as complete audio frames.
export async function* samples(body) {
  const reader = body.getReader();
  let low;
  try {
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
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
