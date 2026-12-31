// Run with node --test tests/preview.mjs (Node 22.7+). No package installation.
import assert from 'node:assert/strict';
import test from 'node:test';
import { samples } from '../python/faster_drama3/web/pcm.js';
import { wavFile } from '../python/faster_drama3/web/wav.js';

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
