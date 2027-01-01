import assert from 'node:assert/strict';
import test from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { SmartWarmup, VoiceWarmup } from '../python/faster_drama3/web/voice-warmup.js';

function fixture(t) {
  let active = false;
  const requests = [], errors = [];
  const warm = new VoiceWarmup({
    changed() {},
    ready: () => active,
    resolve: () => ({voice: 'test'}),
    failed: err => errors.push(err.message),
  });
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(url, '/v1/audio/speech');
    requests.push(JSON.parse(init.body));
    return new Response(new Uint8Array(4096));
  });
  return {warm, requests, errors, enable: () => { active = true; warm.resume(); }};
}

test('debounce switches, defer behind work and force a new request when a voice returns', async t => {
  const {warm, requests, errors, enable} = fixture(t);
  warm.select('default', 0);
  assert.equal(warm.pending, false);
  warm.select('A', 0);
  warm.select('B', 0);
  await sleep(15);
  assert.equal(warm.pending, true);
  assert.equal(requests.length, 0);
  enable();
  warm.resume();
  await sleep(15);
  assert.equal(warm.pending, false);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].max_frames, 1);
  assert.equal(requests[0].response_format, 'pcm');
  warm.select('B', 0);
  assert.equal(warm.pending, false);
  warm.select('A', 0);
  await sleep(15);
  warm.select('default', 0);
  await sleep(15);
  assert.equal(requests.length, 3);
  assert.deepEqual(errors, []);
});

test('superseded work cannot unlock the button, dispatch stale references or report stale errors', async t => {
  const {warm, requests, errors, enable} = fixture(t);
  const waiting = [];
  warm.callbacks.resolve = signal => new Promise((resolve, reject) => waiting.push({signal, resolve, reject}));
  enable();
  warm.select('A', 0);
  await sleep(15);
  warm.select('B', 0);
  assert.ok(waiting[0].signal.aborted);
  waiting[0].resolve({voice: 'A'});
  await sleep(15);
  assert.ok(warm.pending);
  assert.equal(requests.length, 0);
  warm.select(null);
  waiting[1].reject(Error('stale'));
  await sleep(15);
  assert.deepEqual(errors, []);
  assert.equal(warm.pending, false);
  warm.select('C', 0);
  await sleep(15);
  waiting[2].reject(Error('failed'));
  await sleep(15);
  assert.deepEqual(errors, ['failed']);
  assert.equal(warm.pending, false);
});

test('a later selection aborts a warmup that has already reached the service', async t => {
  const {warm, errors, enable} = fixture(t);
  let signal;
  fetch.mock.mockImplementationOnce((_, init) => new Promise((resolve, reject) => {
    signal = init.signal;
    signal.addEventListener('abort', () => reject(signal.reason));
  }));
  enable();
  warm.select('A', 0);
  await sleep(15);
  warm.select('B', 0);
  assert.ok(signal.aborted);
  assert.ok(warm.pending);
  await sleep(15);
  assert.deepEqual(errors, []);
  assert.equal(warm.pending, false);
});

test('smart warmup snapshots, favors the selection and yields to real work', async t => {
  const calls = [];
  let ready = true;
  const warm = new SmartWarmup({
    ready: () => ready,
    changed: () => warm.resume(),
    resolve: key => ({ voice: key }),
  });
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    const key = JSON.parse(init.body).voice;
    calls.push(key);
    if (key === 'B' && calls.length === 2)
      await new Promise((_,reject) => init.signal.addEventListener('abort', () => reject(Error())));
    return new Response(new Uint8Array(4));
  });
  warm.select('A');
  await sleep(260);
  warm.select('B');
  await sleep(260);
  warm.select('A');
  assert.equal(warm.current, false);
  assert.equal(warm.running.key, 'B');
  ready = false;
  warm.interrupt();
  warm.select('C');
  warm.select('D');
  warm.select('C');
  await sleep(240);
  assert.deepEqual(calls, ['A','B']);
  ready = true;
  warm.resume();
  await sleep(800);
  assert.deepEqual(calls, ['A','B','C','D','B']);
  warm.select('A');
  assert.equal(warm.pending, false);
  warm.reset('off');
  warm.select('E');
  assert.equal(warm.pending, false);
});
