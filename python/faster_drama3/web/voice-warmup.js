// A voice switch primes the same reference and prefix caches as a normal
// request. Nothing from the editor, playback queue or take history is used.
export class VoiceWarmup {
  #selection = 'default';
  #task = null;

  constructor(callbacks) {
    this.callbacks = callbacks;
  }

  get pending() {
    return this.#task !== null;
  }

  // null means the recording or its transcript is not ready yet.
  select(selection, delay = 160) {
    if (selection === this.#selection) return;
    this.#selection = selection;
    if (this.#task) {
      clearTimeout(this.#task.timer);
      this.#task.controller.abort();
      this.#task = null;
    }
    if (selection !== null) {
      const task = { controller: new AbortController() };
      this.#task = task;
      task.timer = setTimeout(() => {
        task.due = true;
        this.resume();
      }, delay);
    }
    this.callbacks.changed();
  }

  async resume() {
    const task = this.#task;
    if (!task?.due || !this.callbacks.ready()) return;
    task.due = false;
    const { controller } = task;
    const timeout = setTimeout(() => controller.abort(), 120000);
    try {
      const voice = await this.callbacks.resolve(controller.signal);
      if (!voice || this.#task !== task) return;
      const response = await fetch('/v1/audio/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          model: 'drama-3', input: '好。', voice: 'default', seed: 17,
          response_format: 'pcm', sample_rate: 44100, max_frames: 1, ...voice,
        }),
      });
      if (!response.ok) throw Error((await response.json()).error.message);
      if (!(await response.arrayBuffer()).byteLength) throw Error('Empty warmup response');
    } catch (error) {
      if (this.#task === task) this.callbacks.failed(error);
    } finally {
      clearTimeout(timeout);
      if (this.#task === task) {
        this.#task = null;
        this.callbacks.changed();
      }
    }
  }
}

// The desk owns one speculative request, regardless of the number of real lanes.
// Keys capture ordered IDs and transcripts, never audio or a mutable editor draft.
export class SmartWarmup {
  selected = 'default';
  mode = 'smart';
  queue = new Set();
  recent = new Set();
  running = null;
  timer = null;

  constructor(callbacks) {
    this.callbacks = callbacks;
  }
  get pending() {
    return !!this.running || this.queue.size > 0;
  }
  get current() {
    return this.running?.key === this.selected;
  }
  reset(mode = this.mode) {
    this.mode = mode;
    this.selected = 'default';
    this.recent.clear();
    this.queue.clear();
    this.interrupt();
  }
  interrupt() {
    clearTimeout(this.timer);
    this.timer = null;
    const job = this.running;
    if (!job) return;
    this.running = null;
    job.controller.abort();
    if (this.mode === 'smart' || this.selected === job.key) this.enqueue(job.key);
  }
  enqueue(key) {
    this.queue.delete(key);
    this.queue.add(key);
    if (this.queue.size > 4) this.queue.delete(this.queue.values().next().value);
  }
  select(key) {
    if (key === this.selected) return;
    this.selected = key;
    if (this.mode === 'current') {
      this.interrupt();
      this.queue.clear();
    }
    if (key && this.mode !== 'off' && !this.current && !this.recent.has(key)) this.enqueue(key);
    this.callbacks.changed();
  }
  remember(key) {
    this.queue.delete(key);
    this.recent.delete(key);
    this.recent.add(key);
    if (this.recent.size > 16) this.recent.delete(this.recent.values().next().value);
  }
  resume() {
    if (this.running || this.timer || !this.queue.size || !this.callbacks.ready()) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      if (!this.queue.size || !this.callbacks.ready()) return;
      const key = this.queue.has(this.selected) ? this.selected : [...this.queue].pop();
      this.queue.delete(key);
      this.run(key);
    }, 200);
  }
  async run(key) {
    const controller = new AbortController();
    const job = this.running = { key, controller };
    const timeout = setTimeout(() => controller.abort(), 120000);
    this.callbacks.changed();
    try {
      const voice = await this.callbacks.resolve(key);
      if (!voice || this.running !== job) return;
      const response = await fetch('/v1/audio/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-FD3-Warmup': '1' },
        signal: controller.signal,
        body: JSON.stringify({model:'drama-3', input:'好。', voice:'default', seed:17,
          response_format:'pcm', sample_rate:44100, max_frames:1, ...voice}),
      });
      if (!response.ok) return;
      if ((await response.arrayBuffer()).byteLength && this.running === job) this.remember(key);
    } catch (error) {
      if (!controller.signal.aborted) console.debug('Reference warmup skipped', error);
    } finally {
      clearTimeout(timeout);
      if (this.running === job) {
        this.running = null;
        this.callbacks.changed();
      }
    }
  }
}
