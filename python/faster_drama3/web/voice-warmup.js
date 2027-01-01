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
