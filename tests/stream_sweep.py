"""Opt-in local single-lane PCM timing sweep. See docs/webui-latency.md."""
import base64
import hashlib
import http.client
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

from faster_drama3 import server
from faster_drama3._asr import Transcriber
from faster_drama3.pool import cuda_pool
from faster_drama3.session import Session
from cli_lane import run_cli

ROOT = Path(__file__).resolve().parents[1]


def now():
    return time.perf_counter_ns() / 1e6


def instrument(trace):
    speak = Session.speak
    audio = server.Audio

    def timed(self, text, sink, **settings):
        if "call" in trace:
            raise RuntimeError("Expected a single native call per trial")
        trace["frames"] = settings["max_frames"]
        trace["call"] = now()
        digest = hashlib.sha256()
        def chunk(data):
            trace["native"].append([now(), len(data)])
            digest.update(data)
            return sink(data)
        result = speak(self, text, chunk, **settings)
        trace["finish"] = now()
        trace["sha256"] = digest.hexdigest()
        trace["reason"] = result.name
        return result

    def output(fmt, rate, send):
        def write(data):
            send(data)
            trace["send"].append([now(), len(data)])
        return audio(fmt, rate, write)

    Session.speak = timed
    server.Audio = output


PROBE = """
const stamp = () => performance.now();
window.reset = () => { window.playback=null; window.packets=[]; window.logRun={receive:[],submit:[],long:[]}; };
reset();
new PerformanceObserver(l => {
  for (const e of l.getEntries()) logRun.long.push([e.startTime,e.duration]);
}).observe({type:'longtask'});
addEventListener('click',e=>{
  if (e.target.closest('#generate')) logRun.start = stamp();
},true);
const original = window.fetch;
window.fetch = async (url, opts) => {
  if (url !== '/v1/audio/speech') return original(url, opts);
  const t = logRun;
  t.request = stamp();
  window.wire = opts;
  const response = await original(url, opts);
  const get = response.body.getReader.bind(response.body);
  response.body.getReader = () => {
    const reader = get(), read = reader.read.bind(reader);
    reader.read = async () => {
      const result = await read();
      if (result.done) t.end = stamp();
      else { t.receive.push([stamp(),result.value.length]); packets.push(result.value); }
      return result;
    };
    return reader;
  };
  return response;
};
const startAudio = AudioBufferSourceNode.prototype.start;
AudioBufferSourceNode.prototype.start = function(when,...args){
  const ctx = this.context;
  startAudio.call(this,when,...args);
  logRun.submit.push([stamp(),this.buffer.length*2,ctx.currentTime,when,this.playbackRate.value]);
  window.playback = [ctx,when+this.buffer.duration];
};
"""


def post(url, action, **params):
    req = urllib.request.Request(url + "/preview/references",
                                 json.dumps(dict(action=action, **params)).encode(),
                                 headers={"Origin": url, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)


def busy(url):
    with urllib.request.urlopen(url + "/health", timeout=5) as r:
        return json.load(r)["asr"]["busy"]


def clock(page):
    samples = []
    for _ in range(8):
        a = now()
        b = page.evaluate("performance.now()")
        c = now()
        samples.append((c-a, (a+c)/2-b))
    return min(samples)


def browser_run(page, group, trace, wire):
    page.bring_to_front()
    error, offset = clock(page)
    page.evaluate("reset()")
    if group in "FG":
        page.locator("#generate").click()
        page.wait_for_function("logRun.end", polling=100, timeout=90000)
    else:
        page.evaluate("""async ([body,headers,play])=>{
          if (play) await player.begin(44100);
          logRun.start = performance.now();
          const r=await fetch('/v1/audio/speech',{method:'POST',body,headers});
          if (!r.ok) throw Error(String(r.status));
          if (play) { for await (const chunk of samples(r.body)) player.push(chunk); }
          else { const reader=r.body.getReader(); while (!(await reader.read()).done) {} }
        }""", [*wire, group == "E"])
    result = page.evaluate("logRun")
    for k in ("start", "request", "end"):
        result[k] += offset
    for k in ("receive", "submit", "long"):
        for row in result[k]:
            row[0] += offset
    trace.update(result, clock_rtt=error)
    digest = page.evaluate("""async()=>{
      const bytes = await new Blob(packets).arrayBuffer();
      const hash = await crypto.subtle.digest('SHA-256',bytes);
      return Array.from(new Uint8Array(hash), x=>x.toString(16).padStart(2,'0')).join('');
    }""")
    assert digest == trace["sha256"], "Browser PCM mismatch"
    captured = page.evaluate("[wire.body,wire.headers]")
    if wire:
        assert captured == wire, "changed request"
    if group in "EFG":
        assert trace["submit"] and all(x[4] == 1 for x in trace["submit"])
        page.wait_for_function("window.playback && playback[0].currentTime >= playback[1]", timeout=60000)
    return captured


def run(pool, url, direct, cfg, trace, browser, clips, intervals):
    data = cfg["audio"]
    post(url, "save", name="voice", audio=data, transcript=cfg["original"])
    page = browser.new_page()
    page.add_init_script(PROBE)
    page.on("pageerror", lambda err: print(str(err)[:160]))
    page.goto(url)
    q = page.locator
    page.wait_for_function("!document.querySelector('#booksTab').disabled")
    q("#engineSettings").click()
    q("#seedPolicy").select_option("fixed")
    q("#playMode").select_option("live")
    q("[data-page=compute]").click()
    q("#warmMode").select_option("off")
    q("#savePrefs").click()
    q(".clip-use").first.click()
    raw = browser.new_page()
    raw.add_init_script(PROBE)

    def route(r):
        name = r.request.url.split("/")[-1]
        if name in ("player.js", "pcm.js", "wav.js"):
            r.fulfill(path=ROOT / "python/faster_drama3/web" / name, content_type="text/javascript")
        else:
            r.fulfill(body="<html></html>", content_type="text/html")

    raw.route("**/bench/*", route)
    raw.goto(url + "/bench/check")
    raw.evaluate("""async()=>{
      window.player=new (await import('./player.js')).Player();
      window.samples=(await import('./pcm.js')).samples
    }""")
    raw.unroute("**/bench/*")
    q("#seed").fill(str(cfg["seed"]))
    q("#text").fill(cfg["text"])
    assert q("#text").input_value() == cfg["text"]
    wire = None
    next_start = now()
    for i, group in enumerate("F" + cfg["order"]):
        trace.clear()
        trace.update(group=group if i else "warm", native=[], send=[], receive=[], submit=[])
        if not i:
            trace["order"] = cfg["order"]
        if group == "G":
            post(url, "transcription", paused=True)
            for j in range(5):
                post(url, "enqueue", name=f"bg{i}-{j}", audio=data)
        time.sleep(max(0, next_start - now()) / 1000)
        if i and cfg.get("prime"):
            # Optional replay of the desktop one-frame voice-switch preheat.
            run_cli(pool, dict(body, input="好。", seed=17, max_frames=1), lambda _: None, decode=clips.decode)
            preheat = trace["finish"] - trace["call"]
            trace.clear()
            trace.update(group=group, native=[], send=[], receive=[], submit=[], preheat=preheat)
        if group == "G":
            post(url, "transcription", paused=False)
            for _ in range(200):
                if busy(url):
                    break
                time.sleep(.01)
            else:
                raise RuntimeError("ASR idle")
        if group in "DEFG":
            wire = browser_run(page if group in "FG" else raw, group, trace, wire)
            body = json.loads(wire[0])
            assert body["seed"] == cfg["seed"] and body["input"] == cfg["text"] and body["references"]
            assert wire[1]["X-FD3-Progressive"] == "1"
            if not i and cfg.get("fixture"):
                fixture = json.loads(wire[0])
                for ref in fixture["references"]:
                    ref["audio"] = base64.b64encode(clips.decode(ref["audio"])).decode()
                Path(cfg["fixture"]).write_text(json.dumps(fixture), encoding="utf8")
        elif group == "A":
            trace["start"] = now()
            run_cli(pool, body, lambda pcm: None, decode=clips.decode)
            trace["end"] = now()
        else:
            target = direct if group == "B" else url
            conn = http.client.HTTPConnection(target.split("//")[1], timeout=90)
            received = hashlib.sha256()
            trace["start"] = now()
            conn.request("POST", "/v1/audio/speech", wire[0].encode(), {**wire[1], "Origin": target})
            with conn.getresponse() as r:
                assert r.status == 200
                while chunk := r.read1(65536):
                    trace["receive"].append([now(), len(chunk)])
                    received.update(chunk)
            trace["end"] = now()
            conn.close()
            assert received.hexdigest() == trace["sha256"]
        if group == "G":
            post(url, "transcription", paused=True)
            for _ in range(600):
                if not busy(url):
                    break
                time.sleep(.05)
            trace["asr"] = [[a,b] for a,b in intervals if a <= trace["end"] and b >= trace["start"]]
            assert any(a <= trace["start"] <= b for a,b in trace["asr"]), "No ASR overlap"
            assert not any(trace["call"] < a < trace["finish"] for a,b in trace["asr"])
        native = trace["native"]
        size = sum(row[1] for row in native)
        assert trace["reason"] == "EOS" and size > 0
        if i == 0:
            digest = trace["sha256"]
        assert trace["sha256"] == digest, "PCM mismatch"
        if group != "A":
            assert trace["send"] and trace["receive"]
        for name in ("send", "receive", "submit"):
            if trace[name]:
                assert sum(row[1] for row in trace[name]) == size
        start = trace["start"]
        next_start = trace["end"] + cfg.get("idle_ms", 6000)
        first = (trace["submit"] or trace["receive"] or native)[0][0]
        if trace["submit"]:
            ts, _, current, when, _ = trace["submit"][0]
            trace["scheduled"] = ts + (when-current)*1000
        slack = [(a[3]+a[1]/88200-b[2])*1000 for a,b in zip(trace["submit"],trace["submit"][1:])]
        with open(cfg["output"], "a", encoding="utf8") as f:
            print(json.dumps(trace), file=f)
        print(trace["group"], size, *[round(v,1) for v in (
            trace["call"]-start, first-start, first-native[0][0], trace["end"]-start,
            size/88.2/(trace["end"]-start), min(slack, default=0))], flush=True)


def main(cfg):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if set(cfg["order"]) != set("ABCDEFG"):
        raise ValueError("Expected an order covering A-G")
    Path(cfg["output"]).touch(exist_ok=False)
    os.environ.setdefault("FD3_CUDA_REFERENCE", "stream")
    with tempfile.TemporaryDirectory() as work, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", args=["--autoplay-policy=no-user-gesture-required", "--disable-gpu"])
        with cuda_pool(cfg["model"], positions=512, compact_tower=True, elastic=True, vram_mib=cfg.get("vram_mib", 6144)) as pool:
            server._prepare_icl(pool, "prefault")
            print(pool.placement, flush=True)
            trace = dict(native=[], send=[])
            instrument(trace)
            intervals = []

            class TimedASR(Transcriber):
                def __call__(self, wav):
                    start = now()
                    result = super().__call__(wav)
                    assert result.strip(), "Empty ASR result"
                    intervals.append((start, now()))
                    return result

            with server.Server(pool, preview_library=work, transcriber=TimedASR(cfg["asr"])) as http, server._listening(http):
                env = dict(os.environ, PORT="0", LOCALAPPDATA=work, FD3_PORT=str(http.server_port))
                proxy = subprocess.Popen(["node", "preview.mjs"], cwd=ROOT/"webui", env=env,
                                         stdout=subprocess.PIPE, text=True)
                try:
                    url = proxy.stdout.readline().strip()
                    run(pool, url, f"http://127.0.0.1:{http.server_port}", cfg, trace, browser, http.clips, intervals)
                finally:
                    proxy.terminate()
                    proxy.wait(5)
        browser.close()


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text(encoding="utf8")))
