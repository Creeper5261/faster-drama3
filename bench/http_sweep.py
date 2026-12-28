"""Exercise the real loopback service. Supply a,b,c.wav with matching .txt and story.txt."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import http.client
import itertools
import json
from pathlib import Path
from threading import Barrier, Thread, local
from time import perf_counter as now, sleep

from faster_drama3 import cuda_pool
from faster_drama3.server import Server
from arrival_schedule import arrivals, flood
from session_sweep import VARIED


def cases(story):
    def make(i, ref):
        text, seed = VARIED[i]
        return dict(input=text, seed=seed, max_frames=420, voice="default" if len(ref)!=1 else ref,
                    **(dict(references=list(ref)) if len(ref)>1 else {}))

    items = {f"{v}{i}": make(i, v) for i in range(12) for v in ("a", "abc"[i%3])}
    items.update({v or "none": make(0, v) for v in ("", "a", "b", "c", "ab", "ba")})
    items["story"] = dict(input=story, seed=17, max_frames=1400, voice="a")
    # Tags travel through the normal text field, without client-side interpretation.
    for user in range(12):
        voice = ("a", "b", "c", "", "ab", "c", "b", "a", "c", "b", "", "a")[user]
        item = make((user+5)%12, voice)
        tag = ("[laughs]", "[sighs]", "[whispers]", "", "[angry]", "[excited]")[user%6]
        item.update(input=(tag+" "+item["input"]).strip(), seed=619+user)
        items[f"user{user}"] = item
    # Factorial controls share the same text, seed and sampling settings.
    for i, ref in enumerate(("a", "ab", "ba", "abc")):
        for j, tag in enumerate(("", "[laughs]", "[sighs]")):
            item = make(0, ref)
            item["input"] = (tag+" "+item["input"]).strip()
            user = 3*i+j
            items[f"ref{user}"] = item
            varied = make((user+5)%12, ref)
            varied.update(input=items[f"user{user}"]["input"], seed=619+user)
            items[f"mix{user}"] = varied
    return items


def scheduled(port, payload, due, user):
    sleep(max(0, due-now()))
    return pcm_request(port, payload, None, allow_busy=True, user=user)


def pcm_request(port, payload, gate, *, allow_busy=False, user=None):
    body = json.dumps(dict(model="drama-3", response_format="pcm", sample_rate=44100,
                           wait_ms=60000, timeout_ms=180000, temperature=0.7, top_p=0.7,
                           top_k=30, **payload)).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=190)
    try:
        if gate:
            gate.wait(timeout=30)
        start = now()
        conn.connect()
        connected = now()
        client = conn.sock.getsockname()[1]
        headers = {"Content-Type": "application/json"}
        if user is not None:
            headers["X-FD3-Client"] = f"client-{user}"
        conn.request("POST", "/v1/audio/speech", body, headers)
        resp = conn.getresponse()
        if resp.status == 503 and allow_busy:
            error = json.loads(resp.read())["error"]
            if error["code"] != "busy":
                raise RuntimeError(error)
            if resp.getheader("Retry-After") != "1":
                raise RuntimeError("Missing retry guidance")
            return dict(start=start, connected=connected, end=now(), busy=True)
        if resp.status != 200:
            raise RuntimeError(resp.status, resp.read(512))
        if not resp.chunked or resp.getheader("X-Sample-Rate") != "44100":
            raise RuntimeError("Expected streaming 44.1 kHz audio")
        # http.client normally discards trailers. Read chunk framing to verify EOS.
        packets, digest = [], hashlib.sha256()
        with resp:
            while True:
                size = int(resp.fp.readline(128), 16)
                if not size:
                    trailer = http.client.parse_headers(resp.fp)
                    break
                block = resp.fp.read(size)
                packets.append((now(), size//2))
                if len(block) != size or size%2 or resp.fp.read(2) != b"\r\n":
                    raise RuntimeError("Malformed PCM chunk")
                digest.update(block)
        if not packets or trailer.get("X-Finish") != "eos":
            raise RuntimeError("Missing PCM or EOS", trailer)
        return dict(port=client, start=start, connected=connected, end=now(), packets=packets,
                    pcm=digest.hexdigest(), seconds=sum(x[1] for x in packets)/44100)
    finally:
        conn.close()


def run(args):
    out = args.output
    out.mkdir()
    voices = {v: ((args.refs/f"{v}.wav").read_bytes(),
                  (args.refs/f"{v}.txt").read_text(encoding="utf8").strip()) for v in "abc"}
    items = cases((args.refs/"story.txt").read_text(encoding="utf8").strip())
    with cuda_pool(args.model, library=args.library, positions=1792, sessions=args.sessions,
                   compact_tower=True, max_queue=24, cache_mib=0 if args.gold else 512) as pool:
        plan = pool.state()["placement"]
        print(plan, flush=True)
        if plan["slots"] != 256:
            raise RuntimeError("Need the complete resident graph")
        if args.gold:
            for v, (audio, text) in voices.items():
                pool.register_voice(v, audio, text)
            for key, item in items.items():
                if args.refs_only and not key.startswith(("ref", "mix")):
                    continue
                if args.users_only and not key.startswith("user"):
                    continue
                digest = hashlib.sha256()
                settings = dict(item)
                text = settings.pop("input")
                finish = pool.speak(text, digest.update, temperature=.7, top_p=.7, top_k=30,
                                    trace_path=out/f"{key}.trace", **settings)
                if finish.name != "EOS":
                    raise RuntimeError(key, finish)
                (out/f"{key}.sha").write_text(digest.hexdigest())
                print("gold", key, flush=True)
            return
        serve(pool, args, voices, items)


def serve(pool, args, voices, items):
    out = args.output
    observed, current, ids = {}, local(), itertools.count()
    with Server(pool, max_queue_wait_ms=args.queue_cap_ms) as server:
        port = server.server_port
        print("backlog", server.request_queue_size, flush=True)
        handler, reserve, speak = server.process_request_thread, pool.reserve, pool.speak

        def handle(sock, addr):
            current.port = addr[1]
            handler(sock, addr)

        @contextmanager
        def admission(*a, **kw):
            begin = now()
            with reserve(*a, **kw) as lane:
                current.wait = now()-begin
                yield lane

        def observe(*a, **kw):
            trace = f"req-{next(ids)}.trace" if args.trace else None
            if trace:
                kw["trace_path"] = out/trace
            result = speak(*a, **kw)
            observed[current.port] = dict(wait=current.wait, trace=trace)
            return result

        server.process_request_thread = handle
        pool.reserve, pool.speak = admission, observe
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def register(name, source):
            audio, text = voices[source]
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            try:
                conn.request("PUT", "/v1/audio/voices/"+name, json.dumps(dict(
                    audio=base64.b64encode(audio).decode(), transcript=text)),
                    {"Content-Type": "application/json"})
                resp = conn.getresponse()
                result = json.loads(resp.read())
                if resp.status != 200:
                    raise RuntimeError(result)
                print("voice", result, flush=True)
            finally:
                conn.close()

        def phase(name, keys, clients, alias=None):
            barrier = Barrier(clients)
            before = pool.state()
            with ThreadPoolExecutor(clients) as workers:
                jobs = [workers.submit(pcm_request, port, items[key], barrier if i<clients else None)
                        for i, key in enumerate(keys)]
                rows = []
                for key, job in zip(keys, jobs):
                    row = job.result()
                    row.update(observed.pop(row["port"]), case=alias or key)
                    rows.append(row)
            data = dict(before=before, after=pool.state(), clients=clients, rows=rows)
            (out/f"{name}.json").write_text(json.dumps(data))
            span = max(r["end"] for r in rows)-min(r["start"] for r in rows)
            print(name, len(rows), round(sum(r["seconds"] for r in rows)/span, 3), flush=True)

        def replay(name):
            schedule = flood() if name.startswith("flood") else arrivals(
                light=name=="light", varied=name.startswith("varied"))
            before = pool.state()
            origin = now()+.25
            rows = []
            with ThreadPoolExecutor(len(schedule)) as workers:
                jobs = [workers.submit(scheduled, port, items[k], origin+t, u) for t, u, k in schedule]
                for (t, user, key), job in zip(schedule, jobs):
                    row = job.result()
                    if not row.get("busy"):
                        row.update(observed.pop(row["port"]))
                    row.update(case=key, user=user, due=origin+t, offset=t)
                    rows.append(row)
            data = dict(before=before, after=pool.state(), rows=rows, clients=len({u for _, u, _ in schedule}))
            (out/f"{name}.json").write_text(json.dumps(data))
            print(name, len(rows), "busy", sum(bool(r.get("busy")) for r in rows), flush=True)

        try:
            for v in voices:
                register(v, v)
            n = args.sessions
            switch = ["abc"[i%3]+str(i) for i in range(12)]
            phase("warm", switch[:n], n)
            if args.trace:
                phase("control", ["none","a","b","a","c","ab","ba","none"], 1)
                register("a", "b")
                phase("changed", ["a"], 1, "b")
                register("a", "a")
                phase("restored", ["a"], 1)
            for name in args.scenarios:
                same = ["a"+str(i) for i in range(12)]
                if name in ("arrivals", "light", "varied", "varied_hot", "flood", "flood_hot"):
                    replay(name)
                elif name == "repeat":
                    # Retain the first pass, including any rejected requests.
                    replay("repeat")
                elif name == "controls":
                    phase(name, [f"ref{i}" for i in range(12)]*args.repeat, n)
                elif name == "mixed":
                    phase(name, ["story"] + switch*args.repeat, n)
                elif name == "long":
                    phase(name, ["story"]*n, n)
                elif name == "burst":
                    phase(name, (switch*4)[:2*n], 2*n)
                elif name in ("same", "switch"):
                    phase(name, (same if name=="same" else switch)*args.repeat, n)
                else:
                    raise ValueError(name)
        finally:
            server.shutdown()
            thread.join()



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("refs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", required=True)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--queue-cap-ms", type=int, default=60000)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--refs-only", action="store_true", help="Only serial multi-reference controls")
    subset.add_argument("--users-only", action="store_true", help="Generate only additional serial gold cases")
    parser.add_argument("--gold", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--scenarios", nargs="+", default=["same", "switch", "mixed", "burst"])
    args = parser.parse_args()
    if (args.users_only or args.refs_only) and not args.gold:
        parser.error("Case filters require --gold")
    if args.gold and args.sessions != 1:
        parser.error("Use --sessions 1 for serial gold")
    if not 1 <= args.sessions <= 12 or args.repeat < 1:
        parser.error("Expected 1 to 12 sessions and positive repeat count")
    run(args)
