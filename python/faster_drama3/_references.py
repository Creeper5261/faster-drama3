"""Opt-in local recordings for the preview. No GPU or ASR state lives here."""

from base64 import b64encode
from contextlib import closing, contextmanager
import json
import re
from pathlib import Path
import sys
from threading import Condition, Event, Thread
from uuid import uuid4

from ._audio import reference_samples
from ._protocol import Problem, _text, decode_wav, registration, sampling_settings


def _saved_reference(body):
    name = body["name"]
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 64 or not name.strip().isprintable():
        raise Problem("Expected a name of 1 to 64 characters", "name")
    if body["action"] == "enqueue":
        wav, text = decode_wav(body["audio"]), ""
    else:
        wav, text = registration(dict(audio=body["audio"], transcript=body["transcript"]))
    try:
        samples, _ = reference_samples(wav)
        if samples.min() == samples.max():
            raise ValueError
    except ValueError as exc:
        raise Problem("Expected a speech WAV of up to 30 seconds", "audio") from exc
    filename = body.get("filename", "")
    if (not isinstance(filename, str) or len(filename) > 255 or not filename.isprintable()
            or "/" in filename or "\\" in filename):
        raise Problem("Invalid filename", "filename")
    digest = body.get("source_sha256", "")
    if not isinstance(digest, str) or (digest and (len(digest) != 64 or
                                                  any(c not in "0123456789abcdef" for c in digest))):
        raise Problem("Invalid source digest", "source_sha256")
    return uuid4().hex, name.strip(), wav, text, filename, digest


def _palette(db, body):
    kind = body["kind"]
    if kind not in ("expression", "reference"):
        raise Problem("Unknown palette")
    db.execute("CREATE TABLE IF NOT EXISTS palettes(kind TEXT PRIMARY KEY, version INTEGER, data TEXT)")
    row = db.execute("SELECT version, data FROM palettes WHERE kind=?", (kind,)).fetchone()
    version = row[0] if row else 0
    if "groups" not in body:
        data = {"version": version, "groups": json.loads(row[1]) if row else None}
        if kind == "reference":
            data["tags"] = dict(db.execute("SELECT id, tags FROM clip_metadata WHERE tags <> ''"))
        return data
    groups, changes = body["groups"], body["changes"]
    if body["version"] != version:
        raise Problem("Reload tags before editing", status=409, code="tag_conflict")
    if not isinstance(groups, list) or not groups or not isinstance(changes, dict):
        raise Problem("Invalid tag groups")

    def valid(name, limit=160):
        return isinstance(name, str) and 0 < len(name) <= limit and name.isprintable()

    labels = set()
    for group in groups:
        if (not isinstance(group, dict) or not valid(group.get("name"), 24)
                or not isinstance(group.get("items"), list)):
            raise Problem("Invalid tag group")
        for entry in group["items"]:
            if (not isinstance(entry, dict) or not valid(entry.get("name"))
                    or not valid(entry.get("token")) or entry["name"] in labels):
                raise Problem("Invalid tag")
            name, token = entry["name"], entry["token"]
            if kind == "reference":
                if token != name or re.search(r"[,，;；、\s]", name):
                    raise Problem("Invalid reference tag")
            elif len(name) > 24 or not (token in ("<slow>", "<emphasis>", "<whisper>")
                                       or re.fullmatch(r"\[[^<>\[\]]{1,100}\]", token)):
                raise Problem("Invalid expression tag")
            labels.add(name)
    updated = {}
    if changes:
        if kind != "reference" or any(not valid(k) or not isinstance(v, str)
                                      or v and v not in labels for k, v in changes.items()):
            raise Problem("Invalid tag changes")
        affected = {}
        for key, tags in db.execute("SELECT id, tags FROM clip_metadata WHERE tags <> ''"):
            parts = re.split(r"[,，;；、\s]+", tags)
            if changes.keys().isdisjoint(parts):
                continue
            affected[key] = tags
            result = " ".join(dict.fromkeys(filter(None, (changes.get(t, t) for t in parts))))
            if len(result) > 160:
                raise Problem("Tag list too long", "tags")
            updated[key] = result
        if affected != body.get("affected"):
            raise Problem("Reload references before editing", status=409, code="tag_conflict")
        db.executemany("UPDATE clip_metadata SET tags=? WHERE id=?", ((v, k) for k, v in updated.items()))
    db.execute("INSERT OR REPLACE INTO palettes VALUES (?,?,?)", (kind, version + 1, json.dumps(groups)))
    return {"version": version + 1, "updated": updated}


def _presets(db, action, item):
    db.execute("""CREATE TABLE IF NOT EXISTS voice_presets (
        id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, refs TEXT NOT NULL, sampling TEXT)""")
    if action == "presets":
        return {"items": [dict(id=i, name=name, refs=json.loads(refs), sampling=json.loads(params))
                          for i, name, refs, params in db.execute(
                              "SELECT id,name,refs,sampling FROM voice_presets ORDER BY rowid DESC")]}
    if action == "forget_preset":
        db.execute("DELETE FROM voice_presets WHERE id=?", (item,))
        return {"removed": True}
    if action == "remove":
        # Never silently use a partial voice after one of its recordings disappears.
        db.execute("DELETE FROM voice_presets WHERE instr(refs, ?) > 0", (json.dumps(item),))
        return
    name, refs, sampling, target = item
    for key in refs:
        if not db.execute("SELECT 1 FROM recordings WHERE id=? AND transcript<>''", (key,)).fetchone():
            raise Problem("Recording unavailable", status=404, code="reference_missing")
    if target:
        uid = target
        updated = db.execute("UPDATE voice_presets SET refs=?, sampling=? WHERE id=? AND name=?",
                             (json.dumps(refs), json.dumps(sampling), uid, name))
        if not updated.rowcount:
            raise Problem("Preset unavailable", status=404, code="reference_missing")
    else:
        uid = uuid4().hex
        db.execute("INSERT INTO voice_presets VALUES (?,?,?,?)",
                   (uid, name, json.dumps(refs), json.dumps(sampling)))
    return dict(id=uid, name=name, refs=refs, sampling=sampling)


def _query(db, action, item):
    db.execute("""CREATE TABLE IF NOT EXISTS recordings (
        id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, wav BLOB NOT NULL, transcript TEXT NOT NULL
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS companions (
        owner TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
        clip TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
        position INTEGER NOT NULL, PRIMARY KEY(owner, clip)
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS pending (
        id TEXT PRIMARY KEY REFERENCES recordings(id) ON DELETE CASCADE,
        priority INTEGER DEFAULT 0, failed INTEGER DEFAULT 0
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS clip_metadata (
        id TEXT PRIMARY KEY REFERENCES recordings(id) ON DELETE CASCADE,
        filename TEXT NOT NULL DEFAULT '', tags TEXT NOT NULL DEFAULT '',
        note TEXT NOT NULL DEFAULT '', starred INTEGER NOT NULL DEFAULT 0
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS import_sources (
        id TEXT PRIMARY KEY REFERENCES recordings(id) ON DELETE CASCADE,
        digest TEXT NOT NULL
    )""")
    if action in ("presets", "save_preset", "forget_preset"):
        return _presets(db, action, item)
    if action == "palette":
        return _palette(db, item)
    if action == "metadata":
        key, values = item
        if not db.execute("SELECT 1 FROM recordings WHERE id=?", (key,)).fetchone():
            raise Problem("Recording no longer available", status=404, code="reference_missing")
        db.execute("INSERT OR IGNORE INTO clip_metadata(id) VALUES (?)", (key,))
        if "starred" in values:
            db.execute("UPDATE clip_metadata SET starred=? WHERE id=?", (values["starred"], key))
        else:
            if "previous" in values:
                existing = db.execute("SELECT tags, note FROM clip_metadata WHERE id=?", (key,)).fetchone()
                if list(existing) != values["previous"]:
                    raise Problem("Reload clip metadata", status=409, code="tag_conflict")
            db.execute("UPDATE clip_metadata SET tags=?, note=? WHERE id=?",
                       (values["tags"], values["note"], key))
        return values
    if action in ("catalog", "progress"):
        # Keep transcript reads off WAV overflow pages, including on existing databases.
        db.execute("CREATE INDEX IF NOT EXISTS recording_catalog ON recordings(id,name,transcript)")
    if action == "progress":
        slots = ",".join("?" for _ in item)
        return {"items": [dict(id=i, transcript=text, failed=bool(failed)) for i,text,failed in db.execute(
            f"""SELECT r.id,r.transcript,p.failed FROM recordings r INDEXED BY recording_catalog
                LEFT JOIN pending p ON r.id=p.id WHERE r.id IN ({slots})
                AND (r.transcript<>'' OR p.failed=1)""", item)]}
    if action == "catalog":
        return {"items": [dict(id=i, name=n, transcript=text, failed=bool(failed), extra=count,
                               filename=filename or "", tags=tags or "", note=note or "", starred=bool(star),
                               **({"source_sha256": digest} if digest else {}))
                          for i, n, text, failed, count, filename, tags, note, star, digest in db.execute("""
            SELECT r.id, r.name, r.transcript, p.failed,
                   (SELECT count(*) FROM companions c WHERE c.owner=r.id),
                   m.filename, m.tags, m.note, m.starred, s.digest
            FROM recordings r INDEXED BY recording_catalog LEFT JOIN pending p ON p.id=r.id
            LEFT JOIN import_sources s ON s.id=r.id
            LEFT JOIN clip_metadata m ON m.id=r.id ORDER BY r.rowid DESC""")]}
    if action in ("prepared", "store_prepared"):
        # A recording ID has immutable audio. Edits affect only the original text.
        db.execute("""CREATE TABLE IF NOT EXISTS prepared_v1 (
            id TEXT REFERENCES recordings(id) ON DELETE CASCADE,
            frames INTEGER, wav BLOB NOT NULL, transcript TEXT NOT NULL,
            PRIMARY KEY(id, frames))""")
        if action == "prepared":
            return db.execute("""SELECT c.wav,c.transcript,r.transcript FROM prepared_v1 c
                JOIN recordings r ON r.id=c.id WHERE c.id=? AND c.frames=?""", item).fetchone()
        db.execute("""INSERT OR IGNORE INTO prepared_v1
            SELECT id,?,?,? FROM recordings WHERE id=?""", item)
        return
    if action == "next":
        return db.execute("""SELECT r.id, r.wav, p.priority FROM pending p JOIN recordings r ON p.id=r.id
                             WHERE p.failed=0 AND (? OR p.priority=1)
                             ORDER BY p.priority DESC, p.rowid LIMIT 1""", (item is not False,)).fetchone()
    if action == "finish":
        key, text = item
        if not text:
            db.execute("UPDATE pending SET failed=1 WHERE id=?", (key,))
        else:
            db.execute("UPDATE recordings SET transcript=? WHERE id=? AND transcript=''", (text, key))
            db.execute("DELETE FROM pending WHERE id=?", (key,))
        return
    if action == "priority":
        db.execute("UPDATE pending SET priority=1, failed=0 WHERE id=?", (item,))
        return {"queued": True}
    if action == "combine":
        import sqlite3
        owner, clips = item
        if not db.execute("SELECT 1 FROM recordings WHERE id=?", (owner,)).fetchone():
            raise Problem("Recording no longer available", status=404, code="reference_missing")
        db.execute("DELETE FROM companions WHERE owner=?", (owner,))
        try:
            db.executemany("INSERT INTO companions VALUES (?, ?, ?)",
                           [(owner, clip, position) for position, clip in enumerate(clips)])
        except sqlite3.IntegrityError as exc:
            raise Problem("Recording no longer available", status=404, code="reference_missing") from exc
        return {"clips": clips}
    if action in ("save", "enqueue"):
        # Only file imports opt in. Compare the actual WAV under the write lock,
        # including libraries created before source fingerprints were recorded.
        if item[5]:
            old = db.execute("""SELECT r.id,r.transcript,r.wav=?,m.filename,m.tags,m.note,m.starred,
                                (SELECT count(*) FROM companions WHERE owner=r.id)
                                FROM recordings r LEFT JOIN clip_metadata m ON m.id=r.id
                                WHERE r.name=?""", (item[2], item[1])).fetchone()
            if old:
                key, text, same, filename, tags, note, star, extra = old
                if not same:
                    raise Problem("Different audio at this path", "name", status=409, code="audio_conflict")
                if not text and item[3]:
                    text = item[3]
                    db.execute("UPDATE recordings SET transcript=? WHERE id=?", (text, key))
                    db.execute("DELETE FROM pending WHERE id=?", (key,))
                elif not text:
                    db.execute("UPDATE pending SET failed=0 WHERE id=?", (key,))
                db.execute("INSERT OR REPLACE INTO import_sources VALUES (?,?)", (key, item[5]))
                return dict(id=key, name=item[1], existing=True, transcript=text, filename=filename or "",
                            tags=tags or "", note=note or "", starred=bool(star), extra=extra)
        db.execute("INSERT INTO recordings VALUES (?, ?, ?, ?)", item[:4])
        if item[5]:
            db.execute("INSERT INTO import_sources VALUES (?,?)", (item[0], item[5]))
        if item[4]:
            db.execute("INSERT INTO clip_metadata(id, filename) VALUES (?, ?)", (item[0], item[4]))
        if action == "enqueue":
            db.execute("INSERT INTO pending(id) VALUES (?)", (item[0],))
        return {"id": item[0], "name": item[1], **({"filename": item[4]} if item[4] else {})}
    if action == "edit":
        text, key = item
        if db.execute("UPDATE recordings SET transcript=? WHERE id=?", (text, key)).rowcount:
            db.execute("DELETE FROM pending WHERE id=?", (key,))
            return {"transcript": text}
    if action == "list":
        counts = dict(db.execute("SELECT owner, COUNT(*) FROM companions GROUP BY owner"))
        return {"items": [dict(id=i, name=n, **({"extra": counts[i]} if i in counts else {}))
                          for i, n in db.execute("SELECT id, name FROM recordings ORDER BY rowid DESC")]}
    if action == "audio":
        row = db.execute("SELECT wav FROM recordings WHERE id=?", (item,)).fetchone()
        if row:
            return row[0]
    if action in ("read", "conditioning"):
        row = db.execute("SELECT wav, transcript FROM recordings WHERE id = ?", (item,)).fetchone()
        if row:
            if action == "conditioning":
                return row
            result = dict(audio=b64encode(row[0]).decode("ascii"), transcript=row[1])
            clips = [r[0] for r in db.execute(
                "SELECT clip FROM companions WHERE owner=? ORDER BY position", (item,))]
            if clips:
                result["clips"] = clips
            return result
    if action == "remove":
        db.execute("PRAGMA secure_delete = ON")
        _presets(db, action, item)
        if db.execute("DELETE FROM recordings WHERE id = ?", (item,)).rowcount:
            return {"removed": True}
    raise Problem("Recording no longer available", status=404, code="reference_missing")


def prepared_recording(directory, key, frames, slot, recognize):
    from ._audio import clip_reference
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
        raise Problem("Invalid recording ID", "id")
    cached = _run(directory, "prepared", (key, frames))
    if cached:
        return (*cached, "hit")
    wav, original = _run(directory, "conditioning", key)
    clip = clip_reference(wav, frames)
    if clip is wav:
        return wav, original, original, "original"
    # Do not hold a database transaction while waiting for the recognizer.
    with slot:
        cached = _run(directory, "prepared", (key, frames))
        if cached:
            return (*cached, "hit")
        text = recognize(clip)
        _run(directory, "store_prepared", (frames, clip, text, key))
    return clip, text, original, "miss"


def references(directory, body):
    action = body.get("action")
    item = None
    if action == "folder_aliases" and set(body) in ({"action"}, {"action", "folder", "alias"}):
        if "folder" in body:
            folder, alias = body["folder"], body["alias"]
            if (not isinstance(folder, str) or not 0 < len(folder) <= 64 or not folder.isprintable()
                    or not isinstance(alias, str) or len(alias) > 48 or not alias.isprintable()):
                raise Problem("请检查目录名和备注")
            item = folder, alias.strip()
    elif action == "preferences" and set(body) in ({"action"}, {"action", "values"}):
        item = body.get("values", {})
        if "values" in body:
            if (not isinstance(item, dict) or set(item) - {"retrySilent"} != {
                    "resident", "stream", "startup", "asr", "warm", "seed", "copies", "audioKey", "textKey", "match", "naming"}
                    or type(item.get("retrySilent", True)) is not bool
                    or any(type(item[k]) is not bool for k in ("resident", "stream", "startup", "asr"))
                    or item["warm"] not in ("smart", "current", "off")
                    or item["seed"] not in ("random", "increment", "fixed")
                    or type(item["copies"]) is not int or item["copies"] not in (1, 3, 5)
                    or item["match"] not in ("path", "stem")
                    or any(not isinstance(item[k], str) or not item[k].strip() or len(item[k]) > 120
                           for k in ("audioKey", "textKey", "naming"))):
                raise Problem("无效的工作台设置")
    elif action == "palette" and set(body) in ({"action", "kind"}, {"action", "kind", "groups", "changes", "version", "affected"}):
        item = body
    elif (action == "save" and set(body) - {"filename", "source_sha256"} == {"action", "name", "audio", "transcript"}
            or action == "enqueue" and set(body) - {"filename", "source_sha256"} == {"action", "name", "audio"}):
        try:
            item = _saved_reference(body)
        except (ImportError, OSError) as exc:
            raise Problem("Install faster-drama3[server]", status=503, code="codec_unavailable") from exc
    elif action == "presets" and set(body) == {"action"}:
        pass
    elif action == "forget_preset" and set(body) == {"action", "id"}:
        item = body["id"]
        if not isinstance(item, str) or not re.fullmatch("[0-9a-f]{32}", item):
            raise Problem("Invalid preset ID")
    elif action == "save_preset" and set(body) - {"id"} == {"action", "name", "refs", "sampling"}:
        if "id" in body and (not isinstance(body["id"], str) or not re.fullmatch("[0-9a-f]{32}", body["id"])):
            raise Problem("Invalid preset ID")
        name = _text(body["name"], "name").strip()
        refs, params = body["refs"], body["sampling"]
        if not name or len(name) > 64 or not name.isprintable():
            raise Problem("Invalid preset name", "name")
        if (not isinstance(refs, list) or not 1 <= len(refs) <= 16
                or not all(isinstance(i, str) and re.fullmatch("[0-9a-f]{32}", i) for i in refs)
                or len(set(refs)) != len(refs)):
            raise Problem("Invalid preset recordings")
        if params is not None:
            if not isinstance(params, dict) or set(params) != {"top_p", "top_k", "temperature"}:
                raise Problem("Invalid sampling settings")
            params = sampling_settings(params)
        item = name, refs, params, body.get("id")
    elif action == "combine" and set(body) == {"action", "id", "clips"}:
        owner, clips = body["id"], body["clips"]
        if (not isinstance(clips, list) or len(clips) > 15
                or not all(isinstance(i, str) and len(i) == 32 and i.isascii() for i in [owner, *clips])
                or len(set([owner, *clips])) != len(clips) + 1):
            raise Problem("Invalid reference combination")
        item = owner, clips
    elif action == "progress" and set(body) == {"action", "ids"}:
        item = body["ids"]
        if (not isinstance(item, list) or not 1 <= len(item) <= 500
                or not all(isinstance(k,str) and re.fullmatch("[0-9a-f]{32}", k) for k in item)):
            raise Problem("Invalid recording IDs")
    elif (action in ("read", "audio", "remove", "priority") and set(body) == {"action", "id"}
          or action == "metadata" and set(body) in ({"action", "id", "tags", "note"}, {"action", "id", "tags", "note", "previous"}, {"action", "id", "starred"})
          or action == "edit" and set(body) == {"action", "id", "transcript"}):
        item = body["id"]
        if not isinstance(item, str) or len(item) != 32 or not item.isascii():
            raise Problem("Invalid recording ID", "id")
        if action == "metadata":
            if "starred" in body:
                if not isinstance(body["starred"], bool):
                    raise Problem("Expected boolean", "starred")
                item = item, {"starred": body["starred"]}
            else:
                for field, limit in (("tags", 160), ("note", 512)):
                    value = body[field]
                    if not isinstance(value, str) or len(value) > limit or not value.isprintable():
                        raise Problem("Invalid clip metadata", field)
                item = item, {"tags": body["tags"].strip(), "note": body["note"].strip()}
                if "previous" in body:
                    item[1]["previous"] = body["previous"]
        if action == "edit":
            item = _text(body["transcript"], "transcript"), item
    elif action not in ("list", "catalog") or set(body) != {"action"}:
        raise Problem("Invalid recording request")

    return _run(directory, action, item)


def _run(directory, action, item=None):
    try:
        import sqlite3
    except ImportError as exc:
        raise Problem("SQLite unavailable", status=503, code="library_unavailable") from exc
    root = Path(directory)
    try:
        if action in ("list", "catalog") and not (root / "references.sqlite3").exists():
            return {"items": []}
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(root / "references.sqlite3", timeout=2)) as db, db:
            if action == "folder_aliases":
                db.execute("CREATE TABLE IF NOT EXISTS folder_aliases(folder TEXT PRIMARY KEY, alias TEXT NOT NULL)")
                if item:
                    if item[1]:
                        db.execute("INSERT OR REPLACE INTO folder_aliases VALUES(?, ?)", item)
                    else:
                        db.execute("DELETE FROM folder_aliases WHERE folder=?", (item[0],))
                return {"aliases": dict(db.execute("SELECT folder, alias FROM folder_aliases"))}
            if action == "preferences":
                db.execute("CREATE TABLE IF NOT EXISTS preferences(id INTEGER PRIMARY KEY, data TEXT)")
                if item:
                    db.execute("INSERT OR REPLACE INTO preferences VALUES(1, ?)", (json.dumps(item),))
                row = db.execute("SELECT data FROM preferences WHERE id=1").fetchone()
                return {"values": json.loads(row[0]) if row else {}}
            db.execute("PRAGMA foreign_keys = ON")
            if (action == "save_preset" or (action == "palette" and "groups" in item)
                    or (action in ("save", "enqueue") and item[5])):
                db.execute("BEGIN IMMEDIATE")
            return _query(db, action, item)
    except sqlite3.IntegrityError as exc:
        raise Problem("Name already taken", "name", status=409, code="name_taken") from exc
    except (OSError, sqlite3.Error) as exc:
        raise Problem("Recording library unavailable", status=503, code="library_unavailable") from exc


def worker_priority(level):
    # Dedicated import worker or a single-use preview request thread.
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentThread.restype = ctypes.c_void_p
        thread = ctypes.c_void_p(kernel.GetCurrentThread())
        kernel.SetThreadPriority(thread, level)
        # ThreadPowerThrottling, EXECUTION_SPEED. Opt the CUDA feeder into
        # high QoS. Leave frequency selection to Windows for low priority ASR.
        if level > 0 and hasattr(kernel, "SetThreadInformation"):
            policy = (ctypes.c_ulong * 3)(1, 1, 0)
            kernel.SetThreadInformation(thread, 3, ctypes.byref(policy), ctypes.sizeof(policy))


class TranscriptionQueue:
    """One CPU recognizer per server. Committed imports survive tab and process exits."""

    def __init__(self, server):
        self.server = server
        self.stop = Event()
        self.wake = Event()
        self.paused = Event()
        self.condition = Condition()
        self.waiters = []
        self.occupied = False
        self.worker = Thread(target=self._run, daemon=True)
        self.worker.start()

    @contextmanager
    def slot(self, priority):
        # FIFO within each priority. Never interrupt an in-flight recognition.
        ticket = (priority, object())
        with self.condition:
            self.waiters.append(ticket)
            try:
                self.condition.wait_for(lambda: not self.occupied and
                                        min(self.waiters, key=lambda it: it[0]) is ticket)
                self.occupied = True
            finally:
                self.waiters.remove(ticket)
        try:
            yield
        finally:
            with self.condition:
                self.occupied = False
                self.condition.notify_all()

    def close(self):
        self.stop.set()
        self.wake.set()
        self.worker.join(timeout=2)

    def _run(self):
        worker_priority(-1)
        server = self.server
        directory = server.preview_library
        while self.wake.wait() and not self.stop.is_set():
            self.wake.clear()
            while not self.stop.is_set() and not self.paused.is_set():
                try:
                    if server.warming or server.foreground or server.priming:
                        self.stop.wait(.2)
                        continue
                    state = server.pool.state()
                    if state.get("active") or state.get("waiting"):
                        self.stop.wait(.2)
                        continue
                    row = _run(directory, "next", getattr(server, "auto_asr", True))
                    if not row:
                        break
                    key, wav, manual = row
                    with self.slot(1 if manual else 3), server.asr_lock:
                        if self.paused.is_set() or self.stop.is_set():
                            break
                        if not manual and not server.auto_asr:
                            continue
                        # TTS may have arrived while we waited for the ASR slot.
                        # Serialize admission only, never hold this lock for decode.
                        with server.priority_lock:
                            if server.foreground or server.priming or server.warming:
                                continue
                        try:
                            text = server.transcriber(wav)
                        except (ImportError, OSError, ValueError, RuntimeError):
                            text = ""
                    _run(directory, "finish", (key, text))
                except Problem:
                    if self.stop.wait(1):
                        return
