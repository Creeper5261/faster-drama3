"""Opt-in local recordings for the preview. No GPU or ASR state lives here."""

from base64 import b64encode
from contextlib import closing
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

from ._audio import reference_samples
from ._protocol import Problem, _text, decode_wav, registration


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
    return uuid4().hex, name.strip(), wav, text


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
    if action == "catalog":
        return {"items": [dict(id=i, name=n, transcript=text, failed=bool(failed), extra=count)
                          for i, n, text, failed, count in db.execute("""
            SELECT r.id, r.name, r.transcript, p.failed,
                   (SELECT count(*) FROM companions c WHERE c.owner=r.id)
            FROM recordings r LEFT JOIN pending p ON p.id=r.id ORDER BY r.rowid DESC""")]}
    if action == "next":
        return db.execute("""SELECT r.id, r.wav FROM pending p JOIN recordings r ON p.id=r.id
                             WHERE p.failed=0 ORDER BY p.priority DESC, p.rowid LIMIT 1""").fetchone()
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
        db.execute("INSERT INTO recordings VALUES (?, ?, ?, ?)", item)
        if action == "enqueue":
            db.execute("INSERT INTO pending(id) VALUES (?)", (item[0],))
        return {"id": item[0], "name": item[1]}
    if action == "edit":
        text, key = item
        if db.execute("UPDATE recordings SET transcript=? WHERE id=?", (text, key)).rowcount:
            db.execute("DELETE FROM pending WHERE id=?", (key,))
            return {"transcript": text}
    if action == "list":
        counts = dict(db.execute("SELECT owner, COUNT(*) FROM companions GROUP BY owner"))
        return {"items": [dict(id=i, name=n, **({"extra": counts[i]} if i in counts else {}))
                          for i, n in db.execute("SELECT id, name FROM recordings ORDER BY rowid DESC")]}
    if action == "read":
        row = db.execute("SELECT wav, transcript FROM recordings WHERE id = ?", (item,)).fetchone()
        if row:
            result = dict(audio=b64encode(row[0]).decode("ascii"), transcript=row[1])
            clips = [r[0] for r in db.execute(
                "SELECT clip FROM companions WHERE owner=? ORDER BY position", (item,))]
            if clips:
                result["clips"] = clips
            return result
    if action == "remove":
        db.execute("PRAGMA secure_delete = ON")
        if db.execute("DELETE FROM recordings WHERE id = ?", (item,)).rowcount:
            return {"removed": True}
    raise Problem("Recording no longer available", status=404, code="reference_missing")


def references(directory, body):
    action = body.get("action")
    item = None
    if (action == "save" and set(body) == {"action", "name", "audio", "transcript"}
            or action == "enqueue" and set(body) == {"action", "name", "audio"}):
        try:
            item = _saved_reference(body)
        except (ImportError, OSError) as exc:
            raise Problem("Install faster-drama3[server]", status=503, code="codec_unavailable") from exc
    elif action == "combine" and set(body) == {"action", "id", "clips"}:
        owner, clips = body["id"], body["clips"]
        if (not isinstance(clips, list) or len(clips) > 15
                or not all(isinstance(i, str) and len(i) == 32 and i.isascii() for i in [owner, *clips])
                or len(set([owner, *clips])) != len(clips) + 1):
            raise Problem("Invalid reference combination")
        item = owner, clips
    elif (action in ("read", "remove", "priority") and set(body) == {"action", "id"}
          or action == "edit" and set(body) == {"action", "id", "transcript"}):
        item = body["id"]
        if not isinstance(item, str) or len(item) != 32 or not item.isascii():
            raise Problem("Invalid recording ID", "id")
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
            db.execute("PRAGMA foreign_keys = ON")
            return _query(db, action, item)
    except sqlite3.IntegrityError as exc:
        raise Problem("Name already taken", "name", status=409, code="name_taken") from exc
    except (OSError, sqlite3.Error) as exc:
        raise Problem("Recording library unavailable", status=503, code="library_unavailable") from exc


class TranscriptionQueue:
    """One CPU recognizer per server. Committed imports survive tab and process exits."""

    def __init__(self, server):
        self.server = server
        self.stop = Event()
        self.wake = Event()
        self.worker = Thread(target=self._run, daemon=True)
        self.worker.start()

    def close(self):
        self.stop.set()
        self.wake.set()
        self.worker.join(timeout=2)

    def _run(self):
        server = self.server
        directory = server.preview_library
        while self.wake.wait() and not self.stop.is_set():
            self.wake.clear()
            while not self.stop.is_set():
                try:
                    state = server.pool.state()
                    if state.get("active") or state.get("waiting") or not server.asr_lock.acquire(timeout=.2):
                        self.stop.wait(.2)
                        continue
                    try:
                        row = _run(directory, "next")
                        if not row:
                            break
                        key, wav = row
                        try:
                            text = server.transcriber(wav)
                        except (ImportError, OSError, ValueError, RuntimeError):
                            text = ""
                        _run(directory, "finish", (key, text))
                    finally:
                        server.asr_lock.release()
                except Problem:
                    if self.stop.wait(1):
                        return
