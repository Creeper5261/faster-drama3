"""Opt-in local recordings for the preview. No GPU or ASR state lives here."""

from base64 import b64encode
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from ._audio import reference_samples
from ._protocol import Problem, _text, registration


def _saved_reference(body):
    name = body["name"]
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 64 or not name.strip().isprintable():
        raise Problem("Expected a name of 1 to 64 characters", "name")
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
    if action == "save":
        db.execute("INSERT INTO recordings VALUES (?, ?, ?, ?)", item)
        return {"id": item[0], "name": item[1]}
    if action == "edit":
        text, key = item
        if db.execute("UPDATE recordings SET transcript=? WHERE id=?", (text, key)).rowcount:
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
    if action == "save" and set(body) == {"action", "name", "audio", "transcript"}:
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
    elif (action in ("read", "remove") and set(body) == {"action", "id"}
          or action == "edit" and set(body) == {"action", "id", "transcript"}):
        item = body["id"]
        if not isinstance(item, str) or len(item) != 32 or not item.isascii():
            raise Problem("Invalid recording ID", "id")
        if action == "edit":
            item = _text(body["transcript"], "transcript"), item
    elif action != "list" or set(body) != {"action"}:
        raise Problem("Invalid recording request")

    try:
        import sqlite3
    except ImportError as exc:
        raise Problem("SQLite unavailable", status=503, code="library_unavailable") from exc
    root = Path(directory)
    try:
        if action == "list" and not (root / "references.sqlite3").exists():
            return {"items": []}
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(root / "references.sqlite3", timeout=2)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            return _query(db, action, item)
    except sqlite3.IntegrityError as exc:
        raise Problem("Name already taken", "name", status=409, code="name_taken") from exc
    except (OSError, sqlite3.Error) as exc:
        raise Problem("Recording library unavailable", status=503, code="library_unavailable") from exc
