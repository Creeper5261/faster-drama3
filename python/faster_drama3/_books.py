"""Local script projects. Keep recordings out of list and progress queries."""

from contextlib import closing
import io
import json
from pathlib import Path
import re
import struct
import shutil
import sqlite3
import tempfile
import wave
import zipfile

from ._protocol import Problem, decode_wav

RATE = 44100


def stamp(ms):
    sec, ms = divmod(ms, 1000)
    minutes, sec = divmod(sec, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{sec:02},{ms:03}"


def checked(row):
    if (
        not isinstance(row, dict)
        or not isinstance(row.get("text"), str)
        or not row["text"].strip()
        or len(row["text"]) > 32768
        or any(not isinstance(row.get(k, ""), str) for k in ("role", "chapter", "name"))
        or any(
            type(row.get(k, 0)) is not int or not 0 <= row.get(k, 0) < 10**10 for k in ("start", "end")
        )
    ):
        raise Problem("请检查台词或时间格式")
    return json.dumps(row, ensure_ascii=False)


def archive(db, book, gap, folders, output):
    if type(gap) is not int or not 0 <= gap <= 10000:
        raise Problem("句间停顿应为 0 到 10000 毫秒")
    rows = """FROM lines l JOIN takes t ON t.id=l.pick AND t.book=l.book AND t.n=l.n
              WHERE l.book=?"""
    count, size = db.execute("SELECT count(*), sum(length(t.pcm)) " + rows, (book,)).fetchone()
    if not count:
        raise Problem("尚未生成逐句配音")
    silence = bytes(round(gap * RATE / 1000) * 2)
    size += len(silence) * (count - 1)
    if size > 2**32 - 45:
        raise Problem("合并音频超过 WAV 上限，请分成多个台词本")
    header = io.BytesIO()
    with wave.open(header, "wb") as audio:
        audio.setparams((1, 2, RATE, 0, "NONE", ""))
        audio.writeframes(b"")
    head = bytearray(header.getvalue())
    struct.pack_into("<I", head, 4, size + 36)
    struct.pack_into("<I", head, 40, size)
    with zipfile.ZipFile(output, "w") as z:
        subs, meta = [], []
        cursor = 0
        query = "SELECT l.n,l.data,t.pcm,t.info " + rows + " ORDER BY l.n"
        for n, data, pcm, info in db.execute(query, (book,)):
            row = json.loads(data)
            role = row.get("role") or "旁白"
            name = row.get("name") or role
            safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)[:90].strip(". ")
            folder = (
                "角色-" + re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", role)[:60].strip(". ") + "/"
                if folders
                else "逐句/"
            )
            path = f"{folder}{n+1:05}_{safe}.wav"
            wav = io.BytesIO()
            with wave.open(wav, "wb") as audio:
                audio.setparams((1, 2, RATE, 0, "NONE", ""))
                audio.writeframes(pcm)
            z.writestr(path, wav.getvalue())
            begin = round(cursor * 1000 / RATE)
            cursor += len(pcm) // 2
            end = round(cursor * 1000 / RATE)
            text = re.sub(r"\[[^\]]*\]|<[^>]*>", "", row["text"]).strip()
            subs.append(f"{len(subs)+1}\n{stamp(begin)} --> {stamp(end)}\n{text}\n\n")
            meta.append(
                dict(row, line=n + 1, file=path, take=json.loads(info), from_ms=begin, to_ms=end)
            )
            cursor += len(silence) // 2
        z.writestr("合并.srt", "".join(subs))
        z.writestr("metadata.json", json.dumps(meta, ensure_ascii=False))
        with z.open("合并.wav", "w", force_zip64=True) as dest:
            dest.write(head)
            for i, (pcm,) in enumerate(db.execute("SELECT t.pcm " + rows + " ORDER BY l.n", (book,))):
                if i:
                    dest.write(silence)
                dest.write(pcm)


def query(db, body):
    action = body.get("action")
    if action == "list":
        return {
            "items": [
                dict(id=i, name=name)
                for i, name in db.execute("SELECT id,name FROM books ORDER BY id DESC")
            ]
        }
    if action == "create":
        rows = body.get("rows")
        name = body.get("name")
        if not isinstance(name, str) or not name.strip() or not isinstance(rows, list) or not rows:
            raise Problem("请输入名称和台词")
        book = db.execute(
            "INSERT INTO books(name,settings) VALUES(?,?)",
            (name[:150], json.dumps(body.get("settings", {}))),
        ).lastrowid
        db.executemany(
            "INSERT INTO lines(book,n,data) VALUES(?,?,?)",
            ((book, n, checked(row)) for n, row in enumerate(rows)),
        )
        return {"id": book}
    book, n = body.get("book"), body.get("n")
    if type(book) is not int:
        raise Problem("请选择台词本")
    if action == "load":
        item = db.execute("SELECT settings FROM books WHERE id=?", (book,)).fetchone()
        if not item:
            raise Problem("找不到台词本")
        rows = db.execute("SELECT data,pick FROM lines WHERE book=? ORDER BY n", (book,))
        settings = json.loads(item[0])
        job = settings.get("job")
        if job:
            progress = db.execute(
                "SELECT pos FROM progress WHERE book=? AND token=?", (book, job.get("token"))
            ).fetchone()
            if progress:
                job["pos"] = progress[0]
                if progress[0] >= job["total"]:
                    settings["job"] = None
        return dict(settings=settings, rows=[dict(json.loads(data), pick=pick) for data, pick in rows])
    if action == "settings":
        db.execute("UPDATE books SET settings=? WHERE id=?", (json.dumps(body["settings"]), book))
        return {}
    if (
        type(n) is not int
        or not db.execute("SELECT 1 FROM lines WHERE book=? AND n=?", (book, n)).fetchone()
    ):
        raise Problem("找不到台词")
    if action == "edit":
        db.execute(
            "UPDATE lines SET data=?,pick=NULL WHERE book=? AND n=?", (checked(body["row"]), book, n)
        )
        return {}
    if action == "takes":
        rows = db.execute(
            "SELECT id,info,length(pcm) FROM takes WHERE book=? AND n=? ORDER BY id DESC", (book, n)
        )
        return {
            "takes": [dict(json.loads(info), id=i, seconds=size / (2 * RATE)) for i, info, size in rows]
        }
    if action == "store":
        info = body["info"]
        if not isinstance(info, dict) or not isinstance(info.get("text"), str):
            raise Problem("版本信息无效")
        with wave.open(io.BytesIO(decode_wav(body["audio"]))) as wav:
            if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, RATE, 2):
                raise Problem("请使用 44.1 kHz 单声道音频")
            pcm = wav.readframes(wav.getnframes())
            if not pcm or len(pcm) != wav.getnframes() * 2:
                raise Problem("音频不完整")
        take = db.execute(
            "INSERT INTO takes(book,n,info,pcm) VALUES(?,?,?,?)",
            (book, n, json.dumps(info, ensure_ascii=False), pcm),
        ).lastrowid
        if not info.get("continuous"):
            db.execute("UPDATE lines SET pick=coalesce(pick,?) WHERE book=? AND n=?", (take, book, n))
        if "token" in body:
            db.execute(
                "INSERT OR REPLACE INTO progress VALUES(?,?,?)", (book, body["token"], body["pos"])
            )
        return {"id": take}
    take = body.get("take")
    if type(take) is not int:
        raise Problem("请选择版本")
    if action == "pick":
        item = db.execute(
            "SELECT info FROM takes WHERE id=? AND book=? AND n=?", (take, book, n)
        ).fetchone()
        data = db.execute("SELECT data FROM lines WHERE book=? AND n=?", (book, n)).fetchone()
        if (
            not item
            or json.loads(item[0]).get("continuous")
            or json.loads(item[0])["text"] != json.loads(data[0])["text"]
        ):
            raise Problem("请选择与当前台词一致的单句版本")
        db.execute("UPDATE lines SET pick=? WHERE book=? AND n=?", (take, book, n))
        return {}
    if action == "audio":
        item = db.execute(
            "SELECT pcm FROM takes WHERE id=? AND book=? AND n=?", (take, book, n)
        ).fetchone()
        if item:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", ""))
                wav.writeframes(item[0])
            return buf.getvalue()
    raise Problem("无效的台词本操作")


def handle(handler, directory, body):
    try:
        with closing(sqlite3.connect(Path(directory) / "scripts.sqlite3", timeout=5)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
              CREATE TABLE IF NOT EXISTS books(id INTEGER PRIMARY KEY,name TEXT,settings TEXT);
              CREATE TABLE IF NOT EXISTS lines(book INTEGER,n INTEGER,data TEXT,pick INTEGER,PRIMARY KEY(book,n));
              CREATE TABLE IF NOT EXISTS progress(book INTEGER PRIMARY KEY,token TEXT,pos INTEGER);
              CREATE TABLE IF NOT EXISTS takes(id INTEGER PRIMARY KEY,book INTEGER,n INTEGER,info TEXT,pcm BLOB);
              CREATE INDEX IF NOT EXISTS by_line ON takes(book,n);
            """)
            with db:
                if body.get("action") == "export":
                    db.execute("BEGIN")
                    with tempfile.TemporaryFile() as output:
                        archive(db, body["book"], body["gap"], body.get("folders"), output)
                        db.commit()
                        handler._headers(200, "application/zip", output.tell())
                        output.seek(0)
                        shutil.copyfileobj(output, handler.wfile, 256 * 1024)
                    return
                result = query(db, body)
            if isinstance(result, bytes):
                handler._headers(200, "audio/wav", len(result))
                handler.wfile.write(result)
            else:
                handler._json(200, result)
    except (KeyError, TypeError, wave.Error, EOFError) as exc:
        raise Problem("台词本数据无效") from exc
    except OSError as exc:
        raise Problem("无法保存或导出台词本，请检查目录权限和剩余空间") from exc
    except sqlite3.Error as exc:
        raise Problem("无法读写台词本，请检查本地目录") from exc
