#!/usr/bin/python3 -I
"""Native-messaging host for the Hugin Chrome extension (prototype).

Chrome starts this when the extension opens a port, one process per logged
tab, and talks to it over stdin/stdout: each message is a 4-byte length in
native byte order followed by that many bytes of UTF-8 JSON. Nothing but
framed replies may ever go to stdout.

Everything lands in ``$HUGIN_TAB_OUT/<session>/`` (default ``~/out/hugin-tab``):

    events.jsonl      one JSON record per line, in arrival order
    dom/<t>.html.gz   DOM snapshots, referenced from events.jsonl
    shots/<t>.jpg     shared-screen frames, referenced from events.jsonl

``t`` is the browser's epoch milliseconds. A ``stop`` record ends the
process; end of input without one is logged as ``host_eof`` so a crash or a
restarted service worker shows as a gap rather than a clean end. A later
``resume`` for the same session appends to the same directory.

Standard library only, so Chrome can run it with the system Python.
"""

from __future__ import annotations

import base64
import gzip
import json
import os
import re
import struct
import sys
import time
import traceback
from pathlib import Path
from typing import BinaryIO

SESSION_RE = re.compile(r"^\d{8}-\d{6}-[a-z0-9-]{1,40}$")
END_TYPES = {"stop"}


def out_root() -> Path:
    return Path(os.environ.get("HUGIN_TAB_OUT", "~/out/hugin-tab")).expanduser()


def read_message(stream: BinaryIO) -> dict | None:
    header = stream.read(4)
    if not header:
        return None
    if len(header) < 4:
        raise EOFError("truncated length header")
    (length,) = struct.unpack("=I", header)
    body = stream.read(length)
    if len(body) < length:
        raise EOFError(f"truncated message: {len(body)} of {length} bytes")
    return json.loads(body)


def write_message(stream: BinaryIO, obj: dict) -> None:
    body = json.dumps(obj).encode()
    stream.write(struct.pack("=I", len(body)) + body)
    stream.flush()


class Session:
    def __init__(self, root: Path, session: str):
        if not SESSION_RE.match(session):
            raise ValueError(f"bad session id: {session!r}")
        self.dir = root / session
        (self.dir / "dom").mkdir(parents=True, exist_ok=True)
        (self.dir / "shots").mkdir(exist_ok=True)
        self.id = session
        self.events = open(self.dir / "events.jsonl", "a", encoding="utf-8")

    def log(self, record: dict) -> None:
        self.events.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.events.flush()

    def _unique(self, name: str) -> str:
        # Several frames of one tab can dump in the same millisecond.
        stem, dot, ext = name.partition(".")
        n = 1
        while (self.dir / name).exists():
            name = f"{stem}-{n}{dot}{ext}"
            n += 1
        return name

    def handle(self, msg: dict) -> None:
        kind = msg.get("type")
        t = int(msg.get("t") or time.time() * 1000)
        if kind == "dom":
            html = msg.pop("html").encode()
            name = self._unique(f"dom/{t}.html.gz")
            (self.dir / name).write_bytes(gzip.compress(html, compresslevel=6))
            msg["file"] = name
            msg["bytes"] = len(html)
        elif kind == "shot":
            jpeg = base64.b64decode(msg.pop("jpeg_b64"))
            name = self._unique(f"shots/{t}.jpg")
            (self.dir / name).write_bytes(jpeg)
            msg["file"] = name
            msg["bytes"] = len(jpeg)
        msg.pop("session", None)
        self.log(msg)

    def close(self) -> None:
        self.events.close()


def main() -> int:
    root = out_root()
    root.mkdir(parents=True, exist_ok=True)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    session: Session | None = None
    try:
        while True:
            msg = read_message(stdin)
            if msg is None:
                if session:
                    session.log({"type": "host_eof", "t": int(time.time() * 1000)})
                return 0
            if session is None:
                session = Session(root, msg.get("session", ""))
                session.log({"type": "host_open", "t": int(time.time() * 1000), "pid": os.getpid()})
                write_message(stdout, {"ok": True, "dir": str(session.dir)})
            elif msg.get("session") != session.id:
                raise ValueError(f"session changed from {session.id} to {msg.get('session')!r}")
            session.handle(msg)
            if msg.get("type") in END_TYPES:
                return 0
    except Exception as e:
        # Surface the failure in three places: the session log, a host log
        # next to the sessions, and the extension (badge + console).
        tb = traceback.format_exc()
        if session:
            session.log({"type": "host_error", "t": int(time.time() * 1000), "error": tb})
        with open(root / "host-errors.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()}\n{tb}\n")
        try:
            write_message(stdout, {"error": f"{type(e).__name__}: {e}"})
        except OSError:
            pass
        return 1
    finally:
        if session:
            session.close()


if __name__ == "__main__":
    sys.exit(main())
