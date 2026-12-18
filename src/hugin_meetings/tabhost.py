"""Native-messaging host for the Hugin Chrome extension (``frontends/chrome/``).

Chrome starts this when the extension opens a port, one process per logged
tab, and talks to it over stdin/stdout: each message is a 4-byte length in
native byte order followed by that many bytes of UTF-8 JSON. Nothing but
framed replies may ever go to stdout.

It writes three things (``tabs.py`` describes them):

- the debug log, ``$HUGIN_TAB_OUT/<tab>/`` (default ``~/out/hugin-tab``):
  ``events.jsonl`` with every record and ``shots/<t>.jpg`` (and
  ``dom/<t>.html.gz`` from an extension older than 0.1.8);
- the timeline, the same records less the debug-only ones, in
  ``tab_state_dir/<tab>.jsonl``, moved to the archive on ``stop``;
- the link file for the recorder, ``tab_state_dir/links/<tab>.json``, with a
  heartbeat every few seconds and ``status: ended`` once the meeting ended
  (Meet's end screen), or the session stopped.

``t`` is the browser's epoch milliseconds. A ``stop`` record ends the
process; end of input without one is logged as ``host_eof`` and leaves the
link to go stale, so a crash shows as a gap rather than a clean end. A later
``resume`` for the same tab appends to the same files.

If the recorder tray is not running when a tab session starts, the host
starts it, so the click on the extension is all it takes.
"""

from __future__ import annotations

import base64
import gzip
import json
import os
import struct
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import BinaryIO

from . import tabs

END_TYPES = {"stop"}
RECORDER_DESKTOP_ID = "hugin-recorder"
RECORDER_PROCESS = "hugin-meet-recorder"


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


def recorder_running() -> bool:
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().split(b"\0")
        except OSError:
            continue
        if any(arg.endswith(RECORDER_PROCESS.encode()) for arg in args[:3]):
            return True
    return False


def start_recorder() -> str:
    """Start the tray through its desktop entry, which sets up its environment."""
    subprocess.Popen(
        ["gtk-launch", RECORDER_DESKTOP_ID],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return RECORDER_DESKTOP_ID


class Session:
    def __init__(self, tab: str, *, debug_root: Path, state_dir: Path, archive_dir: Path):
        if not tabs.valid_tab_session(tab):
            raise ValueError(f"bad session id: {tab!r}")
        self.id = tab
        self.dir = debug_root / tab
        (self.dir / "shots").mkdir(parents=True, exist_ok=True)
        self.state_dir = state_dir
        self.archive_dir = archive_dir
        self.links = tabs.link_dir(state_dir)
        self.events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        state_dir.mkdir(parents=True, exist_ok=True)
        self.timeline = open(tabs.timeline_state_path(tab, state_dir), "a", encoding="utf-8")
        self.lock = threading.Lock()
        self.link = tabs.TabLink(tab=tab, started=time.time())
        self.closed = False

    # --- the link ---

    def write_link(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.link.heartbeat = time.time()
            tabs.write_link(self.link, self.links)

    def heartbeat_loop(self, stop: threading.Event) -> None:
        while not stop.wait(tabs.HEARTBEAT_SECONDS):
            try:
                self.write_link()
            except OSError:
                self.log_error(traceback.format_exc())

    def set_status(self, status: str, reason: str | None) -> None:
        if self.link.status == status:
            return
        self.link.status = status
        self.link.reason = reason
        self.link.ended_at = time.time() if status == "ended" else None
        self.write_link()

    # --- records ---

    def log(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        self.events.write(line)
        self.events.flush()
        if record.get("type") not in tabs.DEBUG_ONLY_TYPES:
            self.timeline.write(line)
            self.timeline.flush()

    def log_error(self, tb: str) -> None:
        self.log({"type": "host_error", "t": int(time.time() * 1000), "error": tb})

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
            (self.dir / "dom").mkdir(exist_ok=True)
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

        if kind in ("start", "resume"):
            self.link.url = msg.get("url") or self.link.url
            self.link.title = msg.get("title") or self.link.title
            self.link.version = msg.get("version") or self.link.version
            self.write_link()
        elif kind == "state_ended":
            # Meet's end screen: "You left the meeting", "Rejoin". Rejoining
            # clears it, and the link turns active again.
            if msg.get("value"):
                self.set_status("ended", "meeting ended")
            else:
                self.set_status("active", None)
        elif kind == "stop":
            self.set_status("ended", msg.get("reason") or "stopped")

    def close(self, *, finished: bool) -> Path | None:
        """Close the files; a finished session's timeline goes to the archive."""
        with self.lock:
            self.closed = True
        self.events.close()
        self.timeline.close()
        if finished:
            return tabs.archive_timeline(self.id, self.state_dir, self.archive_dir)
        return None


def main() -> int:
    debug_root = tabs.debug_dir()
    debug_root.mkdir(parents=True, exist_ok=True)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    session: Session | None = None
    stop_beat = threading.Event()
    finished = False
    try:
        while True:
            msg = read_message(stdin)
            if msg is None:
                if session:
                    session.log({"type": "host_eof", "t": int(time.time() * 1000)})
                return 0
            if session is None:
                session = Session(
                    msg.get("session", ""),
                    debug_root=debug_root,
                    state_dir=tabs.tab_state_dir(),
                    archive_dir=tabs.tab_archive_dir(),
                )
                record = {"type": "host_open", "t": int(time.time() * 1000), "pid": os.getpid()}
                if not os.environ.get("HUGIN_TAB_NO_RECORDER") and not recorder_running():
                    record["started_recorder"] = start_recorder()
                session.log(record)
                write_message(stdout, {"ok": True, "dir": str(session.dir)})
                threading.Thread(
                    target=session.heartbeat_loop, args=(stop_beat,), daemon=True
                ).start()
            elif msg.get("session") != session.id:
                raise ValueError(f"session changed from {session.id} to {msg.get('session')!r}")
            session.handle(msg)
            if msg.get("type") in END_TYPES:
                finished = True
                return 0
    except Exception as e:
        # Surface the failure in three places: the session log, a host log
        # next to the sessions, and the extension (badge + console).
        tb = traceback.format_exc()
        if session:
            session.log_error(tb)
        with open(debug_root / "host-errors.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()}\n{tb}\n")
        try:
            write_message(stdout, {"error": f"{type(e).__name__}: {e}"})
        except OSError:
            pass
        return 1
    finally:
        stop_beat.set()
        if session:
            try:
                session.close(finished=finished)
            except Exception:
                with open(debug_root / "host-errors.log", "a", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} archiving {session.id}\n"
                            f"{traceback.format_exc()}\n")


if __name__ == "__main__":
    sys.exit(main())
