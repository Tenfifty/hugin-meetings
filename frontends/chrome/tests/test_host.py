"""Drive the native-messaging host the way Chrome does: framed JSON on stdin."""

import base64
import gzip
import json
import struct
import subprocess
import sys
from pathlib import Path

HOST = Path(__file__).resolve().parents[1] / "host" / "hugin_meet_tab_host.py"
SESSION = "20261208-214500-abc-defg-hij"


def frame(obj: dict) -> bytes:
    body = json.dumps(obj).encode()
    return struct.pack("=I", len(body)) + body


def run(tmp_path: Path, messages: list[dict]) -> tuple[int, list[dict]]:
    proc = subprocess.run(
        [sys.executable, "-I", str(HOST)],
        input=b"".join(frame(m) for m in messages),
        capture_output=True,
        env={"HUGIN_TAB_OUT": str(tmp_path)},
        timeout=30,
    )
    replies, out = [], proc.stdout
    while out:
        (n,) = struct.unpack("=I", out[:4])
        replies.append(json.loads(out[4 : 4 + n]))
        out = out[4 + n :]
    return proc.returncode, replies


def events(tmp_path: Path) -> list[dict]:
    lines = (tmp_path / SESSION / "events.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_session_written_and_stopped(tmp_path):
    jpeg = b"\xff\xd8fake\xff\xd9"
    code, replies = run(tmp_path, [
        {"session": SESSION, "t": 1, "type": "start", "url": "https://meet.google.com/abc-defg-hij"},
        {"session": SESSION, "t": 2, "type": "attr", "pid": "spaces/x/devices/1", "attr": "class"},
        {"session": SESSION, "t": 3, "type": "dom", "html": "<html>hej</html>"},
        {"session": SESSION, "t": 4, "type": "shot", "w": 2, "h": 2, "jpeg_b64": base64.b64encode(jpeg).decode()},
        {"session": SESSION, "t": 5, "type": "stop", "reason": "user"},
        {"session": SESSION, "t": 6, "type": "attr"},  # after stop: never read
    ])
    assert code == 0
    assert replies == [{"ok": True, "dir": str(tmp_path / SESSION)}]
    evs = events(tmp_path)
    assert [e["type"] for e in evs] == ["host_open", "start", "attr", "dom", "shot", "stop"]
    assert all("session" not in e for e in evs)
    dom = next(e for e in evs if e["type"] == "dom")
    assert "html" not in dom
    assert gzip.decompress((tmp_path / SESSION / dom["file"]).read_bytes()) == b"<html>hej</html>"
    shot = next(e for e in evs if e["type"] == "shot")
    assert (tmp_path / SESSION / shot["file"]).read_bytes() == jpeg


def test_eof_without_stop_is_logged_and_resume_appends(tmp_path):
    run(tmp_path, [{"session": SESSION, "t": 1, "type": "start"}])
    run(tmp_path, [{"session": SESSION, "t": 9, "type": "resume"},
                   {"session": SESSION, "t": 10, "type": "stop"}])
    assert [e["type"] for e in events(tmp_path)] == [
        "host_open", "start", "host_eof", "host_open", "resume", "stop"]


def test_bad_session_id_is_reported_not_written(tmp_path):
    code, replies = run(tmp_path, [{"session": "../../etc", "t": 1, "type": "start"}])
    assert code == 1
    assert "bad session id" in replies[0]["error"]
    assert "bad session id" in (tmp_path / "host-errors.log").read_text()
    assert [p.name for p in tmp_path.iterdir()] == ["host-errors.log"]


def test_same_millisecond_dumps_do_not_overwrite(tmp_path):
    run(tmp_path, [
        {"session": SESSION, "t": 1, "type": "start"},
        {"session": SESSION, "t": 7, "type": "dom", "html": "top"},
        {"session": SESSION, "t": 7, "type": "dom", "frame": "https://x/iframe", "html": "iframe"},
        {"session": SESSION, "t": 8, "type": "stop"},
    ])
    files = [e["file"] for e in events(tmp_path) if e["type"] == "dom"]
    assert files == ["dom/7.html.gz", "dom/7-1.html.gz"]
    assert gzip.decompress((tmp_path / SESSION / files[1]).read_bytes()) == b"iframe"
