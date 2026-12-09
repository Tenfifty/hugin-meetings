"""Drive the native-messaging host the way Chrome does: framed JSON on stdin."""

import base64
import gzip
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
SESSION = "20261208-214500-abc-defg-hij"


def frame(obj: dict) -> bytes:
    body = json.dumps(obj).encode()
    return struct.pack("=I", len(body)) + body


def run(tmp_path: Path, messages: list[dict]) -> tuple[int, list[dict]]:
    """Run the host with its debug, state and archive dirs under tmp_path."""
    proc = subprocess.run(
        [sys.executable, "-m", "hugin_meetings.tabhost"],
        input=b"".join(frame(m) for m in messages),
        capture_output=True,
        env={
            "PATH": os.environ["PATH"],
            "HOME": os.environ["HOME"],
            "PYTHONPATH": str(SRC),
            "HUGIN_TAB_OUT": str(tmp_path / "debug"),
            "HUGIN_TAB_STATE_DIR": str(tmp_path / "state"),
            "HUGIN_TAB_ARCHIVE_DIR": str(tmp_path / "archive"),
            "HUGIN_TAB_NO_RECORDER": "1",
        },
        timeout=30,
    )
    replies, out = [], proc.stdout
    while out:
        (n,) = struct.unpack("=I", out[:4])
        replies.append(json.loads(out[4 : 4 + n]))
        out = out[4 + n :]
    return proc.returncode, replies


def events(tmp_path: Path) -> list[dict]:
    lines = (tmp_path / "debug" / SESSION / "events.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def state(tmp_path: Path) -> Path:
    return tmp_path / "state"


def archived(tmp_path: Path) -> Path:
    return tmp_path / "archive" / SESSION[:4] / f"{SESSION}.jsonl"


def link(tmp_path: Path) -> dict:
    return json.loads((state(tmp_path) / "links" / f"{SESSION}.json").read_text())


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
    assert replies == [{"ok": True, "dir": str(tmp_path / "debug" / SESSION)}]
    evs = events(tmp_path)
    assert [e["type"] for e in evs] == ["host_open", "start", "attr", "dom", "shot", "stop"]
    assert all("session" not in e for e in evs)
    dom = next(e for e in evs if e["type"] == "dom")
    assert "html" not in dom
    assert gzip.decompress((tmp_path / "debug" / SESSION / dom["file"]).read_bytes()) == b"<html>hej</html>"
    shot = next(e for e in evs if e["type"] == "shot")
    assert (tmp_path / "debug" / SESSION / shot["file"]).read_bytes() == jpeg
    # The timeline leaves out the debug-only records and is archived on stop.
    timeline = [json.loads(line) for line in archived(tmp_path).read_text().splitlines()]
    assert [e["type"] for e in timeline] == ["host_open", "start", "shot", "stop"]
    assert not (state(tmp_path) / f"{SESSION}.jsonl").exists()
    assert link(tmp_path)["status"] == "ended"
    assert link(tmp_path)["reason"] == "user"
    assert link(tmp_path)["url"] == "https://meet.google.com/abc-defg-hij"


def test_meeting_end_screen_ends_the_link_and_rejoin_reopens_it(tmp_path):
    run(tmp_path, [
        {"session": SESSION, "t": 1, "type": "start", "version": "0.1.2"},
        {"session": SESSION, "t": 2, "type": "state_ended", "value": ["You left the meeting"]},
    ])
    assert link(tmp_path)["status"] == "ended"
    assert link(tmp_path)["reason"] == "meeting ended"
    assert link(tmp_path)["version"] == "0.1.2"
    # No stop: the timeline stays in the state dir, the session may go on.
    assert (state(tmp_path) / f"{SESSION}.jsonl").exists()
    assert not archived(tmp_path).exists()
    run(tmp_path, [
        {"session": SESSION, "t": 3, "type": "resume"},
        {"session": SESSION, "t": 4, "type": "state_ended", "value": []},
    ])
    assert link(tmp_path)["status"] == "active"
    assert link(tmp_path)["ended_at"] is None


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
    assert "bad session id" in (tmp_path / "debug" / "host-errors.log").read_text()
    assert [p.name for p in (tmp_path / "debug").iterdir()] == ["host-errors.log"]
    assert not state(tmp_path).exists()


def test_same_millisecond_dumps_do_not_overwrite(tmp_path):
    run(tmp_path, [
        {"session": SESSION, "t": 1, "type": "start"},
        {"session": SESSION, "t": 7, "type": "dom", "html": "top"},
        {"session": SESSION, "t": 7, "type": "dom", "frame": "https://x/iframe", "html": "iframe"},
        {"session": SESSION, "t": 8, "type": "stop"},
    ])
    files = [e["file"] for e in events(tmp_path) if e["type"] == "dom"]
    assert files == ["dom/7.html.gz", "dom/7-1.html.gz"]
    assert gzip.decompress((tmp_path / "debug" / SESSION / files[1]).read_bytes()) == b"iframe"
