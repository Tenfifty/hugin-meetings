"""What a person marked or wrote while a meeting was going on.

A mark is the person's own input, made once, in the middle of a meeting, and
it cannot be made again. So it is archive: one write-once file per mark under
``cfg.marks_dir/YYYY/``, written the same way as an enrollment event.

Four kinds:

- ``important``: a passage the summary has to cover
- ``comment``: the person's word to the summariser
- ``todo``: something the person means to do. ``live.py`` also puts it in
  their inbox the moment it is made
- ``research``: something the person wants looked up

Times are seconds on the session timeline, the clock the transcript's
timestamps use. A mark made on a selection carries the selected text as the
live transcript had it, which is not word for word what the transcript of
record says; the time range is what ties the two together.

``summarize.py`` reads the marks of a session and puts them in front of the
transcript. Cheap to import: ``pipeline`` uses it.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .config import load_config

SCHEMA = 1
KINDS = ("important", "comment", "todo", "research")

_LABELS = {
    "sv": {"important": "viktigt", "comment": "kommentar", "todo": "todo", "research": "ta reda på"},
    "en": {"important": "important", "comment": "comment", "todo": "todo", "research": "look up"},
}
_WORDS = {
    "sv": {"selected": "Markerad text", "no_time": "utan tid"},
    "en": {"selected": "Selected text", "no_time": "no time"},
}


def _year(session: str) -> str:
    if len(session) < 4 or not session[:4].isdigit():
        raise ValueError(f"not a session id: {session!r}")
    return session[:4]


def session_dir(session: str) -> Path:
    return load_config().marks_dir / _year(session)


def write_mark(session: str, mark: dict, now: datetime | None = None) -> Path:
    """Write one mark into the archive. Never replaces an existing file."""
    if mark.get("kind") not in KINDS:
        raise ValueError(f"unknown kind of mark: {mark.get('kind')!r}")
    now = now or datetime.now(timezone.utc)
    stamp = now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    event = {"schema": SCHEMA, "session": session, **mark, "created": stamp}
    directory = session_dir(session)
    directory.mkdir(parents=True, exist_ok=True)
    name = f"mark-{session}-{stamp}.json"
    target = directory / name
    tmp = directory / f".{name}.tmp"
    tmp.write_text(json.dumps(event, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        os.link(tmp, target)  # fails if the name is taken
    finally:
        tmp.unlink()
    return target


def mark_files(session: str) -> list[Path]:
    directory = session_dir(session)
    if not directory.is_dir():
        return []
    return sorted(directory.glob(f"mark-{session}-*.json"))


def read_marks(session: str) -> list[dict]:
    """The session's marks in the order they were made. An unreadable file is an error."""
    return [json.loads(path.read_text(encoding="utf-8")) for path in mark_files(session)]


def todo_texts(session: str) -> list[str]:
    return [m["text"] for m in read_marks(session) if m["kind"] == "todo" and m.get("text")]


def _clock(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def render(marks: list[dict], language: str) -> str:
    """The marks as a list for the summariser, oldest passage first."""
    labels = _LABELS.get(language, _LABELS["en"])
    words = _WORDS.get(language, _WORDS["en"])

    def when(mark: dict) -> float:
        selection = mark.get("selection")
        if selection:
            return selection["start"]
        return mark["at"] if mark.get("at") is not None else float("inf")

    lines: list[str] = []
    for mark in sorted(marks, key=when):
        selection = mark.get("selection")
        if selection:
            time = f"{_clock(selection['start'])}–{_clock(selection['end'])}"
        elif mark.get("at") is not None:
            time = _clock(mark["at"])
        else:
            time = words["no_time"]
        line = f"- [{time}] {labels[mark['kind']]}"
        text = " ".join((mark.get("text") or "").split())
        if text:
            line += f": {text}"
        if selection and selection.get("text", "").strip():
            quoted = " ".join(selection["text"].split())
            line += f"\n  {words['selected']}: «{quoted}»"
        lines.append(line)
    return "\n".join(lines)
