"""Screenshots of a meeting's shared screen, filed by meeting time.

The Chrome extension saves a frame of the shared screen whenever it has
changed (``frontends/chrome``); the host keeps them in the tab's debug dump,
``~/out/hugin-tab/<tab>/shots/<epoch ms>.jpg``. When a recording is
transcribed, the frames of the tabs that overlap it are copied to
``~/out/hugin-meetings/shots/<session>/HH-MM-SS.jpg``, named by the same
clock as the transcript's ``[HH:MM:SS]``, each with its text as read by
tesseract (``HH-MM-SS.txt``, Swedish and English) and an ``index.md`` that
lists time, file, who presented (Meet's "(Presenting)" name when the frame
was taken) and the start of the text.
The summary links the directory, so a later discussion of the meeting can
look at what was on screen when something was said.

Generated from a source elsewhere, so ``~/out`` (disposable, not backed up):
the debug dump is the source, and this can be rebuilt from it.

CLI: ``hugin-meet-shots <session>`` exports one session again and adds the
link to its summary if the summary has none.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import tabs

SHOT_NAME_RE = re.compile(r"^(\d+)(?:-\d+)?\.jpg$")
INDEX_NAME = "index.md"
OCR_LANGUAGES = "swe+eng"
OCR_WORKERS = 4  # of 8 physical cores; tesseract itself is held to one thread each
INDEX_EXCERPT = 100


def shots_root() -> Path:
    return Path(os.environ.get("HUGIN_SHOTS_DIR", "~/out/hugin-meetings/shots")).expanduser()


def session_shots_dir(session_id: str) -> Path:
    return shots_root() / session_id


@dataclass(frozen=True)
class Shot:
    source: Path
    epoch: float
    tab: str
    presenting: tuple[str, ...] = ()


def tab_shots(tab: str, debug_dir: Path | None = None) -> list[Shot]:
    folder = (debug_dir or tabs.debug_dir()) / tab / "shots"
    if not folder.is_dir():
        return []
    presenting = shot_presenters(folder.parent / "events.jsonl")
    out = []
    for path in sorted(folder.iterdir()):
        m = SHOT_NAME_RE.match(path.name)
        if m:
            out.append(Shot(path, int(m.group(1)) / 1000, tab, presenting.get(path.name, ())))
    return out


def shot_presenters(events: Path) -> dict[str, tuple[str, ...]]:
    """Who was presenting when each frame was taken, by file name, from the host's log."""
    out: dict[str, tuple[str, ...]] = {}
    if not events.exists():
        return out
    with events.open(encoding="utf-8") as fh:
        for line in fh:
            if '"shot"' not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("type") == "shot" and record.get("file"):
                out[Path(record["file"]).name] = tuple(record.get("presenting") or ())
    return out


def ocr(image: Path) -> str:
    """The text tesseract reads in an image; raises when tesseract fails."""
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    done = subprocess.run(
        ["tesseract", str(image), "stdout", "-l", OCR_LANGUAGES],
        capture_output=True, text=True, env=env, check=True,
    )
    return done.stdout.strip()


def excerpt(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= INDEX_EXCERPT else flat[: INDEX_EXCERPT - 1] + "…"


def meeting_time(epoch: float, clocks, total_seconds: float) -> float | None:
    """Where ``epoch`` falls on the transcript's clock; None outside every part."""
    for i, clock in enumerate(clocks):
        end = clocks[i + 1].offset if i + 1 < len(clocks) else total_seconds
        t = clock.offset + (epoch - clock.sys_epoch)
        if clock.offset <= t < end:
            return t
    return None


def stamp(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def export_session(session_id: str, *, debug_dir: Path | None = None) -> tuple[Path, int] | None:
    """Copy the session's screenshots into its shots dir; None when it has none.

    The dir is rebuilt from scratch each time, so a second run after a
    changed clock or a new timeline leaves no stale names behind.
    """
    from . import tabnames

    clocks = tabnames.part_clocks(session_id)
    span = tabnames.recording_span(session_id, clocks)
    if span is None:
        return None
    total = span[1] - span[0]
    placed: list[tuple[float, Shot]] = []
    for timeline in tabs.find_timelines(*span):
        for shot in tab_shots(timeline.stem, debug_dir):
            t = meeting_time(shot.epoch, clocks, total)
            if t is not None:
                placed.append((t, shot))
    target = session_shots_dir(session_id)
    if target.exists():
        shutil.rmtree(target)
    if not placed:
        return None
    target.mkdir(parents=True)
    # The host names a second frame of the same millisecond <t>-1.jpg; it
    # comes after <t>.jpg, which sorts after it by name.
    placed.sort(key=lambda p: (p[0], len(p[1].source.name), p[1].source.name))
    copies = []
    for t, shot in placed:
        name = stamp(t).replace(":", "-")
        dest = target / f"{name}.jpg"
        n = 2
        while dest.exists():
            dest = target / f"{name}_{n}.jpg"
            n += 1
        try:
            os.link(shot.source, dest)
        except OSError:
            shutil.copy2(shot.source, dest)
        copies.append((t, shot, dest))
    texts = read_texts([dest for _, _, dest in copies])
    lines = [f"# Screenshots {session_id}", ""]
    for (t, shot, dest), text in zip(copies, texts):
        if text is not None:
            dest.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
        who = ", ".join(shot.presenting) or "presenter unknown"
        lines.append(f"- [{stamp(t)}] {dest.name}, {who}, tab {shot.tab}")
        if text:
            lines.append(f"  > {excerpt(text)}")
    (target / INDEX_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target, len(placed)


def read_texts(images: list[Path]) -> list[str | None]:
    """OCR of each image, None for one that failed; without tesseract, all None (and said so)."""
    if not images:
        return []
    if shutil.which("tesseract") is None:
        print("  Warning: tesseract is not installed, screenshots get no text", file=sys.stderr)
        return [None] * len(images)

    def one(image: Path) -> str | None:
        try:
            return ocr(image)
        except (subprocess.CalledProcessError, OSError) as exc:
            detail = getattr(exc, "stderr", "") or exc
            print(f"  Warning: OCR failed for {image.name}: {str(detail).strip()}", file=sys.stderr)
            return None

    with ThreadPoolExecutor(OCR_WORKERS) as pool:
        return list(pool.map(one, images))


def export_safely(session_id: str) -> None:
    """For transcription: the screenshots only help, so a failure is printed, not raised."""
    import traceback

    try:
        result = export_session(session_id)
    except Exception:
        print("  Warning: exporting the meeting's screenshots failed:", file=sys.stderr)
        traceback.print_exc()
        return
    if result:
        print(f"  Screenshots: {result[1]} in {result[0]}")


def session_shot_files(session_id: str) -> list[Path]:
    target = session_shots_dir(session_id)
    if not target.is_dir():
        return []
    return sorted(p for p in target.iterdir() if p.suffix in (".jpg", ".txt") or p.name == INDEX_NAME)


def summary_link_line(session_id: str, language: str) -> str | None:
    """The line a summary carries to its screenshots, or None without any."""
    files = [p for p in session_shot_files(session_id) if p.suffix == ".jpg"]
    if not files:
        return None
    label = "Skärmbilder" if language == "sv" else "Screenshots"
    return f"{label} ({len(files)}): {session_shots_dir(session_id).as_uri()}/"


def add_link_to_summary(summary: Path, line: str) -> bool:
    """Append the link line unless the summary already links the shots."""
    text = summary.read_text(encoding="utf-8")
    url = line.split(": ", 1)[1]
    if url in text:
        return False
    summary.write_text(text.rstrip("\n") + "\n\n" + line + "\n", encoding="utf-8")
    return True


def main() -> None:
    from .config import load_config

    from .pipeline import summary_md_path

    parser = argparse.ArgumentParser(description="Export a meeting's screenshots and link them from its summary")
    parser.add_argument("session", nargs="+", help="Recording session id, e.g. 20261209-100545")
    args = parser.parse_args()
    language = load_config().language
    for session_id in args.session:
        result = export_session(session_id)
        if not result:
            print(f"{session_id}: no screenshots")
            continue
        print(f"{session_id}: {result[1]} screenshots in {result[0]}")
        summary = summary_md_path(session_id)
        line = summary_link_line(session_id, language)
        if summary.exists() and line and add_link_to_summary(summary, line):
            print(f"  Linked from {summary}")


if __name__ == "__main__":
    main()
