"""Meeting tabs: what the Chrome extension (``frontends/chrome/``) leaves for
the recorder and the pipeline.

Clicking the extension's icon in a Meet or Teams tab starts a *tab session*,
``YYYYMMDD-HHMMSS-<meet-code>``, served by the native host (``tabhost.py``).
It leaves three kinds of file:

- **Link** (``tab_state_dir/links/<tab>.json``): the host's word to the
  recorder. ``status`` is ``active`` while the tab is logged and ``ended``
  once the meeting ended, the tab closed or the icon was clicked off; the
  host refreshes ``heartbeat`` every few seconds, so a link whose host died
  goes stale instead of lying. The recorder starts a recording for a new
  link, never asks to stop while a link it follows is live, and stops when
  one ends (``TabWatch``). Mutable state: safe to wipe.
- **Timeline** (``tab_state_dir/<tab>.jsonl`` while written, then
  ``tab_dir/YYYY/<tab>.jsonl``): the compact records, one JSON object a
  line with ``t`` in epoch ms. ``meter`` (a participant's audio level),
  ``roster`` (names, microphone state), ``state_ended``, ``start``/``stop``
  and the like. It cannot be fetched again, so it is archive
  (CONVENTIONS.md, "The archive root"): moved in by rename when the session
  stops. The pipeline reads it to name speakers and to find the calendar
  event (``conference_code``).
- **Debug** (``~/out/hugin-tab/<tab>/``): every record and the shared-screen
  frames; up to extension 0.1.7 also DOM snapshots and raw mutations, for
  writing extractors against. Disposable.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

TAB_SESSION_RE = re.compile(r"^(\d{8})-(\d{6})-([a-z0-9-]{1,40})$")
MEET_CODE_RE = re.compile(r"^[a-z]{3}-[a-z]{4}-[a-z]{3}$")
TEAMS_CODE_RE = re.compile(r"^teams-(\d{6,20})$")
# Suffixes Teams adds to a display name; not part of the person's name.
NAME_SUFFIX_RE = re.compile(r"\s*\((Guest|External|Unverified|Gäst|Extern|Overifierad)\)$", re.IGNORECASE)
# The host writes the heartbeat every HEARTBEAT_SECONDS; a link not refreshed
# for HEARTBEAT_STALE_SECONDS has lost its host (Chrome closed or crashed).
HEARTBEAT_SECONDS = 5
HEARTBEAT_STALE_SECONDS = 30
# Link files the recorder is done with, or whose host is long gone.
LINK_MAX_AGE_SECONDS = 3600

# Records that only serve writing extractors: kept in the debug dir, not in
# the archived timeline.
DEBUG_ONLY_TYPES = frozenset({
    "attr", "text", "children", "mutation_summary", "dom", "shot_sample", "state_videos",
})


def _cfg():
    from .config import load_config

    return load_config()


def tab_state_dir() -> Path:
    override = os.environ.get("HUGIN_TAB_STATE_DIR")
    return Path(override) if override else _cfg().tab_state_dir


def tab_archive_dir() -> Path:
    override = os.environ.get("HUGIN_TAB_ARCHIVE_DIR")
    return Path(override) if override else _cfg().tab_dir


def debug_dir() -> Path:
    return Path(os.environ.get("HUGIN_TAB_OUT", "~/out/hugin-tab")).expanduser()


def link_dir(state_dir: Path | None = None) -> Path:
    return (state_dir or tab_state_dir()) / "links"


def valid_tab_session(tab: str) -> bool:
    return bool(TAB_SESSION_RE.match(tab or ""))


def tab_started_epoch(tab: str) -> float | None:
    """Local wall-clock start encoded in the tab session id."""
    from datetime import datetime

    m = TAB_SESSION_RE.match(tab or "")
    if not m:
        return None
    return datetime.strptime(f"{m.group(1)}-{m.group(2)}", "%Y%m%d-%H%M%S").timestamp()


def conference_code(tab: str) -> str | None:
    """The meeting code a tab session was named after: Meet's ``abc-defg-hij``
    or Teams' digits; None when the tab did not show one."""
    m = TAB_SESSION_RE.match(tab or "")
    if not m:
        return None
    if MEET_CODE_RE.match(m.group(3)):
        return m.group(3)
    teams = TEAMS_CODE_RE.match(m.group(3))
    return teams.group(1) if teams else None


# Tiles that are no person: a shared screen gets its own participant tile
# named after the presenter, and note-taking bots join as participants
# (both on 2026-12-11), Claude's own meeting assistant as "Claude (Tenfifty)"
# (2026-12-15).
NOT_A_PERSON_RE = re.compile(
    r"\((Presentation|Presenting|Presenterar|Presentationen?)\)$|\bnote-?taker\b|^Claude \([^)]*\)$",
    re.IGNORECASE,
)


def clean_name(name: str) -> str:
    """The person's name, or "" for a tile that is no person.

    Runs of whitespace become one space: Teams showed "Tom  Ivarsson"
    (2026-12-14), as his calendar entry has it.
    """
    name = " ".join(name.split())
    if NOT_A_PERSON_RE.search(name):
        return ""
    return NAME_SUFFIX_RE.sub("", name)


# --- links ----------------------------------------------------------------


@dataclass
class TabLink:
    tab: str
    url: str = ""
    title: str = ""
    started: float = 0.0
    heartbeat: float = 0.0
    status: str = "active"  # or "ended"
    reason: str | None = None
    ended_at: float | None = None
    version: str | None = None

    def is_live(self, now: float) -> bool:
        return self.status == "active" and now - self.heartbeat <= HEARTBEAT_STALE_SECONDS

    @classmethod
    def from_dict(cls, data: dict) -> "TabLink":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_link(link: TabLink, directory: Path | None = None) -> Path:
    path = (directory or link_dir()) / f"{link.tab}.json"
    _atomic_write(path, json.dumps(asdict(link), ensure_ascii=False) + "\n")
    return path


def read_links(directory: Path | None = None) -> list[TabLink]:
    directory = directory or link_dir()
    if not directory.is_dir():
        return []
    links = []
    for path in sorted(directory.glob("*.json")):
        try:
            links.append(TabLink.from_dict(json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, ValueError, TypeError):
            logging.exception("Unreadable tab link %s", path)
    return links


def remove_link(tab: str, directory: Path | None = None) -> None:
    ((directory or link_dir()) / f"{tab}.json").unlink(missing_ok=True)


# --- what the recorder does -------------------------------------------------


@dataclass
class TabAction:
    kind: str  # "start", "link", "stop", "lost"
    link: TabLink


@dataclass
class TabWatch:
    """The recorder's side of the links, without GTK, so it can be tested.

    A live link not seen before starts a recording, or joins the one that is
    going. While a followed link is live the recorder never asks whether to
    stop (``holds_recording``). When a followed link ends the recording
    stops, unless another followed link is still live. A followed link whose
    heartbeat goes stale is dropped ("lost"): the recording goes on and the
    ordinary stop prompts take over again.
    """

    followed: set[str] = field(default_factory=set)

    def step(self, links: list[TabLink], now: float, *, recording: bool) -> list[TabAction]:
        by_tab = {link.tab: link for link in links}
        actions: list[TabAction] = []
        for link in links:
            if link.tab in self.followed or not link.is_live(now):
                continue
            self.followed.add(link.tab)
            actions.append(TabAction("link" if recording or any(a.kind == "start" for a in actions) else "start", link))
        for tab in sorted(self.followed):
            link = by_tab.get(tab)
            if link is None or (link.status == "active" and not link.is_live(now)):
                self.followed.discard(tab)
                actions.append(TabAction("lost", link or TabLink(tab=tab)))
            elif link.status == "ended":
                self.followed.discard(tab)
                others_live = any(by_tab.get(t) and by_tab[t].is_live(now) for t in self.followed)
                if recording and not others_live:
                    actions.append(TabAction("stop", link))
        return actions

    def holds_recording(self) -> bool:
        return bool(self.followed)


def expired_links(links: list[TabLink], now: float, followed: set[str]) -> list[TabLink]:
    """Links nobody needs any more: ended or stale for an hour, and not followed."""
    out = []
    for link in links:
        if link.tab in followed:
            continue
        last = link.ended_at if link.status == "ended" and link.ended_at else link.heartbeat
        if now - last > LINK_MAX_AGE_SECONDS:
            out.append(link)
    return out


# --- timelines --------------------------------------------------------------


def timeline_state_path(tab: str, state_dir: Path | None = None) -> Path:
    return (state_dir or tab_state_dir()) / f"{tab}.jsonl"


def timeline_archive_path(tab: str, archive_dir: Path | None = None) -> Path:
    return (archive_dir or tab_archive_dir()) / tab[:4] / f"{tab}.jsonl"


def archive_timeline(tab: str, state_dir: Path | None = None, archive_dir: Path | None = None) -> Path | None:
    """Move a finished timeline into the archive by rename; never replace one."""
    src = timeline_state_path(tab, state_dir)
    if not src.exists():
        return None
    dst = timeline_archive_path(tab, archive_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(f"Archived tab timeline already exists, not replacing it: {dst}")
    os.rename(src, dst)
    return dst


def load_timeline(path: Path) -> list[dict]:
    events = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except ValueError:
                logging.warning("Skipping a broken line in %s", path)
    return events


def find_timelines(
    start: float,
    end: float,
    *,
    archive_dir: Path | None = None,
    state_dir: Path | None = None,
) -> list[Path]:
    """Tab timelines whose span overlaps ``[start, end]`` (epoch seconds).

    Archived ones first, then any left in the state dir by a host that never
    got its stop (Chrome crashed). A tab session cannot start more than half a
    day before the recording it belongs to, which bounds the search.
    """
    archive_dir = archive_dir or tab_archive_dir()
    state_dir = state_dir or tab_state_dir()
    from datetime import datetime

    years = {datetime.fromtimestamp(start).year, datetime.fromtimestamp(end).year}
    candidates = [p for y in sorted(years) for p in sorted((archive_dir / str(y)).glob("*.jsonl"))]
    candidates += sorted(state_dir.glob("*.jsonl")) if state_dir.is_dir() else []
    out = []
    for path in candidates:
        began = tab_started_epoch(path.stem)
        if began is None or began > end or began < start - 12 * 3600:
            continue
        span = timeline_span(path)
        if span and span[0] <= end and span[1] >= start:
            out.append(path)
    return out


def timeline_span(path: Path) -> tuple[float, float] | None:
    first = last = None
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                t = json.loads(line).get("t")
            except ValueError:
                continue
            if isinstance(t, (int, float)):
                first = t if first is None else first
                last = t
    return (first / 1000, last / 1000) if first is not None else None


@dataclass
class Participant:
    pid: str
    names: list[str] = field(default_factory=list)
    # (epoch seconds, speaking) at each change of the meter, per source.
    meters: dict[str, list[tuple[float, bool]]] = field(default_factory=dict)

    @property
    def name(self) -> str | None:
        return self.names[0] if self.names else None


@dataclass
class TabTimeline:
    tab: str
    start: float
    end: float
    participants: dict[str, Participant]
    ended_at: float | None = None
    # (epoch seconds, state) at each change: whether the People panel was
    # open (``roster.panel``), and whether the tab was shown (``visibility``).
    # A closed panel leaves its meters stuck at their last level, and a
    # hidden tab moves the tiles into Meet's floating window; ``pip`` says
    # when that window was open (extension 0.1.6 on; empty before).
    panel: list[tuple[float, bool]] = field(default_factory=list)
    visible: list[tuple[float, bool]] = field(default_factory=list)
    pip: list[tuple[float, bool]] = field(default_factory=list)

    @property
    def conference_code(self) -> str | None:
        return conference_code(self.tab)

    def roster_names(self) -> list[str]:
        """Everyone the meeting showed, by name, in order of first appearance."""
        seen = []
        for p in self.participants.values():
            for n in p.names:
                if n not in seen:
                    seen.append(n)
        return seen


def parse_timeline(path: Path) -> TabTimeline:
    events = load_timeline(path)
    participants: dict[str, Participant] = {}

    def person(pid: str) -> Participant:
        return participants.setdefault(pid, Participant(pid))

    ended_at = None
    panel: list[tuple[float, bool]] = []
    visible: list[tuple[float, bool]] = []
    pip: list[tuple[float, bool]] = []
    times = [e["t"] for e in events if isinstance(e.get("t"), (int, float))]
    for e in events:
        kind = e.get("type")
        if kind == "roster":
            if "panel" in e and (not panel or panel[-1][1] != bool(e["panel"])):
                panel.append((e["t"] / 1000, bool(e["panel"])))
            for pid, info in (e.get("people") or {}).items():
                name = clean_name((info or {}).get("name") or "")
                p = person(pid)
                if name and name not in p.names:
                    p.names.append(name)
        elif kind == "meter" and e.get("pid"):
            person(e["pid"]).meters.setdefault(e.get("src") or "list", []).append(
                (e["t"] / 1000, bool(e.get("on")))
            )
        elif kind == "pip":
            is_open = bool(e.get("open"))
            if not pip or pip[-1][1] != is_open:
                pip.append((e["t"] / 1000, is_open))
            # Someone who joins while the tab is hidden is named only here.
            for pid, tile in (e.get("tiles") or {}).items():
                p = person(pid)
                for raw in (tile or {}).get("names") or []:
                    name = clean_name(raw)
                    if name and name not in p.names:
                        p.names.append(name)
        elif kind == "visibility":
            shown = e.get("state") == "visible"
            if not visible or visible[-1][1] != shown:
                visible.append((e["t"] / 1000, shown))
        elif kind == "state_ended" and e.get("value") and ended_at is None:
            ended_at = e["t"] / 1000
    return TabTimeline(
        tab=path.stem,
        start=min(times) / 1000 if times else 0.0,
        end=max(times) / 1000 if times else 0.0,
        participants=participants,
        ended_at=ended_at,
        panel=panel,
        visible=visible,
        pip=pip,
    )


def now() -> float:
    return time.time()
