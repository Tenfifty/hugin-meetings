"""Name transcript speakers from the meeting tab's audio-level meters.

Meet shows a level meter per participant. Laid over the transcript on a
0.1 s grid, a remote participant's meter is on when a diarization label on
the sys channel speaks: on 2026-12-09 the right pairs scored an F1 of
0.67-0.81 and the next best under 0.15. That decides names only under
conditions with margin for noise, because the meter misses short utterances
and a voice from the room can land in the wrong turn:

- only the sys channel (the mic is David, and its echo);
- only labels with ``MIN_SPEECH_SECONDS`` of speech;
- one to one: the participant is the label's best match, at ``MIN_F1`` or
  more and ``MIN_MARGIN`` ahead of its second, and the label is the
  participant's best;
- a participant who is the best match of several labels that each speak
  for a minute is a shared computer or a conference room: none of those
  labels is named from it;
- or by coverage, for a meter that is also on when its owner is silent: the
  label lies almost wholly inside one participant's meter, the only label
  that does, and no participant matched to another label by F1.

A label the voice already named keeps its name; it still claims its
participant, and a disagreement between the two is reported. A label named
here gets ``speaker_from: "tab"`` in the transcript.

The stricter of these matches become enrollment questions, which the TUI
asks: the name alone is not enough to learn a voice from. The report and the
answers are kept in ``tabnames-<session>.json`` beside the transcript JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import tabs

STEP = 0.1  # s
# Meet's meter trails the audio by 0.1-0.25 s (2026-12-09, exact starts).
METER_LAG = 0.15
MIN_SPEECH_SECONDS = 10.0
# A meter that hardly changed tells nothing. One that stays on for a long
# stretch is stuck: a meter on through a meeting would still score F1 0.5
# against a talkative owner. That stretch is unknown, not speech. A real one
# drops within minutes even in a monologue: the longest real run in the logs
# was 243 s (Mikael Alm, on 87 % of a meeting he led, 2026-12-17), while
# Signe Vallin's tile stayed on for 3240 s after she left. An on-fraction cap
# (0.8) dropped Mikael's whole meter and missed a meter stuck halfway.
MIN_METER_CHANGES = 4
MAX_ON_RUN_SECONDS = 600.0
MIN_F1 = 0.4
MIN_MARGIN = 0.15
SHARED_MIN_SPEECH_SECONDS = 60.0
# A shared microphone also shows as voices that each lie almost wholly inside
# one meter, however little of its time each explains: on 2026-12-11 three
# voices behind Björn Pettersson's microphone lay 97, 99 and 91 % inside it,
# at F1 0.65, 0.27 and 0.10. Coverage counts only speech while the meter was
# observable. It cannot tell a room from one voice that diarization split in
# two; that case loses its name, the safer mistake than naming a room.
SHARED_MIN_COVERAGE = 0.8
SHARED_COVERAGE_MARGIN = 0.3
SHARED_MIN_KNOWN_SECONDS = 30.0
# The same coverage names a lone label inside a meter that F1 cannot: on
# 2026-12-14 Tom Ivarsson's meter was on 617 s, his own 106 s of speech lay
# 97 % inside it and no other meter covered more than 21 % of it, but the
# meter lit for others' voices and silence too (F1 0.28). Over the six
# meetings logged until then the rule gave 10 names the voice or F1 had
# given, no other, and Tom.
# Its enrollment questions need the coverage below and ENROLL_MIN_SPEECH_SECONDS.
ENROLL_MIN_COVERAGE = 0.9
# Enrollment questions: a clearer match, and enough speech to learn from.
ENROLL_MIN_F1 = 0.6
ENROLL_MIN_MARGIN = 0.3
ENROLL_MIN_SPEECH_SECONDS = 60.0
# The first part's start when the recording predates the start sidecars:
# the session id is the second before ffmpeg starts, and on 2026-12-09 the
# mic began 0.26 s and the sys track 0.46 s after it.
FALLBACK_MIC_DELAY = 0.26
FALLBACK_SYS_DELAY = 0.46


def report_path(session_id: str) -> Path:
    from .pipeline import tabnames_path

    return tabnames_path(session_id)


# --- where each part sits on the wall clock ---------------------------------


@dataclass
class PartClock:
    """Session time ``offset`` (where the part starts in the transcript) and
    the epoch of the sys track's first sample."""

    offset: float
    sys_epoch: float


def part_start_epoch(part: Path | None) -> float | None:
    from .recording import start_sidecar_path

    if part is None:
        return None
    path = start_sidecar_path(part)
    try:
        return float(json.loads(path.read_text())["start_epoch"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def part_clocks(session_id: str) -> list[PartClock]:
    """One clock per mic part, offsets as ``transcribe.process_session`` lays them."""
    from .pipeline import audio_duration, parse_raw_audio_part, raw_audio_session

    session = raw_audio_session(session_id)
    if session is None:
        return []
    sys_by_index = {
        info.part: path
        for path in session.sys_parts
        if (info := parse_raw_audio_part(path)) is not None
    }
    session_epoch = datetime.strptime(session_id, "%Y%m%d-%H%M%S").timestamp()
    clocks, offset = [], 0.0
    for mic in session.mic_parts:
        info = parse_raw_audio_part(mic)
        if info is None:
            continue
        sys_part = sys_by_index.get(info.part)
        sys_epoch = part_start_epoch(sys_part)
        if sys_epoch is None:
            mic_epoch = part_start_epoch(mic)
            sys_epoch = (
                mic_epoch + FALLBACK_SYS_DELAY - FALLBACK_MIC_DELAY
                if mic_epoch is not None
                else session_epoch + offset + FALLBACK_SYS_DELAY
            )
        clocks.append(PartClock(offset, sys_epoch))
        offset += max(audio_duration(mic), audio_duration(sys_part))
    return clocks


def to_epoch(t: float, clocks: list[PartClock]) -> float:
    clock = clocks[0]
    for c in clocks:
        if c.offset <= t:
            clock = c
    return clock.sys_epoch + (t - clock.offset)


# --- the match ----------------------------------------------------------------


def speech_masks(entries: list[dict], clocks: list[PartClock], grid: np.ndarray) -> dict[str, np.ndarray]:
    """Sys-channel speech per speaker label on the grid."""
    masks: dict[str, np.ndarray] = {}
    for e in entries:
        if e.get("channel") != "sys":
            continue
        a = np.searchsorted(grid, to_epoch(float(e["start"]), clocks))
        b = np.searchsorted(grid, to_epoch(float(e["end"]), clocks))
        if b <= a:
            continue
        mask = masks.setdefault(str(e["speaker"]), np.zeros(len(grid), dtype=bool))
        mask[a:b] = True
    return masks


def step_mask(changes: list[tuple[float, bool]], grid: np.ndarray, default: bool) -> np.ndarray:
    """A state held from each change to the next; ``default`` before the first
    change, and everywhere when nothing was recorded (older timelines)."""
    if not changes:
        return np.full(len(grid), default)
    ts = np.array([c[0] for c in changes])
    states = np.array([c[1] for c in changes])
    idx = np.searchsorted(ts, grid, side="right") - 1
    return np.where(idx >= 0, states[np.clip(idx, 0, None)], default)


def source_mask(changes: list[tuple[float, bool]], grid: np.ndarray, end: float) -> tuple[np.ndarray, np.ndarray]:
    """(speaking, known) for one meter, moved back by its lag; a run on for
    longer than MAX_ON_RUN_SECONDS is stuck, and unknown."""
    if len(changes) < MIN_METER_CHANGES:
        empty = np.zeros(len(grid), dtype=bool)
        return empty, empty
    shifted = [(t - METER_LAG, on) for t, on in changes]
    known = (grid >= shifted[0][0]) & (grid <= end)
    for (t, on), (t_next, _) in zip(shifted, shifted[1:] + [(end, False)]):
        if on and t_next - t > MAX_ON_RUN_SECONDS:
            known &= ~((grid >= t) & (grid < t_next))
    on = step_mask(shifted, grid, False) & known
    return on, known


def is_teams(timeline: tabs.TabTimeline) -> bool:
    return "-teams" in timeline.tab


def meter_mask(
    participant: tabs.Participant, timeline: tabs.TabTimeline, grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(speaking, known) on the grid.

    The People panel's meter while the panel is open (it scored 0.66-0.80
    on 2026-12-09, the tiles as low as 0.18); the tile's where the panel
    tells nothing. Meet moves its tiles to a floating window while the tab
    is hidden, so they count only while it is shown; Teams keeps updating
    them (2026-12-11: 98-100 % of the voices behind a meter while hidden).
    While the tab is hidden, the tile's meter in Meet's floating window
    (src "pip"; 2026-12-15: 461 changes there against 7 in the hidden tab).
    Before the window's own open and close were logged, it counts as open
    whenever the tab was hidden: it opened within a second each time.
    """
    on_l, known_l = source_mask(participant.meters.get("list", []), grid, timeline.end)
    known_l &= step_mask(timeline.panel, grid, True)
    on_t, known_t = source_mask(participant.meters.get("tile", []), grid, timeline.end)
    if not is_teams(timeline):
        known_t &= step_mask(timeline.visible, grid, True)
    known_t &= ~known_l
    on_p, known_p = source_mask(participant.meters.get("pip", []), grid, timeline.end)
    if timeline.pip:
        known_p &= step_mask(timeline.pip, grid, False)
    else:
        known_p &= ~step_mask(timeline.visible, grid, True)
    known_p &= ~known_l & ~known_t
    return (on_l & known_l) | (on_t & known_t) | (on_p & known_p), known_l | known_t | known_p


def coverage(speech: np.ndarray, on: np.ndarray, known: np.ndarray) -> tuple[float, float]:
    """(fraction of the observable speech inside the meter, observable seconds)."""
    sp = speech & known
    n = int(sp.sum())
    return ((sp & on).sum() / n if n else 0.0), n * STEP


def f1(speech: np.ndarray, on: np.ndarray, known: np.ndarray) -> float:
    sp = speech & known
    tp = int((sp & on).sum())
    if tp == 0:
        return 0.0
    precision = tp / int((on & known).sum())
    recall = tp / int(sp.sum())
    return 2 * precision * recall / (precision + recall)


def is_anonymous(label: str) -> bool:
    from .pipeline import SPEAKER_RE

    return bool(SPEAKER_RE.match(label))


def match(
    entries: list[dict],
    clocks: list[PartClock],
    timelines: list[tabs.TabTimeline],
    *,
    exclude_names: set[str] = frozenset(),
) -> dict:
    """The report: scores, names for labels, shared participants, questions."""
    if not entries or not clocks or not timelines:
        return {"labels": {}, "names": {}, "shared": [], "disagreements": [], "questions": []}
    start = to_epoch(0.0, clocks)
    end = to_epoch(max(float(e["end"]) for e in entries), clocks)
    grid = start + np.arange(int((end - start) / STEP) + 1) * STEP

    speech = speech_masks(entries, clocks, grid)
    seconds = {label: float(mask.sum() * STEP) for label, mask in speech.items()}

    # One person per name and tab: someone who rejoins gets a new id
    # (Amer Mohammed, 2026-12-11), and two halves of one meter would split
    # his score and the margin over the next best.
    people: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    for timeline in timelines:
        for pid, p in timeline.participants.items():
            if not p.meters or not p.name or p.name in exclude_names:
                continue
            on, known = meter_mask(p, timeline, grid)
            if not known.any():
                continue
            key = f"{timeline.tab}/{p.name}"
            if key in people:
                _, on0, known0 = people[key]
                on, known = on | on0, known | known0
            people[key] = (p.name, on, known)

    scores = {
        label: {key: f1(mask, on, known) for key, (_, on, known) in people.items()}
        for label, mask in speech.items()
        if seconds[label] >= MIN_SPEECH_SECONDS
    }
    best_of_label = {}
    for label, row in scores.items():
        ranked = sorted(row.items(), key=lambda kv: kv[1], reverse=True)
        if not ranked:
            continue
        (key, best), second = ranked[0], (ranked[1][1] if len(ranked) > 1 else 0.0)
        best_of_label[label] = (key, best, second)
    best_label_of = {}
    for key in people:
        column = [(label, row[key]) for label, row in scores.items()]
        if column:
            best_label_of[key] = max(column, key=lambda kv: kv[1])[0]

    covered_by, coverage_of = {}, {}
    for label, mask in speech.items():
        row = []
        for key, (_, on, known) in people.items():
            frac, observed = coverage(mask, on, known)
            if observed >= SHARED_MIN_KNOWN_SECONDS:
                row.append((frac, key))
        row.sort(reverse=True)
        if not row:
            continue
        second = row[1][0] if len(row) > 1 else 0.0
        if row[0][0] >= SHARED_MIN_COVERAGE and row[0][0] - second >= SHARED_COVERAGE_MARGIN:
            covered_by[label] = row[0][1]
            coverage_of[label] = (float(row[0][0]), float(second))

    shared = set()
    for key in people:
        heavy = [
            label for label, (k, best, _) in best_of_label.items()
            if k == key and best >= MIN_F1 and seconds[label] >= SHARED_MIN_SPEECH_SECONDS
        ]
        inside = [label for label, k in covered_by.items() if k == key]
        if len(heavy) >= 2 or len(inside) >= 2:
            shared.add(key)

    def by_f1(label: str) -> bool:
        key, best, second = best_of_label[label]
        return (
            best >= MIN_F1
            and best - second >= MIN_MARGIN
            and best_label_of.get(key) == label
            and key not in shared
        )

    claimed_by_f1 = {best_of_label[label][0] for label in best_of_label if by_f1(label)}
    labels, names, disagreements, questions = {}, {}, [], []
    for label, (key, best, second) in sorted(best_of_label.items()):
        how = "f1" if by_f1(label) else None
        if how is None:
            cover_key = covered_by.get(label)
            if cover_key is not None and cover_key not in shared and cover_key not in claimed_by_f1:
                how, key, best = "coverage", cover_key, scores[label][cover_key]
        name = people[key][0]
        labels[label] = {
            "participant": name,
            "f1": round(best, 3),
            "second_f1": round(second, 3),
            "speech_seconds": round(seconds[label], 1),
        }
        if covered_by.get(label) == key:
            labels[label]["coverage"] = round(coverage_of[label][0], 3)
            labels[label]["second_coverage"] = round(coverage_of[label][1], 3)
        labels[label]["named"] = how is not None
        if how is None:
            continue
        labels[label]["named_by"] = how
        if not is_anonymous(label):
            if label != name:
                disagreements.append({"voice": label, "tab": name, "f1": round(best, 3)})
            continue
        names[label] = name
        if seconds[label] < ENROLL_MIN_SPEECH_SECONDS:
            continue
        clear_f1 = how == "f1" and best >= ENROLL_MIN_F1 and best - second >= ENROLL_MIN_MARGIN
        clear_coverage = how == "coverage" and labels[label]["coverage"] >= ENROLL_MIN_COVERAGE
        if clear_f1 or clear_coverage:
            question = {
                "label": f"sys:{name}",
                "from_label": f"sys:{label}",
                "name": name,
                "f1": round(best, 3),
                "second_f1": round(second, 3),
                "speech_seconds": round(seconds[label], 1),
            }
            if how == "coverage":
                question["coverage"] = labels[label]["coverage"]
                question["second_coverage"] = labels[label]["second_coverage"]
            questions.append(question)
    return {
        "labels": labels,
        "names": names,
        "shared": sorted(people[k][0] for k in shared),
        "disagreements": disagreements,
        "questions": questions,
    }


def apply_names(entries: list[dict], names: dict[str, str]) -> list[dict]:
    out = []
    for e in entries:
        if e.get("channel") == "sys" and e.get("speaker") in names:
            e = {**e, "speaker": names[e["speaker"]], "speaker_from": "tab", "tab_label": e["speaker"]}
        out.append(e)
    return out


def undo_names(entries: list[dict], previous: dict[str, str]) -> list[dict]:
    """The labels as diarization left them, before an earlier naming from
    the tab: a rerun would otherwise take its own names for voices'. Older
    transcripts lack ``tab_label``; the previous report's names are one to
    one, so its label is found from the name."""
    label_of = {name: label for label, name in previous.items()}
    out = []
    for e in entries:
        if e.get("speaker_from") == "tab":
            label = e.get("tab_label") or label_of.get(e.get("speaker"))
            if label:
                e = {k: v for k, v in e.items() if k not in ("speaker_from", "tab_label")}
                e["speaker"] = label
        out.append(e)
    return out


def recording_span(session_id: str, clocks: list[PartClock]) -> tuple[float, float] | None:
    from .pipeline import audio_duration, raw_audio_session

    session = raw_audio_session(session_id)
    if session is None or not clocks:
        return None
    seconds = max(
        sum(audio_duration(p) for p in session.mic_parts),
        sum(audio_duration(p) for p in session.sys_parts),
    )
    start = clocks[0].sys_epoch
    return start, start + seconds


def session_timelines(session_id: str, clocks: list[PartClock] | None = None) -> list[tabs.TabTimeline]:
    clocks = part_clocks(session_id) if clocks is None else clocks
    span = recording_span(session_id, clocks)
    if span is None:
        return []
    return [tabs.parse_timeline(p) for p in tabs.find_timelines(*span)]


def roster_names(session_id: str) -> list[str]:
    """Everyone the meeting tabs showed during the recording; [] on any failure."""
    try:
        names = []
        for timeline in session_timelines(session_id):
            names += [n for n in timeline.roster_names() if n not in names]
        return names
    except Exception as exc:  # the tab is a help, never a reason to stop
        print(f"  Warning: could not read meeting-tab timelines: {exc}", file=sys.stderr)
        return []


def always_candidate_names() -> set[str]:
    from .transcribe import _ready_speaker_metas

    return {
        meta["display_name"]
        for _, meta in _ready_speaker_metas()
        if meta.get("always_candidate") and meta.get("display_name")
    }


def name_session(session_id: str, entries: list[dict]) -> tuple[list[dict], dict | None]:
    """Name what the tab can name, and the report; (entries, None) without a tab."""
    clocks = part_clocks(session_id)
    timelines = session_timelines(session_id, clocks)
    if not timelines:
        return entries, None
    previous = load_report(session_id) or {}
    entries = undo_names(entries, previous.get("names") or {})
    report = match(entries, clocks, timelines, exclude_names=always_candidate_names())
    report["timelines"] = [t.tab for t in timelines]
    # David's answers outlive a new transcription: a yes was enrolled
    # already, and a no means never ask again.
    report["answers"] = dict(previous.get("answers") or {})
    return apply_names(entries, report["names"]), report


def write_report(session_id: str, report: dict) -> Path:
    path = report_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    tmp.replace(path)
    return path


def load_report(session_id: str) -> dict | None:
    try:
        return json.loads(report_path(session_id).read_text())
    except (OSError, ValueError):
        return None


def pending_questions(session_id: str, report: dict | None = None) -> list[dict]:
    report = load_report(session_id) if report is None else report
    if not report:
        return []
    answers = report.get("answers") or {}
    return [q for q in report.get("questions") or [] if q["label"] not in answers]


def record_answer(session_id: str, label: str, answer: str) -> None:
    """``answer``: "enrolled" or "declined"."""
    report = load_report(session_id)
    if report is None:
        raise FileNotFoundError(report_path(session_id))
    report.setdefault("answers", {})[label] = answer
    write_report(session_id, report)


def describe(report: dict) -> list[str]:
    lines = [f"Tab timelines: {', '.join(report.get('timelines') or []) or '(none)'}"]
    for label, row in report["labels"].items():
        mark = "->" if label in report["names"] else ("ok" if row["named"] else "  ")
        cover = f", inside {row['coverage']:.0%} (next {row['second_coverage']:.0%})" if "coverage" in row else ""
        lines.append(
            f"  {mark} sys:{label:<22} {row['participant']:<26} F1 {row['f1']:.2f} "
            f"(next {row['second_f1']:.2f}){cover}, {row['speech_seconds']:.0f} s"
        )
    for name in report["shared"]:
        lines.append(f"  shared computer or room, not used for names: {name}")
    for d in report["disagreements"]:
        lines.append(f"  voice says {d['voice']}, tab says {d['tab']} (F1 {d['f1']:.2f})")
    for q in report["questions"]:
        lines.append(f"  enrollment question: {q['from_label']} as {q['name']}")
    return lines


def keep_header_blocks(old: str, new: str) -> str:
    """``new``'s turns under ``old``'s head.

    The head (title and the blocks later stages write there, such as the
    calendar metadata) runs up to the first turn; a rewrite that kept only
    format_transcript's output lost the calendar block, and the tray then
    showed the meeting as unprocessed.
    """
    def split(text: str) -> tuple[str, str]:
        i = text.find("\n**[")
        return (text, "") if i < 0 else (text[: i + 1], text[i + 1 :])

    head, _ = split(old)
    _, body = split(new)
    return head + body if old and body else new


def main() -> int:
    from .pipeline import transcript_json_path, transcript_md_path
    from .transcribe import format_transcript

    parser = argparse.ArgumentParser(
        description="Name a transcript's speakers from the meeting tab (dry run unless --apply)"
    )
    parser.add_argument("session", help="Recording session id, YYYYmmdd-HHMMSS")
    parser.add_argument("--apply", action="store_true",
                        help="Write the names into the transcript and keep the report")
    args = parser.parse_args()

    path = transcript_json_path(args.session)
    entries = json.loads(path.read_text())
    named, report = name_session(args.session, entries)
    if report is None:
        print("No meeting-tab timeline overlaps this recording.")
        return 1
    print("\n".join(describe(report)))
    if args.apply:
        path.write_text(json.dumps(named, indent=2, ensure_ascii=False))
        md = transcript_md_path(args.session)
        new = format_transcript(named, args.session)
        md.write_text(keep_header_blocks(md.read_text() if md.exists() else "", new))
        print(f"Wrote {path} and {write_report(args.session, report)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
