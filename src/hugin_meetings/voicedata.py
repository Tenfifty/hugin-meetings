"""More voice data for people already enrolled, as questions for David.

Most profiles come from one meeting in spring 2026, so they know that
meeting's room, microphone and codec, and fit worse the further a meeting is
from it (Filip Wikman was enrolled on the mic in a room and is now heard on
sys through Meet). A profile that names a speaker and then learns from that
name would reinforce its own mistakes, so nothing is added on its own: a
meeting where someone was named by voice, on a channel their profile lacks
or long after its newest data, becomes a question the TUI asks with the
enrollment questions (``voicedata-<session>.json``, like ``tabnames``).

A question needs the label's own segments to sit close to the profile and
clear of everyone else (the cosine of their mean embedding,
``MIN_COSINE``/``MIN_MARGIN``), or, when the meeting tab's meters named the
same person independently, the transcript's own naming thresholds. No more
is asked once a profile holds ``MAX_SESSIONS`` meetings.

CLI: ``hugin-meet-voicedata <session>...`` asks about those meetings;
``--backfill`` looks through every transcript for up to
``BACKFILL_PER_PERSON`` meetings per person.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

MAX_SESSIONS = 3
STALE_DAYS = 90
MIN_SEGMENTS = 15
MIN_COSINE = 0.65
MIN_MARGIN = 0.15
# When the tab's meters named the same person: the transcript's own gates
# (transcribe.SPEAKER_MATCH_THRESHOLD, AMBIGUITY_GAP).
TAB_MIN_COSINE = 0.6
TAB_MIN_MARGIN = 0.1
BACKFILL_PER_PERSON = 2
BACKFILL_TRIES = 5


@dataclass
class Profile:
    name: str
    slug: str
    segments: int
    sources: list[tuple[str, str]]  # (session, channel)
    centroid: np.ndarray | None = field(default=None, repr=False)

    @property
    def sessions(self) -> set[str]:
        return {s for s, _ in self.sources}

    @property
    def channels(self) -> set[str]:
        return {c for _, c in self.sources}

    @property
    def newest(self) -> str | None:
        return max(self.sessions) if self.sources else None


def session_date(session_id: str) -> datetime:
    return datetime.strptime(session_id[:8], "%Y%m%d")


def load_profiles(speakers_dir: Path | None = None) -> dict[str, Profile]:
    """Ready profiles by display name, with their centroids."""
    from .config import load_config

    speakers_dir = speakers_dir or load_config().speakers_dir
    out = {}
    if not speakers_dir.exists():
        return out
    for d in sorted(speakers_dir.iterdir()):
        meta_path, centroid_path = d / "meta.json", d / "centroid.npy"
        if not d.is_dir() or not meta_path.exists() or not centroid_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        if not meta.get("ready"):
            continue
        name = meta.get("display_name", d.name)
        out[name] = Profile(
            name=name,
            slug=d.name,
            segments=int(meta.get("total_segments", 0)),
            sources=[(s["session"], s["channel"]) for s in meta.get("sources", [])],
            centroid=np.load(centroid_path),
        )
    return out


def gaps(profile: Profile, session_id: str, channel: str) -> list[str]:
    """What this meeting would add to the profile; [] when nothing worth asking about."""
    if len(profile.sessions) >= MAX_SESSIONS or session_id in profile.sessions:
        return []
    reasons = []
    if channel not in profile.channels:
        reasons.append(f"the {channel} channel (the profile has only {', '.join(sorted(profile.channels))})")
    newest = profile.newest
    if newest and (session_date(session_id) - session_date(newest)).days > STALE_DAYS:
        reasons.append(f"newer data (the newest is from {session_date(newest):%Y-%m-%d})")
    return reasons


@dataclass
class Candidate:
    session: str
    channel: str
    name: str
    segments: list[dict]
    reasons: list[str]
    tab_f1: float | None = None

    @property
    def label(self) -> str:
        return f"{self.channel}:{self.name}"


def candidates(session_id: str, entries: list[dict], profiles: dict[str, Profile],
               tab_report: dict | None = None) -> list[Candidate]:
    """Labels named by voice after someone enrolled, with enough clean speech and a gap to fill."""
    from .speakers import enrollable

    by_label: dict[tuple[str, str], list[dict]] = {}
    for e in entries:
        name = e.get("speaker")
        if name not in profiles or e.get("speaker_from") == "tab":
            continue
        if enrollable(e):
            by_label.setdefault((e["channel"], name), []).append(e)
    tab_labels = (tab_report or {}).get("labels") or {}
    out = []
    for (channel, name), segments in sorted(by_label.items()):
        if len(segments) < MIN_SEGMENTS:
            continue
        reasons = gaps(profiles[name], session_id, channel)
        if not reasons:
            continue
        tab = tab_labels.get(name) if channel == "sys" else None
        tab_f1 = tab["f1"] if tab and tab.get("participant") == name else None
        out.append(Candidate(session_id, channel, name, segments, reasons, tab_f1))
    return out


def evaluate(candidate: Candidate, profiles: dict[str, Profile], embedder) -> dict | None:
    """The question for a candidate, or None when its voice is not clearly the profile's."""
    from .speakers import cosine_similarities

    spans = [(e["start"], e["end"]) for e in candidate.segments]
    embeddings = embedder.embed(candidate.session, candidate.channel, spans)
    mean = embeddings.mean(axis=0)
    names = list(profiles)
    sims = cosine_similarities(np.stack([profiles[n].centroid for n in names]), mean)
    ranked = sorted(zip(names, sims.tolist()), key=lambda x: x[1], reverse=True)
    own = dict(ranked)[candidate.name]
    second_name, second = next(((n, s) for n, s in ranked if n != candidate.name), (None, 0.0))
    min_cos, min_margin = (TAB_MIN_COSINE, TAB_MIN_MARGIN) if candidate.tab_f1 else (MIN_COSINE, MIN_MARGIN)
    if ranked[0][0] != candidate.name or own < min_cos or own - second < min_margin:
        print(
            f"  {candidate.session} {candidate.label}: not asked, cosine {own:.2f}, "
            f"next {second_name} {second:.2f}", flush=True,
        )
        return None
    profile = profiles[candidate.name]
    return {
        "kind": "voicedata",
        "label": candidate.label,
        "from_label": candidate.label,
        "name": candidate.name,
        "segments": len(candidate.segments),
        "cosine": round(own, 3),
        "second_name": second_name,
        "second_cosine": round(second, 3),
        "tab_f1": candidate.tab_f1,
        "reasons": candidate.reasons,
        "profile": {
            "segments": profile.segments,
            "sources": [f"{s} {c}" for s, c in profile.sources],
        },
    }


# --- storage, like tabnames -----------------------------------------------------


def report_path(session_id: str) -> Path:
    from .pipeline import voicedata_path

    return voicedata_path(session_id)


def load_report(session_id: str) -> dict | None:
    try:
        return json.loads(report_path(session_id).read_text())
    except (OSError, ValueError):
        return None


def _write(session_id: str, report: dict) -> Path:
    path = report_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    tmp.replace(path)
    return path


def add_questions(session_id: str, questions: list[dict]) -> Path:
    """Add questions to the session's file, keeping earlier questions and answers."""
    report = load_report(session_id) or {"questions": [], "answers": {}}
    known = {q["label"] for q in report["questions"]}
    report["questions"] += [q for q in questions if q["label"] not in known]
    return _write(session_id, report)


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
    _write(session_id, report)


def asked_about(session_id: str, label: str) -> bool:
    report = load_report(session_id) or {}
    return any(q["label"] == label for q in report.get("questions") or [])


def people_with_open_questions() -> set[str]:
    from .pipeline import TRANSCRIPT_JSON_DIR

    names = set()
    for path in TRANSCRIPT_JSON_DIR.rglob("voicedata-*.json"):
        session_id = path.stem.removeprefix("voicedata-")
        names |= {q["name"] for q in pending_questions(session_id)}
    return names


# --- sessions ---------------------------------------------------------------------


def session_candidates(session_id: str, profiles: dict[str, Profile], entries: list[dict] | None = None) -> list[Candidate]:
    from .pipeline import transcript_json_path
    from . import tabnames

    if entries is None:
        path = transcript_json_path(session_id)
        if not path.exists():
            return []
        entries = json.loads(path.read_text())
    return [
        c for c in candidates(session_id, entries, profiles, tabnames.load_report(session_id))
        if not asked_about(session_id, c.label)
    ]


def ask_about_session(session_id: str, entries: list[dict] | None = None) -> list[dict]:
    """Questions for one meeting, written beside its transcript. Skips anyone
    with a question still open elsewhere, so one person is asked about one
    meeting at a time."""
    from .speakers import PyannoteEmbedder

    profiles = load_profiles()
    open_names = people_with_open_questions()
    found = [c for c in session_candidates(session_id, profiles, entries) if c.name not in open_names]
    if not found:
        return []
    with PyannoteEmbedder() as embedder:
        questions = [q for c in found if (q := evaluate(c, profiles, embedder))]
    if questions:
        add_questions(session_id, questions)
    return questions


def ask_safely(session_id: str, entries: list[dict]) -> None:
    """For transcription: a failure is printed, never raised."""
    import traceback

    try:
        questions = ask_about_session(session_id, entries)
    except Exception:
        print("  Warning: looking for more voice data failed:", file=sys.stderr)
        traceback.print_exc()
        return
    for q in questions:
        print(f"  Voice data question: {q['label']} ({q['segments']} segments, cosine {q['cosine']:.2f})")


def backfill() -> list[tuple[str, dict]]:
    """Up to BACKFILL_PER_PERSON questions per person over every transcript,
    one per channel: a missing channel first, then the most recent, the most
    speech breaking ties."""
    from .pipeline import TRANSCRIPT_JSON_DIR
    from .speakers import PyannoteEmbedder

    profiles = load_profiles()
    open_names = people_with_open_questions()
    by_person: dict[str, list[Candidate]] = {}
    for path in sorted(TRANSCRIPT_JSON_DIR.rglob("transcript-*.json")):
        session_id = path.stem.removeprefix("transcript-")
        try:
            entries = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for c in session_candidates(session_id, profiles, entries):
            if c.name not in open_names:
                by_person.setdefault(c.name, []).append(c)

    asked: list[tuple[str, dict]] = []
    with PyannoteEmbedder() as embedder:
        for name, found in sorted(by_person.items()):
            missing = profiles[name].channels
            found.sort(key=lambda c: (c.channel in missing, -int(c.session[:8]), -len(c.segments)))
            tries = found[:BACKFILL_TRIES]
            kept_channels: list[str] = []
            for c in tries:
                if len(kept_channels) >= BACKFILL_PER_PERSON:
                    break
                # One meeting per channel: a second on the same channel adds
                # little once the first is in, and the next meeting asks anyway.
                if c.channel in kept_channels:
                    continue
                q = evaluate(c, profiles, embedder)
                if q:
                    kept_channels.append(c.channel)
                    add_questions(c.session, [q])
                    asked.append((c.session, q))
    return asked


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask whether to add meetings to enrolled voice profiles")
    parser.add_argument("session", nargs="*", help="Recording session ids")
    parser.add_argument("--backfill", action="store_true", help="Look through every transcript")
    args = parser.parse_args()
    if args.backfill:
        asked = backfill()
    else:
        asked = [(s, q) for s in args.session for q in ask_about_session(s)]
    for session_id, q in asked:
        tab = f", tab F1 {q['tab_f1']:.2f}" if q.get("tab_f1") else ""
        print(
            f"{session_id} {q['label']}: {q['segments']} segments, cosine {q['cosine']:.2f} "
            f"(next {q['second_name']} {q['second_cosine']:.2f}{tab}); adds {'; '.join(q['reasons'])}"
        )
    print(f"{len(asked)} question(s); the TUI asks them.")


if __name__ == "__main__":
    main()
