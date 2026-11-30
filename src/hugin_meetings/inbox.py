"""Offer what the user took on in a meeting as suggestions in their inbox.

The summary's personal section (``### För David``) lists what the user clearly
took on. Each item becomes a line in the inbox section of the GTD file, linked
to the summary, through ``hugin.inbox``, which also keeps the ledger that stops
an item from being suggested twice.

Before writing, one model call drops the items the user's own open lines
already cover by meaning: in a trial on two weeks of meetings, four of nine
items were things he had written down himself the same day, none of them in
the summary's words. If that call fails, every item is written and the failure
is reported, since a duplicate costs less than a lost commitment.

A task the user marked during the meeting (``marks.py``, kind ``todo``) is not
handled here: ``live.py`` put it in the inbox when it was made. Here it only
counts among the user's own lines, so the summary's version of the same
commitment is not suggested beside it.

This runs right after the summary is written. The summary's text is final
then: the link stage only adds the project link, and it never runs for a
meeting without a verified project, which can hold commitments all the same.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

from hugin import inbox as hugin_inbox
from hugin.inbox import Suggestion
from hugin.llm import run_prompt
from hugin.prompts import resolve_prompt

from . import context as meeting_context
from . import marks as meeting_marks
from . import pipeline
from .config import load_config

_PROMPTS_DIR = Path(__file__).parent / "prompts"
_BULLET_RE = re.compile(r"^[-*]\s+(?:\[[ xX]\]\s+)?(.*)$")
_OPEN_CHECKBOX_RE = re.compile(r"^\s*[-*]\s+\[ \]\s+\S")
_DAY_HEADING_RE = re.compile(r"^##\s+\S")
COVERED_EFFORT = "low"
COVERED_TIMEOUT = 180
MAX_JOURNAL_LINES = 200


def personal_items(body: str) -> list[str]:
    """The items of the summary's personal section, one string each.

    Top-level bullets when the section has any, with their indented lines
    folded in. Otherwise its paragraphs: a section with a single commitment is
    often written as a sentence.
    """
    section = pipeline.personal_section(body)
    lines = section.splitlines()[1:]  # drop the header
    if any(_BULLET_RE.match(line) for line in lines):
        items: list[str] = []
        for line in lines:
            bullet = _BULLET_RE.match(line)
            if bullet:
                items.append(bullet.group(1))
            elif line.strip() and items:
                items[-1] += " " + line.strip()
        return [" ".join(item.split()) for item in items if item.strip()]
    paragraphs = re.split(r"\n\s*\n", "\n".join(lines))
    return [" ".join(p.split()) for p in paragraphs if p.strip()]


_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ])")


def task_text(item: str) -> str:
    """The item's first sentence, which is the task.

    The summary often follows it with a sentence of background. In the trial
    that made inbox lines of 200 characters and more; the line links to the
    summary, where the background is.
    """
    return _SENTENCE_END_RE.split(item, maxsplit=1)[0].strip()


def link_label(ts: str, language: str) -> str:
    day = datetime.strptime(ts, "%Y%m%d-%H%M%S")
    if language == "sv":
        return f"möte {day.day}/{day.month}"
    return f"meeting {day.day} {day:%b}"


def suggestions_for(ts: str, summary_path: Path) -> list[Suggestion]:
    cfg = load_config()
    label = link_label(ts, cfg.language)
    return [
        Suggestion(
            key=f"meeting:{ts}:{index}",
            text=task_text(item),
            link_target=summary_path.stem,
            link_label=label,
        )
        for index, item in enumerate(personal_items(pipeline.summary_body(summary_path)))
    ]


def open_lines(gtd_path: Path) -> list[str]:
    """Every unticked checkbox line in the GTD file, as written."""
    if not gtd_path.exists():
        return []
    return [
        line.strip()
        for line in gtd_path.read_text(encoding="utf-8").splitlines()
        if _OPEN_CHECKBOX_RE.match(line)
    ]


def latest_journal_day(journal_path: Path | None) -> str:
    """The newest day entry of the journal: from its first ``## `` heading to the next."""
    if journal_path is None or not journal_path.exists():
        return ""
    day: list[str] = []
    for line in journal_path.read_text(encoding="utf-8").splitlines():
        if _DAY_HEADING_RE.match(line):
            if day:
                break
            day.append(line)
        elif day:
            day.append(line)
    return "\n".join(day[:MAX_JOURNAL_LINES]).strip()


def build_covered_prompt(items: list[str], gtd_lines: list[str], journal_day: str) -> str:
    cfg = load_config()
    path = resolve_prompt(
        base="inbox_covered", language=cfg.language, explicit=None, package_dir=_PROMPTS_DIR
    )
    empty = "(inga)" if cfg.language == "sv" else "(none)"
    values = {
        "{{user_name}}": cfg.user_name or ("användaren" if cfg.language == "sv" else "the user"),
        "{{items}}": "\n".join(f"{n}. {item}" for n, item in enumerate(items, 1)),
        "{{open_lines}}": "\n".join(gtd_lines) or empty,
        "{{journal}}": journal_day or empty,
    }
    text = path.read_text(encoding="utf-8")
    # One pass, so a placeholder that happens to occur in the user's own lines
    # is not filled in a second time.
    return re.sub(r"\{\{\w+\}\}", lambda m: values.get(m.group(0), m.group(0)), text)


def parse_covered(answer: str, count: int) -> set[int]:
    """Zero-based indexes of the covered items in the model's answer."""
    match = re.search(r"\{.*\}", answer, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in the answer: {answer.strip()[:200]!r}")
    data = json.loads(match.group(0))
    numbers = data.get("covered") if isinstance(data, dict) else None
    if not isinstance(numbers, list) or not all(isinstance(n, int) and not isinstance(n, bool) for n in numbers):
        raise ValueError(f"expected {{\"covered\": [numbers]}}, got: {match.group(0)[:200]!r}")
    if any(n < 1 or n > count for n in numbers):
        raise ValueError(f"item number out of range 1..{count}: {numbers}")
    return {n - 1 for n in numbers}


def covered_indexes(items: list[str], gtd_path: Path, own_lines: list[str] | None = None) -> set[int]:
    """Which items the user's own lines already cover. Raises if the model cannot say.

    ``own_lines`` are lines of the user's that the GTD file may no longer
    show as open: what they marked as a task during the meeting went to the
    inbox then, and can have been ticked off since.
    """
    cfg = load_config()
    gtd_lines = open_lines(gtd_path)
    gtd_lines += [f"- [ ] {line}" for line in own_lines or [] if not any(line in have for have in gtd_lines)]
    journal_day = latest_journal_day(cfg.journal_path)
    if not gtd_lines and not journal_day:
        return set()
    prompt = build_covered_prompt(items, gtd_lines, journal_day)
    answer = run_prompt(
        cfg.llm, cfg.summary_model, prompt, effort=COVERED_EFFORT, timeout=COVERED_TIMEOUT
    )
    return parse_covered(answer, len(items))


def suggest_from_summary(ts: str, summary_path: Path) -> str | None:
    """Put the summary's personal items in the inbox.

    Returns a one-line report, or None when the inbox is off (no GTD file
    configured, see ``hugin.inbox``).
    """
    cfg = load_config()
    gtd_path = hugin_inbox.gtd_path(cfg)
    if gtd_path is None:
        return None
    if not gtd_path.exists():
        raise FileNotFoundError(f"GTD file not found: {gtd_path}")

    fresh = hugin_inbox.unseen(cfg, suggestions_for(ts, summary_path))
    if not fresh:
        return "nothing new for the inbox"

    note = ""
    try:
        covered = covered_indexes([s.text for s in fresh], gtd_path, meeting_marks.todo_texts(ts))
    except Exception as exc:  # reported below and in the result, never dropped
        covered = set()
        note = f", check against own lines failed ({type(exc).__name__}: {exc})"
        print(
            f"  Inbox: could not check the items against the user's own lines, "
            f"writing all {len(fresh)}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

    already = [s for i, s in enumerate(fresh) if i in covered]
    hugin_inbox.mark(cfg, already, "covered")
    written = hugin_inbox.add(cfg, [s for i, s in enumerate(fresh) if i not in covered])
    return f"{len(written)} to the inbox, {len(already)} already covered{note}"


def suggest_safely(ts: str, summary_path: Path) -> None:
    """Run the inbox step without letting it fail the summary it follows.

    The summary is already written when this runs, so an error here must not
    turn the stage into a failure. It is printed to stderr and kept in the
    session's context, where the next look at the session finds it.
    """
    try:
        report = suggest_from_summary(ts, summary_path)
    except Exception as exc:
        report = f"failed: {type(exc).__name__}: {exc}"
        print(f"  Inbox step failed for {ts}: {type(exc).__name__}: {exc}", file=sys.stderr)
    else:
        if report is None:
            return
        print(f"  Inbox: {report}")
    meeting_context.record_applied(ts, inbox=report)
