#!/usr/bin/env python3
"""Summarize a meeting transcript with the configured LLM provider (codex / claude / agy).

Usage:
    summarize.py                                    # latest transcript
    summarize.py transcript-20260409-100207.md
    summarize.py --all                              # all unsummarized
"""

import argparse
from pathlib import Path

from hugin.llm import run_prompt
from hugin.prompts import resolve_prompt

from . import context as meeting_context
from . import inbox as meeting_inbox
from . import marks as meeting_marks
from .cli_utils import resolve_transcript_md
from .config import load_config
from . import shots as meeting_shots
from .pipeline import extract_timestamp, project_page_path, summary_md_path

TRANSCRIPT_DIR = load_config().transcripts_dir
SUMMARY_DIR = load_config().summaries_dir
DEFAULT_MODEL = load_config().summary_model

_PROMPTS_DIR = Path(__file__).parent / "prompts"


def _load_prompt() -> str:
    cfg = load_config()
    path = resolve_prompt(
        base="summary",
        language=cfg.language,
        explicit=cfg.summarize_prompt_path,
        package_dir=_PROMPTS_DIR,
    )
    text = path.read_text(encoding="utf-8")
    return text.replace("{{user_name}}", cfg.user_name or "mig")


def verified_project_page(ts: str | None) -> Path | None:
    """The start page of the project a person verified for this session, if there is one.

    Only a verified context with a verified ``link_existing`` customer counts:
    the page is chosen by the project, and the project is a person's decision,
    never the matcher's guess. Anything else, or a page that does not exist or
    is empty, gives None and the summary is made without it.
    """
    cfg = load_config()
    if not ts or not cfg.summary_project_context:
        return None
    context = meeting_context.load_context(ts)
    if context is None or not context.verified:
        return None
    state = meeting_context.customer_state(context)
    if state is None or not state.verified or state.action != "link_existing" or state.customer_path is None:
        return None
    page = project_page_path(state.customer_path, cfg.language)
    if not page.is_file() or not page.read_text(encoding="utf-8").strip():
        return None
    return page


def _load_project_context_block(page_text: str) -> str:
    cfg = load_config()
    path = resolve_prompt(
        base="summary_project_context",
        language=cfg.language,
        explicit=None,
        package_dir=_PROMPTS_DIR,
    )
    return path.read_text(encoding="utf-8").strip().replace("{{project_page}}", page_text.strip())


def _load_marks_block(marks: list[dict]) -> str:
    cfg = load_config()
    path = resolve_prompt(
        base="summary_marks",
        language=cfg.language,
        explicit=None,
        package_dir=_PROMPTS_DIR,
    )
    text = path.read_text(encoding="utf-8").strip()
    text = text.replace("{{user_name}}", cfg.user_name or ("användaren" if cfg.language == "sv" else "the user"))
    # Last, so nothing the person wrote is taken for a placeholder.
    return text.replace("{{marks}}", meeting_marks.render(marks, cfg.language))


def build_prompt(
    transcript_text: str, project_page: Path | None = None, marks: list[dict] | None = None
) -> str:
    """The summary prompt, the project page's context block if any, the marks if any, then the transcript.

    The page is there to understand the meeting, not as a source; the block in
    ``prompts/summary_project_context_*.md`` says so. The marks are what the
    person marked and wrote during the meeting (``marks.py``); they say what
    matters, not what was said, and ``prompts/summary_marks_*.md`` says so.
    Without a page and without marks the prompt is exactly what it was before
    either existed.
    """
    parts = [_load_prompt()]
    if project_page is not None:
        parts.append(_load_project_context_block(project_page.read_text(encoding="utf-8")))
    if marks:
        parts.append(_load_marks_block(marks))
    parts.append(f"Transcript:\n\n{transcript_text}")
    return "\n\n".join(parts)


def summarize_remote(
    model_id: str,
    transcript_text: str,
    project_page: Path | None = None,
    marks: list[dict] | None = None,
) -> str:
    prompt = build_prompt(transcript_text, project_page, marks)

    print(f"  Running {load_config().llm.provider} with model: {model_id}")
    # A provider failure used to print a line and write an empty summary,
    # which link could then publish. It now stops the stage instead.
    summary = run_prompt(load_config().llm, model_id, prompt, effort=load_config().summary_effort)
    if not summary.strip():
        raise RuntimeError(f"{load_config().llm.provider} returned an empty summary")
    return summary


def process_transcript(model_key: str, md_path: Path):
    ts = extract_timestamp(md_path.name)
    out_path = summary_md_path(ts)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        existing = out_path.read_text().strip()
        if existing:
            print(f"  Already summarized: {out_path.name}")
            return
        print(f"  Replacing empty summary: {out_path.name}")

    transcript_text = md_path.read_text()
    project_page = verified_project_page(ts)
    marks = meeting_marks.read_marks(ts) if ts else []

    print(f"  Summarizing: {md_path.name}")
    if project_page is not None:
        print(f"  Project context: {project_page.name}")
    if marks:
        print(f"  Marks from the meeting: {len(marks)}")
    summary = summarize_remote(model_key, transcript_text, project_page, marks)
    # Where the shared screen's frames are, by meeting time (``shots.py``).
    shots_line = meeting_shots.summary_link_line(ts, load_config().language) if ts else None
    if shots_line:
        summary = summary.rstrip("\n") + "\n\n" + shots_line

    out_path.write_text(summary + "\n")
    print(f"  Wrote {out_path}")
    # Which page the summary saw, so one made without a page, or before the
    # page changed, can be told apart from one made with it.
    meeting_context.record_applied(
        ts,
        summary_project_page=str(project_page) if project_page else "",
        summary_marks=len(marks),
    )
    # What the user took on in the meeting goes to their inbox as suggestions.
    meeting_inbox.suggest_safely(ts, out_path)


def find_unsummarized() -> list[Path]:
    summarized = {
        p.stem.removeprefix("summary-")
        for p in SUMMARY_DIR.rglob("summary-*.md")
        if p.read_text().strip()
    }
    transcripts = sorted(TRANSCRIPT_DIR.rglob("transcript-*.md"))
    return [t for t in transcripts if t.stem.removeprefix("transcript-") not in summarized]


def main():
    parser = argparse.ArgumentParser(description="Summarize meeting transcripts")
    parser.add_argument("transcript", nargs="?", help="Transcript .md file (default: latest)")
    parser.add_argument("--all", action="store_true", help="Summarize all unsummarized transcripts")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model for the configured provider (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    if args.all:
        unsummarized = find_unsummarized()
        if not unsummarized:
            print("Nothing to summarize.")
            return
        print(f"Found {len(unsummarized)} unsummarized transcript(s)")
        for md_path in unsummarized:
            process_transcript(args.model, md_path)
    else:
        md_path = resolve_transcript_md(args.transcript)
        process_transcript(args.model, md_path)


if __name__ == "__main__":
    main()
