"""Marks made during a meeting: the archive, the summary prompt, the inbox and the cleaning up."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np
import pytest

from hugin_meetings import inbox, live, marks, pipeline, summarize
from hugin_meetings.config import load_config

TS = "20261130-100000"
GTD = "# Todo\n## Soon\n- [ ] Kontakta Robin\n"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """The cached config, with everything this file touches moved into ``tmp_path``."""
    cfg = load_config()
    gtd = tmp_path / "gtd.md"
    gtd.write_text(GTD, encoding="utf-8")
    monkeypatch.setattr(cfg, "archive_root", tmp_path / "archive")
    monkeypatch.setattr(cfg, "state_dir", tmp_path / "state")
    monkeypatch.setattr(cfg, "transcripts_dir", tmp_path / "vault" / "meetings" / "transcripts")
    monkeypatch.setattr(cfg, "language", "sv")
    monkeypatch.setattr(cfg, "user_name", "David")
    monkeypatch.setattr(cfg, "raw", {"gtd_path": str(gtd), "inbox": {"state_dir": str(tmp_path / "hugin-state")}})
    monkeypatch.setattr(pipeline, "LIVE_STATE_DIR", cfg.live_state_dir)
    monkeypatch.setattr(pipeline, "LIVE_NOTE_DIR", cfg.live_note_dir)
    monkeypatch.setattr(pipeline, "MARKS_DIR", cfg.marks_dir)
    monkeypatch.setattr(pipeline, "TRANSCRIPT_DIR", cfg.transcripts_dir)
    monkeypatch.setattr(pipeline, "SUMMARY_DIR", tmp_path / "vault" / "meetings" / "summaries")
    cfg.gtd = gtd
    yield cfg
    del cfg.gtd


def _at(second: int) -> datetime:
    return datetime(2026, 11, 30, 9, 0, second, tzinfo=timezone.utc)


SELECTION = {"start": 754.2, "end": 771.9, "channels": ["sys"], "text": "**[00:12:34] sys**\n\nVi fryser\ndesignen den tionde."}


# ------------------------------------------------------------------ the archive


def test_marks_are_read_back_in_the_order_they_were_made(cfg):
    marks.write_mark(TS, {"kind": "comment", "text": "andra", "at": 30.0, "selection": None}, _at(2))
    first = marks.write_mark(TS, {"kind": "important", "text": "", "at": 10.0, "selection": SELECTION}, _at(1))

    assert first == cfg.marks_dir / "2026" / f"mark-{TS}-20261130T090001.000000Z.json"
    assert [m["kind"] for m in marks.read_marks(TS)] == ["important", "comment"]
    assert marks.read_marks(TS)[0]["session"] == TS
    assert marks.read_marks("20261130-110000") == []


def test_a_mark_is_never_replaced(cfg):
    marks.write_mark(TS, {"kind": "comment", "text": "först", "at": 1.0, "selection": None}, _at(1))
    with pytest.raises(FileExistsError):
        marks.write_mark(TS, {"kind": "comment", "text": "sedan", "at": 2.0, "selection": None}, _at(1))
    assert [m["text"] for m in marks.read_marks(TS)] == ["först"]
    assert not list((cfg.marks_dir / "2026").glob(".*"))


def test_an_unknown_kind_is_refused(cfg):
    with pytest.raises(ValueError):
        marks.write_mark(TS, {"kind": "urgent", "text": "x"})


def test_the_list_for_the_summariser_goes_by_meeting_time():
    text = marks.render(
        [
            {"kind": "comment", "text": "Det här  är\nhuvudsaken", "at": 1200.0, "selection": None},
            {"kind": "important", "text": "", "at": 900.0, "selection": SELECTION},
            {"kind": "todo", "text": "Skicka offerten", "at": None, "selection": None},
        ],
        "sv",
    )
    assert text.splitlines() == [
        "- [00:12:34–00:12:51] viktigt",
        "  Markerad text: «**[00:12:34] sys** Vi fryser designen den tionde.»",
        "- [00:20:00] kommentar: Det här är huvudsaken",
        "- [utan tid] todo: Skicka offerten",
    ]
    assert marks.render([{"kind": "research", "text": "MDR-klass", "at": 5.0, "selection": None}], "en") == (
        "- [00:00:05] look up: MDR-klass"
    )


# ------------------------------------------------------------------ the summary


def test_the_marks_stand_between_the_prompt_and_the_transcript(cfg):
    made = [{"kind": "important", "text": "", "at": 900.0, "selection": SELECTION}]
    prompt = summarize.build_prompt("**[00:12:30] sys**\n\nHej.", marks=made)

    assert prompt.startswith(summarize._load_prompt())
    assert prompt.endswith("Transcript:\n\n**[00:12:30] sys**\n\nHej.")
    block = prompt.index("## Markeringar från mötet")
    assert block < prompt.index("För vad som sades gäller transkriptet.") < prompt.index("<markeringar>")
    assert prompt.index("- [00:12:34–00:12:51] viktigt") < prompt.index("</markeringar>") < prompt.index("Transcript:")
    assert "{{" not in prompt[block:prompt.index("Transcript:")]
    assert "David" in prompt[block:]


def test_no_marks_no_block(cfg):
    assert summarize.build_prompt("Hej.", marks=[]) == summarize.build_prompt("Hej.")


def test_the_english_block_is_used_for_english(cfg, monkeypatch):
    monkeypatch.setattr(cfg, "language", "en")
    prompt = summarize.build_prompt("Hi.", marks=[{"kind": "comment", "text": "the point", "at": 5.0, "selection": None}])
    assert "## Marks from the meeting" in prompt
    assert "<marks>\n- [00:00:05] comment: the point\n</marks>" in prompt


# -------------------------------------------------------------------- the inbox


def _live_run(cfg, mode="live"):
    """A run that ``current_state`` finds, as ``run`` or ``replay`` leaves it."""
    name = f"{'live' if mode == 'live' else 'fakelive'}-{TS}"
    state = live.state_for(cfg, name)
    state.directory.mkdir(parents=True)
    state.note.parent.mkdir(parents=True, exist_ok=True)
    state.note.write_text("# Live\n", encoding="utf-8")
    state.blocks.write_text("", encoding="utf-8")
    state.meta.write_text(
        json.dumps(
            {"name": name, "session": TS, "mode": mode, "note": str(state.note), "started_wall": 1.0, "ended_at": 60.0}
        ),
        encoding="utf-8",
    )
    (cfg.live_state_dir / "current").write_text(name + "\n", encoding="utf-8")
    return state


def _mark(kind, *text):
    return live.cmd_mark(argparse.Namespace(kind=kind, text=list(text), no_selection=True))


def test_a_task_marked_in_a_meeting_is_archived_and_in_the_inbox_at_once(cfg, capsys):
    _live_run(cfg)
    assert _mark("todo", "Skicka offerten till Anna") == 0

    made = marks.read_marks(TS)
    assert [(m["kind"], m["text"], m["at"]) for m in made] == [("todo", "Skicka offerten till Anna", 60.0)]
    line = f"- [ ] Skicka offerten till Anna [[summary-{TS}|möte 30/11]]"
    assert cfg.gtd.read_text(encoding="utf-8") == f"# Todo\n## Inkorg\n{line}\n## Soon\n- [ ] Kontakta Robin\n"
    assert f"In the inbox: {line}" in capsys.readouterr().out


def test_other_marks_are_archived_and_leave_the_inbox_alone(cfg):
    state = _live_run(cfg)
    assert _mark("comment", "Budgeten är huvudsaken") == 0
    assert [m["kind"] for m in marks.read_marks(TS)] == ["comment"]
    assert cfg.gtd.read_text(encoding="utf-8") == GTD
    assert not state.marks.exists()


def test_a_task_needs_its_line(cfg, capsys):
    _live_run(cfg)
    assert _mark("todo") == 1
    assert marks.read_marks(TS) == []
    assert "needs its line" in capsys.readouterr().err


def test_a_replay_keeps_its_marks_to_itself(cfg, capsys):
    state = _live_run(cfg, mode="replay")
    assert _mark("todo", "Prova") == 0
    assert marks.read_marks(TS) == []
    assert cfg.gtd.read_text(encoding="utf-8") == GTD
    assert json.loads(state.marks.read_text(encoding="utf-8"))["text"] == "Prova"
    assert "not sent to the inbox" in capsys.readouterr().out


def test_with_the_inbox_off_the_task_is_only_archived(cfg, monkeypatch, capsys):
    monkeypatch.setattr(cfg, "raw", {})
    _live_run(cfg)
    assert _mark("todo", "Skicka offerten") == 0
    assert len(marks.read_marks(TS)) == 1
    assert "inbox is off" in capsys.readouterr().out


def test_an_inbox_that_cannot_be_written_is_reported_and_the_task_kept(cfg, capsys):
    _live_run(cfg)
    cfg.gtd.unlink()
    assert _mark("todo", "Skicka offerten") == 1
    assert len(marks.read_marks(TS)) == 1
    assert "the inbox was not written: FileNotFoundError" in capsys.readouterr().err


def test_a_marked_task_counts_among_the_users_own_lines(cfg, monkeypatch):
    """So the summary's wording of the same task is not suggested beside it, ticked or not."""
    marks.write_mark(TS, {"kind": "todo", "text": "Skicka offerten till Anna", "at": 5.0, "selection": None})
    seen = {}

    def model(_llm, _model, prompt, **_kwargs):
        seen["prompt"] = prompt
        return '{"covered": [1]}'

    monkeypatch.setattr(inbox, "run_prompt", model)
    covered = inbox.covered_indexes(["Offert till Anna"], cfg.gtd, marks.todo_texts(TS))

    assert covered == {0}
    assert "- [ ] Skicka offerten till Anna" in seen["prompt"]
    assert "- [ ] Kontakta Robin" in seen["prompt"]


# ----------------------------------------------------------------- cleaning up


def test_the_live_run_goes_when_the_transcript_exists_and_the_marks_stay(cfg, capsys):
    state = _live_run(cfg)
    _mark("comment", "Viktigt")
    replayed = _live_run(cfg, mode="replay")

    assert live.cmd_clean(argparse.Namespace()) == 0
    assert state.note.exists() and state.directory.exists()  # the meeting has no transcript yet
    assert not replayed.note.exists() and not replayed.directory.exists()
    assert not (cfg.live_state_dir / "current").exists()  # it named the replay
    assert "no transcript of the meeting yet" in capsys.readouterr().out

    transcript = pipeline.transcript_md_path(TS)
    transcript.parent.mkdir(parents=True)
    transcript.write_text("# Transcript\n", encoding="utf-8")
    assert live.cmd_clean(argparse.Namespace()) == 0
    assert not state.note.exists() and not state.directory.exists()
    assert len(marks.read_marks(TS)) == 1


def test_a_run_that_is_still_going_is_left_alone(cfg):
    state = _live_run(cfg)
    meta = json.loads(state.meta.read_text(encoding="utf-8"))
    state.meta.write_text(json.dumps({**meta, "pid": os.getpid(), "ended_at": None}), encoding="utf-8")

    assert pipeline.remove_live_run(state.name) == []
    assert state.note.exists()


def test_deleting_a_meeting_takes_its_marks_and_its_live_run(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "RAW_AUDIO_DIR", tmp_path / "raw")
    monkeypatch.setattr(pipeline, "RECORDING_DIR", tmp_path / "recording")
    monkeypatch.setattr(pipeline, "WAV_CACHE_DIR", tmp_path / "wav")
    monkeypatch.setattr(pipeline, "TRANSCRIPT_JSON_DIR", tmp_path / "json")
    audio = tmp_path / "raw" / "2026" / f"mic-{TS}-p01.opus"
    audio.parent.mkdir(parents=True)
    audio.write_text("x", encoding="utf-8")
    state = _live_run(cfg)
    _mark("comment", "Viktigt")
    other = marks.write_mark("20261130-110000", {"kind": "comment", "text": "annat möte", "at": 1.0, "selection": None})

    rec = next(r for r in pipeline.scan_recordings() if r.timestamp == TS)
    deleted = pipeline.delete_meeting_entry(rec)

    assert state.note in deleted and state.meta in deleted
    assert marks.read_marks(TS) == []
    assert not state.directory.exists()
    assert other.exists()


# ---------------------------------------------------------------- the language


def _speech(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * live.SAMPLE_RATE), dtype=np.float32)


def _follower(answers, language="sv"):
    answers = iter(answers)
    asked = []

    def detect(audio):
        asked.append(len(audio) / live.SAMPLE_RATE)
        return next(answers)

    return live.LanguageFollower(detect, language, ("sv", "en"), 0.5), asked


def test_the_language_changes_after_two_answers_in_a_row():
    follower, asked = _follower([("sv", 0.9), ("en", 0.9), ("en", 0.8), ("en", 0.9)])
    out = [follower.heard(_speech(5)) for _ in range(8)]

    # Asked after every ten seconds of speech, over at most the last twenty.
    assert asked == [10, 20, 20, 20]
    assert out == [None, None, None, None, None, "en", None, None]
    assert follower.language == "en"


def test_one_stray_answer_changes_nothing():
    follower, _ = _follower([("en", 0.9), ("sv", 0.9), ("en", 0.9), ("sv", 0.9)])
    assert [follower.heard(_speech(10)) for _ in range(4)] == [None] * 4
    assert follower.language == "sv"


def test_a_confused_probe_is_not_counted():
    # A language no meeting is held in, and an answer too weak to count.
    follower, _ = _follower([("en", 0.9), ("cy", 0.9), ("en", 0.3), ("en", 0.9)])
    assert [follower.heard(_speech(10)) for _ in range(4)] == [None, None, None, "en"]


class _Model:
    device = "cpu"

    def __init__(self, name, log):
        self.name, self.log = name, log

    def transcribe(self, audio):
        return f"Sagt med {self.name}."

    def close(self):
        self.log.append(f"closed {self.name}")


def test_the_model_follows_the_language(tmp_path):
    log: list[str] = []
    follower, _ = _follower([("en", 0.9), ("en", 0.9), ("en", 0.9)])
    models = {"sv": "svensk", "en": "flerspråkig"}

    def load(name):
        log.append(f"loaded {name}")
        return _Model(name, log)

    writer = live.NoteWriter(tmp_path / "live.md", tmp_path / "blocks.jsonl", "Live")
    changed = []
    transcriber = live.Transcriber(
        ["sys"], _Model("svensk", log), lambda audio: [], writer, quiet=True,
        follower=follower, model_for=models.__getitem__, load=load, on_language=lambda: changed.append(True),
    )
    segments = [live.Segment("sys", n * 10.0, n * 10.0 + 10.0, _speech(10), n * 10.0 + 10.5) for n in range(3)]
    transcriber.write(segments)

    lines = [line for entry in live.read_blocks(tmp_path / "blocks.jsonl") for line in entry["lines"]]
    assert lines == ["Sagt med svensk.", "Sagt med svensk.", "Sagt med flerspråkig."]
    assert log == ["closed svensk", "loaded flerspråkig"]
    assert transcriber.languages == [{"language": "sv", "from": 0.0}, {"language": "en", "from": 20.0}]
    assert changed == [True]


def test_the_model_for_a_language(cfg, monkeypatch):
    assert live.live_model_for("sv", cfg) == "KlangAI/pianissimo-sv"
    assert live.live_model_for("en", cfg) == live.live_model_for("de", cfg) == "nvidia/parakeet-tdt-0.6b-v3"
    monkeypatch.setattr(cfg, "raw", {"meetings": {"live_models": {"en": "x/english"}, "live_model": "x/other"}})
    assert live.live_model_for("sv", cfg) == "KlangAI/pianissimo-sv"
    assert live.live_model_for("en", cfg) == "x/english"
    assert live.live_model_for("de", cfg) == "x/other"
