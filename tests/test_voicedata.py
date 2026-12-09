from __future__ import annotations

import numpy as np
import pytest

from hugin_meetings import voicedata
from hugin_meetings.voicedata import Candidate, Profile


def unit(*xs):
    v = np.array(xs, dtype=float)
    return v / np.linalg.norm(v)


def profiles():
    return {
        "Anders": Profile("Anders", "anders", 31, [("20260413-100100", "mic")], unit(1, 0, 0, 0)),
        "Filip": Profile("Filip", "filip", 91, [("20260413-110356", "mic")], unit(0, 1, 0, 0)),
        "Full": Profile("Full", "full", 300, [("20261101-100000", "mic"), ("20261102-100000", "sys"),
                                              ("20261103-100000", "mic")], unit(0, 0, 1, 0)),
    }


def test_gaps_name_what_a_meeting_adds():
    p = profiles()
    assert voicedata.gaps(p["Anders"], "20261207-100257", "mic") == [
        "newer data (the newest is from 2026-04-13)"]
    assert voicedata.gaps(p["Anders"], "20260420-100000", "sys") == [
        "the sys channel (the profile has only mic)"]
    assert voicedata.gaps(p["Anders"], "20260420-100000", "mic") == []  # same channel, recent
    assert voicedata.gaps(p["Anders"], "20260413-100100", "sys") == []  # already a source
    assert voicedata.gaps(p["Full"], "20261209-100000", "sys") == []    # enough meetings


def seg(i, speaker, channel="sys", **extra):
    return {"start": i * 10.0, "end": i * 10.0 + 4.0, "text": "ett två tre fyra fem sex sju",
            "speaker": speaker, "channel": channel, **extra}


def test_candidates_need_enough_voice_named_speech(monkeypatch):
    entries = (
        [seg(i, "Filip") for i in range(20)]
        + [seg(100 + i, "Anders", "mic") for i in range(10)]                      # too little
        + [seg(200 + i, "Full") for i in range(30)]                               # no gap
        + [seg(300 + i, "Anders", speaker_from="tab") for i in range(30)]         # named by the tab
        + [seg(400 + i, "SPEAKER_3") for i in range(30)]                          # not enrolled
    )
    tab = {"labels": {"Filip": {"participant": "Filip", "f1": 0.8}}}
    found = voicedata.candidates("20261209-110545", entries, profiles(), tab)
    assert [(c.label, len(c.segments), c.tab_f1) for c in found] == [("sys:Filip", 20, 0.8)]
    assert found[0].reasons[0].startswith("the sys channel")


class FakeEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, session, channel, spans):
        return np.stack([self.vectors[(session, channel)]] * len(spans))


def candidate(name="Filip", tab_f1=None):
    return Candidate("20261209-110545", "sys", name, [seg(i, name) for i in range(20)],
                     ["the sys channel (the profile has only mic)"], tab_f1)


def test_a_clear_voice_becomes_a_question():
    emb = FakeEmbedder({("20261209-110545", "sys"): unit(0.2, 1, 0, 0)})
    q = voicedata.evaluate(candidate(), profiles(), emb)
    assert q["kind"] == "voicedata" and q["label"] == "sys:Filip" and q["segments"] == 20
    assert q["cosine"] == pytest.approx(0.981, abs=0.001)
    assert q["second_name"] == "Anders"
    assert q["profile"]["sources"] == ["20260413-110356 mic"]


def test_an_unclear_voice_is_not_asked_unless_the_tab_agrees(capsys):
    # Cosine 0.63 to Filip, 0.45 to Anders, 0.2 to Full: under MIN_COSINE.
    vector = np.array([0.45, 0.63, 0.2, np.sqrt(1 - 0.45**2 - 0.63**2 - 0.2**2)])
    emb = FakeEmbedder({("20261209-110545", "sys"): vector})
    assert voicedata.evaluate(candidate(), profiles(), emb) is None
    assert "not asked, cosine 0.63" in capsys.readouterr().out
    assert voicedata.evaluate(candidate(tab_f1=0.8), profiles(), emb) is not None
    # Closer to someone else: never.
    emb = FakeEmbedder({("20261209-110545", "sys"): unit(1, 0.9, 0, 0)})
    assert voicedata.evaluate(candidate(tab_f1=0.8), profiles(), emb) is None


def test_questions_and_answers_survive_new_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(voicedata, "report_path", lambda s: tmp_path / f"voicedata-{s}.json")
    q1 = {"label": "sys:Filip", "name": "Filip"}
    q2 = {"label": "mic:Anders", "name": "Anders"}
    voicedata.add_questions("s1", [q1])
    voicedata.record_answer("s1", "sys:Filip", "declined")
    voicedata.add_questions("s1", [q1, q2])
    report = voicedata.load_report("s1")
    assert [q["label"] for q in report["questions"]] == ["sys:Filip", "mic:Anders"]
    assert report["answers"] == {"sys:Filip": "declined"}
    assert voicedata.pending_questions("s1") == [q2]
    assert voicedata.asked_about("s1", "sys:Filip")


def test_the_tui_records_a_voicedata_answer_in_its_own_file(monkeypatch):
    from types import SimpleNamespace

    from hugin_meetings import tabnames
    from hugin_meetings.tui import AudioTui

    events = []
    tui = AudioTui.__new__(AudioTui)
    tui.log_lines, tui.message, tui.postponed = [], "", set()
    tui.refresh = lambda: None
    rec = SimpleNamespace(timestamp="20261207-100257", enroll_questions=[
        {"kind": "voicedata", "label": "mic:Anders", "name": "Anders"},
        {"label": "sys:Fredrik", "name": "Fredrik"},
    ])
    tui.recordings = [rec]
    tui.ask_enroll_question = lambda *a: "no"
    monkeypatch.setattr(voicedata, "record_answer", lambda ts, label, a: events.append(("voicedata", label, a)))
    monkeypatch.setattr(tabnames, "record_answer", lambda ts, label, a: events.append(("tabnames", label, a)))
    tui.ask_enroll_questions(None)
    assert events == [("voicedata", "mic:Anders", "declined"), ("tabnames", "sys:Fredrik", "declined")]


def test_the_evidence_text_says_what_the_meeting_adds():
    from hugin_meetings.tui import AudioTui

    q = {"kind": "voicedata", "label": "mic:Anders", "name": "Anders", "segments": 42, "cosine": 0.74,
         "second_name": "Filip", "second_cosine": 0.31, "tab_f1": None,
         "reasons": ["newer data (the newest is from 2026-04-13)"],
         "profile": {"segments": 31, "sources": ["20260413-100100 mic"]}}
    text = " ".join(line for line, _ in AudioTui.enroll_question_evidence(q))
    assert "42 clear segments, cosine 0.74" in text
    assert "31 segments from 20260413-100100 mic" in text
    assert "adds newer data" in text


def test_backfill_asks_once_per_channel(monkeypatch, tmp_path):
    p = profiles()
    found = [
        Candidate("20261204-110159", "sys", "Anders", [], ["sys"]),
        Candidate("20261124-140157", "sys", "Anders", [], ["sys"]),
        Candidate("20261207-100257", "mic", "Anders", [], ["newer"]),
    ]
    monkeypatch.setattr(voicedata, "load_profiles", lambda: p)
    monkeypatch.setattr(voicedata, "people_with_open_questions", lambda: set())
    monkeypatch.setattr(voicedata, "session_candidates", lambda s, profiles, entries: [c for c in found if c.session == s])
    monkeypatch.setattr(voicedata, "evaluate", lambda c, profiles, embedder: {"label": c.label, "session": c.session})
    monkeypatch.setattr(voicedata, "add_questions", lambda s, q: None)

    import hugin_meetings.speakers as speakers

    class NoModel:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(speakers, "PyannoteEmbedder", NoModel)
    from hugin_meetings import pipeline

    for c in found:
        (tmp_path / f"transcript-{c.session}.json").write_text("[]")
    monkeypatch.setattr(pipeline, "TRANSCRIPT_JSON_DIR", tmp_path)
    asked = voicedata.backfill()
    # The missing channel first (sys, most recent), then one mic; the older sys waits.
    assert [(s, q["label"]) for s, q in asked] == [("20261204-110159", "sys:Anders"), ("20261207-100257", "mic:Anders")]
