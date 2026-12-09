from __future__ import annotations

from pathlib import Path

import pytest

from hugin_meetings import shots, tabnames, tabs
from hugin_meetings.tabnames import PartClock

SESSION = "20261209-100545"
TAB = "20261209-100404-abc-defg-hij"
# Two parts: the first 600 s from epoch 1000, the second from epoch 2000
# (a pause of 400 s between them), 300 s long.
CLOCKS = [PartClock(0.0, 1000.0), PartClock(600.0, 2000.0)]


def test_meeting_time_follows_the_parts_and_skips_the_pause():
    assert shots.meeting_time(1000.0, CLOCKS, 900.0) == 0.0
    assert shots.meeting_time(1599.0, CLOCKS, 900.0) == 599.0
    assert shots.meeting_time(1700.0, CLOCKS, 900.0) is None  # paused
    assert shots.meeting_time(2010.0, CLOCKS, 900.0) == 610.0
    assert shots.meeting_time(999.0, CLOCKS, 900.0) is None  # before the recording
    assert shots.meeting_time(2400.0, CLOCKS, 900.0) is None  # after it


@pytest.fixture
def setup(tmp_path, monkeypatch):
    debug = tmp_path / "debug"
    folder = debug / TAB / "shots"
    folder.mkdir(parents=True)
    for ms in (1_000_500, 2_154_000, 1_800_000, 2_010_000):
        (folder / f"{ms}.jpg").write_bytes(b"jpeg")
    (folder / "2154000-1.jpg").write_bytes(b"jpeg")  # same millisecond, second frame
    (folder / "notes.txt").write_text("not a shot")
    monkeypatch.setenv("HUGIN_SHOTS_DIR", str(tmp_path / "shots"))
    monkeypatch.setattr(tabnames, "part_clocks", lambda s: CLOCKS)
    monkeypatch.setattr(tabnames, "recording_span", lambda s, c: (1000.0, 1900.0))
    monkeypatch.setattr(tabs, "find_timelines", lambda start, end: [Path(f"/x/{TAB}.jsonl")])
    return debug


def test_export_names_frames_by_meeting_time(setup):
    target, count = shots.export_session(SESSION, debug_dir=setup)
    names = sorted(p.name for p in target.iterdir())
    # 1_800_000 ms falls in the pause and is left out.
    assert count == 4
    assert names == ["00-00-00.jpg", "00-10-10.jpg", "00-12-34.jpg", "00-12-34_2.jpg", "index.md"]
    index = (target / "index.md").read_text()
    assert "- [00:12:34] 00-12-34.jpg  (tab 20261209-100404-abc-defg-hij)" in index


def test_a_second_export_leaves_no_stale_frames(setup):
    target, _ = shots.export_session(SESSION, debug_dir=setup)
    (target / "99-99-99.jpg").write_bytes(b"old")
    shots.export_session(SESSION, debug_dir=setup)
    assert not (target / "99-99-99.jpg").exists()


def test_the_summary_links_the_frames_once(setup, tmp_path):
    shots.export_session(SESSION, debug_dir=setup)
    line = shots.summary_link_line(SESSION, "sv")
    assert line.startswith("Skärmbilder (4): file://")
    assert line.endswith(f"/shots/{SESSION}/")
    summary = tmp_path / "summary.md"
    summary.write_text("## Mötessammanfattning\n\nText.\n")
    assert shots.add_link_to_summary(summary, line)
    assert not shots.add_link_to_summary(summary, line)
    assert summary.read_text().count("Skärmbilder") == 1


def test_no_frames_no_link_and_no_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HUGIN_SHOTS_DIR", str(tmp_path / "shots"))
    monkeypatch.setattr(tabnames, "part_clocks", lambda s: CLOCKS)
    monkeypatch.setattr(tabnames, "recording_span", lambda s, c: (1000.0, 1900.0))
    monkeypatch.setattr(tabs, "find_timelines", lambda start, end: [])
    assert shots.export_session(SESSION, debug_dir=tmp_path) is None
    assert shots.summary_link_line(SESSION, "en") is None
    assert not (tmp_path / "shots" / SESSION).exists()


def test_deleting_the_meeting_takes_its_frames(setup):
    from hugin_meetings import pipeline

    target, _ = shots.export_session(SESSION, debug_dir=setup)
    rec = pipeline.MeetingStatus(
        timestamp=SESSION, mic_parts=(), sys_parts=(), transcript_json=None, transcript_md=None,
        summary_md=None, calendar_fields={}, anonymous_speakers=[],
    )
    paths = pipeline.meeting_artifact_paths(rec)
    assert target / "index.md" in paths and target / "00-00-00.jpg" in paths
    pipeline.delete_meeting_entry(rec)
    assert not target.exists()
    assert (setup / TAB / "shots" / "1000500.jpg").exists()  # the source stays
