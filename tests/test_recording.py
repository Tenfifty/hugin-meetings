from __future__ import annotations

import json

import pytest

from hugin_meetings import recording


def make_track(tmp_path, name="mic-20260424-101112-p01.opus"):
    track = recording.RecordingTrack(
        "mic", "", audio_dir=tmp_path / "archive" / "raw", recording_dir=tmp_path / "recording"
    )
    track.current_file = tmp_path / "recording" / name
    track.current_file.parent.mkdir(parents=True)
    track.current_file.write_bytes(b"opus")
    return track


def test_a_part_is_written_outside_the_archive() -> None:
    path = recording.recording_part_path(recording.RECORDING_DIR, "sys", "20260424-101112", 3)
    assert path == recording.RECORDING_DIR / "sys-20260424-101112-p03.opus"


def test_ffmpeg_keeps_its_banner_and_progress_out_of_the_log(tmp_path) -> None:
    command = recording.build_ffmpeg_recording_command(
        source="mic-source", output_path=tmp_path / "out.opus"
    )
    assert {"-hide_banner", "-nostats"} <= set(command)
    assert "-loglevel" not in command
    assert command[-1] == str(tmp_path / "out.opus")


def test_ffmpeg_writes_the_part_to_disk_as_it_records(tmp_path) -> None:
    # live.py follows the part while it is written, and a crash should cost
    # seconds of a meeting, not minutes.
    command = recording.build_ffmpeg_recording_command(
        source="mic-source", output_path=tmp_path / "out.opus"
    )
    flag = command.index("-flush_packets")
    assert command[flag + 1] == "1"
    assert flag > command.index("-i")  # an output option
    page = command.index("-page_duration")
    assert command[page + 1] == "200000" and page > command.index("-i")


def test_a_stopped_part_moves_into_the_archive(tmp_path) -> None:
    track = make_track(tmp_path)

    track.stop_segment()

    archived = tmp_path / "archive" / "raw" / "2026" / "mic-20260424-101112-p01.opus"
    assert archived.read_bytes() == b"opus"
    assert list((tmp_path / "recording").iterdir()) == []
    assert track.current_file == archived


def test_an_archived_part_is_never_replaced(tmp_path, caplog) -> None:
    track = make_track(tmp_path)
    existing = tmp_path / "archive" / "raw" / "2026" / "mic-20260424-101112-p01.opus"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"first")

    with pytest.raises(FileExistsError):
        recording.archive_part(track.current_file, track.audio_dir)
    # stop_segment must not raise, or a rotation would stop the recording.
    track.stop_segment()

    assert existing.read_bytes() == b"first"
    assert track.current_file.exists()
    # The failure is logged, not swallowed.
    assert any(r.levelname == "ERROR" and r.exc_info for r in caplog.records)


def test_leftover_parts_are_what_the_recording_dir_holds(tmp_path) -> None:
    assert recording.leftover_parts(tmp_path / "missing") == []
    track = make_track(tmp_path)
    (tmp_path / "recording" / "20260424-101112.lock").touch()
    assert recording.leftover_parts(tmp_path / "recording") == [track.current_file]


# Two tracks log into one file; this is the start of a real one (2026-12-09).
RECORDER_LOG = """\
2026-12-09 11:05:45,211 INFO Starting mic recording from mic-src: /rec/mic-20261209-110545-p01.opus

--- ffmpeg mic 20261209-110545 p01 2026-12-09T11:05:45 ---
[aist#0:0/pcm_s16le @ 0x55a5673cac00] Guessed Channel Layout: stereo
Input #0, pulse, from 'mic-src':
  Duration: N/A, start: 1796810745.259290, bitrate: 1536 kb/s
  Stream #0:0: Audio: pcm_s16le, 48000 Hz, stereo, s16, 1536 kb/s, start 1796810745.259290
2026-12-09 11:05:45,412 INFO Starting sys recording from sys-src: /rec/sys-20261209-110545-p01.opus

--- ffmpeg sys 20261209-110545 p01 2026-12-09T11:05:45 ---
Input #0, pulse, from 'sys-src':
  Duration: N/A, start: 1796810745.456986, bitrate: 1536 kb/s
"""
MIC_HEADER = "--- ffmpeg mic 20261209-110545 p01 2026-12-09T11:05:45 ---"
SYS_HEADER = "--- ffmpeg sys 20261209-110545 p01 2026-12-09T11:05:45 ---"


def test_each_part_start_is_read_from_its_own_ffmpeg_input() -> None:
    assert recording.ffmpeg_input_start(RECORDER_LOG, MIC_HEADER, "mic-src") == 1796810745.259290
    assert recording.ffmpeg_input_start(RECORDER_LOG, SYS_HEADER, "sys-src") == 1796810745.456986
    # The sys header comes after the mic input; the mic source is not under it.
    assert recording.ffmpeg_input_start(RECORDER_LOG, SYS_HEADER, "mic-src") is None
    assert recording.ffmpeg_input_start(RECORDER_LOG, "--- ffmpeg mic 2099", "mic-src") is None


def test_a_stopped_part_keeps_its_exact_start_beside_it(tmp_path) -> None:
    track = make_track(tmp_path, "mic-20261209-110545-p01.opus")
    track.source = "mic-src"
    track.log_path = tmp_path / "recorder.log"
    track.log_path.write_text(RECORDER_LOG)
    track._log_header = MIC_HEADER

    track.stop_segment()

    sidecar = tmp_path / "archive" / "raw" / "2026" / "mic-20261209-110545-p01.start.json"
    assert json.loads(sidecar.read_text())["start_epoch"] == 1796810745.259290
    assert track._log_header is None


def test_a_missing_start_is_logged_and_the_part_still_archived(tmp_path, caplog) -> None:
    track = make_track(tmp_path, "mic-20261209-110545-p01.opus")
    track.source = "other-src"
    track.log_path = tmp_path / "recorder.log"
    track.log_path.write_text(RECORDER_LOG)
    track._log_header = MIC_HEADER

    track.stop_segment()

    archived = tmp_path / "archive" / "raw" / "2026"
    assert sorted(p.name for p in archived.iterdir()) == ["mic-20261209-110545-p01.opus"]
    assert any(r.levelname == "WARNING" and "No input start" in r.getMessage() for r in caplog.records)
