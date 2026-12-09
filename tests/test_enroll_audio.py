from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import soundfile as sf

from hugin_meetings import echo, pipeline, speakers

SR = echo.SR


def write(path, value, seconds=2):
    sf.write(path, np.full(seconds * SR, value, np.float32), SR, subtype="PCM_16", format="WAV")
    return path


def test_enrollment_hears_the_mic_as_transcription_does(tmp_path, monkeypatch):
    """Part 1 had an echo (cancelled), part 2 did not (headphones): one WAV, raw length kept."""
    raw = tmp_path / "raw"
    raw.mkdir()
    mic = [write(raw / "mic-20261209-110545-p01.opus", 0.5), write(raw / "mic-20261209-110545-p02.opus", 0.25)]
    sys_ = [write(raw / "sys-20261209-110545-p01.opus", 0.1), write(raw / "sys-20261209-110545-p02.opus", 0.1)]
    monkeypatch.setattr(pipeline, "raw_audio_session",
                        lambda s: SimpleNamespace(mic_parts=mic, sys_parts=sys_))
    calls = []

    def fake_cancel(mic_part, sys_part, out):
        calls.append((mic_part.name, sys_part.name))
        if "p02" in mic_part.name:
            return None
        write(out, 0.125)
        return echo.EchoReport(250.0, 3, 3, 0.3)

    monkeypatch.setattr(echo, "cancel_echo", fake_cancel)
    from hugin_meetings import transcribe

    monkeypatch.setattr(transcribe, "is_silent", lambda path: False)
    out = speakers.session_audio_path("20261209-110545", "mic", tmp_path)
    assert calls == [("mic-20261209-110545-p01.opus", "sys-20261209-110545-p01.opus"),
                     ("mic-20261209-110545-p02.opus", "sys-20261209-110545-p02.opus")]
    pcm = echo.load_pcm(out)
    assert len(pcm) == 4 * SR
    assert abs(pcm[SR] - 0.125) < 1e-3 and abs(pcm[3 * SR] - 0.25) < 1e-3


def test_sys_is_never_echo_cancelled(tmp_path, monkeypatch):
    sys_ = [write(tmp_path / "sys-20261209-110545-p01.wav", 0.1)]
    monkeypatch.setattr(pipeline, "raw_audio_session", lambda s: SimpleNamespace(mic_parts=[], sys_parts=sys_))
    monkeypatch.setattr(echo, "cancel_echo", lambda *a: (_ for _ in ()).throw(AssertionError("called")))
    assert speakers.session_audio_path("20261209-110545", "sys", tmp_path) == sys_[0]


def test_a_silent_sys_part_leaves_the_mic_raw_as_transcription_does(tmp_path, monkeypatch):
    from hugin_meetings import transcribe

    mic = [write(tmp_path / "mic-20261203-100015-p01.opus", 0.5)]
    sys_ = [write(tmp_path / "sys-20261203-100015-p01.opus", 0.0)]
    monkeypatch.setattr(pipeline, "raw_audio_session", lambda s: SimpleNamespace(mic_parts=mic, sys_parts=sys_))
    monkeypatch.setattr(transcribe, "is_silent", lambda path: True)
    monkeypatch.setattr(echo, "cancel_echo", lambda *a: (_ for _ in ()).throw(AssertionError("called")))
    assert speakers.session_audio_path("20261203-100015", "mic", tmp_path) == mic[0]
