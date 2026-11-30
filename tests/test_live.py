"""The parts of live.py that need neither a model nor audio hardware."""

import json

import numpy as np

from hugin_meetings import live
from hugin_meetings.live import SAMPLE_RATE, NoteWriter, Segment, Segmenter


def _seconds(n: float) -> np.ndarray:
    return np.zeros(int(n * SAMPLE_RATE), dtype=np.float32)


def _vad(regions):
    """A VAD that reports speech at fixed session times, whatever the buffer."""
    state = {"segmenter": None}

    def run(buf):
        start = state["segmenter"].buf_start
        end = start + len(buf) / SAMPLE_RATE
        out = []
        for a, b in regions:
            if b <= start or a >= end:
                continue
            out.append({
                "start": int(round((max(a, start) - start) * SAMPLE_RATE)),
                "end": int(round((min(b, end) - start) * SAMPLE_RATE)),
            })
        return out

    return run, state


def _run(regions, total, final=True):
    vad, state = _vad(regions)
    segmenter = Segmenter("sys", vad)
    state["segmenter"] = segmenter
    out, t = [], 0.0
    while t < total:
        t += 0.5
        out += segmenter.feed(_seconds(0.5), t)
    if final:
        out += segmenter.feed(_seconds(0), t, final=True)
    return out, segmenter


def test_a_region_is_handed_on_once_silence_follows_it():
    out, _ = _run([(1.0, 2.2)], 4.0)
    assert [(round(s.start, 2), round(s.end, 2)) for s in out] == [(1.0, 2.2)]
    assert out[0].heard_at == 2.5
    assert len(out[0].audio) == int(1.2 * SAMPLE_RATE)


def test_a_region_that_reaches_the_end_of_the_buffer_waits():
    out, segmenter = _run([(1.0, 9.0)], 3.0, final=False)
    assert out == []
    assert segmenter.buf_start == 1.0  # trimmed to where the open region starts


def test_the_open_region_is_flushed_at_the_end():
    out, _ = _run([(1.0, 9.0)], 3.0)
    assert [(s.start, s.end) for s in out] == [(1.0, 3.0)]


def test_nothing_is_handed_on_twice_and_silence_does_not_pile_up():
    out, segmenter = _run([(1.0, 2.0), (2.6, 3.4), (20.0, 21.0)], 30.0)
    assert [(round(s.start, 1), round(s.end, 1)) for s in out] == [(1.0, 2.0), (2.6, 3.4), (20.0, 21.0)]
    assert len(segmenter.buf) == 0


def test_split_sentences():
    assert live.split_sentences("Ja. Det tror jag. vi får se") == ["Ja.", "Det tror jag. vi får se"]
    assert live.split_sentences("  ") == []


def _segment(channel, start, end):
    return Segment(channel, start, end, _seconds(0.1), end + 0.5)


def test_note_groups_lines_under_one_header_until_the_channel_changes(tmp_path):
    writer = NoteWriter(tmp_path / "n.md", tmp_path / "b.jsonl", "Live x")
    writer.add(_segment("sys", 0.0, 2.0), "Hej. Hur är det?")
    writer.add(_segment("sys", 2.5, 4.0), "Vi börjar.")
    writer.add(_segment("mic", 4.2, 5.0), "Ja.")
    writer.add(_segment("mic", 30.0, 31.0), "En sak till.")
    assert writer.add(_segment("mic", 31.0, 31.5), "") is None
    assert (tmp_path / "n.md").read_text() == (
        "# Live x\n"
        "\n**[00:00:00] sys**\n\nHej.\nHur är det?\nVi börjar.\n"
        "\n**[00:00:04] mic**\n\nJa.\n"
        "\n**[00:00:30] mic**\n\nEn sak till.\n"
    )
    blocks = live.read_blocks(tmp_path / "b.jsonl")
    assert [b["new_block"] for b in blocks] == [True, False, True, True]
    assert live.render_blocks(blocks[1:3]) == "**[00:00:00] sys**\n\nVi börjar.\n\n**[00:00:04] mic**\n\nJa."


def test_selection_gets_its_times_from_what_was_written(tmp_path):
    writer = NoteWriter(tmp_path / "n.md", tmp_path / "b.jsonl", "Live x")
    writer.add(_segment("sys", 61.0, 64.0), "Priset är hundra.")
    writer.add(_segment("sys", 64.5, 70.0), "Det gäller piloten.")
    writer.add(_segment("mic", 71.0, 72.0), "Okej.")
    lines = (tmp_path / "n.md").read_text().split("\n")
    blocks = live.read_blocks(tmp_path / "b.jsonl")
    first = lines.index("Det gäller piloten.")
    one = live.resolve_selection(lines, first, first, "gäller piloten", blocks)
    assert (one.start, one.end, one.channels) == (64.5, 70.0, ("sys",))
    both = live.resolve_selection(lines, first, lines.index("Okej."), "x", blocks)
    assert (both.start, both.end, both.channels) == (64.5, 72.0, ("sys", "mic"))


def test_an_edited_line_falls_back_on_its_header(tmp_path):
    writer = NoteWriter(tmp_path / "n.md", tmp_path / "b.jsonl", "Live x")
    writer.add(_segment("sys", 61.0, 64.0), "Priset är hundra.")
    lines = ["# Live x", "", "**[00:01:01] sys**", "", "Priset är 100 kronor."]
    found = live.resolve_selection(lines, 4, 4, "100", live.read_blocks(tmp_path / "b.jsonl"))
    assert (found.start, found.end) == (61.0, 61.0)
    assert live.resolve_selection(lines, 1, 1, "", []) is None


def test_times():
    assert live.format_time(3725.9) == "01:02:05"
    assert live.parse_time("1:30") == 90 and live.parse_time("0:01:30") == 90 and live.parse_time("45") == 45


def test_echo_canceller_leaves_the_mic_alone_without_an_echo():
    canceller = live.EchoCanceller()
    rng = np.random.default_rng(0)
    for tick in range(30):
        mic = rng.normal(0, 0.05, SAMPLE_RATE // 2).astype(np.float32)
        ref = rng.normal(0, 0.05, SAMPLE_RATE // 2).astype(np.float32)
        out = canceller.process(mic, ref, tick * 0.5)
        assert out is mic
    assert canceller.delay_ms is None


def test_echo_canceller_finds_the_delay_of_an_echo():
    canceller = live.EchoCanceller()
    rng = np.random.default_rng(1)
    ref_all = rng.normal(0, 0.1, SAMPLE_RATE * 20).astype(np.float32)
    delay = int(0.150 * SAMPLE_RATE)
    mic_all = 0.5 * np.concatenate([np.zeros(delay, np.float32), ref_all])[: len(ref_all)]
    half = SAMPLE_RATE // 2
    for tick in range(40):
        canceller.process(mic_all[tick * half:(tick + 1) * half], ref_all[tick * half:(tick + 1) * half], tick * 0.5)
        if canceller.delay_ms is not None:
            break
    assert canceller.delay_ms is not None and abs(canceller.delay_ms - 150) < 2


class _FakeReader:
    """A PartReader with its audio already decoded."""

    def __init__(self, seconds: float, level: float = 0.0):
        import threading

        samples = np.full(int(seconds * SAMPLE_RATE), int(level * 32767), dtype=np.int16)
        self.pcm = bytearray(samples.tobytes())
        self.done = threading.Event()
        self.done.set()
        self.error = None

    def available(self):
        return len(self.pcm)

    def take(self, size):
        data = bytes(self.pcm[:size])
        del self.pcm[:size]
        return data


class _Recorder:
    def __init__(self):
        self.fed, self.written = [], 0

    def feed(self, heard, position, ended=()):
        self.fed.append(({c: len(s) for c, s in heard.items()}, round(position, 3), tuple(ended)))
        return []

    def write(self, segments, clock=None):
        self.written += 1


def test_a_part_is_fed_in_step_and_its_shorter_track_padded():
    readers = {"mic": _FakeReader(1.2), "sys": _FakeReader(1.7)}
    sink = _Recorder()
    position = live._consume_part(readers, sink, 10.0, None, skip_until=0.0)
    half = SAMPLE_RATE // 2
    assert position == 11.7  # the longer track, as the batch lays parts out
    assert [f[0] for f in sink.fed] == [
        {"mic": half, "sys": half}, {"mic": half, "sys": half},
        {"mic": half, "sys": half}, {"mic": int(0.2 * SAMPLE_RATE), "sys": int(0.2 * SAMPLE_RATE)},
    ]
    assert [f[2] for f in sink.fed] == [(), (), (), ("mic", "sys")]


def test_what_an_earlier_run_wrote_is_not_fed_again():
    readers = {"mic": _FakeReader(3.0), "sys": _FakeReader(3.0)}
    sink = _Recorder()
    live._consume_part(readers, sink, 0.0, None, skip_until=2.0)
    assert [f[1] for f in sink.fed] == [2.5, 3.0]


def test_the_part_to_read_is_waited_for_while_the_session_records(tmp_path):
    paths = {c: (tmp_path / f"rec-{c}.opus", tmp_path / f"arch-{c}.opus") for c in ("mic", "sys")}
    assert live._wait_for_part(paths, lambda: False) == {}
    paths["sys"][1].write_bytes(b"x")
    assert set(live._wait_for_part(paths, lambda: False)) == {"sys"}
    looks = iter([True, True, True])

    def recording():
        paths["mic"][0].write_bytes(b"x")  # the other track turns up while we wait
        return next(looks)

    assert set(live._wait_for_part(paths, recording)) == {"mic", "sys"}


def test_a_resumed_note_carries_on_under_its_last_header(tmp_path):
    note, log = tmp_path / "n.md", tmp_path / "b.jsonl"
    first = NoteWriter(note, log, "Live x")
    first.add(_segment("sys", 0.0, 2.0), "Hej.")
    note.write_text(note.read_text() + "en rad jag skrev själv")  # edited, and no newline last
    second = NoteWriter(note, log, "Live x", resume=True)
    second.add(_segment("sys", 2.5, 4.0), "Vi börjar.")
    assert note.read_text() == "# Live x\n\n**[00:00:00] sys**\n\nHej.\nen rad jag skrev själv\nVi börjar.\n"
    assert len(live.read_blocks(log)) == 2
