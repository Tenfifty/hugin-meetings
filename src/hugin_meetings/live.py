"""Live transcript while a meeting is going on. Prototype.

Each channel is cut at pauses and every utterance is transcribed once, so what
is written is final: no sliding window and no agreement between passes. That
costs a few seconds of delay (the pause that closes an utterance, plus the
tick), which is fine for a transcript that is read and marked, not captioned.

    audio (16 kHz PCM per channel)
      -> Segmenter   Silero VAD over the open buffer on every tick; a speech
                     region followed by silence is closed and handed on
      -> Recognizer  one ASR call per closed region
      -> NoteWriter  appends to a markdown note and to blocks.jsonl

The note is plain markdown in the batch transcripts' format, so it can be open
in Obsidian while it grows. A plain append keeps an editor selection intact
(tried 2026-11-29). ``blocks.jsonl`` is the record of what was written, with
times, and is what ``new`` and ``selection`` read.

``run`` follows the parts the recorder is writing. It has no audio tap of its
own: the recorder flushes each second to disk (``-flush_packets`` in
``recording.py``), and a part is decoded while it grows. So it can be started
at any point in a meeting and catches up from the first second, it hears
exactly what the batch pipeline will, and a change of audio device is just the
next part. It is the one reader of parts in ``recording_dir``, and it only
reads. ``replay`` plays an archived session back at a chosen speed.

Parts are laid on the session timeline as the batch does it: each starts where
the longer track of the one before ended.

On a call through the speakers the mic hears the far end too. ``EchoCanceller``
is ``echo.py`` as a stream: it measures the delay once sys has played for a
while and from then on runs the mic through AEC3. What the mic picked up
before that is transcribed twice.

The echo delay belongs to one pair of recorder processes, so it is measured
again for every part.

The model follows the language. Swedish is recognised by a model trained for
it and every other language by the multilingual model it was made from, and
which of them a meeting is in is not known when it starts: it often opens in
one language and changes when a guest joins. ``LanguageFollower`` listens to
the last stretch of speech every few utterances and changes model when the
language has changed.

What a person marks goes to the archive (``marks.py``), and a task also to
their inbox, at once. The note and the run's state are working material:
``transcribe.py`` removes them when the transcript of record is written.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

SAMPLE_RATE = 16000
CHUNK_S = 0.5
# The VAD ends a region after MIN_SILENCE_MS of silence. One that is still
# open ends exactly at the end of the buffer, which is how the two are told
# apart; the margin only absorbs rounding.
CLOSE_MARGIN_S = 0.05
MIN_SILENCE_MS = 400
SPEECH_PAD_MS = 200
MIN_SPEECH_MS = 200
# The VAD splits a longer region at its last short silence, or hard. This is
# the longest anyone waits for the first words of an unbroken stretch.
# Measured on one 26-minute Swedish meeting (2026-11-29), delay from a word
# being said to its line being written, median / p90, and words in common
# with the batch transcript on sys:
#   12 s, 500 ms: 6.7 / 12.1 s, 82 %
#    6 s, 400 ms: 5.1 /  6.3 s, 81 %
#    5 s, 300 ms: 4.1 /  5.3 s, 80 %
MAX_SPEECH_S = 6.0
# Audio kept ahead of the next region when the buffer holds no open one.
TAIL_S = 0.5
# A new header when the channel changes, after this long a pause, or when the
# block has run this long (a header is what a selection is anchored to).
BLOCK_GAP_S = 3.0
BLOCK_MAX_S = 45.0

# The model for each language. Pianissimo is Parakeet TDT 0.6B v3 trained on
# Swedish; every other language gets the model it was made from, which knows
# 25 European ones. Pianissimo still writes English, but worse: on one English
# meeting of 35 minutes (2026-11-30) it shared 88 % of the batch transcript's
# words on sys and the multilingual model 96 %. Override or extend with
# ``meetings.live_models: {<lang>: <model>}`` and ``meetings.live_model``.
DEFAULT_LIVE_MODELS = {"sv": "KlangAI/pianissimo-sv"}
DEFAULT_MODEL = "nvidia/parakeet-tdt-0.6b-v3"
# The language is asked for again after this much new speech, over the last
# window of it, and the model changes when this many answers in a row name
# another language than the one in use. So a change of language shows after
# some 20 to 30 seconds of speech, and one stray sentence changes nothing.
PROBE_EVERY_S = 10.0
PROBE_WINDOW_S = 20.0
PROBE_AGREE = 2
CHANNELS = ("mic", "sys")
HEADER_RE = re.compile(r"^\*\*\[(\d\d):(\d\d):(\d\d)\] (\w+)\*\*\s*$")
MARK_KINDS = ("important", "comment", "todo", "research")


# --------------------------------------------------------------------- times


def format_time(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def parse_time(text: str) -> float:
    """``90``, ``1:30`` or ``0:01:30`` as seconds."""
    seconds = 0.0
    for part in text.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


# ----------------------------------------------------------------- segmenter


@dataclass(frozen=True)
class Segment:
    channel: str
    start: float
    end: float
    audio: np.ndarray
    # Session time at which the region was known to be closed.
    heard_at: float


VadFn = Callable[[np.ndarray], list[dict]]


def silero_vad(max_speech_s: float = MAX_SPEECH_S, min_silence_ms: int = MIN_SILENCE_MS) -> VadFn:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=min(SPEECH_PAD_MS, min_silence_ms // 2),
        min_speech_duration_ms=MIN_SPEECH_MS,
        max_speech_duration_s=max_speech_s,
    )
    return lambda audio: get_speech_timestamps(audio, options)


class Segmenter:
    """Cuts one channel's stream into closed speech regions.

    The VAD is run over the whole open buffer on every tick. The buffer is
    trimmed to the start of the open region, so it stays within MAX_SPEECH_S
    plus a tick and the repeated work is small.
    """

    def __init__(self, channel: str, vad: VadFn, start: float = 0.0):
        self.channel = channel
        self.vad = vad
        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = start

    def feed(self, samples: np.ndarray, now: float, final: bool = False) -> list[Segment]:
        if len(samples):
            if not len(self.buf):
                # ``now`` is where the stream stands after these samples.
                self.buf_start = now - len(samples) / SAMPLE_RATE
            self.buf = np.concatenate([self.buf, samples])
        if not len(self.buf):
            return []
        limit = len(self.buf) - int(CLOSE_MARGIN_S * SAMPLE_RATE)
        closed: list[Segment] = []
        consumed = 0
        open_from: int | None = None
        for region in self.vad(self.buf):
            start, end = int(region["start"]), int(region["end"])
            if not final and end > limit:
                open_from = start
                break
            closed.append(
                Segment(
                    self.channel,
                    self.buf_start + start / SAMPLE_RATE,
                    self.buf_start + end / SAMPLE_RATE,
                    self.buf[start:end].copy(),
                    now,
                )
            )
            consumed = end
        if final:
            keep = len(self.buf)
        elif open_from is not None:
            keep = max(consumed, open_from)
        else:
            keep = max(consumed, len(self.buf) - int(TAIL_S * SAMPLE_RATE))
        self.buf = self.buf[keep:]
        self.buf_start += keep / SAMPLE_RATE
        return closed


# --------------------------------------------------------------------- echo


class EchoCanceller:
    """``echo.py`` for a stream: sys cancelled out of the mic, chunk by chunk.

    The echo trails its reference by a delay that is constant within a
    session. Until it is known the mic passes through as it is. It is taken
    from GCC-PHAT over the last ``WINDOW_S`` whenever sys has been playing,
    and trusted once ``AGREE`` measurements in a row fall within ``SPREAD_MS``.
    No confident peak ever (headphones) means the mic is never touched.
    """

    WINDOW_S = 8.0
    EVERY_S = 1.0
    AGREE = 3
    SPREAD_MS = 3.0
    HISTORY_S = 10.0

    def __init__(self):
        self.mic = np.zeros(0, dtype=np.float32)
        self.ref = np.zeros(0, dtype=np.float32)
        self.delay_ms: float | None = None
        self.locked_at: float | None = None
        # Measurements made while sys was playing that did not end in a delay.
        self.misses = 0
        self._lags: list[float] = []
        self._since = 0.0
        self._apm = None

    def process(self, mic: np.ndarray, ref: np.ndarray, now: float) -> np.ndarray:
        from . import echo

        if len(ref) < len(mic):
            ref = np.concatenate([ref, np.zeros(len(mic) - len(ref), dtype=np.float32)])
        keep = int(self.HISTORY_S * SAMPLE_RATE)
        self.mic = np.concatenate([self.mic, mic])[-keep:]
        self.ref = np.concatenate([self.ref, ref[: len(mic)]])[-keep:]
        if self.delay_ms is None:
            self._since += len(mic) / SAMPLE_RATE
            if self._since >= self.EVERY_S:
                self._since = 0.0
                self._measure(echo, now)
            return mic
        return self._cancel(echo, mic)

    def _measure(self, echo, now: float) -> None:
        window = int(self.WINDOW_S * SAMPLE_RATE)
        if len(self.ref) < window:
            return
        ref = self.ref[-window:]
        if np.sqrt(np.mean(ref**2)) < echo.MIN_REF_RMS:
            return
        lag, peak = echo._gcc_phat(self.mic[-window:], ref, int(echo.MAX_DELAY_S * SAMPLE_RATE))
        self.misses += 1
        if peak < echo.MIN_PEAK or lag < 0:
            self._lags.clear()
            return
        self._lags.append(lag / SAMPLE_RATE * 1000)
        recent = self._lags[-self.AGREE:]
        if len(recent) == self.AGREE and max(recent) - min(recent) <= self.SPREAD_MS:
            from livekit import rtc

            self.delay_ms = float(np.median(recent))
            self.locked_at = now
            self._apm = rtc.AudioProcessingModule(echo_cancellation=True, high_pass_filter=True)

    def _cancel(self, echo, mic: np.ndarray) -> np.ndarray:
        from livekit import rtc

        shift = max(0, int(round((self.delay_ms - echo.LEAD_MS) / 1000 * SAMPLE_RATE)))
        end = len(self.ref) - shift
        ref = self.ref[max(0, end - len(mic)):end]
        if len(ref) < len(mic):
            ref = np.concatenate([np.zeros(len(mic) - len(ref), dtype=np.float32), ref])
        m16 = (np.clip(mic, -1, 1) * 32767).astype(np.int16)
        r16 = (np.clip(ref, -1, 1) * 32767).astype(np.int16)
        out = m16.copy()
        frame_len = echo.FRAME
        for i in range(0, len(m16) - frame_len + 1, frame_len):
            self._apm.process_reverse_stream(
                rtc.AudioFrame(r16[i:i + frame_len].tobytes(), SAMPLE_RATE, 1, frame_len)
            )
            frame = rtc.AudioFrame(m16[i:i + frame_len].tobytes(), SAMPLE_RATE, 1, frame_len)
            self._apm.process_stream(frame)
            out[i:i + frame_len] = np.frombuffer(bytes(frame.data), dtype=np.int16)
        return out.astype(np.float32) / 32768.0


# ---------------------------------------------------------------- recognizer


def live_model_for(language: str, cfg) -> str:
    meetings = cfg.raw.get("meetings", {}) or {}
    models = {**DEFAULT_LIVE_MODELS, **(meetings.get("live_models") or {})}
    return models.get(language, meetings.get("live_model", DEFAULT_MODEL))


Detector = Callable[[np.ndarray], tuple[str, float]]


def whisper_language_detector(device: str = "cpu") -> tuple[Detector, tuple[str, ...], float]:
    """The batch pipeline's language probe (``langid.py``) for one stretch of speech.

    Returns the detector, the languages that count and the probability an
    answer needs. A small Whisper, since the question is much easier than
    recognition, on the device the recogniser runs on.

    The answer is asked for with numpy's BLAS pool held to one thread.
    Whisper's mel filter is a small matrix product, and left alone the pool
    wakes every core for it and keeps them spinning afterwards: one answer
    then cost a whole CPU second, against 0.03 with the limit, on the
    graphics card (2026-11-30). On the CPU it is 1.1 seconds with the limit.
    """
    from faster_whisper import WhisperModel
    from threadpoolctl import threadpool_limits

    from . import langid

    settings = langid._settings()
    if device == "cuda":
        model = WhisperModel(settings["model"], device="cuda", compute_type="float16")
    else:
        model = WhisperModel(settings["model"], device="cpu", compute_type=settings["compute_type"], cpu_threads=2)

    def detect(audio: np.ndarray) -> tuple[str, float]:
        with threadpool_limits(limits=1, user_api="blas"):
            language, probability, _ = model.detect_language(
                audio[: model.feature_extractor.n_samples], vad_filter=False, language_detection_segments=1
            )
        return language, probability

    return detect, settings["languages"], settings["threshold"]


class LanguageFollower:
    """Which language the meeting is in now, from the speech that was just heard.

    Both channels feed it: they carry one conversation. An answer outside the
    languages meetings are held in, or a weak one, is the probe being
    confused and is not counted.
    """

    def __init__(self, detect: Detector, language: str, languages: Iterable[str], threshold: float = 0.5):
        self.detect = detect
        self.language = language
        self.languages = tuple(languages)
        self.threshold = threshold
        self.recent: deque[np.ndarray] = deque()
        self.held = 0
        self.fresh = 0
        self.answers: list[str] = []

    def heard(self, audio: np.ndarray) -> str | None:
        """Take one utterance. Returns a language when the meeting has changed to it."""
        self.recent.append(audio)
        self.held += len(audio)
        self.fresh += len(audio)
        window = int(PROBE_WINDOW_S * SAMPLE_RATE)
        while self.held - len(self.recent[0]) >= window:
            self.held -= len(self.recent.popleft())
        if self.fresh < PROBE_EVERY_S * SAMPLE_RATE:
            return None
        self.fresh = 0
        language, probability = self.detect(np.concatenate(self.recent)[-window:])
        if language not in self.languages or probability < self.threshold:
            return None
        self.answers = (self.answers + [language])[-PROBE_AGREE:]
        if language != self.language and self.answers == [language] * PROBE_AGREE:
            self.language = language
            return language
        return None


class Recognizer:
    """One NeMo ASR model, kept loaded until the language changes."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "auto"):
        self.name = model_name
        import logging

        import torch
        from nemo.collections.asr.models import ASRModel
        from nemo.utils import logging as nemo_logging

        nemo_logging.setLevel(logging.ERROR)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.torch = torch
        self.model = ASRModel.from_pretrained(
            model_name=model_name, map_location=torch.device(device)
        ).eval()

    def transcribe(self, audio: np.ndarray) -> str:
        # The encoder subsamples by 8 and wants a few frames to work with.
        short = SAMPLE_RATE // 2 - len(audio)
        if short > 0:
            audio = np.concatenate([audio, np.zeros(short, dtype=np.float32)])
        with self.torch.inference_mode():
            hypotheses = self.model.transcribe(
                audio=[audio], batch_size=1, return_hypotheses=True, verbose=False
            )
        return (hypotheses[0].text or "").strip()

    def close(self) -> None:
        """Give the memory back before another model is loaded."""
        import gc

        self.model = None
        gc.collect()
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


# ----------------------------------------------------------------- the note


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÅÄÖÉ0-9\"“])")


def split_sentences(text: str) -> list[str]:
    return [line.strip() for line in _SENTENCE_END.split(text.strip()) if line.strip()]


class NoteWriter:
    """Appends to the note and to ``blocks.jsonl``, and nothing else.

    Lines go under the last header for as long as the same channel keeps
    talking, so a short pause does not start a new block.
    """

    def __init__(self, note: Path, log: Path, title: str, preamble: str = "", resume: bool = False):
        self.note = note
        self.log = log
        note.parent.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        self.channel: str | None = None
        self.last_end = 0.0
        self.block_start = 0.0
        earlier = read_blocks(log) if resume and note.exists() else []
        if earlier:
            # Carry on under the last header. The note may have been edited, so
            # only make sure the next line starts on a line of its own.
            last = earlier[-1]
            self.channel, self.last_end, self.block_start = last["channel"], last["end"], last["block_start"]
            if not note.read_bytes().endswith(b"\n"):
                with note.open("a", encoding="utf-8") as handle:
                    handle.write("\n")
            return
        head = f"# {title}\n"
        if preamble:
            head += f"\n{preamble}\n"
        note.write_text(head, encoding="utf-8")
        log.write_text("", encoding="utf-8")

    def add(self, segment: Segment, text: str, timing: dict | None = None) -> dict | None:
        lines = split_sentences(text)
        if not lines:
            return None
        new_block = (
            segment.channel != self.channel
            or segment.start - self.last_end > BLOCK_GAP_S
            or segment.start - self.block_start > BLOCK_MAX_S
        )
        out = ""
        if new_block:
            self.block_start = segment.start
            out += f"\n**[{format_time(segment.start)}] {segment.channel}**\n\n"
        out += "".join(line + "\n" for line in lines)
        with self.note.open("a", encoding="utf-8") as handle:
            handle.write(out)
        self.channel = segment.channel
        self.last_end = segment.end
        entry = {
            "channel": segment.channel,
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "block_start": round(self.block_start, 2),
            "new_block": new_block,
            "lines": lines,
        }
        entry.update(timing or {})
        with self.log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry


def read_blocks(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def render_blocks(entries: Iterable[dict]) -> str:
    """Entries in the note's own format. The first one always gets a header."""
    out: list[str] = []
    first = True
    for entry in entries:
        if first or entry["new_block"]:
            if out:
                out.append("")
            out.append(f"**[{format_time(entry['block_start'])}] {entry['channel']}**")
            out.append("")
        out.extend(entry["lines"])
        first = False
    return "\n".join(out)


# ------------------------------------------------------------ the selection


@dataclass(frozen=True)
class Selection:
    start: float
    end: float
    channels: tuple[str, ...]
    first_line: int
    last_line: int
    text: str


def resolve_selection(
    note_lines: list[str], first: int, last: int, text: str, blocks: list[dict]
) -> Selection | None:
    """The time range of note lines ``first``..``last`` (0-based, inclusive).

    Lines are matched to what was written by their text, nearest in time to
    the header they stand under, so the answer survives edits elsewhere in the
    note. A line that was changed falls back on its header's time.
    """
    last = min(last, len(note_lines) - 1)
    if first > last or not text.strip():
        return None
    by_text: dict[str, list[dict]] = {}
    for entry in blocks:
        for line in entry["lines"]:
            by_text.setdefault(line, []).append(entry)

    header: tuple[float, str] | None = None
    for index in range(first, -1, -1):
        match = HEADER_RE.match(note_lines[index])
        if match:
            header = (parse_time(":".join(match.group(1, 2, 3))), match.group(4))
            break

    starts: list[float] = []
    ends: list[float] = []
    channels: list[str] = []
    for index in range(first, last + 1):
        line = note_lines[index].strip()
        match = HEADER_RE.match(line)
        if match:
            header = (parse_time(":".join(match.group(1, 2, 3))), match.group(4))
            continue
        if not line or header is None:
            continue
        candidates = by_text.get(line)
        if candidates:
            entry = min(candidates, key=lambda e: abs(e["block_start"] - header[0]))
            starts.append(entry["start"])
            ends.append(entry["end"])
            channel = entry["channel"]
        else:
            starts.append(header[0])
            ends.append(header[0])
            channel = header[1]
        if channel not in channels:
            channels.append(channel)
    if not starts:
        return None
    return Selection(min(starts), max(ends), tuple(channels), first, last, text)


_SELECTION_JS = """(()=>{const want=%s;const base=app.vault.adapter.basePath;
const leaf=app.workspace.getLeavesOfType("markdown").find(l=>l.view&&l.view.file&&(base+"/"+l.view.file.path)===want);
if(!leaf)return JSON.stringify({open:false});
const e=leaf.view.editor;
return JSON.stringify({open:true,mode:leaf.view.getMode(),text:e.getSelection(),from:e.getCursor("from").line,to:e.getCursor("to").line,toCh:e.getCursor("to").ch});})()"""


class ObsidianError(RuntimeError):
    pass


def obsidian_selection(note: Path) -> dict:
    """What is selected in ``note`` in the running Obsidian."""
    binary = shutil.which("obsidian")
    if not binary:
        raise ObsidianError("the obsidian CLI is not on PATH")
    code = _SELECTION_JS % json.dumps(str(note))
    result = subprocess.run(
        [binary, "eval", f"code={code}"], capture_output=True, text=True, timeout=15
    )
    out = result.stdout.strip()
    if result.returncode != 0 or "=>" not in out:
        raise ObsidianError((result.stderr or out or "no answer from Obsidian").strip())
    value = out.split("=>", 1)[1].strip()
    data = json.loads(value)
    return json.loads(data) if isinstance(data, str) else data


def current_selection(state: "LiveState") -> tuple[Selection | None, str]:
    """The selection in the live note, and a sentence for when there is none."""
    note = state.note
    data = obsidian_selection(note)
    if not data.get("open"):
        return None, f"The live note is not open in Obsidian: {note}"
    text = data.get("text") or ""
    if not text.strip():
        hint = " (the note is in reading view; select in the editor)" if data.get("mode") == "preview" else ""
        return None, f"Nothing is selected in {note.name}{hint}."
    last = data["to"]
    # A selection that ends at the start of a line does not include that line.
    if data.get("toCh") == 0 and last > data["from"]:
        last -= 1
    lines = note.read_text(encoding="utf-8").split("\n")
    selection = resolve_selection(lines, data["from"], last, text, read_blocks(state.blocks))
    if selection is None:
        return None, f"The selection in {note.name} holds no transcript lines."
    return selection, ""


def describe_selection(selection: Selection) -> str:
    return (
        f"Selection {format_time(selection.start)}–{format_time(selection.end)} "
        f"({', '.join(selection.channels)}), note lines {selection.first_line + 1}–{selection.last_line + 1}:\n"
        f"{selection.text.strip()}"
    )


# -------------------------------------------------------------------- state


@dataclass(frozen=True)
class LiveState:
    """Where one live run keeps its files."""

    name: str
    directory: Path
    note: Path

    @property
    def blocks(self) -> Path:
        return self.directory / "blocks.jsonl"

    @property
    def cursor(self) -> Path:
        return self.directory / "cursor"

    @property
    def marks(self) -> Path:
        return self.directory / "marks.jsonl"

    @property
    def meta(self) -> Path:
        return self.directory / "meta.json"

    def read_meta(self) -> dict:
        return json.loads(self.meta.read_text(encoding="utf-8")) if self.meta.exists() else {}

    def session_time_now(self) -> float | None:
        """Where the meeting is now, from the clock the run was started on."""
        meta = self.read_meta()
        if not meta.get("started_wall"):
            return None
        if meta.get("ended_at") is not None:
            return meta["ended_at"]
        speed = meta.get("speed") or 0
        if speed <= 0:
            return None
        return meta.get("start_offset", 0.0) + (time.time() - meta["started_wall"]) * speed


def live_root(cfg) -> Path:
    return cfg.live_state_dir


def live_note_dir(cfg) -> Path:
    return cfg.live_note_dir


def state_for(cfg, name: str, out_dir: Path | None = None) -> LiveState:
    if out_dir is not None:
        return LiveState(name, out_dir, out_dir / f"{name}.md")
    return LiveState(name, live_root(cfg) / name, live_note_dir(cfg) / f"{name}.md")


def current_state(cfg) -> LiveState:
    pointer = live_root(cfg) / "current"
    if not pointer.exists():
        raise SystemExit("No live run yet. Start one with: hugin-meet-live run, or replay <session>")
    name = pointer.read_text(encoding="utf-8").strip()
    state = state_for(cfg, name)
    meta = state.read_meta()
    if meta.get("note"):
        state = LiveState(name, state.directory, Path(meta["note"]))
    return state


# -------------------------------------------------------------- transcriber


_EMPTY = np.zeros(0, dtype=np.float32)


class Transcriber:
    """What every source of audio shares: cancel echo, cut, recognise, write."""

    def __init__(
        self,
        channels: Iterable[str],
        recognizer,
        vad: VadFn,
        writer: NoteWriter,
        start: float = 0.0,
        cancel_echo: bool = True,
        written_until: dict[str, float] | None = None,
        quiet: bool = False,
        follower: LanguageFollower | None = None,
        model_for: Callable[[str], str] | None = None,
        load: Callable[[str], object] | None = None,
        on_language: Callable[[], None] | None = None,
    ):
        channels = list(channels)
        self.segmenters = {channel: Segmenter(channel, vad, start) for channel in channels}
        self.recognizer = recognizer
        self.writer = writer
        self.cancel_echo = cancel_echo and {"mic", "sys"} <= set(channels)
        self.canceller = EchoCanceller() if self.cancel_echo else None
        # After a new part: measuring its delay while the old one still cancels.
        self.next_canceller: EchoCanceller | None = None
        # An earlier run of the same session wrote each channel up to here.
        self.written_until = written_until or {}
        self.quiet = quiet
        self.echo_delays: list[dict] = []
        # The language is followed only when all three are given.
        self.follower = follower if model_for and load else None
        self.model_for = model_for
        self.load = load
        self.on_language = on_language
        self.languages: list[dict] = []
        if self.follower is not None:
            self.languages.append({"language": self.follower.language, "from": round(start, 1)})

    def _change_language(self, language: str, position: float) -> None:
        model = self.model_for(language)
        self.languages.append({"language": language, "from": round(position, 1)})
        print(f"Language: {language} from {format_time(position)}, model {model}.", file=sys.stderr, flush=True)
        if model != getattr(self.recognizer, "name", None):
            self.recognizer.close()
            self.recognizer = None  # nothing holds the old model while the new one loads
            self.recognizer = self.load(model)
        if self.on_language is not None:
            self.on_language()

    # sys has played this long in a new part without an echo being found:
    # the call has moved to headphones, and the mic is left alone again.
    NO_ECHO_AFTER = 15

    def new_part(self) -> None:
        """The echo delay belongs to one pair of recorder processes.

        The old delay is kept until the new part's is known. It is usually
        close enough to go on cancelling, and a new one takes some ten seconds
        of the far end talking to measure.
        """
        if self.cancel_echo:
            self.next_canceller = EchoCanceller()

    def _cancel(self, mic: np.ndarray, ref: np.ndarray, position: float) -> np.ndarray:
        known = self.canceller.delay_ms is not None
        out = self.canceller.process(mic, ref, position)
        changed = self.canceller.delay_ms is not None and not known
        coming = self.next_canceller
        if coming is not None:
            coming.process(mic, ref, position)
            if coming.delay_ms is not None or coming.misses >= self.NO_ECHO_AFTER:
                changed = coming.delay_ms is not None
                if not changed and known:
                    print(f"Echo: none in this part, the mic is left alone from {format_time(position)}.",
                          file=sys.stderr, flush=True)
                self.canceller, self.next_canceller = coming, None
        if changed:
            self.echo_delays.append({"delay_ms": round(self.canceller.delay_ms, 1), "from": round(position, 1)})
            print(
                f"Echo: the mic trails sys by {self.canceller.delay_ms:.0f} ms, "
                f"cancelling from {format_time(position)}.",
                file=sys.stderr,
                flush=True,
            )
        return out

    def feed(self, heard: dict[str, np.ndarray], position: float, ended: Iterable[str] = ()) -> list[Segment]:
        """Take the next stretch of every channel. ``position`` is where the stream stands after it."""
        heard = dict(heard)
        ended = set(ended)
        if self.canceller is not None and "mic" in heard:
            heard["mic"] = self._cancel(heard["mic"], heard.get("sys", _EMPTY), position)
        closed: list[Segment] = []
        for channel, samples in heard.items():
            closed += self.segmenters[channel].feed(samples, position, final=channel in ended)
        return closed

    def flush(self, position: float) -> list[Segment]:
        closed: list[Segment] = []
        for segmenter in self.segmenters.values():
            closed += segmenter.feed(_EMPTY, position, final=True)
        return closed

    def write(self, segments: list[Segment], clock: Callable[[], float] | None = None) -> None:
        """Recognise and append. ``clock`` says where the meeting is right now."""
        for segment in sorted(segments, key=lambda s: s.end):
            # The same speech is not cut at exactly the same place twice, so
            # a region counts as written when most of it lies before the mark.
            if (segment.start + segment.end) / 2 <= self.written_until.get(segment.channel, 0.0):
                continue
            began = time.monotonic()
            text = self.recognizer.transcribe(segment.audio)
            asr_s = time.monotonic() - began
            timing = {"heard_after": round(segment.heard_at - segment.end, 2), "asr_s": round(asr_s, 3)}
            if clock is not None:
                # How long after the last word the line was in the note.
                timing["delay"] = round(clock() - segment.end, 2)
            entry = self.writer.add(segment, text, timing)
            if entry and not self.quiet:
                delay = timing.get("delay", timing["heard_after"] + asr_s)
                print(
                    f"[{format_time(segment.start)} {segment.channel} +{delay:.1f}s] {' '.join(entry['lines'])}",
                    flush=True,
                )
            if self.follower is not None:
                changed = self.follower.heard(segment.audio)
                if changed:
                    self._change_language(changed, segment.end)


def _interrupt_on_sigterm() -> None:
    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)


def _recognition(args: argparse.Namespace, cfg, language: str = "") -> dict:
    """The recogniser to start with, and what it takes to follow the language.

    ``--model`` is one model whatever is spoken and ``--language`` one
    language for the whole meeting. Otherwise the meeting starts in
    ``language`` (the configured one when none is given) and is followed.
    """

    def load(name: str) -> Recognizer:
        print(f"Loading {name} ...", file=sys.stderr, flush=True)
        return Recognizer(name, args.device)

    def model_for(language: str) -> str:
        return live_model_for(language, cfg)

    if args.model:
        return {"recognizer": load(args.model), "language": ""}
    if args.language != "auto":
        return {"recognizer": load(model_for(args.language)), "language": args.language}
    language = language or cfg.language
    recognizer = load(model_for(language))
    detect, languages, threshold = whisper_language_detector(recognizer.device)
    return {
        "recognizer": recognizer,
        "language": language,
        "follower": LanguageFollower(detect, language, languages, threshold),
        "model_for": model_for,
        "load": load,
    }


# ------------------------------------------------------------------- replay


def _ffmpeg_pcm(parts: list[Path], start: float, workdir: Path, channel: str) -> subprocess.Popen:
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    if start > 0:
        command += ["-ss", f"{start:.3f}"]
    if len(parts) == 1:
        command += ["-i", str(parts[0])]
    else:
        listing = workdir / f"{channel}.concat"
        listing.write_text("".join(f"file '{part}'\n" for part in parts), encoding="utf-8")
        command += ["-f", "concat", "-safe", "0", "-i", str(listing)]
    command += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
    return subprocess.Popen(command, stdout=subprocess.PIPE)


def _read_chunk(proc: subprocess.Popen, samples: int) -> np.ndarray:
    data = proc.stdout.read(samples * 2)
    return _pcm(data)


def _pcm(data: bytes) -> np.ndarray:
    return np.frombuffer(data[: len(data) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0


def _save_meta(state: LiveState, meta: dict, transcriber: Transcriber, language: str) -> None:
    """What ``status`` and the other commands read about the run."""
    meta["model"] = transcriber.recognizer.name
    meta["device"] = transcriber.recognizer.device
    # The language now, or "" when one model was asked for whatever is spoken.
    meta["language"] = transcriber.languages[-1]["language"] if transcriber.languages else language
    meta["languages"] = transcriber.languages
    meta["echo"] = transcriber.echo_delays
    state.meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def replay(args: argparse.Namespace) -> int:
    from .config import load_config
    from .pipeline import scan_raw_audio_sessions

    cfg = load_config()
    session = scan_raw_audio_sessions().get(args.session)
    if session is None:
        raise SystemExit(f"No archived session {args.session}")
    name = f"fakelive-{args.session}"
    out_dir = Path(args.out).expanduser() if args.out else None
    state = state_for(cfg, name, out_dir)
    state.directory.mkdir(parents=True, exist_ok=True)
    start = parse_time(args.start)
    stop = start + parse_time(args.duration) if args.duration else None

    recognition = _recognition(args, cfg)
    language = recognition.pop("language")
    writer = NoteWriter(
        state.note,
        state.blocks,
        title=f"Live {args.session} (replay)",
        preamble=(
            f"Replay of the archived session {args.session} through the live transcriber, "
            "for testing. Not a meeting record: the transcript of the meeting is in the "
            "transcripts folder."
        ),
    )
    if state.cursor.exists():
        state.cursor.unlink()
    if state.marks.exists():
        # Marks belong to the run they were made in. They are a person's input,
        # so a new replay sets them aside and does not delete them.
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(state.marks.stat().st_mtime))
        state.marks.rename(state.directory / f"marks-{stamp}.jsonl")
    sources = {
        channel: _ffmpeg_pcm(parts, start, state.directory, channel)
        for channel, parts in (("mic", session.mic_parts), ("sys", session.sys_parts))
        if parts
    }
    meta = {
        "name": name,
        "session": args.session,
        "mode": "replay",
        "note": str(state.note),
        "started_wall": time.time(),
        "start_offset": start,
        "speed": args.speed,
        "pid": os.getpid(),
        "ended_at": None,
    }
    transcriber = Transcriber(
        sources,
        recognition.pop("recognizer"),
        silero_vad(args.max_speech, args.min_silence),
        writer,
        start=start,
        cancel_echo=not args.no_echo_cancel,
        quiet=args.quiet,
        on_language=lambda: _save_meta(state, meta, transcriber, language),
        **recognition,
    )
    _save_meta(state, meta, transcriber, language)
    if out_dir is None:
        (live_root(cfg) / "current").write_text(name + "\n", encoding="utf-8")
    print(f"Note: {state.note}", file=sys.stderr)

    chunk = int(CHUNK_S * SAMPLE_RATE)
    clock0 = time.monotonic()
    position = start
    live = dict(sources)
    clock = (lambda: start + (time.monotonic() - clock0) * args.speed) if args.speed > 0 else None
    _interrupt_on_sigterm()
    try:
        while live and (stop is None or position < stop):
            position += CHUNK_S
            heard = {channel: _read_chunk(live[channel], chunk) for channel in live}
            ended = [channel for channel, samples in heard.items() if len(samples) < chunk]
            closed = transcriber.feed(heard, position, ended)
            for channel in ended:
                del live[channel]
            if args.speed > 0:
                wait = clock0 + (position - start) / args.speed - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            transcriber.write(closed, clock)
        transcriber.write(transcriber.flush(position))
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
    finally:
        for proc in sources.values():
            proc.kill()
        meta["ended_at"] = round(position, 2)
        _save_meta(state, meta, transcriber, language)
    return 0


# ---------------------------------------------------------------------- run


class PartReader(threading.Thread):
    """Decodes one part of one channel, also while the recorder is writing it.

    The part is fed to an ffmpeg decoder through a pipe, a piece at a time as
    the file grows. It is complete once the recorder has moved it into the
    archive (which it does after its own ffmpeg has exited), or once nothing
    holds the session's lock any more: a part cut off by a crash stays where
    it was written.
    """

    def __init__(self, recording_path: Path, archive_path: Path, recording: Callable[[], bool]):
        super().__init__(daemon=True)
        self.recording_path = recording_path
        self.archive_path = archive_path
        self.recording = recording
        self.pcm = bytearray()
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.error: BaseException | None = None
        self._proc: subprocess.Popen | None = None

    def stop(self) -> None:
        """End the decoder now, without its complaints about a closed pipe."""
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()

    def available(self) -> int:
        with self.lock:
            return len(self.pcm)

    def take(self, size: int) -> bytes:
        with self.lock:
            data = bytes(self.pcm[:size])
            del self.pcm[:size]
        return data

    def run(self) -> None:
        try:
            handle = self._open()
            if handle is None:
                return
            proc = subprocess.Popen(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    # Start on the first page instead of waiting to have seen
                    # five seconds of the stream.
                    "-fflags", "nobuffer", "-probesize", "4096", "-analyzeduration", "0",
                    "-f", "ogg", "-i", "pipe:0",
                    "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-flush_packets", "1", "pipe:1",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            self._proc = proc
            pump = threading.Thread(target=self._pump, args=(handle, proc), daemon=True)
            pump.start()
            descriptor = proc.stdout.fileno()
            while True:
                data = os.read(descriptor, 1 << 16)
                if not data:
                    break
                with self.lock:
                    self.pcm += data
            proc.wait()
            pump.join()
        except BaseException as error:  # reported by the loop that reads us
            self.error = error
        finally:
            self.done.set()

    def _open(self):
        # The part can move into the archive between two looks at it.
        for path in (self.recording_path, self.archive_path, self.recording_path, self.archive_path):
            try:
                return path.open("rb")
            except FileNotFoundError:
                continue
        return None

    def _pump(self, handle, proc: subprocess.Popen) -> None:
        complete = False
        try:
            while True:
                data = handle.read(1 << 16)
                if data:
                    proc.stdin.write(data)
                    proc.stdin.flush()
                    continue
                if complete:
                    break
                if self.archive_path.exists() or not self.recording():
                    # One more read: what was written before the part was finished.
                    complete = True
                    continue
                time.sleep(0.2)
        except (BrokenPipeError, ValueError):  # the decoder was stopped
            pass
        finally:
            handle.close()
            try:
                proc.stdin.close()
            except OSError:
                pass


def _wait_for_part(
    paths: dict[str, tuple[Path, Path]], recording: Callable[[], bool], patience: float = 5.0
) -> dict[str, tuple[Path, Path]]:
    """The channels whose part exists, or none when the session is over.

    A part of only one channel is taken after ``patience`` seconds: the other
    track did not start.
    """
    waited = 0.0
    while True:
        found = {
            channel: pair for channel, pair in paths.items() if pair[0].exists() or pair[1].exists()
        }
        still = recording()
        if len(found) == len(paths) or (found and (waited >= patience or not still)):
            return found
        if not found and not still:
            # The lock is released after the last parts are archived, so one
            # more look is not needed: a next part would have been there.
            return {}
        time.sleep(0.2)
        waited += 0.2


def _consume_part(
    readers: dict[str, PartReader],
    transcriber: Transcriber,
    position: float,
    clock: Callable[[], float] | None,
    skip_until: float,
) -> float:
    """Feed one part of every channel in step. Returns where the stream stands after it."""
    chunk_bytes = int(CHUNK_S * SAMPLE_RATE) * 2
    channels = list(readers)
    while True:
        # ``done`` before ``available``: what is there once a reader is done is all of it.
        done = {channel: readers[channel].done.is_set() for channel in channels}
        have = {channel: readers[channel].available() // 2 * 2 for channel in channels}
        if not all(have[channel] >= chunk_bytes or done[channel] for channel in channels):
            time.sleep(0.05)
            continue
        size = min(chunk_bytes, max(have.values()))
        last = all(done[channel] and have[channel] <= size for channel in channels)
        if size:
            heard = {}
            for channel in channels:
                samples = _pcm(readers[channel].take(min(size, have[channel])))
                if len(samples) < size // 2:
                    # The shorter track of a part is padded, as the batch lays parts out.
                    samples = np.concatenate([samples, np.zeros(size // 2 - len(samples), dtype=np.float32)])
                heard[channel] = samples
            position += size / 2 / SAMPLE_RATE
            if position > skip_until:
                transcriber.write(transcriber.feed(heard, position, channels if last else ()), clock)
        if last:
            break
    for reader in readers.values():
        if reader.error is not None:
            raise reader.error
    return position


def recording_session(cfg) -> str:
    """The session being recorded right now."""
    from . import recording

    held = [
        path.stem
        for path in sorted(cfg.recording_dir.glob("*.lock"))
        if recording.session_is_recording(cfg.recording_dir, path.stem)
    ]
    if not held:
        raise SystemExit("No recording is going on. Give a session id to go through a finished one.")
    return held[-1]


_OPEN_JS = """(async()=>{const want=%s;const base=app.vault.adapter.basePath;
if(!want.startsWith(base+"/"))return "outside the vault";
const file=app.vault.getAbstractFileByPath(want.slice(base.length+1));
if(!file)return "not indexed";
const open=app.workspace.getLeavesOfType("markdown").find(l=>l.view&&l.view.file&&l.view.file.path===file.path);
if(open){app.workspace.setActiveLeaf(open,{focus:true});return "ok";}
await app.workspace.getLeaf("tab").openFile(file);return "ok";})()"""


def open_in_obsidian(note: Path) -> str:
    """Show the note in the running Obsidian. Returns "ok" or why not."""
    binary = shutil.which("obsidian")
    if not binary:
        return "the obsidian CLI is not on PATH"
    code = _OPEN_JS % json.dumps(str(note))
    answer = "no answer"
    for _ in range(10):  # a new file takes a moment to reach Obsidian's index
        try:
            result = subprocess.run([binary, "eval", f"code={code}"], capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as error:
            return str(error)
        answer = result.stdout.split("=>", 1)[-1].strip() or result.stderr.strip() or "no answer"
        if answer != "not indexed":
            break
        time.sleep(0.5)
    return answer


def run(args: argparse.Namespace) -> int:
    from . import recording
    from .config import load_config

    cfg = load_config()
    session_id = args.session or recording_session(cfg)
    name = f"live-{session_id}"
    out_dir = Path(args.out).expanduser() if args.out else None
    state = state_for(cfg, name, out_dir)
    state.directory.mkdir(parents=True, exist_ok=True)

    def still_recording() -> bool:
        return recording.session_is_recording(cfg.recording_dir, session_id)

    # The session id is the start cut to the second; the lock was made then.
    try:
        started_wall = recording.session_lock_path(cfg.recording_dir, session_id).stat().st_mtime
    except FileNotFoundError:
        started_wall = datetime.strptime(session_id, "%Y%m%d-%H%M%S").timestamp()
    earlier = [] if args.restart else read_blocks(state.blocks)
    written_until: dict[str, float] = {}
    for entry in earlier:
        written_until[entry["channel"]] = max(written_until.get(entry["channel"], 0.0), entry["end"])

    # A run that carries on starts in the language the last one ended in.
    recognition = _recognition(args, cfg, state.read_meta().get("language", "") if earlier else "")
    language = recognition.pop("language")
    writer = NoteWriter(
        state.note,
        state.blocks,
        title=f"Live {session_id}",
        preamble=(
            f"Transcript of session {session_id}, written while the meeting is going on. "
            "Working material: the transcript of record is made afterwards and is in the "
            "transcripts folder."
        ),
        resume=bool(earlier),
    )
    if not earlier and state.cursor.exists():
        state.cursor.unlink()
    meta = {
        "name": name,
        "session": session_id,
        "mode": "live",
        "note": str(state.note),
        "started_wall": started_wall,
        "start_offset": 0.0,
        "speed": 1.0,
        "pid": os.getpid(),
        "ended_at": None,
    }
    transcriber = Transcriber(
        CHANNELS,
        recognition.pop("recognizer"),
        silero_vad(args.max_speech, args.min_silence),
        writer,
        cancel_echo=not args.no_echo_cancel,
        written_until=written_until,
        quiet=args.quiet,
        on_language=lambda: _save_meta(state, meta, transcriber, language),
        **recognition,
    )
    _save_meta(state, meta, transcriber, language)
    if out_dir is None:
        (live_root(cfg) / "current").write_text(name + "\n", encoding="utf-8")
    print(f"Note: {state.note}", file=sys.stderr, flush=True)
    if written_until:
        print(f"Carrying on from {format_time(max(written_until.values()))}.", file=sys.stderr, flush=True)
    if args.open:
        answer = open_in_obsidian(state.note)
        if answer != "ok":
            print(f"Could not open the note in Obsidian: {answer}", file=sys.stderr, flush=True)

    def clock() -> float:
        return time.time() - started_wall

    # What an earlier run wrote is not recognised again, but the echo
    # canceller and the VAD need a run-up before the first new word.
    skip_until = max(0.0, min(written_until.values(), default=0.0) - 30.0)
    position = 0.0
    part = 1
    readers: dict[str, PartReader] = {}
    _interrupt_on_sigterm()
    try:
        while True:
            paths = {
                channel: (
                    recording.recording_part_path(cfg.recording_dir, channel, session_id, part),
                    recording.raw_audio_part_path(cfg.raw_audio_dir, channel, session_id, part),
                )
                for channel in CHANNELS
            }
            found = _wait_for_part(paths, still_recording)
            if not found:
                break
            if part > 1:
                transcriber.new_part()
            readers = {channel: PartReader(*pair, still_recording) for channel, pair in found.items()}
            for reader in readers.values():
                reader.start()
            position = _consume_part(readers, transcriber, position, clock, skip_until)
            part += 1
        transcriber.write(transcriber.flush(position), clock)
        print(f"The recording has ended at {format_time(position)}.", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr, flush=True)
    finally:
        for reader in readers.values():
            reader.stop()
        meta["ended_at"] = round(position, 2)
        _save_meta(state, meta, transcriber, language)
    return 0


# ----------------------------------------------------------- reading it back


def cmd_new(args: argparse.Namespace) -> int:
    from .config import load_config

    state = current_state(load_config())
    blocks = read_blocks(state.blocks)
    seen = 0
    if not args.all and state.cursor.exists():
        seen = int(state.cursor.read_text().strip() or 0)
    fresh = blocks[min(seen, len(blocks)):]
    now = state.session_time_now()
    stamp = f", meeting time {format_time(now)}" if now is not None else ""
    if not fresh:
        print(f"Nothing new since the last read{stamp}.")
    else:
        print(f"{state.name}: {len(fresh)} new segments{stamp}.\n")
        print(render_blocks(fresh))
    if not args.peek:
        state.cursor.write_text(str(len(blocks)), encoding="utf-8")
    return 0


def cmd_selection(args: argparse.Namespace) -> int:
    from .config import load_config

    state = current_state(load_config())
    try:
        selection, why = current_selection(state)
    except ObsidianError as error:
        # An answer, not a failure: a skill reads this output into its prompt.
        print(f"Could not ask Obsidian what is selected: {error}")
        return 0
    print(describe_selection(selection) if selection else why)
    return 0


def cmd_mark(args: argparse.Namespace) -> int:
    """Record that something matters: a marked passage, a comment, or both."""
    from .config import load_config

    cfg = load_config()
    state = current_state(cfg)
    meta = state.read_meta()
    text = " ".join(args.text).strip()
    if args.kind == "todo" and not text:
        print('A task needs its line: mark todo "<the task>"', file=sys.stderr)
        return 1
    selection = None
    if not args.no_selection:
        try:
            selection, _ = current_selection(state)
        except ObsidianError as error:
            print(f"Could not ask Obsidian: {error}", file=sys.stderr)
            return 1
    if selection is None and not text:
        print("Nothing to record: no selection and no text.", file=sys.stderr)
        return 1
    now = state.session_time_now()
    event = {
        "kind": args.kind,
        "text": text,
        "at": round(now, 2) if now is not None else None,
        "wall": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "selection": None,
    }
    where = f"at {format_time(now)}" if now is not None else "with no time"
    if selection is not None:
        event["selection"] = {
            "start": selection.start,
            "end": selection.end,
            "channels": list(selection.channels),
            "text": selection.text.strip(),
        }
        where = f"{format_time(selection.start)}–{format_time(selection.end)}"
    # A mark made in a meeting is the person's input and goes to the archive.
    # One made in a replay is a try-out and stays with the run.
    in_meeting = meta.get("mode") == "live" and bool(meta.get("session"))
    if in_meeting:
        from . import marks

        written = marks.write_mark(meta["session"], event)
    else:
        with state.marks.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    print(f"Recorded {args.kind} {where}." + (f" Text: {text}" if text else ""))
    if args.kind != "todo":
        return 0
    if not in_meeting:
        print("This is a replay, so the task is not sent to the inbox.")
        return 0
    try:
        print(_task_to_inbox(cfg, meta["session"], text, written.stem))
    except Exception as error:
        print(f"The task is recorded, but the inbox was not written: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


def _task_to_inbox(cfg, session: str, text: str, mark_name: str) -> str:
    """Put a task marked in the meeting in the person's inbox, linked to the summary.

    The summary does not exist yet. Its name is known from the session, so
    the link is written now and leads somewhere once the summary is made.
    """
    from hugin import inbox as hugin_inbox

    from .inbox import link_label
    from .pipeline import summary_md_path

    if not hugin_inbox.enabled(cfg):
        return "The inbox is off (no gtd_path in the config), so the task is only recorded."
    suggestion = hugin_inbox.Suggestion(
        key=f"meeting:{session}:{mark_name}",
        text=text,
        link_target=summary_md_path(session).stem,
        link_label=link_label(session, cfg.language),
    )
    if not hugin_inbox.add(cfg, [suggestion]):
        return "The inbox already had it."
    return f"In the inbox: {hugin_inbox.format_line(suggestion)}"


def cmd_status(args: argparse.Namespace) -> int:
    from .config import load_config

    state = current_state(load_config())
    meta = state.read_meta()
    blocks = read_blocks(state.blocks)
    pid = meta.get("pid")
    running = bool(pid) and meta.get("ended_at") is None and Path(f"/proc/{pid}").exists()
    now = state.session_time_now()
    print(f"Run: {state.name} ({meta.get('mode', '?')}, speed {meta.get('speed', '?')})")
    if meta.get("model"):
        print(f"Language: {meta.get('language') or 'not followed'}, model {meta['model']}")
    print(f"State: {'running' if running else 'stopped'}" + (f", meeting time {format_time(now)}" if now is not None else ""))
    print(f"Note: {state.note}")
    print(f"Segments: {len(blocks)}" + (f", last ends {format_time(blocks[-1]['end'])}" if blocks else ""))
    if meta.get("mode") == "live" and meta.get("session"):
        from . import marks as meeting_marks

        print(f"Marks: {len(meeting_marks.mark_files(meta['session']))} ({meeting_marks.session_dir(meta['session'])})")
    else:
        count = state.marks.read_text(encoding="utf-8").count("\n") if state.marks.exists() else 0
        print(f"Marks: {count} ({state.marks})")
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    """Remove the runs that are over: their notes and their state."""
    from . import pipeline
    from .config import load_config

    cfg = load_config()
    names: set[str] = set()
    if cfg.live_state_dir.is_dir():
        names |= {path.name for path in cfg.live_state_dir.iterdir() if path.is_dir()}
    if cfg.live_note_dir.is_dir():
        names |= {path.stem for path in cfg.live_note_dir.glob("*live-*.md")}
    for name in sorted(names):
        if pipeline.live_run_is_going(name):
            print(f"{name}: still going, left alone")
            continue
        if name.startswith("live-") and not pipeline.transcript_md_path(name.removeprefix("live-")).exists():
            # Until the meeting has a transcript of record, this is the only one.
            print(f"{name}: no transcript of the meeting yet, left alone")
            continue
        removed = pipeline.remove_live_run(name)
        print(f"{name}: removed {len(removed)} files")
    if not names:
        print("Nothing to clean.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hugin-meet-live", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("replay", help="Play an archived session through the live transcriber")
    p.add_argument("session", help="Session id, e.g. 20260102-093000")
    p.add_argument("--speed", type=float, default=1.0, help="1 is real time, 0 is as fast as it goes (default 1)")
    p.add_argument("--start", default="0", help="Where to start, as seconds or [h:]mm:ss")
    p.add_argument("--duration", default="", help="How much to play, as seconds or [h:]mm:ss")
    p.add_argument("--language", default="auto", help="auto follows the language as the meeting goes (default), or one language code for all of it")
    p.add_argument("--model", default="", help="One model whatever is spoken (default: the model for the language)")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--out", default="", help="Write the note and the state here, and leave the current run alone")
    p.add_argument("--max-speech", type=float, default=MAX_SPEECH_S, help="Longest unbroken stretch, in seconds, before it is split")
    p.add_argument("--min-silence", type=int, default=MIN_SILENCE_MS, help="Pause, in ms, that ends an utterance")
    p.add_argument("--no-echo-cancel", action="store_true", help="Leave the mic as it is")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=replay)

    p = sub.add_parser("run", help="Follow the recording that is going on, from its first second")
    p.add_argument("session", nargs="?", default="", help="Session id (default: the one being recorded)")
    p.add_argument("--open", action="store_true", help="Open the note in Obsidian")
    p.add_argument("--restart", action="store_true", help="Write the note from the start even if an earlier run left one")
    p.add_argument("--language", default="auto", help="auto follows the language as the meeting goes (default), or one language code for all of it")
    p.add_argument("--model", default="", help="One model whatever is spoken (default: the model for the language)")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--out", default="", help="Write the note and the state here, and leave the current run alone")
    p.add_argument("--max-speech", type=float, default=MAX_SPEECH_S, help="Longest unbroken stretch, in seconds, before it is split")
    p.add_argument("--min-silence", type=int, default=MIN_SILENCE_MS, help="Pause, in ms, that ends an utterance")
    p.add_argument("--no-echo-cancel", action="store_true", help="Leave the mic as it is")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=run)

    p = sub.add_parser("new", help="Print what has been said since the last read")
    p.add_argument("--all", action="store_true", help="From the beginning")
    p.add_argument("--peek", action="store_true", help="Do not move the read position")
    p.set_defaults(func=cmd_new)

    p = sub.add_parser("selection", help="Print what is selected in the live note in Obsidian, with its time range")
    p.set_defaults(func=cmd_selection)

    p = sub.add_parser("mark", help="Record a mark or a comment for the summariser; a todo also goes to the inbox")
    p.add_argument("kind", choices=MARK_KINDS)
    p.add_argument("text", nargs="*")
    p.add_argument("--no-selection", action="store_true", help="Do not attach what is selected")
    p.set_defaults(func=cmd_mark)

    p = sub.add_parser("status", help="The current run, its note and how far it has come")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser(
        "clean",
        help="Remove the notes and state of runs that are over: replays, and meetings that have their transcript",
    )
    p.set_defaults(func=cmd_clean)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
