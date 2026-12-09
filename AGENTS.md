# Repo guidance for Claude / Codex

`hugin-meetings` is the **core engine** of a meeting recorder /
transcriber / summarizer pipeline — part of the Hugin
personal productivity stack. It is deliberately OS- and language-
agnostic. GUI/tray frontends (e.g. `frontends/gnome/`) are separate
installable packages that call into this engine via CLI entry points
and read pipeline state by scanning directories.

The shared contract (config layout, language handling, vault
structure, markdown headers, LLM provider naming, prompt-file
convention) lives in the separate hugin package in `hugin/CONVENTIONS.md`.
Read that before touching `config.py` or anything that crosses tool
boundaries.

On the author's machine `~/.config/hugin/` is managed by chezmoi
(source in `~/projs/dotfiles`). When a change here adds, renames or
drops a config key, update the live `meetings.yaml` with `chezmoi edit`,
or edit it directly and run `chezmoi re-add ~/.config/hugin/meetings.yaml`,
then commit the dotfiles repo. A key changed only in the live file
drifts from the source, and the next `chezmoi apply` brings it back.

## Install / dev setup

```
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -e ".[transcribe]"   # optional extra
```

Use the repo-local venv for the transcribe stack. WhisperX, PyAnnote,
NeMo, Torch, NumPy, Pandas, and pip-installed NVIDIA CUDA/cuDNN runtimes
have tight binary compatibility constraints, and global/user-site
installs on PEP 668 systems can conflict with unrelated tools. `hugin`
(the shared library) is pulled in transitively; install it editable too
if you want to develop against local hugin changes:

```
python -m pip install -e ~/projs/hugin
python -m pip install -e ".[transcribe]" -e frontends/gnome
```

System deps (not pip-installable): `ffmpeg` (audio), `codex` / `claude` /
`agy` CLI (remote summary providers), `gws` (Google Workspace CLI,
for calendar matching). `torch`/`pyannote.audio` come in via the
`transcribe` extra.

## Tests

```
pytest                                 # full suite
pytest tests/test_pipeline_delete.py   # single file
pytest tests/test_pipeline_delete.py::test_name   # single test
```

Tests that need a config build one from a dict with `MeetingsConfig.from_merged` rather than reading `~/.config/hugin`. `load_config()` is `lru_cache`d, so a test that needs code reading the live config to see a different value patches an attribute on the cached object (`patch.object(load_config(), ...)`) — see `tests/test_prompts_config.py` for both patterns.

## CLI entry points (installed by `pip install -e .`)

All are defined in `pyproject.toml [project.scripts]`:

- `hugin-meet-context` → `context:main` — **first stage.** Guesses language (`langid.py`), calendar event and customer for a session, before anything expensive runs
- `hugin-meet-langid` → `langid:main` — the language probe on its own, useful for checking a batch of sessions
- `hugin-meet-transcribe` → `transcribe:main` — Whisper + diarization, merges mic+sys tracks
- `hugin-meet-summarize` → `summarize:main` — LLM summarization through codex / claude / agy
- `hugin-meet-match-calendar` → `calendar_match:main` — attaches Google Calendar metadata via `gws`
- `hugin-meet-enroll` → `enroll:main` — interactive speaker enrollment, plus the correction events (`--remove`, `--remove-session`, `--always`) and `--update-cache` / `--rebuild`
- `hugin-meet-link` → `link:main` — **last stage.** Publishes a summary into its verified customer note
- `hugin-meet-tui` → `tui:main` — curses driver for the whole pipeline
- `hugin-meet-live` → `live:main` — **prototype, beside the pipeline.** A transcript while the meeting is going on; the pipeline only reads the marks made in it. `run` follows the recording in progress from its first second and ends when it does, `replay <session>` plays an archived session through the same code, `new` / `selection` / `mark` / `status` are what an agent session beside the meeting reads and writes, and `clean` removes the runs that are over

## Architecture

The pipeline is **file/directory driven, not daemon-driven**. Each stage reads from and writes to well-known directories; state discovery works by scanning them. This is why frontends and the TUI can coordinate without IPC.

```
recording ends →  context.py  →  context-{ts}.json   language (langid) + calendar event + customer
                                        ↓
                              [ a person verifies ]   TUI only; nothing expensive runs before this
                                        ↓
raw opus files  →  transcribe.py (language from context; Whisper + diarizer + merge)
                                                               →  transcript .md
                                                               →  transcripts/*.json (cache)
transcript      →  calendar_match.py (renders the stored event; --rematch to ask gws again)
transcript      →  summarize.py (LLM) → summaries/*.md
summary         →  link.py → writes the summary into the verified customer note
```

**Verification is a precondition, not a correction.** The language and the
customer are *inputs* to the pipeline, decided up front and confirmed by a
person, not conclusions drawn from its output afterwards. Two rules follow:
`transcribe` refuses to run without a context, and nothing infers a customer
from a summary — that would only contradict the person who already decided.
The TUI additionally refuses to process a session that is not verified;
the engine only requires that the context exists.

### Key modules

- **`config.py`** — `MeetingsConfig` subclasses `hugin.SharedConfig`. Loading goes through `hugin.config.load_tool("meetings", MeetingsConfig.from_merged)`, which reads `~/.config/hugin/hugin.yaml` + `meetings.yaml` and deep-merges. `HUGIN_CONFIG_DIR` overrides the dir. `load_config()` is `lru_cache(maxsize=1)`. `MeetingsConfig` exposes `state_dir` and derived subdirs (`recording_dir`, `wav_cache_dir`, `speakers_dir`, `transcript_json_dir`, `recorder_state_dir`), plus `raw_audio_dir` and `enrollments_dir`, which are archive: `archive_dir("hugin-meetings") / "raw"` and `/ "enrollments"`, outside `state_dir`. The `LLMConfig`, the codex/claude/agy runner (`hugin.llm.run_prompt`), and the prompt resolver (`hugin.prompts.resolve_prompt`, which auto-picks `<base>_<lang>.md`) all live in the shared library.
- **`pipeline.py`** — central metadata/filename conventions and shared helpers. Most cross-module logic lives here: session scanning (`scan_raw_audio_sessions`, `scan_recordings`), filename parsing and the per-session path helpers (`transcript_md_path`, `transcript_json_path`, `summary_md_path`, `context_path`), calendar metadata markers, customer notes, and the summary-body helpers that both the customer note and Slack use. It must stay cheap to import: the GNOME tray imports it to scan sessions, so nothing LLM-related belongs here. When adding a new pipeline stage, read this first. `MeetingStatus` counts five steps — verify, transcribe, calendar, summarize, link — and `ready_for_pipeline` is false until a person has verified.
- **`context.py`** — the first stage. `build_context()` guesses, `verify()` is the single write point for a person's decision (it also materializes the customer note). The context is the only place a session's customer and verification live; `MeetingStatus.customer_state` reads it from there. A chosen event is stored as `calendar.chosen` beside the guessed ranking, never by reordering it; `ordered_candidates()` / `best_candidate()` are the only readers of which event a session was, and an empty `event_id` there means none of them. `record_applied()` notes what a stage actually used so a later change reads as drift. Imports `pipeline`, so `pipeline` may only import it inside functions.
- **`langid.py`** — VAD-filtered language identification. Samples three 30s windows at 25/50/75% of the *speech* of each channel's largest part and votes. Never samples the opening: meetings routinely start in the local language while waiting for a guest who switches the room to English. Only the sampled regions are decoded, and the probes run as threads against one shared `base` CPU model.
- **`transcribe.py`** / **`transcribe_part.py`** — `transcribe_part.py` is spawned as a **subprocess** per audio part (to release GPU memory between parts). Do not refactor that into an in-process call without thinking about VRAM. Within a part, a model is only freed if nothing still refers to it: a library that keeps an exception with its traceback (optuna does, for its optional redis backend) pins every frame on the stack at the time, so lazy imports must happen before a model is loaded, never inside a loader (see the `import whisperx.asr` in `process_part`). The Whisper model is chosen per language by `whisper_model_for()`: `meetings.whisper_models` overrides the default `whisper_model` (large-v3), and Swedish defaults to `KBLab/kb-whisper-large`. The model used is recorded in the context's `applied`. Enrolled speaker names are applied only through `speaker_allowlist(context)`: a label may only become a name that is among the verified calendar event's attendees (or organizer), plus speakers whose `meta.json` has `always_candidate: true` (the recording person). No attendee list → only those. The voice match alone cannot say "stranger"; with one woman enrolled, every woman on a call cleared the 0.5 threshold as her (eight meetings, Apr–Sep 2026). Transcription never writes enrollment events; `process_session` only brings the `speakers/` cache up to date with them first (`ensure_speaker_cache`, via `hugin-meet-enroll --update-cache` in a subprocess).
- **`echo.py`** — cancels sys out of the mic before ASR when the call went through the speakers: WebRTC AEC3 (LiveKit's build), with the echo delay measured per part by GCC-PHAT. `process_part` swaps the mic track for the cancelled WAV in the cache, so alignment, diarization and speaker naming all see it; the raw opus is never touched. No confident echo peak (headphones) means the mic is transcribed as recorded. The text dedup in `merge_channels` stays as a backstop. Measurements and the double-talk cost are in the module docstring.
- **`speakers.py`** — enrolled speakers. The truth is the write-once events in `cfg.enrollments_dir` (archive): `enroll` events carry the *accepted* segments as `{start, end}` on the session timeline of `session_audio_path`, and corrections (`remove_person`, `remove_segments`, `always_candidate`) are further events, never edits. `fold()` applies them in filename (= UTC time) order; `update_cache()` embeds each person's segment set and writes `speakers/<slug>/{meta.json, centroid.npy, embeddings.npy, segments.json}` plus `cache.json` (model id + event-set fingerprint). No outlier filtering on the fold: that happens once, in `enroll.do_enrollment`, and the result is what the event records. `speakers/` is a plain cache, safe to wipe. A missing session, a malformed event or a model failure raises `EnrollmentError`; nothing is skipped. `speakers.enrollable` is the one test of which transcript segments can say who is speaking, used both to enroll and to name speakers in a transcript. Unit tests use a fake embedder (`tests/test_speakers.py`); never load pyannote there.
- **`sortformer.py`** — the diarizer, the only one since the WhisperX/pyannote diarization path was removed (2026-11-02). NVIDIA's streaming Sortformer v2.1 finds the turns; identity is then re-decided from TitaNet voice embeddings (split a label holding two voices, merge labels holding one), because Sortformer has four speaker slots for a whole recording and can re-slot a speaker after a long silence. The thresholds are calibrated in the module docstring; the pure logic (`embedding_pieces`, `refine_speakers`) is torch-free and tested with synthetic vectors. It replaced NeMo's MSDD (removed in NeMo 3), whose clusters were the calibration reference. Enrolled names are applied afterwards by the pyannote step.
- **`matcher.py`** — the LLM customer matcher (`suggest_customer_from_calendar`, `decide_customer`, the matcher prompt). Only `context._guess_customer` uses it, and imports it lazily.
- **`summarize.py`** — runs the summary prompt through the shared `hugin.llm.run_prompt` for codex / claude / agy. Local llama.cpp summarization was removed on 2026-11-02. Prompt selection uses `hugin.prompts.resolve_prompt` so `language: sv` auto-picks `prompts/summary_sv.md` when shipped. When the session's context is verified and its customer is a verified `link_existing`, the project's knowledge-layer start page (`pipeline.project_page_path`: `<Project>/<Project> - nuläge.md` for `sv`, `- current state.md` otherwise, beside the note) goes between the prompt and the transcript, wrapped in `prompts/summary_project_context_<lang>.md`. That block says the page is for understanding names, terms and references only and the transcript is the only source for claims; keep that wording strict. No verified project, no page, an empty page or `summary_project_context: false` gives the prompt exactly as before. The page used is recorded in the context's `applied.summary_project_page`. The session's marks (`marks.py`), when there are any, go after the page block and before the transcript, wrapped in `prompts/summary_marks_<lang>.md`: they say what matters, the transcript says what was said, and a comment is the person's note, never something the meeting said. Their number is recorded in `applied.summary_marks`.
- **`calendar_match.py`** — calls `gws` through `hugin.gws` (shared with hugin-agenda), so the account is `gws_config_dir` in `hugin.yaml`, which wins over a `GOOGLE_WORKSPACE_CLI_CONFIG_DIR` in the shell. `GwsError` / `GwsOfflineError` are re-exported here for `context.py`. By default only searches calendars the user owns; `--include-shared-calendars` / `--calendar <id>` override. Matching works from a `MatchWindow`, which comes either from a transcript or straight from raw audio — that is what lets the calendar be matched before transcription. Candidates are stored whole in the context (`serialize_candidate`) so the metadata block and the matcher prompt share one representation.
- **`link.py`** — the last stage. Writes the customer link into the summary and the summary into the customer note. Refuses unverified state.
- **`live.py`** — prototype (2026-11-29), not a pipeline stage and not read by one. Each channel is cut at pauses (Silero VAD over the open buffer on every half-second tick) and each utterance is transcribed once with a Parakeet TDT model through NeMo, so what is written is final. `run` has no audio tap of its own: `PartReader` decodes the recorder's parts while they are written, which only works because `recording.py` flushes every 200 ms page to disk (`-flush_packets 1 -page_duration 200000`; without them nothing reached the file for half a minute). That is what lets it start at any point in a meeting and catch up, hear exactly what the batch will, and treat a device change as just the next part. Parts go on the session timeline as `transcribe.py` lays them out: each starts where the longer track of the one before ended. `EchoCanceller` is `echo.py` as a stream, measured again for every part while the old delay keeps cancelling. A second `run` for the same session carries on after what the first wrote; `--restart` begins again. It appends to a markdown note in the batch transcripts' format (`cfg.live_note_dir`: beside the meetings folder, not in it) and to `blocks.jsonl` under `cfg.live_state_dir/<run>/`, where the read position for `new` also lives. The model follows the language: `live_model_for()` gives Pianissimo for Swedish and the multilingual Parakeet it was made from for everything else (`meetings.live_models` / `live_model` override), and `LanguageFollower` asks `langid`'s small Whisper about the last 20 s of speech after every 10 s of it and changes model when two answers in a row name another language. The language is not known at the start, and a meeting can change it, so nothing here reads the context's language. `--language` and `--model` turn the following off. `mark` writes to the archive through `marks.py` and puts a `todo` in the inbox at once (`hugin.inbox`, linked to the summary that will exist); in a replay both stay with the run. The note and the run's state are working material: `transcribe.py` removes them once the transcript of record is written (`pipeline.remove_live_run`), and deleting a meeting takes them and its marks. The cut settings and what they cost in delay are measured in the constants' comment. Torch and NeMo are imported inside `Recognizer`, so the module and its tests load without them.
- **`marks.py`** — what a person marked or wrote during a meeting (`important`, `comment`, `todo`, `research`), one write-once file per mark in `cfg.marks_dir` (archive), with times on the session timeline. `summarize.py` is the reader. Cheap to import.
- **`tui.py`** — curses UI that orchestrates the other CLIs. It is the pipeline driver: frontends hand off to it rather than calling the stage CLIs themselves (see *Frontend integration contract*).

### Filename / directory conventions (load-bearing — see `pipeline.py`)

- Per-session files live under a `YYYY/` subdir of their base dir, derived from the session timestamp by `pipeline.year_subdir()`. Scans use `rglob`; writers must go through the path helpers.
- Raw audio: `cfg.raw_audio_dir/YYYY/{mic|sys}-{YYYYMMDD-HHMMSS}-p{NN}.opus`, built by `recording.raw_audio_part_path`. Parsed by `RAW_AUDIO_RE`. Session ID is the timestamp.
- Beside each part, `{mic|sys}-{YYYYMMDD-HHMMSS}-p{NN}.start.json` holds `start_epoch`, the wall-clock time of the part's first sample as ffmpeg's pulse input reports it (`recording.ffmpeg_input_start`, read from the recorder log at `stop_segment`). The session ID is only the whole second before ffmpeg starts; on 2026-12-09 mic began 0.26 s and sys 0.46 s after it. Missing for parts recorded before 2026-12-09 or when the log lacked the line (logged as a warning). Deleted with the meeting entry.
- Raw audio is a write-once archive (`hugin/CONVENTIONS.md`, "The archive root"). A part is recorded flat into `cfg.recording_dir` (`recording.recording_part_path`) and moved into the archive by `RecordingTrack.stop_segment` once ffmpeg has exited, via `recording.archive_part`, which refuses to replace an existing file. Every reader goes through `scan_raw_audio_sessions` and so sees finished parts only. Parts left in `recording_dir` are shown (`MeetingStatus.in_progress_parts`, `.recording_state`: `recording` while the session's `.lock` is flock-held by a recorder, else `interrupted`) and never moved or deleted by the code, and read only by `live.py`, which follows a part while it is written; a session with any of them is not `ready_for_pipeline` and `transcribe` refuses it.
- Marks: `cfg.marks_dir/YYYY/mark-{ts}-{UTC %Y%m%dT%H%M%S.%fZ}.json`, written by `marks.write_mark` the way enrollment events are, so an existing mark is never replaced.
- Enrollment events: `cfg.enrollments_dir/{UTC %Y%m%dT%H%M%S.%fZ}-{slug}.json`, flat, written by `speakers.write_event` (temp name + hard link, so an existing event is never replaced). The slug is `name.lower().replace(" ", "_")`, the same as the `speakers/<slug>/` cache dir.
- Transcripts: `transcripts_dir/YYYY/transcript-{ts}.md` (`pipeline.transcript_md_path`), JSON cache at `cfg.transcript_json_dir/YYYY/transcript-{ts}.json` (`pipeline.transcript_json_path`). The JSON is a bare list of segment dicts — several modules read it positionally, so it has no metadata wrapper.
- Summaries: `summaries_dir/YYYY/summary-{ts}.md` (`pipeline.summary_md_path`).
- Session context (language, calendar candidates, customer, verification): `cfg.transcript_json_dir/YYYY/context-{ts}.json` (`pipeline.context_path`). Until 2026-11-02 a verified customer was also written to `transcript-{ts}.customer.json`; those files were folded into the contexts and removed (backup in `~/.archive/hugin-meetings/migrations/`).
- Calendar metadata in transcripts is bracketed by `<!-- calendar-metadata:start -->` / `<!-- calendar-metadata:end -->` (constants `CALENDAR_METADATA_START/END`).
- Summary header is configurable (`summary_header`, default `## Meeting Summary`); `personal_section_header` optionally carves out an H3 for personal follow-ups.
- Speaker labels in transcripts match `SPEAKER_RE` (`speaker_01`, `SPEAKER_01`, optional `_p01` part suffix).

### Prompts

Summary + project-matcher prompts are plain Markdown templates in `src/hugin_meetings/prompts/` (shipped as package data). Resolution order — see `hugin.prompts.resolve_prompt`:

1. Explicit `meetings.summarize_prompt_path` / `meetings.project_matcher.prompt_path` in config.
2. `<base>_<lang>.md` for the active language (e.g. `summary_sv.md`).
3. `<base>_default.md` (English fallback, always shipped).

Files suffixed `.example.md` are starter templates for users to copy — they are never auto-picked. Matcher templates interpolate `{{candidate_context}}`, `{{calendar_lines}}`, `{{summary_body}}`, `{{internal_rules}}`, `{{evidence_rules}}`.

### Frontend integration contract

A frontend's job is narrow: **record, and show state**. It does not run the
pipeline — it hands off to the TUI, which drives transcription/summarization.
`frontends/gnome/` is the reference implementation of exactly this surface.

`frontends/chrome/` is not a recorder: an extension (black bird icon) that logs a
Meet or Teams tab through a native-messaging host (`hugin_meetings.tabhost`). It
talks to the recorder through files only (`hugin_meetings.tabs`): a link file per
tab session with a heartbeat and `status` active/ended, which the tray follows with
`tabs.TabWatch` (start or join a recording, no stop prompts while a tab is live,
stop when it ends). Its timeline is archived under `archive_dir("hugin-meetings")/tab/`
and read by the pipeline: the Meet or Teams meeting code picks the calendar event
(`calendar_match.event_conference_code`), the roster joins the invitation in the
speaker allowlist, and `tabnames` names the remaining sys-channel speakers from the
meters, one to one with margins, writing `tabnames-<session>.json` whose
enrollment questions the TUI asks on start (all questions first, then the
enrollments). `voicedata` adds questions of its own: a meeting where an enrolled
person was named by voice on a channel their profile lacks, or long after its
newest data, with a clear cosine to the profile, until the profile holds three
meetings (`voicedata-<session>.json`; never added without David's yes, since a
profile learning from its own names would reinforce its mistakes). Debug output (DOM, mutations, shared screens) still goes to
`~/out/hugin-tab/`; transcription copies the shared screens, named by meeting
time, to `~/out/hugin-meetings/shots/<session>/` (`shots.py`) and the summary
links them. See its README.

1. Record via `hugin_meetings.recording` — `RecordingSession(audio_dir=cfg.raw_audio_dir, recording_dir=cfg.recording_dir)`
   with `start()` / `stop()` / `rotate()`. It builds the `ffmpeg` command,
   writes each part into `recording_dir` and moves it to its archive path
   (`recording.raw_audio_part_path`, which includes the `YYYY/` subdir) when
   the part is finished. Don't reimplement the ffmpeg invocation, the filename
   layout or the move in the frontend.
2. Resolve input devices via `hugin_meetings.audio_routes`
   (`get_default_audio_routes()` to start, `current_audio_routes()` to watch
   for device changes; None when PipeWire cannot be inspected), not by
   parsing PipeWire yourself.
3. Read pipeline state via `hugin_meetings.pipeline.scan_recordings()` →
   `MeetingStatus.needs_pipeline` for a pending count.
   `scan_raw_audio_sessions()` is the rawer view if that is all you need.
4. Hand off processing by launching `hugin-meet-tui`
   (`cli_utils.resolve_sibling_bin("hugin-meet-tui")`). Frontends do **not**
   call `hugin-meet-transcribe` / `-summarize` / `-match-calendar` directly;
   those stages have ordering requirements the TUI owns.
5. Optionally surface upcoming meetings via `hugin_meetings.schedule`
   (journal-derived, plus the recorder reminder state). Stop reminders are
   repeating: `stop_reminder_candidate()` returns a `StopPrompt` (not a
   meeting) for the *latest* deadline that has passed, starting at the
   scheduled end — or `OPEN_ENDED_STOP_DELAY` after the start for a journal
   entry with no end time — and again every `STOP_PROMPT_INTERVAL` until the
   recording stops. Pass `recording_started_at` (see
   `RecordingSession.started_at`) so a recording that never matched a journal
   meeting is asked about too; without it those get no stop prompt at all.
   Mark a prompt with `prompt.state_key`, not `meeting.key`, or every repeat
   is suppressed. A start prompt must expire — pass
   `seconds_until_start_prompt_expires()` as the dialog's timeout and re-check
   `start_reminder_is_current()` before tagging the recording. A modal dialog
   holds a nested main loop, so one left unanswered stalls every other
   reminder, and a late yes would otherwise associate a fresh recording with a
   meeting that ended hours ago.

6. Optionally offer the live transcript by launching `hugin-meet-live run
   <session id> --open` (`cli_utils.resolve_sibling_bin`) as a process of its
   own, at the start of a recording or at any point during it. Stop it with
   SIGINT. Do not stop it when the recording stops: it ends by itself once it
   has read the last part. A frontend never imports `live`, which loads a
   speech model.

Don't expand this surface casually — frontends live in other repos and would break.

## Status

Early. Config boundary is stable; internals are still in flux.
