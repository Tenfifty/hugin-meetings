#!/usr/bin/env python3
"""GNOME panel indicator for toggling meeting audio recording."""

import logging
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import date, datetime

import gi
gi.require_version('Gtk', '3.0')
gi.require_version('AyatanaAppIndicator3', '0.1')
from gi.repository import Gtk, AyatanaAppIndicator3, Gio, GLib

from hugin_meetings import audio_routes
from hugin_meetings import pipeline as audio_pipeline
from hugin_meetings import recording
from hugin_meetings import schedule as meeting_schedule
from hugin_meetings import tabs
from hugin_meetings.cli_utils import resolve_sibling_bin
from hugin_meetings.config import load_config

_cfg = load_config()

AUDIO_TUI_BIN = resolve_sibling_bin("hugin-meet-tui")
LIVE_BIN = resolve_sibling_bin("hugin-meet-live")
USER_SHELL = os.environ.get("SHELL") or "/usr/bin/zsh"

AUDIO_DIR = _cfg.raw_audio_dir
RECORDING_DIR = _cfg.recording_dir
STATE_DIR = _cfg.recorder_state_dir
# Optional: path to a daily journal file. Recorder reads it to pre-populate
# today's scheduled meetings in the menu. Set journal_path in hugin.yaml
# (or meetings.journal_path) to enable; otherwise the feature is silently skipped.
JOURNAL_PATH = _cfg.journal_path
REMINDER_STATE_PATH = STATE_DIR / "recorder-reminders.json"
LIVE_LOG_DIR = _cfg.state_dir / "logs" / "live"
# The start prompt's third answer: record, with the live transcript.
RESPONSE_LIVE = 1
SEGMENT_MINUTES = recording.DEFAULT_SEGMENT_MINUTES
PENDING_REFRESH_SECONDS = 10
REMINDER_CHECK_SECONDS = 30
DEVICE_CHECK_SECONDS = 2
TAB_CHECK_SECONDS = 2
JOURNAL_SETTLE_MS = 1000
LOG_PATH = recording.DEFAULT_RECORDER_LOG_PATH
TERMINAL_CANDIDATES = [
    ["gnome-terminal", "--geometry=120x40", "--", USER_SHELL, "-lic"],
    ["kgx", "-e", USER_SHELL, "-lic"],
    ["x-terminal-emulator", "-geometry", "120x40", "-e", USER_SHELL, "-lic"],
]


logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


def _log_unhandled_exception(exc_type, exc_value, exc_traceback):
    logging.exception("Unhandled exception", exc_info=(exc_type, exc_value, exc_traceback))
    sys.__excepthook__(exc_type, exc_value, exc_traceback)


sys.excepthook = _log_unhandled_exception


class AudioRecorder:
    def __init__(self):
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        STATE_DIR.mkdir(parents=True, exist_ok=True)

        self.session = recording.RecordingSession(audio_dir=AUDIO_DIR, recording_dir=RECORDING_DIR)
        self.pending_count = 0
        self.pending_refresh_at = 0.0
        self.today = date.today()
        self.scheduled_meetings = []
        self.meeting_index = {}
        self.reminder_state = self._load_reminder_state()
        self._reset_reminder_state_for_today(persist=False)
        self.prompt_open = False
        # The dialog of that prompt, so a meeting tab can close it.
        self.open_prompt = None
        self.journal_monitor = None
        self.journal_reload_timer = None
        self.segment_timer = None
        self.live_process = None
        # Meeting tabs logged by the Chrome extension (hugin_meetings.tabs).
        self.tab_watch = tabs.TabWatch()

        self.indicator = AyatanaAppIndicator3.Indicator.new(
            "hugin-recorder",
            "audio-input-microphone",
            AyatanaAppIndicator3.IndicatorCategory.APPLICATION_STATUS,
        )
        self.indicator.set_status(AyatanaAppIndicator3.IndicatorStatus.ACTIVE)
        self._build_menu()
        self._reload_journal_meetings()
        self._watch_journal()
        GLib.timeout_add_seconds(1, self._update_status)
        GLib.timeout_add_seconds(REMINDER_CHECK_SECONDS, self._check_reminders)
        GLib.timeout_add_seconds(DEVICE_CHECK_SECONDS, self._check_audio_device_changes)
        GLib.timeout_add_seconds(TAB_CHECK_SECONDS, self._check_tabs)

    @property
    def is_recording(self):
        return self.session.recording

    @property
    def is_live(self):
        return self.live_process is not None and self.live_process.poll() is None

    def _load_reminder_state(self):
        return meeting_schedule.load_reminder_state(REMINDER_STATE_PATH)

    def _save_reminder_state(self):
        meeting_schedule.save_reminder_state(REMINDER_STATE_PATH, self.reminder_state)

    def _reset_reminder_state_for_today(self, persist=True):
        self.reminder_state, changed = meeting_schedule.reset_reminder_state_for_today(
            self.reminder_state
        )
        if changed and persist:
            self._save_reminder_state()

    def _reload_journal_meetings(self):
        try:
            self.today = date.today()
            self._reset_reminder_state_for_today()
            self.scheduled_meetings = meeting_schedule.load_todays_journal_meetings(
                JOURNAL_PATH, self.today
            )
            # The recording's meeting is left alone even when it is missing
            # from what was just read. A journal caught mid-write reads as
            # empty, and dropping the association then cost every recording
            # its meeting once the start grace had passed (2026-10-14). A key
            # missing from the index already reads as "no meeting" to the stop
            # reminder, and the association is cleared when the recording stops.
            self.meeting_index = {meeting.key: meeting for meeting in self.scheduled_meetings}
            logging.info("Loaded %d journal meetings for %s", len(self.scheduled_meetings), self.today)
        except Exception:
            logging.exception("Failed to reload journal meetings")

    def _watch_journal(self):
        if JOURNAL_PATH is None:
            return
        journal_file = Gio.File.new_for_path(str(JOURNAL_PATH))
        self.journal_monitor = journal_file.monitor_file(Gio.FileMonitorFlags.NONE, None)
        self.journal_monitor.connect("changed", self._on_journal_changed)

    def _on_journal_changed(self, *_args):
        # One save arrives as several events, the first often while the file
        # is still truncated. Read it once, after the writes have settled.
        if self.journal_reload_timer:
            GLib.source_remove(self.journal_reload_timer)
        self.journal_reload_timer = GLib.timeout_add(
            JOURNAL_SETTLE_MS, self._reload_journal_after_settle
        )

    def _reload_journal_after_settle(self):
        self.journal_reload_timer = None
        self._reload_journal_meetings()
        return False

    def _set_recording_meeting(self, meeting_key):
        self.reminder_state = meeting_schedule.set_recording_meeting(
            self.reminder_state, meeting_key
        )
        self._save_reminder_state()

    def _clear_recording_meeting(self):
        if self.reminder_state.get("recording_meeting_key") is None:
            return
        self.reminder_state = meeting_schedule.set_recording_meeting(
            self.reminder_state, None
        )
        self._save_reminder_state()

    def _mark_prompted(self, kind, meeting_key):
        self.reminder_state, changed = meeting_schedule.mark_prompted(
            self.reminder_state, kind, meeting_key
        )
        if changed:
            self._save_reminder_state()

    def _start_recording(self, meeting_key=None, live=False):
        if self.is_recording:
            return

        mic_source, system_source = audio_routes.get_default_audio_routes()
        try:
            self.session.start(mic_source, system_source)
        except Exception:
            logging.exception("Failed to start recording")
            self._teardown_recording()
            raise

        # One timer for the session, not one per track: session.rotate keeps
        # the two tracks' part numbers aligned.
        self.segment_timer = GLib.timeout_add_seconds(
            SEGMENT_MINUTES * 60, self._rotate_segment
        )

        self.toggle_item.set_label("Stop Recording")
        if meeting_key:
            self._set_recording_meeting(meeting_key)
        else:
            self._clear_recording_meeting()
            self._maybe_associate_current_recording(datetime.now())
        self._update_icon()
        if live:
            self._start_live()

    def _start_live(self):
        """Start the live transcript for the recording that is going on.

        A process of its own: it loads a speech model, which has no place in
        the tray, and whatever happens to it the recording goes on. It follows
        the parts as they are written, from the first one, so starting it late
        loses nothing. It ends by itself when the recording does, once it has
        read the last part, which is why stopping a recording does not stop it.
        """
        session_id = self.session.session_id
        if not session_id or self.is_live:
            return
        try:
            LIVE_LOG_DIR.mkdir(parents=True, exist_ok=True)
            with (LIVE_LOG_DIR / f"{session_id}.log").open("ab") as log_file:
                self.live_process = subprocess.Popen(
                    [LIVE_BIN, "run", session_id, "--open"],
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            logging.info("Started live transcript for %s (pid %d)", session_id, self.live_process.pid)
        except Exception:
            logging.exception("Failed to start the live transcript")
            self.live_process = None
            self.status_item.set_label("Could not start the live transcript")
        self._update_live_item()

    def _stop_live(self):
        if self.is_live:
            logging.info("Stopping live transcript (pid %d)", self.live_process.pid)
            self.live_process.send_signal(signal.SIGINT)
        self._update_live_item()

    def _update_live_item(self):
        if not self.is_recording:
            label = "Start Live Recording"
        elif self.is_live:
            label = "Stop Live Transcript"
        else:
            label = "Start Live Transcript"
        self.live_item.set_label(label)

    def _stop_recording(self):
        if not self.is_recording:
            return
        self._teardown_recording()

    def _teardown_recording(self):
        if self.segment_timer:
            GLib.source_remove(self.segment_timer)
            self.segment_timer = None
        self.session.stop()
        self.toggle_item.set_label("Start Recording")
        self._clear_recording_meeting()
        self._update_icon()
        self._update_live_item()

    def _rotate_segment(self):
        try:
            self.session.rotate()
        except Exception:
            logging.exception("Failed to rotate recording to its next part")
            # The timer source ends with this return; teardown must not remove it.
            self.segment_timer = None
            self._teardown_recording()
            self.status_item.set_label("Recorder error while rotating")
            return False
        return True

    def _rotate_recording_to_sources(self, mic_source, system_source):
        logging.info(
            "Audio device change detected; rotating recording "
            "mic=%s->%s sys=%s->%s",
            self.session.mic.source,
            mic_source,
            self.session.system.source,
            system_source,
        )
        try:
            self.session.rotate(mic_source, system_source)
        except Exception:
            logging.exception("Failed to rotate recording after audio device change")
            self._teardown_recording()
            self.status_item.set_label("Recorder error after device change")
            raise

    def _check_audio_device_changes(self):
        try:
            if not self.is_recording:
                return True
            current_routes = audio_routes.current_audio_routes()
            if current_routes is None:
                return True
            mic_source, system_source = current_routes
            if (
                mic_source == self.session.mic.source
                and system_source == self.session.system.source
            ):
                return True
            self._rotate_recording_to_sources(mic_source, system_source)
        except Exception:
            logging.exception("Failed during audio device change check")
        return True

    def _prompt_yes_no(self, title, text, secondary, timeout_seconds=None):
        response = self._prompt(title, text, secondary, timeout_seconds=timeout_seconds)
        return response == Gtk.ResponseType.YES

    def _prompt(
        self,
        title,
        text,
        secondary,
        buttons=(("No", Gtk.ResponseType.NO), ("Yes", Gtk.ResponseType.YES)),
        timeout_seconds=None,
    ):
        """Ask, and return the response id of the button that was clicked."""
        dialog = Gtk.MessageDialog(
            transient_for=None,
            flags=0,
            message_type=Gtk.MessageType.QUESTION,
            buttons=Gtk.ButtonsType.NONE,
            text=text,
        )
        dialog.set_title(title)
        dialog.format_secondary_text(secondary)
        dialog.set_keep_above(True)
        # The prompt pops up while David is typing elsewhere, and a stray
        # keystroke answered it at random (Enter hit the default, a letter a
        # mnemonic). It answers to the mouse only: it does not take focus, has
        # no mnemonics or default, and swallows every key. The focus hints
        # alone are not enough, since Wayland may ignore them.
        dialog.set_accept_focus(False)
        dialog.set_focus_on_map(False)
        for label, response_id in buttons:
            dialog.add_button(label, response_id)
            dialog.get_widget_for_response(response_id).set_can_focus(False)
        dialog.connect("key-press-event", lambda *_: True)
        # An unanswered dialog holds a nested main loop, which stalls every
        # other reminder behind it. A prompt that has gone stale answers itself.
        expiry = None
        if timeout_seconds:
            def expire():
                nonlocal expiry
                expiry = None  # a source that has fired must not be removed again
                dialog.response(Gtk.ResponseType.NO)
                return False

            expiry = GLib.timeout_add_seconds(timeout_seconds, expire)
        self.prompt_open = True
        self.open_prompt = dialog
        try:
            response = dialog.run()
        finally:
            self.prompt_open = False
            self.open_prompt = None
            if expiry:
                GLib.source_remove(expiry)
            dialog.destroy()
        return response

    def _maybe_associate_current_recording(self, now):
        meeting = meeting_schedule.associate_current_recording(
            self.scheduled_meetings,
            self.reminder_state,
            now,
            is_recording=self.is_recording,
        )
        if meeting:
            logging.info("Associating current recording with %s", meeting.title)
            self._set_recording_meeting(meeting.key)

    def _check_start_reminders(self, now):
        meeting = meeting_schedule.start_reminder_candidate(
            self.scheduled_meetings,
            self.reminder_state,
            now,
            is_recording=self.is_recording,
        )
        if not meeting:
            return

        logging.info("Prompting to start recording for %s", meeting.title)
        response = self._prompt(
            "Start recording?",
            f'Record "{meeting.title}" now?',
            f"Scheduled time: {meeting.time_label}",
            buttons=(
                ("No", Gtk.ResponseType.NO),
                ("Yes", Gtk.ResponseType.YES),
                ("Yes, live", RESPONSE_LIVE),
            ),
            timeout_seconds=meeting_schedule.seconds_until_start_prompt_expires(
                meeting, now
            ),
        )
        self._mark_prompted("start", meeting.key)
        live = response == RESPONSE_LIVE
        should_record = live or response == Gtk.ResponseType.YES
        if not should_record or self.is_recording:
            return

        # The answer can arrive long after the question. Record either way, but
        # only tag the recording with the meeting while that is still true.
        answered_at = datetime.now()
        if meeting_schedule.start_reminder_is_current(meeting, answered_at):
            self._start_recording(meeting.key, live=live)
        else:
            logging.info(
                "Start prompt for %s answered at %s, too late to associate",
                meeting.title,
                answered_at.strftime("%H:%M:%S"),
            )
            self._start_recording(live=live)

    def _notify(self, summary, body=""):
        try:
            subprocess.Popen(
                ["notify-send", "--app-name=Hugin", "--icon=audio-input-microphone", summary, body],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            logging.exception("Could not show a notification: %s", summary)

    def _check_tabs(self):
        """Follow the meeting tabs the Chrome extension logs (``tabs.TabWatch``).

        A tab starts a recording, or joins the one going; its meeting ending
        stops it. While a followed tab is live no stop prompt is shown.
        """
        try:
            now = time.time()
            links = tabs.read_links()
            for action in self.tab_watch.step(links, now, recording=self.is_recording):
                self._on_tab_action(action)
            for link in tabs.expired_links(links, now, self.tab_watch.followed):
                tabs.remove_link(link.tab)
        except Exception:
            logging.exception("Failed during meeting-tab check")
        return True

    def _on_tab_action(self, action):
        link = action.link
        title = link.title or link.tab
        logging.info("Meeting tab %s: %s (%s)", link.tab, action.kind, link.reason or link.status)
        if action.kind in ("start", "link"):
            self._close_prompt_for_tab()
        if action.kind == "start":
            self._start_recording()
            self._notify("Recording the meeting", title)
        elif action.kind == "link":
            self._notify("Following the meeting tab", title)
        elif action.kind == "stop":
            self._stop_recording()
            self._notify("Meeting over, recording stopped", f"{title} ({link.reason})")
        elif action.kind == "lost" and self.is_recording:
            self._notify(
                "Lost the meeting tab",
                f"{title}: no word from the extension. Still recording; stop it by hand.",
            )

    def _close_prompt_for_tab(self):
        """A meeting tab now drives the recording: answer an open prompt No.

        The start prompt would only offer a second recording beside the one
        the tab starts (an answer of Yes is ignored then anyway), and a stop
        prompt is not shown while a tab is followed. No still marks the
        meeting as prompted, so it is not asked again.
        """
        if self.open_prompt is None:
            return
        logging.info("Closing the open prompt: a meeting tab is recording")
        self.open_prompt.response(Gtk.ResponseType.NO)

    def _check_stop_reminders(self, now):
        self._maybe_associate_current_recording(now)
        # A followed meeting tab says when the meeting ends; asking would only
        # interrupt the meeting.
        if self.tab_watch.holds_recording():
            return
        prompt = meeting_schedule.stop_reminder_candidate(
            self.meeting_index,
            self.reminder_state,
            now,
            is_recording=self.is_recording,
            recording_started_at=self.session.started_at,
        )
        if not prompt:
            return

        logging.info(
            "Prompting to stop recording for %s (reminder %d, key %s)",
            prompt.title,
            prompt.index + 1,
            prompt.state_key,
        )
        if prompt.meeting is not None:
            question = f'Stop recording for "{prompt.meeting.title}"?'
        else:
            question = "Still recording. Stop?"
        should_stop = self._prompt_yes_no("Stop recording?", question, prompt.detail)
        self._mark_prompted("stop", prompt.state_key)
        if should_stop and self.is_recording:
            self._stop_recording()

    def _check_reminders(self):
        # A dialog runs its own nested main loop, so this timer keeps firing
        # while one is open. Without the guard an unanswered prompt stacks up.
        if self.prompt_open:
            return True
        try:
            self._reset_reminder_state_for_today()
            # The association only describes a running recording. Letting it
            # outlive one is what made a later, unrelated recording inherit it.
            if not self.is_recording:
                self._clear_recording_meeting()
            now = datetime.now()
            self._check_start_reminders(now)
            self._check_stop_reminders(now)
        except Exception:
            logging.exception("Failed during reminder check")
        return True

    def _build_menu(self):
        menu = Gtk.Menu()

        self.toggle_item = Gtk.MenuItem(label="Start Recording")
        self.toggle_item.connect("activate", self._on_toggle)
        menu.append(self.toggle_item)

        # Idle: record with the live transcript. Recording: turn the live
        # transcript on or off; it can be turned on at any point.
        self.live_item = Gtk.MenuItem(label="Start Live Recording")
        self.live_item.connect("activate", self._on_live)
        menu.append(self.live_item)

        self.status_item = Gtk.MenuItem(label="Idle")
        self.status_item.set_sensitive(False)
        menu.append(self.status_item)

        self.pending_item = Gtk.MenuItem(label="Pending pipeline: 0")
        self.pending_item.set_sensitive(False)
        menu.append(self.pending_item)

        self.next_meeting_item = Gtk.MenuItem(label="Next meeting: -")
        self.next_meeting_item.set_sensitive(False)
        menu.append(self.next_meeting_item)

        open_tui_item = Gtk.MenuItem(label="Open Audio TUI")
        open_tui_item.connect("activate", self._on_open_tui)
        menu.append(open_tui_item)

        sep = Gtk.SeparatorMenuItem()
        menu.append(sep)

        quit_item = Gtk.MenuItem(label="Quit")
        quit_item.connect("activate", self._on_quit)
        menu.append(quit_item)

        menu.show_all()
        self.indicator.set_menu(menu)

    def _on_toggle(self, _):
        try:
            if self.is_recording:
                self._stop_recording()
            else:
                self._start_recording()
        except Exception:
            logging.exception("Failed to toggle recording")
            self.status_item.set_label("Error while toggling recording")

    def _on_live(self, _):
        try:
            if not self.is_recording:
                self._start_recording(live=True)
            elif self.is_live:
                self._stop_live()
            else:
                self._start_live()
        except Exception:
            logging.exception("Failed to toggle the live transcript")
            self.status_item.set_label("Error while toggling the live transcript")

    def _update_icon(self):
        if self.is_recording:
            self.indicator.set_icon_full("media-record", "Recording")
        elif self.pending_count > 0:
            self.indicator.set_icon_full("dialog-warning", "Pending audio processing")
        else:
            self.indicator.set_icon_full("audio-input-microphone", "Idle")

    def _refresh_pending_count(self):
        now = time.time()
        if now < self.pending_refresh_at:
            return

        try:
            recordings = audio_pipeline.scan_recordings()
            self.pending_count = sum(1 for rec in recordings if rec.needs_pipeline)
        except Exception:
            # The recorder should keep working even if pipeline state inspection fails.
            logging.exception("Failed to refresh pending pipeline count")

        self.pending_refresh_at = now + PENDING_REFRESH_SECONDS

    def _update_status(self):
        try:
            self._refresh_pending_count()

            parts = []
            if self.session.mic.recording:
                parts.append(f"Mic {self.session.mic.elapsed_str()}")
            if self.session.system.recording:
                parts.append(f"Sys {self.session.system.elapsed_str()}")
            if self.is_live:
                parts.append("Live")
            self.status_item.set_label(" | ".join(parts) if parts else "Idle")
            self._update_live_item()
            self.pending_item.set_label(f"Pending pipeline: {self.pending_count}")
            self.next_meeting_item.set_label(f"Next meeting: {self._next_meeting_label()}")
            self._update_icon()
        except Exception:
            logging.exception("Failed during status update")
            self.status_item.set_label("Recorder error")
        return True  # keep timer alive

    def _next_meeting_label(self):
        return meeting_schedule.next_meeting_label(self.scheduled_meetings, datetime.now())

    def _on_open_tui(self, _):
        command = (
            "printf '\\033[8;40;120t'; "
            f"{shlex.quote(AUDIO_TUI_BIN)}; "
            f"exec {shlex.quote(USER_SHELL)} -i"
        )
        env = os.environ.copy()
        # The snap GTK variables are already unset by launcher.sh, the only way
        # the tray is started.
        for var in (
            # Name the terminal tab the tray was started from. gnome-terminal
            # opens the new window relative to it and fails outright once that
            # tab is closed (2026-10-15).
            "GNOME_TERMINAL_SCREEN",
            "GNOME_TERMINAL_SERVICE",
        ):
            env.pop(var, None)

        for terminal_cmd in TERMINAL_CANDIDATES:
            try:
                with LOG_PATH.open("ab") as log_file:
                    process = subprocess.Popen(
                        [*terminal_cmd, command],
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=log_file,
                        stdin=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                logging.info("Launched audio-tui via %s", terminal_cmd[0])
                self.status_item.set_label("Opened Audio TUI")
                # gnome-terminal only hands the request to its server and
                # exits; a window that never opened shows up as its exit code.
                GLib.child_watch_add(
                    GLib.PRIORITY_DEFAULT,
                    process.pid,
                    self._on_terminal_exited,
                    (terminal_cmd[0], process),
                )
                return
            except FileNotFoundError:
                continue
            except Exception:
                logging.exception("Failed to launch audio-tui via %s", terminal_cmd[0])
                self.status_item.set_label("Failed to open Audio TUI")
                return

        logging.error("No terminal emulator found for audio-tui launch")
        self.status_item.set_label("No terminal found for Audio TUI")

    def _on_terminal_exited(self, _pid, wait_status, launch):
        # The Popen rides along only so it is not collected, and reaped behind
        # GLib's back, before this watch has seen the exit.
        terminal, _process = launch
        try:
            GLib.spawn_check_wait_status(wait_status)
        except GLib.Error as exc:
            logging.error(
                "%s failed to open Audio TUI (%s); its stderr is above", terminal, exc.message
            )
            self.status_item.set_label("Failed to open Audio TUI")

    def _on_quit(self, _):
        self._stop_recording()
        Gtk.main_quit()


def main():
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    logging.info("Starting Hugin audio recorder")
    AudioRecorder()
    Gtk.main()


if __name__ == "__main__":
    main()
