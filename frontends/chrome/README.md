# Hugin for Chrome (prototype)

Logs a Google Meet or Teams tab for hugin-meetings. Click the black bird in a
Meet or Teams tab to start, click again to stop; closing the tab or leaving
Meet also stops it.

The click also drives the recorder (`hugin_meetings/tabs.py`): the host
starts the tray if it is not running, the tray starts a recording (or joins
the one going), asks no stop questions while the tab is live, and stops the
recording with a notification when Meet shows its end screen or the session
stops. The pipeline then uses the tab's timeline to find the calendar event
by its Meet code, to let the people in the meeting be named by voice, and
to name the remaining speakers from the meters (`hugin_meetings/tabnames.py`,
dry run: `hugin-meet-tabnames <recording>`). The end screen and the meters
are read on Meet only; on Teams the tab still logs everything for debugging.

## Install

```
./install.sh
```

registers the native-messaging host (`hugin-meet-tabhost`, from the
hugin-meetings package, so install that first) with Google Chrome. Then open
`chrome://extensions`, turn on Developer mode, choose "Load unpacked" and
pick `extension/`. The `key` in `manifest.json` pins the extension id to
`hmohegcflliaolhabbeaejjbjjkfiidi`, which the host registration allows.
A Meet tab that was open before the extension was loaded needs a reload.

Every change that needs a reload in `chrome://extensions` bumps the last
digit of `version` in `manifest.json`, so the version shown there tells
whether the new code is running. Each session's `start` record carries it.

## What it writes

One tab session per click, `<YYYYMMDD-HHMMSS>-<meet-code>` (`teams` for Teams):

- the timeline, the records below less the debug-only ones (`attr`, `text`,
  `children`, `mutation_summary`, `dom`, `shot_sample`, `state_videos`), in
  the state dir while written and in the archive,
  `<archive_root>/hugin-meetings/tab/YYYY/<tab>.jsonl`, once it stops
- the link to the recorder, `<state_dir>/tab/links/<tab>.json`: `status`
  active or ended, refreshed every 5 s
- the debug log, `~/out/hugin-tab/<tab>/` (override with `HUGIN_TAB_OUT`):

- `events.jsonl`: every record in arrival order, `t` in epoch ms. Exact
  audio start for lining these up with a recording: the recorder's
  `*.start.json` beside each part
  - `start` / `stop` / `resume` / `host_eof` / `host_error`: session life;
    `host_eof` without a `stop` before it means the port closed unexpectedly
  - `meter` (Meet): a participant's audio-level class when it changes, from
    the People panel (`src: list`) or a tile (`src: tile`); `on` is false
    only for the silent class. The panel is the one to use; open it
  - `roster` (Meet): participants by id with name and microphone state
    (`muted` true/false/null, `mic` the button label it came from), when any
    of it changes; `panel: false` means the list was closed, so someone
    missing is not someone who left
  - `visibility`: the tab shown or hidden
  - `attr` / `text` / `children`: DOM mutations, in full inside participant
    tiles and list items, as counts per second elsewhere (`mutation_summary`)
  - `state_participants` / `state_presenting` / `state_ended` /
    `state_videos`: a first guess at structure, logged when it changes
  - `shot_sample`: each 2 s sample of the shared screen with its block-change
    fractions and the verdict (`save`, `unchanged`, `moving`, `too_soon`,
    `rate_capped`)
- `dom/<t>.html.gz`: the whole DOM every 10 s, when it changed
- `shots/<t>.jpg`: the shared screen when it has changed and settled
- `../host-errors.log`: host failures across sessions

## Layout

- `extension/background.js`: service worker, one native port per logged tab
- `extension/content.js`: what is read from the Meet page; tuning constants
  at the top
- the native host is `hugin_meetings/tabhost.py` in the package, its tests
  `tests/test_tabhost.py`
- `make_icons.py`: renders `extension/icons/`: the black bird emoji on a light purple disc
