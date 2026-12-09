# Hugin for Chrome (prototype)

Logs a Google Meet or Teams tab for hugin-meetings. Click the black bird in a Meet or Teams tab to
start, click again to stop; closing the tab or leaving Meet also stops it.
Not yet connected to the recorder: this phase collects raw data from real
meetings so the extractors (who speaks, who is present, when the call ends)
can be written against it.

## Install

```
./install.sh
```

registers the native-messaging host with Google Chrome. Then open
`chrome://extensions`, turn on Developer mode, choose "Load unpacked" and
pick `extension/`. The `key` in `manifest.json` pins the extension id to
`hmohegcflliaolhabbeaejjbjjkfiidi`, which the host registration allows.
A Meet tab that was open before the extension was loaded needs a reload.

Every change that needs a reload in `chrome://extensions` bumps the last
digit of `version` in `manifest.json`, so the version shown there tells
whether the new code is running. Each session's `start` record carries it.

## What it writes

`~/out/hugin-tab/<YYYYMMDD-HHMMSS>-<meet-code>/` (override with
`HUGIN_TAB_OUT`), one directory per click:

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
- `host/hugin_meet_tab_host.py`: the native host, standard library only
- `make_icons.py`: renders `extension/icons/`: the black bird emoji on a light purple disc
- `tests/`: host tests (`pytest frontends/chrome/tests`)
