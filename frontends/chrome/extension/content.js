// Hugin content script for Google Meet and Teams on the web. Idle until the
// black bird is clicked. On Teams it runs in every frame (the meeting stage may
// sit in an iframe); records from a frame other than the top one carry
// `frame` with that frame's URL.
//
// Compact timelines on Meet, read off the People panel (2026-12-09: the
// panel keeps its meters and names while Meet moves the tiles into its
// floating window, and each tile has two meter elements that get mixed up):
//   - meter: a participant's audio-level class, logged when it changes
//   - roster: participants with name and microphone state, when it changes;
//     panel=false says the list was closed, so a missing name is not a leave
//   - visibility: the tab shown or hidden
//   - pip: Meet's floating window, whether it is reachable and what it holds
//     (a probe, see readPip)
// Teams (seen 2026-12-09, the guest web client) has no People-panel meters:
// each remote tile, div[data-tid="video-item-container-<Name>"], holds a
// voice-level-stream-outline whose class gains vdi-frame-occlusion while the
// person speaks (a 1 s clock, about 2 s of hangover). That becomes `meter`
// with src "tile" and the display name as pid, and the tiles become `roster`
// (panel=false: the People panel's markup is not known yet). Remote mute is
// only a swapped icon; your own comes from the toolbar's mic button.
//
// These are what the extractors use. Under them the debug logging stays,
// for Teams and for whatever Meet changes next:
//   - the whole DOM every DOM_EVERY_MS (skipped when unchanged), Meet only:
//     Teams ran two meetings with no fixes (2026-12-17, 12-18) and stopped
//   - attribute/text/child mutations, in full inside participant tiles and
//     list items (where the speaking indicator should live), as counts
//     elsewhere
//   - a first guess at structure: participants, who presents, call ended
//   - a JPEG of the shared screen whenever it has changed
// Selectors lean on data-participant-id, role and aria-label: Meet's class
// names and jsname values are obfuscated and change between releases.

(() => {
  const DOM_EVERY_MS = 10_000;
  const STATE_EVERY_MS = 2_000;
  const SHOT_SAMPLE_MS = 2_000;
  const FLUSH_EVERY_MS = 1_000;
  const MAX_MUTATIONS_PER_FLUSH = 3_000;
  // Shared-screen frames. The screen is sampled as a 128x72 grey thumbnail
  // cut into 16x9 blocks of 8x8; a block has changed when its mean absolute
  // difference exceeds BLOCK_DIFF (0-255). A cursor or codec noise moves a
  // block or two at most; a new slide moves most of them. A frame is saved
  // when it differs from the last saved one in CHANGED_FRACTION of the
  // blocks, has settled (differs from the previous sample in at most
  // STABLE_FRACTION), and the rate limits allow it. Every sample is logged
  // as shot_sample so these numbers can be tuned on a real meeting.
  const THUMB_W = 128, THUMB_H = 72, BLOCK = 8;
  const BLOCK_DIFF = 10;
  const CHANGED_FRACTION = 0.05;
  const STABLE_FRACTION = 0.02;
  const MIN_SHOT_INTERVAL_MS = 10_000;
  // A share that keeps moving (a video) never settles, so it gets a frame
  // every MOVING_SHOT_EVERY_MS instead (2026-12-11: 15 minutes of a video
  // demo gave 4 frames, all from its pauses).
  const MOVING_SHOT_EVERY_MS = 60_000;
  const MAX_SHOTS_PER_WINDOW = 30;
  const SHOT_WINDOW_MS = 10 * 60_000;
  const TEXT_CAP = 300;

  const END_TEXTS = [
    "You left the meeting", "You've left the meeting", "The call has ended",
    "Return to home screen", "Rejoin", "The meeting has ended", "This meeting has ended",
    "Mötet har avslutats", "Du lämnade mötet", "Du har lämnat mötet", "Samtalet har avslutats",
    "Tillbaka till startskärmen", "Gå med igen",
  ];
  const PRESENTING_RE = /^(.+?) \((Presenting|Presenterar)[^)]*\)$/;
  // Teams' wording for someone sharing is not seen yet (2026-12-09): guesses.
  const TEAMS_PRESENTING_RE = /^(.+?) (is presenting|is sharing|presenterar|delar (sin )?skärm)/i;

  // Meet's audio-level meter (seen 2026-12-09): an element with this jsname
  // whose class holds one of these tokens. Only SILENT is known for certain;
  // the order of the other four is not.
  const METER_JSNAME = "QgSmzd";
  const SILENT = "gjg47c";
  const METER_LEVELS = new Set([SILENT, "OgVli", "HX2H7", "Oaajhc", "wEsLMd"]);
  // Of a tile's two meter elements, the one built like the panel's.
  const TILE_METER_CLASS = "IisKdb";
  const ROSTER_EVERY_MS = 1_000;
  const PIP_EVERY_MS = 1_000;
  // Microphone state from the buttons on a People-panel row (English UI).
  const MUTED_RE = /can't unmute|microphone is off/i;
  const UNMUTED_RE = /^Mute .+'s microphone$/;
  // Written into the page by the Claude in Chrome extension; not Meet's.
  const IGNORED_ATTRS = new Set(["data-claude-in-chrome"]);

  // Teams. The tile's data-tid carries the display name after this prefix.
  const TEAMS_TILE_PREFIX = "video-item-container-";
  // A tile with the camera off has no container, only its stream element
  // named by data-tid beside an avatar (2026-12-11), in the same menuitem.
  const TEAMS_TILE_SEL = `[data-tid^="${TEAMS_TILE_PREFIX}"], [role="menuitem"]`;
  const TEAMS_STREAM_SEL = '[data-stream-type="Video"][data-tid]';
  // Participants panel rows: data-tid="attendeesInMeeting-<Name>", the mic
  // state in a data-cid roster-participant-muted/-unmuted icon.
  const TEAMS_PANEL_PREFIX = "attendeesInMeeting-";
  const TEAMS_OUTLINE_TID = "voice-level-stream-outline";
  const TEAMS_SPEAKING_CLASS = "vdi-frame-occlusion";
  // First path of the microphone icon beside a tile's name: off, on.
  const TEAMS_MIC_OFF_PATH = "M12 5v4.879";
  const TEAMS_MIC_ON_PATH = "M10 13C11.6569";
  const TEAMS_SELF_MIC_RE = /^(Unmute|Mute) mic|^(Slå på|Stäng av) mikrofon/;
  const TEAMS_SHARING_RE = /^(Stop sharing|Sluta dela)$/;
  // A call timer ("00:03", "01:02:14") changes the page every second.
  const CLOCK_RE = /^\d{1,2}:\d{2}(:\d{2})?$/;
  const CLOCK_IN_HTML_RE = />\d{1,2}:\d{2}(:\d{2})?</g;

  let session = null;
  let timers = [];
  let observer = null;
  let queue = [];
  let dropped = 0;
  let quietCounts = {};
  let lastState = {};
  let savedThumb = null;
  let prevThumb = null;
  let shotTimes = [];
  let meterLevels = {};
  let lastRoster = null;
  let lastDomKey = null;
  let movingSince = null;
  let pipDoc = null;
  let pipWin = null;
  let pipObserver = null;
  let lastPip = null;
  let lastPipDomKey = null;

  const now = () => Date.now();
  const frame = window === window.top ? {} : { frame: location.href.slice(0, 300) };

  function push(type, data) {
    queue.push({ type, t: now(), ...frame, ...data });
  }

  function sendRecord(record) {
    if (!session) return;
    chrome.runtime.sendMessage({ kind: "record", session, record })
      .catch((e) => console.warn("[hugin] send failed", e));
  }

  function flush() {
    if (!session) return;
    if (dropped || Object.keys(quietCounts).length) {
      push("mutation_summary", { dropped, outside_tiles: quietCounts });
      dropped = 0;
      quietCounts = {};
    }
    if (!queue.length) return;
    const events = queue;
    queue = [];
    chrome.runtime.sendMessage({ kind: "events", session, events })
      .catch((e) => console.warn("[hugin] send failed", e));
  }

  function clip(s) {
    if (s == null) return null;
    s = String(s);
    return s.length > TEXT_CAP ? s.slice(0, TEXT_CAP) + "…" : s;
  }

  function describe(node) {
    const el = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
    if (!el) return {};
    const tile = el.closest("[data-participant-id]");
    const d = {
      tag: el.tagName.toLowerCase(),
      jsname: el.getAttribute("jsname"),
      cls: clip(el.getAttribute("class")),
      label: clip(el.getAttribute("aria-label")),
      role: el.getAttribute("role"),
      pid: tile ? tile.getAttribute("data-participant-id") : null,
      in_list: !!el.closest('[role="listitem"]'),
    };
    if (!IS_MEET) {
      d.tid = el.getAttribute("data-tid");
      d.pid = teamsTileName(teamsTile(el));
    }
    return d;
  }

  // On Meet the signal should be in participant tiles and list items; on
  // Teams nobody knows yet, so everything is logged in full there.
  const IS_MEET = location.hostname === "meet.google.com";

  function teamsTile(el) {
    return el?.closest(`[data-tid^="${TEAMS_TILE_PREFIX}"]`) || el?.closest('[role="menuitem"]') || null;
  }

  function teamsTileName(tile) {
    const tid = tile?.getAttribute("data-tid");
    if (tid && tid.startsWith(TEAMS_TILE_PREFIX)) return tid.slice(TEAMS_TILE_PREFIX.length);
    if (!tile || tile.getAttribute("role") !== "menuitem") return null;
    if (tile.querySelector(`[data-tid^="${TEAMS_TILE_PREFIX}"]`)) return null;
    return tile.querySelector(TEAMS_STREAM_SEL)?.getAttribute("data-tid") || null;
  }

  function interesting(d, attr) {
    return !IS_MEET || d.pid !== null || d.in_list || (attr || "").startsWith("aria-");
  }

  function meterLevel(cls) {
    for (const tok of (cls || "").split(/\s+/)) if (METER_LEVELS.has(tok)) return tok;
    return null;
  }

  // The compact meter timeline; called for every class change.
  function onMeterChange(el) {
    if (el.getAttribute("jsname") !== METER_JSNAME) return;
    const cls = el.getAttribute("class");
    const level = meterLevel(cls);
    const row = el.closest("[data-participant-id]");
    if (!level || !row) return;
    let src;
    if (el.closest('[role="listitem"]')) src = "list";
    else if ((cls || "").split(/\s+/).includes(TILE_METER_CLASS)) src = "tile";
    else return;
    const pid = row.getAttribute("data-participant-id");
    const key = `${src} ${pid}`;
    if (meterLevels[key] === level) return;
    meterLevels[key] = level;
    push("meter", { pid, src, level, on: level !== SILENT });
  }

  // Teams: the speaking outline of one tile; called on its class changes
  // and from the roster poll (a tile can appear already speaking).
  function onTeamsOutline(el) {
    if (el.getAttribute("data-tid") !== TEAMS_OUTLINE_TID) return;
    const name = teamsTileName(teamsTile(el));
    if (!name) return;
    const on = el.classList.contains(TEAMS_SPEAKING_CLASS);
    const key = `tile ${name}`;
    if (meterLevels[key] === on) return;
    meterLevels[key] = on;
    push("meter", { pid: name, src: "tile", on });
  }

  // Meet's floating window. While its tab is hidden Meet moves the tiles
  // into a window of its own (2026-12-11: the tab hidden 60 % of a meeting,
  // its meters and a whole share lost), presumably a Document
  // Picture-in-Picture window. A probe for now: `pip` says whether that
  // window can be reached from here and what it holds, its DOM is dumped
  // beside the page's, and its tile meters are logged as src "pip" (and
  // "pip_other" for a tile's second meter element), which naming ignores
  // until a meeting shows they are live.
  function onPipMutations(records) {
    for (const r of records) if (r.attributeName === "class") onPipMeter(r.target);
  }

  function onPipMeter(el) {
    if (el.getAttribute("jsname") !== METER_JSNAME) return;
    const cls = el.getAttribute("class");
    const level = meterLevel(cls);
    const row = el.closest("[data-participant-id]");
    if (!level || !row) return;
    const src = (cls || "").split(/\s+/).includes(TILE_METER_CLASS) ? "pip" : "pip_other";
    const pid = row.getAttribute("data-participant-id");
    const key = `${src} ${pid}`;
    if (meterLevels[key] === level) return;
    meterLevels[key] = level;
    push("meter", { pid, src, level, on: level !== SILENT });
  }

  function watchPip(doc) {
    pipObserver?.disconnect();
    pipObserver = null;
    lastPipDomKey = null;
    pipDoc = doc;
    if (!doc) return;
    pipObserver = new MutationObserver(onPipMutations);
    pipObserver.observe(doc, { subtree: true, attributes: true, attributeFilter: ["class"] });
    for (const el of doc.querySelectorAll(`[jsname="${METER_JSNAME}"]`)) onPipMeter(el);
  }

  function readPip() {
    const api = "documentPictureInPicture" in window;
    let win = null, doc = null, error = null;
    try {
      win = api ? window.documentPictureInPicture.window : null;
      doc = win ? win.document : null;
    } catch (e) {
      error = String(e);
    }
    if (doc !== pipDoc) watchPip(doc);
    pipWin = doc ? win : null;
    const pip = { api, open: !!win, error };
    if (!doc) return pip;
    const tiles = {};
    for (const el of doc.querySelectorAll("[data-participant-id]")) {
      const pid = el.getAttribute("data-participant-id");
      const t = tiles[pid] || (tiles[pid] = { names: [], meters: 0 });
      const label = el.getAttribute("aria-label");
      if (label && !t.names.includes(label)) t.names.push(label);
      const span = [...el.querySelectorAll("span.notranslate")].find((x) => x.textContent.trim());
      if (span && !t.names.includes(span.textContent.trim())) t.names.push(span.textContent.trim());
    }
    for (const el of doc.querySelectorAll(`[jsname="${METER_JSNAME}"]`)) {
      const pid = el.closest("[data-participant-id]")?.getAttribute("data-participant-id");
      if (pid && tiles[pid]) tiles[pid].meters++;
    }
    pip.tiles = tiles;
    pip.videos = [...doc.querySelectorAll("video")].map((v) => {
      const r = v.getBoundingClientRect();
      return { w: Math.round(r.width), h: Math.round(r.height), vw: v.videoWidth, vh: v.videoHeight };
    });
    pip.size = { w: win.innerWidth, h: win.innerHeight };
    pip.text = clip((doc.body?.innerText || "").trim());
    return pip;
  }

  function pollPip() {
    const pip = readPip();
    const json = JSON.stringify(pip);
    if (json === lastPip) return;
    lastPip = json;
    push("pip", pip);
  }

  // Noise that says nothing about the meeting: the call timer and <head>.
  function noise(r) {
    if (r.type === "characterData" && CLOCK_RE.test(r.target.data.trim())) return "clock";
    if (document.head?.contains(r.target)) return `head:${r.type}`;
    return null;
  }

  function onMutations(records) {
    for (const r of records) {
      if (r.type === "attributes" && IGNORED_ATTRS.has(r.attributeName)) continue;
      if (IS_MEET && r.type === "attributes" && r.attributeName === "class") onMeterChange(r.target);
      if (!IS_MEET && r.type === "attributes" && r.attributeName === "class") onTeamsOutline(r.target);
      const quiet = noise(r);
      if (quiet) {
        quietCounts[quiet] = (quietCounts[quiet] || 0) + 1;
        continue;
      }
      const d = describe(r.target);
      if (!interesting(d, r.attributeName) && r.type !== "childList") {
        const key = r.type === "attributes" ? `attr:${r.attributeName}` : r.type;
        quietCounts[key] = (quietCounts[key] || 0) + 1;
        continue;
      }
      if (queue.length >= MAX_MUTATIONS_PER_FLUSH) {
        dropped++;
        continue;
      }
      if (r.type === "attributes") {
        push("attr", { ...d, attr: r.attributeName, old: clip(r.oldValue),
          new: clip(r.target.getAttribute(r.attributeName)) });
      } else if (r.type === "characterData") {
        push("text", { ...d, old: clip(r.oldValue), new: clip(r.target.data) });
      } else {
        const added = [...r.addedNodes].filter((n) => n.nodeType === Node.ELEMENT_NODE);
        const removed = [...r.removedNodes].filter((n) => n.nodeType === Node.ELEMENT_NODE);
        if (!added.length && !removed.length) continue;
        if (!interesting(d) && !added.some((n) => n.textContent.trim())) {
          quietCounts.childList = (quietCounts.childList || 0) + 1;
          continue;
        }
        push("children", {
          ...d,
          added: added.map((n) => ({ ...describe(n), text: clip(n.textContent.trim()) })),
          removed: removed.map((n) => ({ tag: n.tagName.toLowerCase(), label: clip(n.getAttribute("aria-label")) })),
        });
      }
    }
  }

  // A page that differs only in its clock is not dumped again.
  function dumpDom() {
    if (!IS_MEET) return;
    const html = document.documentElement.outerHTML;
    const key = html.replace(CLOCK_IN_HTML_RE, "><");
    if (key !== lastDomKey) {
      lastDomKey = key;
      sendRecord({ type: "dom", t: now(), ...frame, url: location.href, html });
    }
    if (!pipDoc) return;
    const pipHtml = pipDoc.documentElement.outerHTML;
    const pipKey = pipHtml.replace(CLOCK_IN_HTML_RE, "><");
    if (pipKey === lastPipDomKey) return;
    lastPipDomKey = pipKey;
    sendRecord({ type: "dom", t: now(), ...frame, pip: true, url: location.href, html: pipHtml });
  }

  function readState() {
    const participants = {};
    for (const el of document.querySelectorAll("[data-participant-id]")) {
      const pid = el.getAttribute("data-participant-id");
      const p = participants[pid] || (participants[pid] = { names: [], tile: false });
      const label = el.getAttribute("aria-label");
      if (label && !p.names.includes(label)) p.names.push(label);
      if (el.matches('[data-requested-participant-id]')) p.tile = true;
    }
    // While the tab is hidden Meet shows the meeting in its floating window.
    const text = (document.body?.innerText || "") + "\n" + (pipDoc?.body?.innerText || "");
    const lines = text.split("\n").map((l) => l.trim());
    const presentingRe = IS_MEET ? PRESENTING_RE : TEAMS_PRESENTING_RE;
    const presenting = [...new Set(lines.map((l) => l.match(presentingRe)?.[1]).filter(Boolean))];
    const endHits = END_TEXTS.filter((t) => lines.includes(t));
    const videos = [...document.querySelectorAll("video")].map((v) => {
      const r = v.getBoundingClientRect();
      const stream = v.closest("[data-stream-type]")?.getAttribute("data-stream-type") || null;
      return { w: Math.round(r.width), h: Math.round(r.height), vw: v.videoWidth, vh: v.videoHeight, stream };
    });
    const state = { participants, presenting, ended: endHits, videos };
    if (!IS_MEET) {
      state.self_sharing = [...document.querySelectorAll("button")]
        .some((b) => TEAMS_SHARING_RE.test((b.getAttribute("aria-label") || b.textContent || "").trim()));
    }
    return state;
  }

  function readRoster() {
    const people = {};
    const rows = document.querySelectorAll('[role="listitem"][data-participant-id]');
    for (const row of rows) {
      const pid = row.getAttribute("data-participant-id");
      const labels = [...row.querySelectorAll("[aria-label]")].map((e) => e.getAttribute("aria-label"));
      const mic = labels.find((l) => MUTED_RE.test(l) || UNMUTED_RE.test(l)) || null;
      people[pid] = { name: row.getAttribute("aria-label"), muted: mic ? MUTED_RE.test(mic) : null, mic };
    }
    for (const tile of document.querySelectorAll("[data-requested-participant-id]")) {
      const pid = tile.getAttribute("data-participant-id");
      const span = [...tile.querySelectorAll("span.notranslate")].find((x) => x.textContent.trim());
      const p = people[pid] || (people[pid] = { name: null, muted: null, mic: null });
      p.tile = true;
      if (!p.name && span) p.name = span.textContent.trim();
    }
    return { panel: rows.length > 0, people };
  }

  function teamsMuted(tile) {
    for (const path of tile.querySelectorAll("span.ui-icon path, svg path")) {
      const d = path.getAttribute("d") || "";
      if (d.startsWith(TEAMS_MIC_OFF_PATH)) return true;
      if (d.startsWith(TEAMS_MIC_ON_PATH)) return false;
    }
    return null;
  }

  function readTeamsRoster() {
    const people = {};
    for (const tile of document.querySelectorAll(TEAMS_TILE_SEL)) {
      const name = teamsTileName(tile);
      if (!name || people[name]) continue;
      people[name] = { name, muted: teamsMuted(tile), tile: true };
      for (const outline of tile.querySelectorAll(`[data-tid="${TEAMS_OUTLINE_TID}"]`)) onTeamsOutline(outline);
    }
    const rows = document.querySelectorAll(`[data-tid^="${TEAMS_PANEL_PREFIX}"]`);
    for (const row of rows) {
      const name = row.getAttribute("data-tid").slice(TEAMS_PANEL_PREFIX.length);
      const mic = row.querySelector('[data-cid^="roster-participant-"]')?.getAttribute("data-cid");
      const muted = mic === "roster-participant-muted" ? true : mic === "roster-participant-unmuted" ? false : null;
      const p = people[name] || (people[name] = { name, muted, tile: false });
      if (muted !== null) p.muted = muted;
      p.panel = true;
    }
    const mic = [...document.querySelectorAll("button[aria-label]")]
      .map((b) => b.getAttribute("aria-label")).find((l) => TEAMS_SELF_MIC_RE.test(l)) || null;
    // "Unmute mic" is offered while you are muted.
    const self_muted = mic ? /^(Unmute|Slå på)/.test(mic) : null;
    return { panel: rows.length > 0, people, self_muted };
  }

  function pollRoster() {
    const roster = IS_MEET ? readRoster() : readTeamsRoster();
    const json = JSON.stringify(roster);
    if (json === lastRoster) return;
    lastRoster = json;
    push("roster", roster);
  }

  function onVisibility() {
    push("visibility", { state: document.visibilityState });
  }

  function pollState() {
    const s = readState();
    for (const key of Object.keys(s)) {
      const json = JSON.stringify(s[key]);
      if (json !== lastState[key]) {
        lastState[key] = json;
        push(`state_${key}`, { value: s[key] });
      }
    }
  }

  // Meet names the presenter in its "(Presenting)" text. On Teams, the
  // text if it has one, else the tile the shared screen sits in (a guess:
  // a remote share has not been seen yet).
  function presenterOf(video) {
    const named = JSON.parse(lastState.presenting || "[]");
    if (named.length || IS_MEET) return named;
    const tile = teamsTileName(teamsTile(video));
    return tile ? [tile] : [];
  }

  function presentationVideo() {
    // The shared screen is the one big video. Without someone presenting,
    // a big video is usually a face, which is not worth keeping. On Teams a
    // camera sits in data-stream-type="Video"; a shared screen is assumed to
    // be any other stream type (not yet seen: state_videos logs the types).
    // While the tab is hidden, Meet's floating window is searched too, big
    // measured against that window (a guess: no share has been seen there).
    const teams = !IS_MEET;
    if (!teams && (!lastState.presenting || lastState.presenting === "[]")) return null;
    const places = [[document, window.innerWidth * window.innerHeight]];
    if (pipDoc && pipWin && document.visibilityState === "hidden") {
      places.push([pipDoc, pipWin.innerWidth * pipWin.innerHeight]);
    }
    for (const [doc, screen] of places) {
      let best = null;
      let bestArea = 0;
      for (const v of doc.querySelectorAll("video")) {
        if (v.readyState < 2 || !v.videoWidth) continue;
        if (teams) {
          const stream = v.closest("[data-stream-type]")?.getAttribute("data-stream-type");
          if (!stream || stream === "Video") continue;
        }
        const r = v.getBoundingClientRect();
        const area = r.width * r.height;
        if (area > bestArea) { best = v; bestArea = area; }
      }
      if (bestArea > screen * 0.25) return best;
    }
    return null;
  }

  function thumbnail(video) {
    const c = new OffscreenCanvas(THUMB_W, THUMB_H);
    const g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(video, 0, 0, THUMB_W, THUMB_H);
    const px = g.getImageData(0, 0, THUMB_W, THUMB_H).data;
    const grey = new Uint8Array(THUMB_W * THUMB_H);
    for (let i = 0; i < grey.length; i++) {
      grey[i] = (px[4 * i] * 77 + px[4 * i + 1] * 150 + px[4 * i + 2] * 29) >> 8;
    }
    return grey;
  }

  // Fraction of blocks whose mean absolute difference exceeds BLOCK_DIFF.
  function changedFraction(a, b) {
    if (!a || !b) return 1;
    const bx = THUMB_W / BLOCK, by = THUMB_H / BLOCK;
    let changed = 0;
    for (let j = 0; j < by; j++) {
      for (let i = 0; i < bx; i++) {
        let sum = 0;
        for (let y = j * BLOCK; y < (j + 1) * BLOCK; y++) {
          for (let x = i * BLOCK; x < (i + 1) * BLOCK; x++) {
            const k = y * THUMB_W + x;
            sum += Math.abs(a[k] - b[k]);
          }
        }
        if (sum / (BLOCK * BLOCK) > BLOCK_DIFF) changed++;
      }
    }
    return changed / (bx * by);
  }

  async function maybeShot() {
    const video = presentationVideo();
    if (!video) {
      // Keep the saved frame: the video goes away whenever the tab is hidden
      // or the layout changes, and coming back to the same screen is no new
      // frame (2026-12-11: 7 shots of one unchanged share, 5 after a switch
      // back to the tab). A new share is compared with it like any frame.
      prevThumb = null;
      movingSince = null;
      return;
    }
    const t = now();
    const thumb = thumbnail(video);
    const vsSaved = changedFraction(thumb, savedThumb);
    const vsPrev = changedFraction(thumb, prevThumb);
    prevThumb = thumb;
    shotTimes = shotTimes.filter((s) => t - s < SHOT_WINDOW_MS);
    const last = shotTimes[shotTimes.length - 1] || 0;
    let verdict = "save";
    if (vsSaved < CHANGED_FRACTION) verdict = "unchanged";
    else if (vsPrev > STABLE_FRACTION) verdict = "moving";
    else if (t - last < MIN_SHOT_INTERVAL_MS) verdict = "too_soon";
    else if (shotTimes.length >= MAX_SHOTS_PER_WINDOW) verdict = "rate_capped";
    if (verdict !== "moving") movingSince = null;
    else if (movingSince === null) movingSince = t;
    else if (t - movingSince >= MOVING_SHOT_EVERY_MS && t - last >= MOVING_SHOT_EVERY_MS
      && shotTimes.length < MAX_SHOTS_PER_WINDOW) verdict = "save_moving";
    const round = (x) => Math.round(x * 1000) / 1000;
    push("shot_sample", { vs_saved: round(vsSaved), vs_prev: round(vsPrev), verdict });
    if (verdict !== "save" && verdict !== "save_moving") return;
    savedThumb = thumb;
    shotTimes.push(t);
    const c = new OffscreenCanvas(video.videoWidth, video.videoHeight);
    c.getContext("2d").drawImage(video, 0, 0);
    const blob = await c.convertToBlob({ type: "image/jpeg", quality: 0.85 });
    const buf = new Uint8Array(await blob.arrayBuffer());
    let bin = "";
    for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode(...buf.subarray(i, i + 0x8000));
    sendRecord({ type: "shot", t, w: video.videoWidth, h: video.videoHeight,
      vs_saved: round(vsSaved), moving: verdict === "save_moving", presenting: presenterOf(video),
      jpeg_b64: btoa(bin) });
  }

  function guarded(name, fn) {
    return async () => {
      try {
        await fn();
      } catch (e) {
        push("error", { where: name, error: String(e && e.stack || e) });
      }
    };
  }

  function start(id, resumed) {
    if (session) stop();  // a restart drops the old session's last second
    session = id;
    lastDomKey = null;
    lastState = {};
    savedThumb = prevThumb = null;
    movingSince = null;
    shotTimes = [];
    lastPip = null;
    watchPip(null);
    meterLevels = {};
    lastRoster = null;
    push(resumed ? "content_resumed" : "content_started", {
      url: location.href, ua: navigator.userAgent, lang: document.documentElement.lang,
      viewport: { w: window.innerWidth, h: window.innerHeight },
    });
    observer = new MutationObserver(onMutations);
    observer.observe(document.documentElement, {
      subtree: true, childList: true, characterData: true, characterDataOldValue: true,
      attributes: true, attributeOldValue: true,
    });
    guarded("dom", dumpDom)();
    guarded("state", pollState)();
    document.addEventListener("visibilitychange", onVisibility);
    onVisibility();
    guarded("roster", pollRoster)();
    guarded("pip", pollPip)();
    timers.push(
      setInterval(guarded("roster", pollRoster), ROSTER_EVERY_MS),
      setInterval(guarded("pip", pollPip), PIP_EVERY_MS),
      setInterval(guarded("dom", dumpDom), DOM_EVERY_MS),
      setInterval(guarded("state", pollState), STATE_EVERY_MS),
      setInterval(guarded("shot", maybeShot), SHOT_SAMPLE_MS),
      setInterval(flush, FLUSH_EVERY_MS),
    );
  }

  // Returns what was still queued, so the worker can write it before it
  // tells the host to stop; a flush of its own could arrive after the host
  // has exited.
  function stop() {
    if (!session) return [];
    observer?.disconnect();
    observer = null;
    watchPip(null);
    document.removeEventListener("visibilitychange", onVisibility);
    timers.forEach(clearInterval);
    timers = [];
    if (dropped || Object.keys(quietCounts).length) {
      push("mutation_summary", { dropped, outside_tiles: quietCounts });
      dropped = 0;
      quietCounts = {};
    }
    push("content_stopped", {});
    const rest = queue;
    queue = [];
    session = null;
    return rest;
  }

  chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
    if (msg.cmd === "start") start(msg.session, false);
    if (msg.cmd === "stop") reply({ ok: true, events: stop() });
    else reply({ ok: true });
  });

  // After a page reload, pick the session up again if the tab is still logged.
  chrome.runtime.sendMessage({ kind: "hello" })
    .then((r) => { if (r?.session) start(r.session, true); })
    .catch(() => {});
})();
