// Hugin content script for Google Meet and Teams on the web. Idle until the
// black bird is clicked. On Teams it runs in every frame (the meeting stage may
// sit in an iframe); records from a frame other than the top one carry
// `frame` with that frame's URL. Structure and screenshots are Meet's; on
// Teams only the raw DOM and mutations mean anything yet.
//
// Debug phase: it records broadly so the real extractors can be written
// against data from an actual meeting rather than guessed from one snapshot.
//   - the whole DOM every DOM_EVERY_MS (skipped when unchanged)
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
  const MAX_SHOTS_PER_WINDOW = 30;
  const SHOT_WINDOW_MS = 10 * 60_000;
  const TEXT_CAP = 300;

  const END_TEXTS = [
    "You left the meeting", "You've left the meeting", "The call has ended",
    "Return to home screen", "Rejoin",
    "Du lämnade mötet", "Du har lämnat mötet", "Samtalet har avslutats",
    "Tillbaka till startskärmen", "Gå med igen",
  ];
  const PRESENTING_RE = /^(.+?) \((Presenting|Presenterar)[^)]*\)$/;

  let session = null;
  let timers = [];
  let observer = null;
  let queue = [];
  let dropped = 0;
  let quietCounts = {};
  let lastHtml = null;
  let lastState = {};
  let savedThumb = null;
  let prevThumb = null;
  let shotTimes = [];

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
    return {
      tag: el.tagName.toLowerCase(),
      jsname: el.getAttribute("jsname"),
      cls: clip(el.getAttribute("class")),
      label: clip(el.getAttribute("aria-label")),
      role: el.getAttribute("role"),
      pid: tile ? tile.getAttribute("data-participant-id") : null,
      in_list: !!el.closest('[role="listitem"]'),
    };
  }

  // On Meet the signal should be in participant tiles and list items; on
  // Teams nobody knows yet, so everything is logged in full there.
  const IS_MEET = location.hostname === "meet.google.com";

  function interesting(d, attr) {
    return !IS_MEET || d.pid !== null || d.in_list || (attr || "").startsWith("aria-");
  }

  function onMutations(records) {
    for (const r of records) {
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

  function dumpDom() {
    const html = document.documentElement.outerHTML;
    if (html === lastHtml) return;
    lastHtml = html;
    sendRecord({ type: "dom", t: now(), ...frame, url: location.href, html });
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
    const lines = (document.body?.innerText || "").split("\n").map((l) => l.trim());
    const presenting = [...new Set(lines.map((l) => l.match(PRESENTING_RE)?.[1]).filter(Boolean))];
    const endHits = END_TEXTS.filter((t) => lines.includes(t));
    const videos = [...document.querySelectorAll("video")].map((v) => {
      const r = v.getBoundingClientRect();
      return { w: Math.round(r.width), h: Math.round(r.height), vw: v.videoWidth, vh: v.videoHeight };
    });
    return { participants, presenting, ended: endHits, videos };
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

  function presentationVideo() {
    // The shared screen is the one big video. Without someone presenting,
    // a big video is usually a face, which is not worth keeping.
    if (!lastState.presenting || lastState.presenting === "[]") return null;
    let best = null;
    let bestArea = 0;
    for (const v of document.querySelectorAll("video")) {
      if (v.readyState < 2 || !v.videoWidth) continue;
      const r = v.getBoundingClientRect();
      const area = r.width * r.height;
      if (area > bestArea) { best = v; bestArea = area; }
    }
    return bestArea > window.innerWidth * window.innerHeight * 0.25 ? best : null;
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
      savedThumb = prevThumb = null;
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
    const round = (x) => Math.round(x * 1000) / 1000;
    push("shot_sample", { vs_saved: round(vsSaved), vs_prev: round(vsPrev), verdict });
    if (verdict !== "save") return;
    savedThumb = thumb;
    shotTimes.push(t);
    const c = new OffscreenCanvas(video.videoWidth, video.videoHeight);
    c.getContext("2d").drawImage(video, 0, 0);
    const blob = await c.convertToBlob({ type: "image/jpeg", quality: 0.85 });
    const buf = new Uint8Array(await blob.arrayBuffer());
    let bin = "";
    for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode(...buf.subarray(i, i + 0x8000));
    sendRecord({ type: "shot", t, w: video.videoWidth, h: video.videoHeight,
      vs_saved: round(vsSaved), presenting: JSON.parse(lastState.presenting), jpeg_b64: btoa(bin) });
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
    lastHtml = null;
    lastState = {};
    savedThumb = prevThumb = null;
    shotTimes = [];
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
    timers = [
      setInterval(guarded("dom", dumpDom), DOM_EVERY_MS),
      setInterval(guarded("state", pollState), STATE_EVERY_MS),
      setInterval(guarded("shot", maybeShot), SHOT_SAMPLE_MS),
      setInterval(flush, FLUSH_EVERY_MS),
    ];
  }

  // Returns what was still queued, so the worker can write it before it
  // tells the host to stop; a flush of its own could arrive after the host
  // has exited.
  function stop() {
    if (!session) return [];
    observer?.disconnect();
    observer = null;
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
