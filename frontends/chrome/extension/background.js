// Hugin service worker: one native-messaging port per logged tab.
//
// Clicking the black bird starts or stops logging the tab. Chrome starts the
// native host (hugin-meet-tabhost, from the hugin-meetings package) when the
// port opens; it writes the debug dump under ~/out/hugin-tab/<session>/ and
// the timeline and link file the recorder reads. The port also
// keeps this worker alive; if Chrome restarts it anyway, the session ids
// survive in storage.session and the next event from the tab reopens the
// port with a "resume" record, so the gap shows in the log.

const HOST = "se.fendrich.hugin_meet_tab";
const ports = new Map(); // tabId -> Port
// Must match the content_scripts in manifest.json.
const MEETING_SITES = [
  "https://meet.google.com/",
  "https://teams.microsoft.com/",
  "https://teams.live.com/",
  "https://teams.cloud.microsoft/",
];
const isMeetingUrl = (url) => MEETING_SITES.some((s) => url?.startsWith(s));

async function activeSessions() {
  const { sessions = {} } = await chrome.storage.session.get("sessions");
  return sessions;
}

async function setSession(tabId, session) {
  const sessions = await activeSessions();
  if (session) sessions[tabId] = session;
  else delete sessions[tabId];
  await chrome.storage.session.set({ sessions });
}

function pad(n) {
  return String(n).padStart(2, "0");
}

// Teams' meeting id: /meet/<digits> in a join link, or meetingCode in the
// base64 JSON `coords` parameter of the guest launcher
// (light-meetings/launch?...&coords=...). The signed-in client's URL is not
// known to carry it.
function teamsCode(u) {
  const direct = u.pathname.match(/\/meet\/(\d{6,20})/);
  if (direct) return direct[1];
  const coords = u.searchParams.get("coords");
  if (!coords) return null;
  try {
    const code = String(JSON.parse(atob(coords)).meetingCode || "");
    return /^\d{6,20}$/.test(code) ? code : null;
  } catch (e) {
    console.warn("[hugin] unreadable Teams coords:", e.message);
    return null;
  }
}

function newSessionId(url) {
  const d = new Date();
  const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-` +
    `${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  const u = new URL(url);
  let code;
  if (u.hostname === "meet.google.com") {
    code = (u.pathname.match(/^\/([a-z]{3}-[a-z]{4}-[a-z]{3})/) || [])[1] || "meet";
  } else {
    const teams = teamsCode(u);
    code = teams ? `teams-${teams}` : "teams";
  }
  return `${stamp}-${code}`;
}

function badge(tabId, text, color, title) {
  const warn = (e) => console.warn("[hugin] badge:", e.message);
  chrome.action.setBadgeText({ tabId, text }).catch(warn);
  if (color) chrome.action.setBadgeBackgroundColor({ tabId, color }).catch(warn);
  chrome.action.setTitle({ tabId, title }).catch(warn);
}

function openPort(tabId, session, record) {
  const port = chrome.runtime.connectNative(HOST);
  port.onMessage.addListener((msg) => {
    if (msg.dir) badge(tabId, "REC", "#b3261e", `Hugin: logging to ${msg.dir} (click to stop)`);
    if (msg.error) console.error("[hugin] host:", msg.error);
  });
  port.onDisconnect.addListener(async () => {
    const err = chrome.runtime.lastError?.message;
    if (ports.get(tabId) === port) ports.delete(tabId);
    const sessions = await activeSessions();
    if (sessions[tabId] === session) {
      // The host went away while we still meant to log: say so, don't retry.
      console.error("[hugin] native host disconnected:", err);
      await setSession(tabId, null);
      chrome.tabs.sendMessage(tabId, { cmd: "stop" }).catch(() => {});
      badge(tabId, "ERR", "#000000", `Hugin: host disconnected: ${err || "unknown"}`);
    }
  });
  ports.set(tabId, port);
  port.postMessage({ session, t: Date.now(), ...record });
  return port;
}

async function portFor(tabId, session) {
  return ports.get(tabId) || openPort(tabId, session, { type: "resume", reason: "worker restarted" });
}

async function start(tab) {
  if (!isMeetingUrl(tab.url)) {
    badge(tab.id, "?", "#666666", "Hugin: not a Meet or Teams tab");
    return;
  }
  const session = newSessionId(tab.url);
  await setSession(tab.id, session);
  openPort(tab.id, session, { type: "start", url: tab.url, title: tab.title, tabId: tab.id,
    version: chrome.runtime.getManifest().version });
  badge(tab.id, "…", "#b3261e", "Hugin: starting");
  try {
    await chrome.tabs.sendMessage(tab.id, { cmd: "start", session });
  } catch (e) {
    // The content script is missing when the tab was open before the
    // extension was loaded: a reload of the meeting tab fixes it.
    ports.get(tab.id)?.postMessage({ session, t: Date.now(), type: "error", where: "content", error: String(e) });
    await stop(tab.id, "content script unreachable");
    badge(tab.id, "ERR", "#000000", "Hugin: reload the meeting tab, then click again");
  }
}

// tabGone: the tab was closed, so it has no frames to ask and no badge to
// reset (Chrome rejects both with "No tab with id").
async function stop(tabId, reason, { tabGone = false } = {}) {
  const sessions = await activeSessions();
  const session = sessions[tabId];
  await setSession(tabId, null);
  // Each frame hands back what it still had queued (Teams logs in several
  // frames, and tabs.sendMessage without a frameId returns only one reply).
  // When the tab was closed there is nothing left to collect.
  const frames = await chrome.webNavigation.getAllFrames({ tabId }).catch(() => null) || [];
  const rests = await Promise.all(frames.map((f) =>
    chrome.tabs.sendMessage(tabId, { cmd: "stop" }, { frameId: f.frameId }).catch(() => null)));
  const port = ports.get(tabId);
  if (session && port) {
    for (const rest of rests) for (const ev of rest?.events || []) port.postMessage({ session, ...ev });
    // The host exits on its own after a stop record; that closes the port.
    port.postMessage({ session, t: Date.now(), type: "stop", reason });
  }
  ports.delete(tabId);
  if (!tabGone) badge(tabId, "", null, "Hugin: click to log this meeting");
}

chrome.action.onClicked.addListener(async (tab) => {
  const sessions = await activeSessions();
  if (sessions[tab.id]) await stop(tab.id, "user");
  else await start(tab);
});

chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  const tabId = sender.tab?.id;
  if (tabId === undefined) return false;
  (async () => {
    const sessions = await activeSessions();
    const session = sessions[tabId];
    if (msg.kind === "hello") {
      // A content script that just loaded (page reload) asks whether to log.
      if (session) (await portFor(tabId, session)).postMessage({ session, t: Date.now(), type: "content_reloaded", url: sender.tab.url });
      reply({ session: session || null });
      return;
    }
    if (!session || msg.session !== session) {
      reply({ ok: false });
      return;
    }
    const port = await portFor(tabId, session);
    if (msg.kind === "events") {
      for (const ev of msg.events) port.postMessage({ session, ...ev });
    } else {
      port.postMessage({ session, ...msg.record });
    }
    reply({ ok: true });
  })();
  return true;
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  const sessions = await activeSessions();
  if (sessions[tabId]) await stop(tabId, "tab closed", { tabGone: true });
});

chrome.tabs.onUpdated.addListener(async (tabId, change) => {
  if (!change.url) return;
  const sessions = await activeSessions();
  const session = sessions[tabId];
  if (!session) return;
  (await portFor(tabId, session)).postMessage({ session, t: Date.now(), type: "tab_navigated", url: change.url });
  if (!isMeetingUrl(change.url)) await stop(tabId, "navigated away from the meeting site");
});
