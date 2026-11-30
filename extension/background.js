/**
 * background.js — MV3 service worker
 *
 *  1. Starts/stops capture of one tab (audio + video) via an offscreen document.
 *  2. Injects the page-text scanner (content.js) into that tab, and re-injects
 *     it after navigation.
 *  3. Opens the response window, and reopens it when a new question arrives
 *     if it was closed.
 *  4. The keyboard shortcut (Alt+Shift+M, change it at chrome://extensions/shortcuts)
 *     starts or stops monitoring the current tab, with the options last used
 *     in the popup. The toolbar icon shows "REC" while monitoring.
 *
 * State lives in chrome.storage.session because Chrome suspends idle service
 * workers; in-memory flags would silently reset and stop the capture.
 */

// The server takes the first free port from 5000 up (see PORTS in server.py),
// so find it by asking each one. 127.0.0.1, not "localhost": on macOS,
// localhost can reach AirPlay Receiver on port 5000 instead of the server.
const HOST = 'http://127.0.0.1';
const PORTS = Array.from({ length: 11 }, (_, i) => 5000 + i); // 5000–5010, same as server.py
const OFFLINE = 'Server offline — run: python server.py';

async function isOurServer(base) {
  try {
    const r = await fetch(`${base}/status`, { signal: AbortSignal.timeout(800) });
    return r.ok && (await r.json()).service === 'tab-assistant';
  } catch (_) {
    return false;
  }
}

// The server's address, e.g. http://127.0.0.1:5001, or null if it isn't running.
let finding = null;
function findServer() {
  if (finding) return finding;
  finding = (async () => {
    const { serverUrl } = await chrome.storage.session.get('serverUrl');
    if (serverUrl && await isOurServer(serverUrl)) return serverUrl;
    const bases = PORTS.map(port => `${HOST}:${port}`);
    const hits = await Promise.all(bases.map(isOurServer)); // all at once: ~1 s at worst
    const found = bases[hits.indexOf(true)] || null;
    if (found) await chrome.storage.session.set({ serverUrl: found });
    else await chrome.storage.session.remove('serverUrl');
    return found;
  })().finally(() => { finding = null; });
  return finding;
}

async function requireServer() {
  const base = await findServer();
  if (!base) throw new Error(OFFLINE);
  return base;
}

const isWebUrl = (url) => /^https?:/.test(url || '');

async function getState() {
  const { state } = await chrome.storage.session.get('state');
  return state || null;
}

async function setState(state) {
  if (state) await chrome.storage.session.set({ state });
  else await chrome.storage.session.remove('state');
}

function toOffscreen(type, extra = {}) {
  return chrome.runtime.sendMessage({ target: 'offscreen', type, ...extra });
}

async function postJson(path, data) {
  const r = await fetch(await requireServer() + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  if (!r.ok) throw new Error(`Server error ${r.status}`);
  return r.json();
}

// ─── Message router ──────────────────────────────────────────────────────────
chrome.runtime.onMessage.addListener((msg, sender, respond) => {
  if (msg.target === 'offscreen') return; // meant for the offscreen document

  (async () => {
    try {
      switch (msg.type) {
        case 'START_CAPTURE':
          await startCapture(msg.tabId, msg.options || {});
          respond({ ok: true });
          break;

        case 'STOP_CAPTURE':
          await stopCapture();
          respond({ ok: true });
          break;

        // From popup.js: where is the server?
        case 'GET_SERVER':
          respond({ server: await findServer() });
          break;

        case 'GET_STATUS': {
          const s = await getState();
          respond({ isCapturing: !!s, capturedTabId: s?.tabId ?? null, options: s?.options });
          break;
        }

        case 'OPEN_WINDOW': {
          // Native macOS window: ask the server to bring it forward.
          // Otherwise (no pyobjc): open/focus the Chrome popup window.
          const base = await requireServer();
          const r = await fetch(`${base}/window/show`, { method: 'POST' })
            .then(res => res.json())
            .catch(() => null);
          if (r === null) throw new Error(OFFLINE);
          if (!r.ok) await ensureResponseWindow(true);
          respond({ ok: true });
          break;
        }

        // From content.js: a problem statement found in the page's text.
        case 'QUESTION_DETECTED': {
          const s = await getState();
          if (s && s.options.dom && sender.tab?.id === s.tabId) {
            postJson('/page-text', { text: msg.question, url: sender.tab.url }).catch(() => {});
          }
          respond({ ok: true });
          break;
        }

        // From offscreen.js: the server started answering a new question.
        case 'QUESTION_SHOWN': {
          const base = await findServer();
          const st = base ? await fetch(`${base}/status`).then(r => r.json()).catch(() => ({})) : {};
          if (await getState() && !st.native_ui) await ensureResponseWindow(false);
          respond({ ok: true });
          break;
        }

        default:
          respond({ ok: false, error: 'Unknown message' });
      }
    } catch (err) {
      console.error('[bg]', msg.type, err);
      respond({ ok: false, error: err.message });
    }
  })();

  return true;
});

// ─── Capture start/stop ──────────────────────────────────────────────────────
async function startCapture(tabId, options) {
  if (await getState()) throw new Error('Already capturing. Stop first.');

  const tab = await chrome.tabs.get(tabId);
  if (!isWebUrl(tab.url)) throw new Error('Open a normal web page (http/https) first.');

  const opts = {
    speech: options.speech !== false,
    visual: options.visual !== false,
    dom:    options.dom !== false,
  };

  const server = await requireServer();
  const cfg = await fetch(`${server}/config`).then(r => r.json());
  if (!cfg.has_key) throw new Error('No Gemini API key — set it in the response window.');

  const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tabId });

  await postJson('/session/start', { url: tab.url, title: tab.title, options: opts });

  await ensureOffscreen();
  const r = await toOffscreen('OFFSCREEN_START', {
    streamId,
    server,
    options: { ...opts, frameIntervalMs: (cfg.frame_interval || 15) * 1000 },
  });
  if (!r?.ok) {
    await closeOffscreen();
    throw new Error(r?.error || 'Could not capture the tab.');
  }

  await setState({ tabId, options: opts });
  await chrome.storage.local.set({ lastOptions: opts });  // the shortcut starts with these
  showBadge('REC', '#dc2626', `Monitoring: ${tab.title || tab.url}`);

  if (opts.dom) await injectScanner(tabId);
  if (!cfg.native_ui) await ensureResponseWindow(true);
}

async function stopCapture() {
  const s = await getState();
  await setState(null);
  showBadge('', null, 'Tab Q&A Assistant');
  if (s) chrome.tabs.sendMessage(s.tabId, { type: 'DEACTIVATE' }).catch(() => {});
  try { await toOffscreen('OFFSCREEN_STOP'); } catch (_) {}
  await closeOffscreen();
  postJson('/session/stop', {}).catch(() => {});
}

async function injectScanner(tabId) {
  try {
    await chrome.scripting.executeScript({ target: { tabId }, files: ['content.js'] });
    await chrome.tabs.sendMessage(tabId, { type: 'ACTIVATE' });
  } catch (err) {
    console.warn('[bg] page scanner unavailable:', err.message);
  }
}

// ─── Keyboard shortcut ───────────────────────────────────────────────────────
// Pressing the shortcut counts as invoking the extension on the current tab,
// which Chrome requires before it lets a tab be recorded — like clicking.
chrome.commands.onCommand.addListener(async (command, tab) => {
  if (command !== 'toggle-monitoring') return;
  try {
    if (await getState()) {
      await stopCapture();
      return;
    }
    const target = tab?.id ? tab : (await chrome.tabs.query({ active: true, lastFocusedWindow: true }))[0];
    if (!target) throw new Error('No active tab found.');
    const { lastOptions } = await chrome.storage.local.get('lastOptions');
    await startCapture(target.id, lastOptions || {});
  } catch (err) {
    console.error('[bg] shortcut:', err);
    showBadge('!', '#d97706', `Couldn't start monitoring: ${err.message}`);
    setTimeout(async () => { if (!(await getState())) showBadge('', null, 'Tab Q&A Assistant'); }, 8000);
  }
});

// The toolbar icon shows whether a tab is being monitored (and why starting failed).
function showBadge(text, color, title) {
  chrome.action.setBadgeText({ text }).catch(() => {});
  if (color) chrome.action.setBadgeBackgroundColor({ color }).catch(() => {});
  if (title) chrome.action.setTitle({ title }).catch(() => {});
}

// A suspended service worker forgets the badge: put it back on wake-up.
getState().then(s => showBadge(s ? 'REC' : '', '#dc2626', s ? 'Monitoring a tab' : 'Tab Q&A Assistant'));

// ─── Offscreen document ─────────────────────────────────────────────────────
async function ensureOffscreen() {
  if (await chrome.offscreen.hasDocument()) return;
  await chrome.offscreen.createDocument({
    url: 'offscreen.html',
    reasons: ['USER_MEDIA'],
    justification: 'Capture tab audio and video to detect questions',
  });
}

async function closeOffscreen() {
  if (await chrome.offscreen.hasDocument()) await chrome.offscreen.closeDocument();
}

// ─── Response window ────────────────────────────────────────────────────────
// Reuses ANY open answer page (from an earlier session, or opened by hand)
// instead of remembering a window id, which was lost when monitoring stopped.
let openingWindow = null;

async function ensureResponseWindow(focus) {
  // Several questions can arrive together; don't open a window for each.
  if (openingWindow) return openingWindow;
  openingWindow = (async () => {
    const responseUrl = `${await requireServer()}/response`;
    // Any open answer page, whichever port it was opened on.
    const [existing] = await chrome.tabs.query({ url: PORTS.map(p => `${HOST}:${p}/response*`) });
    if (existing) {
      await chrome.windows.update(existing.windowId, focus ? { focused: true } : { drawAttention: true });
      if (focus) await chrome.tabs.update(existing.id, { active: true });
      return;
    }
    await chrome.windows.create({
      url: responseUrl,
      type: 'popup',
      width: 560,
      height: 820,
      focused: focus,
    });
  })();
  try {
    await openingWindow;
  } finally {
    openingWindow = null;
  }
}

// ─── Tab lifecycle ──────────────────────────────────────────────────────────
chrome.tabs.onUpdated.addListener(async (tabId, info, tab) => {
  if (info.status !== 'complete') return;
  const s = await getState();
  // Scripts injected with executeScript vanish on navigation: re-inject.
  if (s && tabId === s.tabId && s.options.dom && isWebUrl(tab.url)) {
    injectScanner(tabId);
  }
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  const s = await getState();
  if (s && tabId === s.tabId) await stopCapture();
});