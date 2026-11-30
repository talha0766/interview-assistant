// The server's port is found by background.js (it may not be 5000).

let isCapturing = false;
let currentTabId = null;

// ─── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('main-btn').addEventListener('click', toggleCapture);
  document.getElementById('response-window-btn').addEventListener('click', openResponseWindow);
  checkServer();
  syncState();
  showShortcut();
  setInterval(checkServer, 5000);
});

// ─── Server health ────────────────────────────────────────────────────────────
async function checkServer() {
  try {
    const { server } = await chrome.runtime.sendMessage({ type: 'GET_SERVER' });
    if (!server) throw new Error('offline');
    const r = await fetch(`${server}/status`, { signal: AbortSignal.timeout(2000) });
    const s = await r.json();
    setServerStatus(true, !s.has_key ? '⚠ No API key — set it in the response window'
      : s.generating ? '⚡ Answering…'
      : s.detecting ? '👂 Listening…'
      : '✓ Ready');
  } catch (_) {
    setServerStatus(false, 'Server offline — run: python server.py');
  }
}

function setServerStatus(ok, msg) {
  document.getElementById('server-dot').className = 'server-dot' + (ok ? ' ok' : '');
  document.getElementById('server-status').textContent = msg;
  document.getElementById('main-btn').disabled = !ok;
}

// ─── State sync ───────────────────────────────────────────────────────────────
async function syncState() {
  const r = await chrome.runtime.sendMessage({ type: 'GET_STATUS' });
  isCapturing  = r.isCapturing;
  currentTabId = r.capturedTabId;
  // While monitoring: the options in use. Otherwise: the ones last used (the
  // keyboard shortcut starts with those too).
  const opts = r.options || (await chrome.storage.local.get('lastOptions')).lastOptions;
  if (opts) {
    document.getElementById('toggle-speech').checked = opts.speech;
    document.getElementById('toggle-visual').checked = opts.visual;
    document.getElementById('toggle-dom').checked    = opts.dom;
  }
  updateUI();

  if (isCapturing && currentTabId) {
    chrome.tabs.get(currentTabId, tab => {
      if (!chrome.runtime.lastError) showTab(tab.title || tab.url);
    });
  }
}

function updateUI() {
  const btn   = document.getElementById('main-btn');
  const dot   = document.getElementById('cap-dot');
  const label = document.getElementById('cap-status');

  for (const id of ['toggle-speech', 'toggle-visual', 'toggle-dom']) {
    document.getElementById(id).disabled = isCapturing; // settings apply at start
  }

  if (isCapturing) {
    btn.textContent = '■ Stop Monitoring';
    btn.classList.add('stop');
    dot.classList.add('on');
    label.textContent = 'Monitoring this tab…';
    label.classList.add('active');
  } else {
    btn.textContent = '▶ Start Monitoring';
    btn.classList.remove('stop');
    dot.classList.remove('on');
    label.textContent = 'Not monitoring';
    label.classList.remove('active');
    document.getElementById('tab-name').style.display = 'none';
  }
}

function showTab(title) {
  const el = document.getElementById('tab-name');
  el.textContent = title;
  el.style.display = 'block';
}

// ─── Main action ──────────────────────────────────────────────────────────────
async function toggleCapture() {
  hideError();

  if (isCapturing) {
    await chrome.runtime.sendMessage({ type: 'STOP_CAPTURE' });
    isCapturing = false;
    currentTabId = null;
    updateUI();
    return;
  }

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab) { showError('No active tab found.'); return; }
  if (!/^https?:/.test(tab.url || '')) {
    showError('Open a normal web page (http/https) first.');
    return;
  }

  const options = {
    speech: document.getElementById('toggle-speech').checked,
    visual: document.getElementById('toggle-visual').checked,
    dom:    document.getElementById('toggle-dom').checked,
  };
  if (!options.speech && !options.visual && !options.dom) {
    showError('Turn on at least one detection option.');
    return;
  }

  // Note: the popup closes when the response window opens; the service
  // worker carries on regardless.
  const resp = await chrome.runtime.sendMessage({ type: 'START_CAPTURE', tabId: tab.id, options });
  if (!resp?.ok) { showError(resp?.error || 'Failed to start capture.'); return; }

  isCapturing  = true;
  currentTabId = tab.id;
  showTab(tab.title || tab.url);
  updateUI();
}

// ─── Keyboard shortcut hint ───────────────────────────────────────────────────
async function showShortcut() {
  const el = document.getElementById('shortcut-hint');
  if (!el) return;
  const [cmd] = (await chrome.commands.getAll()).filter(c => c.name === 'toggle-monitoring');
  el.textContent = cmd?.shortcut
    ? `Shortcut: ${cmd.shortcut} starts/stops monitoring (change it in chrome://extensions/shortcuts)`
    : 'No shortcut set — add one in chrome://extensions/shortcuts';
}

// ─── Response window ──────────────────────────────────────────────────────────
function openResponseWindow() {
  chrome.runtime.sendMessage({ type: 'OPEN_WINDOW' });
}

// ─── Error helpers ────────────────────────────────────────────────────────────
function showError(msg) {
  const el = document.getElementById('error-msg');
  el.textContent = msg;
  el.style.display = 'block';
}
function hideError() {
  document.getElementById('error-msg').style.display = 'none';
}