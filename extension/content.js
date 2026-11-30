/**
 * content.js — injected into the monitored tab.
 *
 * Reads problem statements from the page's text when the page has one
 * (LeetCode, HackerRank, Codeforces, Stack Overflow, or any block with
 * "Example / Input: / Output: / Constraints"). Page text is more exact than
 * reading a screenshot, especially for code.
 *
 * It does NOT fall back to the page title or a random paragraph: the server's
 * detector decides whether the text actually contains a question.
 */

(function () {
  if (window.__qaAssistantInjected) {
    window.__qaAssistantRescan?.();
    return;
  }
  window.__qaAssistantInjected = true;

  const MIN_GAP_MS = 4000;   // at most one scan per 4 s, however busy the page is
  let active = false;
  let observer = null;
  let timer = null;
  let lastScan = 0;
  let lastSent = '';

  function isVisible(el) {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && r.bottom > 0 && r.top < window.innerHeight * 2;
  }

  const SELECTORS = [
    '[data-track-load="description_content"]', // LeetCode
    '.challenge-body-html',                    // HackerRank
    '.problem-statement',                      // HackerRank / Codeforces
    '.s-prose.js-post-body',                   // Stack Overflow
    '.postcell .s-prose',
    '[class*="question-content"]',
    '[class*="problem-description"]',
    '[class*="description-content"]',
  ];

  function extractProblem() {
    for (const sel of SELECTORS) {
      const el = document.querySelector(sel);
      const text = el?.innerText?.trim();
      if (text && text.length > 50 && isVisible(el)) return withHeading(text);
    }

    // Coding problems nearly always contain these words; take the smallest
    // visible block that has at least two of them.
    const keywords = ['Example', 'Input:', 'Output:', 'Constraints'];
    let best = null;
    for (const el of document.querySelectorAll('div, section, article')) {
      // Cheap checks on textContent first; innerText forces layout.
      const raw = el.textContent || '';
      if (raw.length < 150 || raw.length > 20000 || !keywords.some((k) => raw.includes(k))) continue;
      const t = el.innerText || '';
      if (t.length < 150 || t.length > 10000) continue;
      if (keywords.filter((k) => t.includes(k)).length < 2) continue;
      if (!isVisible(el)) continue;
      if (!best || t.length < best.length) best = t;
    }
    return best ? withHeading(best.trim()) : null;
  }

  function withHeading(text) {
    const h1 = document.querySelector('h1')?.innerText?.trim();
    const body = text.slice(0, 4000);
    return h1 && !body.startsWith(h1) ? `${h1}\n\n${body}` : body;
  }

  function scan() {
    timer = null;
    if (!active) return;
    lastScan = Date.now();
    const problem = extractProblem();
    if (problem && problem !== lastSent) {
      lastSent = problem;
      try {
        chrome.runtime.sendMessage({ type: 'QUESTION_DETECTED', question: problem }).catch(() => {});
      } catch (_) {
        stop(); // extension was reloaded; this copy is orphaned
      }
    }
  }

  function scheduleScan() {
    if (!active || timer) return;
    timer = setTimeout(scan, Math.max(0, MIN_GAP_MS - (Date.now() - lastScan)));
  }

  function start() {
    active = true;
    scheduleScan();
    if (!observer) {
      observer = new MutationObserver(scheduleScan);
      observer.observe(document.body, { childList: true, subtree: true, characterData: true });
    }
  }

  function stop() {
    active = false;
    clearTimeout(timer);
    timer = null;
    observer?.disconnect();
    observer = null;
    lastSent = '';
  }

  window.__qaAssistantRescan = scheduleScan;

  chrome.runtime.onMessage.addListener((msg) => {
    if (msg.type === 'ACTIVATE') start();
    else if (msg.type === 'DEACTIVATE') stop();
  });

  start();
})();
