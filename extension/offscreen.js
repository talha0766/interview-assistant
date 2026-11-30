/**
 * offscreen.js — owns the captured tab's audio + video stream.
 *
 *  • Plays the tab's audio back (capturing a tab mutes it otherwise).
 *  • Speech: detects talking in the tab audio; at each pause it sends the clip
 *    (16 kHz WAV) plus a screenshot of that moment → spoken questions and
 *    questions about what's on screen.
 *  • Screen: when the picture changes noticeably (new slide, code, problem),
 *    it sends a screenshot → questions written on screen.
 *  • Listens to the server's event stream and tells the service worker when
 *    a question is being answered, so the response window can be reopened.
 *  • Follows the response window's tools: Listen and Screen switch speech
 *    clips and screen-change screenshots on/off; Screenshot sends one now.
 */

const SPEECH = {
  thresholdDb: -45,   // louder than this counts as sound
  minVoiceMs: 200,    // sound must last this long to start a clip
  silenceMs: 600,     // this much quiet ends the clip
  prerollMs: 400,     // keep audio from just before speech started
  minClipMs: 800,     // shorter clips are ignored (clicks, noise)
  maxClipMs: 20000,   // long monologues are split
  targetRate: 16000,
};

const SCREEN = {
  checkEveryMs: 2000,     // how often the picture is compared
  changeThreshold: 0.06,  // mean pixel difference (0-1) that counts as "changed"
  maxWidth: 1024,         // automatic screenshots are scaled down to this width…
  quality: 0.7,           // …at this JPEG quality (enough to read text, fewer tokens)
  snapshotWidth: 1280,    // the snapshot button keeps more detail: small code stays readable
  snapshotQuality: 0.8,
};

let server = null;
let opts = null;
let stream = null;
let video = null;
let audioCtx = null;
let tap = null;
let screenTimer = null;
let events = null;

let sampleRate = 48000;
let speaking = false;
let voicedMs = 0;
let silentMs = 0;
let preroll = [];
let clip = [];
let clipMs = 0;
let clipStartedAt = 0;

let lastThumb = null;
let lastScreenSentAt = 0;

// Uploads go out one at a time, in order.
let sendChain = Promise.resolve();

function post(path, form) {
  const job = sendChain
    .then(() => fetch(server + path, { method: 'POST', body: form }))
    .then((r) => { if (!r.ok) throw new Error(`Server error ${r.status}`); });
  sendChain = job.catch((err) => console.warn('[offscreen] upload failed:', err.message));
  return job;
}

// ─── Start / stop ───────────────────────────────────────────────────────────
async function start(msg) {
  server = msg.server;
  opts = msg.options;

  stream = await navigator.mediaDevices.getUserMedia({
    audio: { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: msg.streamId } },
    video: {
      mandatory: {
        chromeMediaSource: 'tab',
        chromeMediaSourceId: msg.streamId,
        maxWidth: 1920,
        maxHeight: 1080,
        maxFrameRate: 15,
      },
    },
  });

  // Keep the tab audible.
  audioCtx = new AudioContext();
  const source = audioCtx.createMediaStreamSource(stream);
  source.connect(audioCtx.destination);

  video = document.createElement('video');
  video.muted = true;
  video.srcObject = stream;
  await video.play();

  // Both are always set up so the Listen / Screen tools can switch them on
  // later; opts.speech and opts.visual decide whether anything is sent.
  sampleRate = audioCtx.sampleRate;
  resetSpeech();
  await audioCtx.audioWorklet.addModule('vad-worklet.js');
  tap = new AudioWorkletNode(audioCtx, 'pcm-tap');
  tap.port.onmessage = (e) => onAudioBlock(e.data);
  source.connect(tap);
  const mute = audioCtx.createGain(); // keeps the tap running without doubling audio
  mute.gain.value = 0;
  tap.connect(mute).connect(audioCtx.destination);

  lastThumb = null;
  lastScreenSentAt = 0;
  screenTimer = setInterval(() => checkScreen().catch(() => {}), SCREEN.checkEveryMs);

  listenForAnswers();
}

async function stop() {
  clearInterval(screenTimer);
  screenTimer = null;
  if (events) { events.close(); events = null; }

  await finishClip();
  if (tap) { tap.port.onmessage = null; tap.disconnect(); tap = null; }
  stream?.getTracks().forEach((t) => t.stop());
  await audioCtx?.close().catch(() => {});
  await sendChain;
  stream = video = audioCtx = null;
}

// ─── Screenshots ────────────────────────────────────────────────────────────
async function grabJpeg(maxWidth = SCREEN.maxWidth, quality = SCREEN.quality) {
  if (!video?.videoWidth) return null;
  const scale = Math.min(1, maxWidth / video.videoWidth);
  const w = Math.round(video.videoWidth * scale);
  const h = Math.round(video.videoHeight * scale);
  const canvas = new OffscreenCanvas(w, h);
  canvas.getContext('2d').drawImage(video, 0, 0, w, h);
  return canvas.convertToBlob({ type: 'image/jpeg', quality });
}

// Tiny grayscale thumbnail used to notice when the screen changes.
function thumbnail() {
  if (!video?.videoWidth) return null;
  const w = 48, h = 27;
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(video, 0, 0, w, h);
  const px = ctx.getImageData(0, 0, w, h).data;
  const gray = new Float32Array(w * h);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = (px[i * 4] * 0.299 + px[i * 4 + 1] * 0.587 + px[i * 4 + 2] * 0.114) / 255;
  }
  return gray;
}

function difference(a, b) {
  if (!a || !b) return 1;
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
  return sum / a.length;
}

async function checkScreen() {
  if (!opts.visual) return;
  if (Date.now() - lastScreenSentAt < opts.frameIntervalMs) return;
  const thumb = thumbnail();
  if (!thumb || difference(thumb, lastThumb) < SCREEN.changeThreshold) return;

  const frame = await grabJpeg();
  if (!frame) return;
  lastThumb = thumb;
  lastScreenSentAt = Date.now();

  const form = new FormData();
  form.append('kind', 'screen');
  form.append('t', String(Date.now()));
  form.append('frame', frame, 'frame.jpg');
  post('/observe', form).catch(() => {});
}

// ─── Speech detection ───────────────────────────────────────────────────────
// Tell the server the moment someone starts talking (and when a sound turned out
// too short to be a clip), so it knows whether more of a sentence is coming.
// Sent through the same queue as the clips, so it arrives after the clip before it.
function notifySpeech(state) {
  const form = new FormData();
  form.append('state', state);
  post('/speaking', form).catch(() => {});
}

function resetSpeech() {
  speaking = false;
  voicedMs = silentMs = clipMs = 0;
  preroll = [];
  clip = [];
}

const blockMs = (block) => (block.length / sampleRate) * 1000;

function onAudioBlock(block) {
  if (!opts.speech) {           // Listen is off: drop audio, including a clip in progress
    if (speaking || preroll.length) resetSpeech();
    return;
  }
  let sum = 0;
  for (let i = 0; i < block.length; i++) sum += block[i] * block[i];
  const db = 20 * Math.log10(Math.sqrt(sum / block.length) || 1e-10);
  const voiced = db > SPEECH.thresholdDb;
  const ms = blockMs(block);

  if (!speaking) {
    preroll.push(block);
    let prerollMs = preroll.reduce((t, b) => t + blockMs(b), 0);
    while (preroll.length > 1 && prerollMs - blockMs(preroll[0]) >= SPEECH.prerollMs) {
      prerollMs -= blockMs(preroll.shift());
    }
    voicedMs = voiced ? voicedMs + ms : 0;
    if (voicedMs >= SPEECH.minVoiceMs) {
      speaking = true;
      notifySpeech('start');
      silentMs = 0;
      clip = preroll;
      preroll = [];
      clipMs = prerollMs;
      clipStartedAt = Date.now() - prerollMs;
    }
    return;
  }

  clip.push(block);
  clipMs += ms;
  silentMs = voiced ? 0 : silentMs + ms;

  if (silentMs >= SPEECH.silenceMs || clipMs >= SPEECH.maxClipMs) finishClip();
}

// The speaker paused: send what was said + what the screen showed right then.
async function finishClip() {
  if (!speaking) return;
  const blocks = clip;
  const durationMs = clipMs - silentMs;
  const startedAt = clipStartedAt;
  resetSpeech();
  if (durationMs < SPEECH.minClipMs) { notifySpeech('dropped'); return; }

  const wav = encodeWav(resample(concat(blocks), sampleRate, SPEECH.targetRate), SPEECH.targetRate);
  const form = new FormData();
  form.append('kind', 'speech');
  form.append('t', String(Math.round(startedAt)));
  form.append('audio', wav, 'speech.wav');

  if (opts.visual) {
    const frame = await grabJpeg().catch(() => null);
    if (frame) {
      form.append('frame', frame, 'frame.jpg');
      // The server has now seen this screen; don't resend it as a "change".
      lastThumb = thumbnail();
      lastScreenSentAt = Date.now();
    }
  }
  await post('/observe', form).catch(() => {});
}

function concat(blocks) {
  const out = new Float32Array(blocks.reduce((n, b) => n + b.length, 0));
  let offset = 0;
  for (const b of blocks) { out.set(b, offset); offset += b.length; }
  return out;
}

function resample(input, fromRate, toRate) {
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const out = new Float32Array(Math.floor(input.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.floor((i + 1) * ratio));
    let s = 0;
    for (let j = start; j < end; j++) s += input[j];
    out[i] = s / Math.max(1, end - start);
  }
  return out;
}

function encodeWav(samples, rate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const text = (o, s) => [...s].forEach((c, i) => view.setUint8(o + i, c.charCodeAt(0)));
  text(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, 'WAVE');
  text(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

// Screenshot tool: send what the tab shows right now, to be answered directly.
async function snapshot() {
  const frame = await grabJpeg(SCREEN.snapshotWidth, SCREEN.snapshotQuality).catch(() => null);
  if (!frame) return;
  const form = new FormData();
  form.append('kind', 'snapshot');
  form.append('t', String(Date.now()));
  form.append('frame', frame, 'frame.jpg');
  await post('/observe', form).catch(() => {});
}

// ─── Server events ──────────────────────────────────────────────────────────
//  new_question → reopen the response window
//  controls     → Listen / Screen switched in the response window
//  control      → Screenshot button pressed
function listenForAnswers() {
  events = new EventSource(`${server}/stream`);
  events.onmessage = (e) => {
    let msg;
    try { msg = JSON.parse(e.data); } catch (_) { return; }
    if (!opts) return;
    if (msg.type === 'new_question') {
      chrome.runtime.sendMessage({ type: 'QUESTION_SHOWN' }).catch(() => {});
    } else if (msg.type === 'controls' && msg.capturing) {
      opts.speech = !!msg.listen;
      if (opts.visual !== !!msg.watch) {
        opts.visual = !!msg.watch;
        lastThumb = null;  // when switched back on, the current screen counts as new
      }
    } else if (msg.type === 'control' && msg.action === 'screenshot') {
      snapshot();
    }
  };
}

// ─── Messages from the service worker ───────────────────────────────────────
chrome.runtime.onMessage.addListener((msg, _sender, respond) => {
  if (msg.target !== 'offscreen') return;
  (async () => {
    try {
      if (msg.type === 'OFFSCREEN_START') await start(msg);
      else if (msg.type === 'OFFSCREEN_STOP') await stop();
      respond({ ok: true });
    } catch (err) {
      respond({ ok: false, error: err.message });
    }
  })();
  return true;
});