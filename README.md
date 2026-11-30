# Tab Q&A Assistant

Listens to one Chrome tab — a video call, a mock interview, a lecture — picks out the questions being asked, and shows a suggested answer in a small floating window. Built for practising interviews: it can record your own spoken answers and, when the session ends, write a review of how you did.

It has two parts:

- **A Chrome extension** that records the tab's audio (and, if you want, screenshots and the page's text) and sends it to the server.
- **A Python server** that turns speech into text with Whisper on your computer, finds the questions with Gemini, writes the answers, and shows them in a native window on macOS (or Windows).

## How it works

```
Chrome tab ──► extension ──► server
                              │
                              ├─ joins speech that was cut into pieces
                              ├─ Whisper (on your computer): speech → text
                              ├─ Gemini: finds and labels the questions
                              ├─ drops statements, small talk and repeats
                              ├─ Gemini: writes the answer (with your CV when the question is about you)
                              └─► floating answer window
```

After you press stop, it also writes down your microphone answers and writes a session review: a summary, a score for each question, and what to work on.

## Features

- **Spoken questions** from the tab's audio, including questions split across pauses, two-part questions, and follow-ups ("and how would you implement them?").
- **On-screen questions** from screenshots (automatic when the screen changes, or with the screenshot button) and from the page's text — useful for coding problems.
- **Answers in your voice**: load your CV and a job description, and questions about you are answered from them.
- **Your answers recorded** from the microphone, written down after the session.
- **Session transcript** (`sessions/<id>.md`) and **session review** (`sessions/<id>-review.md`), saved automatically.
- **Backup models**: if the main model is busy, slow or out of quota, it switches to the next one in your list — Gemini or [Groq](https://groq.com) models.
- **Keyboard shortcut** to start and stop monitoring (Option+Shift+M / Alt+Shift+M by default).

## Requirements

- Python 3.10 or newer
- Google Chrome 116 or newer
- A **Gemini API key** (free tier works) — from [Google AI Studio](https://aistudio.google.com/apikey)
- Optional: a **Groq API key** for Groq backup models
- macOS on Apple Silicon for the built-in Whisper (`mlx-whisper`). On other computers, install `faster-whisper` instead, or the app falls back to Gemini for speech-to-text.

## Setup

**1. Install the server**

```bash
git clone https://github.com/YOUR-USERNAME/tab-assistant.git
cd tab-assistant
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Start it**

```bash
python3 server.py
```

The first start downloads the Whisper model (about 1.6 GB). The answer window opens, and the console shows a short summary of the setup.

**3. Add your keys and documents**

In the answer window, open ⚙ settings:

- paste your **Gemini API key** (and **Groq API key** if you have one);
- optionally upload your **CV** and paste the **job description**.

Keys and documents are saved in your home folder (`~/.tab_assistant_config.json`, `~/.tab_assistant_profile.json`), never in this project folder.

**4. Install the extension**

1. Open `chrome://extensions` and turn on **Developer mode**.
2. Click **Load unpacked** and choose the `extension` folder.
3. Pin the extension to the toolbar.

**5. Use it**

Open the tab you want to follow, then click the extension and **▶ Start Monitoring** — or press **Option+Shift+M**. The toolbar icon shows **REC** while it's listening. Press the shortcut again, or **■ Stop Monitoring**, to end the session.

In the answer window's toolbar:

| Button | What it does |
|---|---|
| 📸 Screenshot | Answer what's on the screen right now |
| Screen | Send a screenshot automatically when the screen changes |
| 🎧 Listen | Listen to the tab's audio |
| 🎤 Mic | Record your own answers (use headphones, or it also hears the interviewer) |

You can also type a question into the box at the bottom.

## Settings

Most settings are in the answer window. All of them are saved in `~/.tab_assistant_config.json`; the defaults are in `tab_assistant/config.py`.

| Setting | What it does |
|---|---|
| `detect_model`, `respond_model` | Models for finding questions and writing answers |
| `backup_model` | Backup models, in order, comma-separated. Groq models are written `groq:<name>`, e.g. `gemini-3.1-flash-lite, groq:openai/gpt-oss-20b` |
| `stt` | Who turns speech into text: `whisper` (your computer) or `gemini` |
| `stt_model` | The Whisper model (empty = large-v3-turbo) |
| `record_mic` | Record your answers (same as the 🎤 Mic button) |
| `save_transcript` | Write `sessions/<id>.md` |
| `transcribe_my_answers` | Write down your microphone answers after each session |
| `review_session` | Write the session review after each session |

Change the keyboard shortcut at `chrome://extensions/shortcuts`. Set it to **Global** there to use it while another app is in front.

## Project layout

```
server.py               start the app
requirements.txt
tab_assistant/          the server
  main.py               startup
  web.py                routes the extension and window talk to
  detector.py           joins speech, finds questions
  answerer.py           writes answers
  review.py             transcribes your answers and reviews the session
  gemini.py             model calls, backups, quota handling
  groq_api.py           Groq models
  stt.py                Whisper
  prompts.py            all the text sent to the models
  dedup.py              duplicate and repeated questions
  session.py            session log and transcript
  mic.py                your microphone
  audio.py              audio clips
  profile_docs.py       CV and job description
  config.py             default settings
  ui/                   native answer window (macOS, Windows)
templates/response.html the answer window's page
extension/              the Chrome extension
```

Helper scripts:

- `test_model.py` — check whether a model can do this app's jobs and how fast it is, e.g. `python3 test_model.py groq:openai/gpt-oss-20b --compare gemini-3.1-flash-lite`
- `python3 -m tab_assistant.review <session id>` — write (or rewrite) the review of a saved session
- `python3 -m tab_assistant.mic <session id>` — write down your recorded answers for a saved session

## Privacy

- Audio is turned into text on your computer (Whisper). The text, any screenshots, and — for questions about you — your CV are sent to the model provider you've chosen (Google, or Groq) to find questions and write answers.
- Sessions are saved in the `sessions/` folder: audio clips, transcripts and reviews. That folder is in `.gitignore`, so it is never uploaded.
- Free API tiers may let the provider use what you send to improve their models; check their terms.

## Notes

- Free tiers have daily limits (for example, about 500 requests a day for the Gemini Flash-Lite models, and 20 for Flash). Most questions use two requests: one to find it, one to answer it. When a model runs out, the app moves to the next backup.
- Use it where it's allowed. Many interviews and exams don't permit outside help, and recording a call can require the other person's consent.
