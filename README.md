# SilentSpeak AI

**Gestures in, speech out.** SilentSpeak watches hands, face and body through a webcam, recognises gestures in real time, and uses an LLM to work out what the person means before speaking it aloud.

**Live demo:** https://silentspeak-ai-27313.web.app/

## How it works

```
webcam ─► MediaPipe (hands · face · pose) ─► gesture recogniser ─► FastAPI agent ─► decision ─► speech
            in the browser                    25-gesture vocabulary   LLM reasoning    SPEAK / CONFIRM / IGNORE
```

1. **Perceive:** MediaPipe Tasks Vision tracks both hands, the face and the body pose in the browser. No video leaves the device.
2. **Recognise:** a rule-based recogniser classifies each hand against a 25-gesture vocabulary (yes, no, help, water, stop, thank you, namaste, pointing, and more). Each gesture carries a confidence score and is only passed on once it is stable.
3. **Reason:** the backend agent turns the gesture into an intent and returns a structured decision: **SPEAK** when confident, **CONFIRM** when unsure, **IGNORE** for unknown input. It never guesses.
4. **Observe:** for movements that are not single gestures, an action observer collects what it saw over a short window and asks the agent to describe it.
5. **Speak:** the response is spoken aloud with the browser's speech synthesis and added to an on-screen conversation log.

## Tech stack

| Layer | Used |
|---|---|
| Frontend | React 19, TypeScript, Vite, MediaPipe Tasks Vision, Web Speech API |
| Backend | Python, FastAPI, Pydantic schemas for every agent decision |
| AI | Groq-hosted LLM for interpretation, Google ADK + Gemini agent path |
| Hosting | Firebase Hosting (frontend), Docker container (backend) |

## Project structure

```
backend/
├── main.py         # FastAPI app: /api/agent/interpret and /api/agent/observe
├── agent.py        # SilentSpeakAgent: prompts, schemas, LLM calls
└── Dockerfile
frontend/src/
├── App.tsx                  # camera, MediaPipe pipeline, UI, speech
└── lib/
    ├── GestureRecognizer.ts # landmark rules → gesture + confidence
    ├── GestureVocabulary.ts # the 25 gestures and their meanings
    └── ActionObserver.ts    # multi-frame movement observation
```

## Run it locally

**Backend** (Python 3.10+):

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env      # add GOOGLE_API_KEY and GROQ_API_KEY
uvicorn main:app --port 8001
```

**Frontend** (Node 20+):

```bash
cd frontend
npm install
npm run dev               # set VITE_API_BASE_URL if the backend is not on http://127.0.0.1:8001
```

Open the page, allow camera access and start signing.

**Checks:**

```bash
cd backend && pip install -r requirements-dev.txt && python -m pytest -q   # no keys or network needed
cd frontend && npm run lint && npm run build
```

`backend/adk_smoke.py` is a manual check that calls Gemini through Google ADK; it needs `GOOGLE_API_KEY`.

## Status

A working prototype for assistive communication. The gesture vocabulary is deliberately small and controlled; it is not a full sign-language translator.
