# BriefReady — Evidence-First Project Brief Review

Turn unclear client messages into verified, editable project briefs, deliverables checklists, and prioritized client questions.

## Run Locally
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env        # Paste your GEMINI_API_KEY inside .env
uvicorn api.index:app --reload --port 8000
```
Open `http://localhost:8000` (check `http://localhost:8000/api/health` to confirm `"liveModeAvailable": true`).

## Deploy to Vercel (3 Steps)
1. Push this folder to a GitHub repository.
2. Import the repository at https://vercel.com/new.
3. Add Environment Variables:
   - `GEMINI_API_KEY` = your Google AI Studio key
   - `GEMINI_MODEL` = `gemini-3.5-flash-lite`
   - `GEMINI_FALLBACK_MODELS` = `gemini-flash-lite-latest,gemini-3.1-flash-lite` *(optional automatic fallback during 503 spikes)*
4. Click **Deploy**.
   - Note: Extraction calls can take 6–16s (longer for multilingual messages), so enable **Fluid Compute** on Vercel Hobby so requests do not hit legacy 10s timeouts.
