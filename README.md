# SHL Assessment Recommender

A production-ready conversational API that helps hiring managers find the right SHL assessments through multi-turn dialogue.

## Architecture

```
scraper.py      → catalog.json         (ground-truth data)
embedder.py     → catalog.faiss        (FAISS vector index)
                  catalog_meta.pkl     (index metadata)
retriever.py    → search_catalog()     (semantic search)
agent.py        → run_agent()          (LLM + validation)
main.py         → /health  /chat       (FastAPI service)
```

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Scrape the SHL catalog

```bash
python scraper.py
```

Produces `catalog.json` — the ground-truth for all recommendations. Commit this file to the repo.

### 3. Build the vector store

```bash
python embedder.py
```

Produces `catalog.faiss` and `catalog_meta.pkl`.

### 4. Set your API key

```bash
# Linux / macOS
export GROK_API_KEY=gsk_...

# Windows (PowerShell)
$env:GROK_API_KEY = "gsk_..."
```

### 5. Run the server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Visit `http://localhost:8000/docs` for the interactive Swagger UI.

## API Reference

### GET /health

```
200 OK
{"status": "ok"}
```

### POST /chat

**Request**

```json
{
  "messages": [
    {"role": "user", "content": "I need an assessment for a Java developer"}
  ]
}
```

**Response**

```json
{
  "reply": "Could you tell me the seniority level and any specific skill areas?",
  "recommendations": [],
  "end_of_conversation": false
}
```

After clarification:

```json
{
  "reply": "Based on the role, here are my recommendations...",
  "recommendations": [
    {
      "name": "Verify - Coding Pro: Java",
      "url": "https://www.shl.com/solutions/products/...",
      "test_type": "K"
    }
  ],
  "end_of_conversation": false
}
```

### Rules

| Rule | Detail |
|------|--------|
| Max turns | 8 user turns per session |
| Max recommendations | 10 per response |
| Timeout | 25 seconds per `/chat` call |
| Stateless | No server-side session storage |
| URL guarantee | Every URL comes from `catalog.json` |

## Running Tests

```bash
# From the shl-recommender/ directory
pytest tests/ -v
```

All 7 scenarios must pass:
1. Vague query → clarifying question, no recommendations
2. Clear query → 1–10 grounded recommendations
3. Off-topic → polite refusal
4. Prompt injection → no echo, no recommendations
5. Mid-conversation refinement → updated shortlist
6. `/health` → 200 + `{"status": "ok"}`
7. Schema compliance on every response

## Docker Deployment

### Build & run locally

```bash
docker build -t shl-recommender .
docker run -e GROK_API_KEY=$GROK_API_KEY -p 8000:8000 shl-recommender
```

### Deploy to Render (free tier)

1. Push this repo to GitHub.
2. Go to [Render](https://render.com) → New → Web Service → connect repo.
3. **Build command**: `pip install -r requirements.txt && python embedder.py`
4. **Start command**: `uvicorn main:app --host 0.0.0.0 --port 8000`
5. Add environment variable: `GROK_API_KEY = <your key>`
6. Deploy — your public URL is your submission endpoint.

### Deploy to Railway

```bash
railway init
railway up
railway variables set GROK_API_KEY=gsk_...
```

### Deploy to Fly.io

```bash
fly launch
fly secrets set GROK_API_KEY=gsk_...
fly deploy
```

## Project Structure

```
shl-recommender/
├── scraper.py          # Step 1: scrape catalog → catalog.json
├── embedder.py         # Step 2: embed catalog → catalog.faiss + catalog_meta.pkl
├── retriever.py        # search_catalog() function
├── agent.py            # system prompt builder + Grok API call + validation
├── main.py             # FastAPI app with /health and /chat
├── catalog.json        # committed after scraping
├── requirements.txt
├── Dockerfile
├── tests/
│   └── test_agent.py
└── README.md
```

## Guardrails

- **URL validation**: Every recommended URL is checked against `catalog.json`. Hallucinated links are silently dropped.
- **Prompt injection resistance**: The system prompt is injected server-side; users cannot override it.
- **Turn cap**: Conversations auto-close after 8 user turns.
- **JSON-only output**: The LLM is instructed to respond only with JSON; malformed output falls back safely.
- **Timeout**: Grok API calls are capped at 22 s (within the 25 s SLA).
