# Hybrid SMC AI Server v2.0

Advanced local + OpenAI hybrid analysis server for the Hybrid SMC MT5 EA.

## Features
- Full compatibility with EA `/api/analyze` endpoint
- Local SMC + regime + confluence analysis
- Lightweight ML feedback loop (probability calibration)
- Optional OpenAI integration
- Docker ready
- Easy deployment on Render.com

## Quick Start (Local)

```bash
cp .env.example .env
# Edit .env and add your OpenAI key if desired
docker compose up --build
```

Server will be available at: `http://127.0.0.1:8001/api/analyze`

## Deploy to Render.com
1. Push this folder to a GitHub repository
2. Go to Render → New → Web Service → Connect the repo
3. Render will detect `render.yaml`
4. Add environment variables (API_KEY, OPENAI_API_KEY, etc.)
5. Deploy

Update EA input:
```
InpServerUrl = "https://your-app.onrender.com/api/analyze"
```

## Endpoints
- `GET /` - Service info
- `GET /api/health` - Health check
- `POST /api/analyze` - Main analysis (used by EA)
- `POST /api/feedback` - Record trade outcomes for ML

## API Key
Default: `$B$Wakhungu32$8$`  
Change it in `.env` and in the EA.
