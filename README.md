# Aelox Model Router

> Classify, route, fuse, and optimize — a multi-model proxy that learns which model is best for which query.

Built by [Aelox Holdings LLC](https://github.com/AeloxCom).

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) &nbsp; [中文文档](README.zh.md)

## Why?

Running LLMs in production means choosing between **cost** and **quality**. Pick one model and you either burn money on Claude for every "what's 2+2" query, or suffer GPT-3.5 vibes on the hard stuff.

Model Router solves this with a **bandit-optimized routing pipeline** that classifies intent, dispatches through fallback chains, runs parallel fusion, and learns from outcomes over time.

## System Requirements

| Requirement | Minimum | Recommended |
|------------|---------|-------------|
| **Python** | 3.11+ | 3.11+ |
| **RAM** | 256 MB idle | 512 MB (concurrent requests) |
| **Storage** | 100 MB | 500 MB (analytics history) |
| **Network** | Outbound internet to API providers | Low-latency (<100ms to API endpoints) |
| **OS** | Linux, macOS, Windows | Linux (Ubuntu 22.04+) |

**Python dependencies** (from `requirements.txt`):
```
fastapi>=0.100.0
uvicorn[standard]>=0.22.0
pydantic>=2.0.0
httpx>=0.24.0
numpy>=1.24.0
```

**API keys** — at least one of these is required:
- DeepSeek API key (for deepseek-flash/deepseek-pro) — fastest, ~$0.15/M tokens
- OpenRouter API key (for 300+ free/paid models)
- Gemini API key (for free tier, ~200 req/day limit with multi-key rotation)
- Anthropic API key (for Claude)

Keys load from environment variables or backup key files. See `start-service.py`.

**Disk usage grows over time** — SQLite analytics (`data/analytics.db`) logs every request. Prune via the `/analytics` endpoint.

## Quick Start

```bash
pip install -r requirements.txt

# Set at least one API key
export DEEPSEEK_API_KEY="sk-..."
# or
export OPENROUTER_API_KEY="sk-or-..."

python server.py
```

That's it. Server starts on `http://127.0.0.1:19002`.

## How It Works

```
                   ┌─────────────┐
                   │  /chat POST  │
                   └──────┬──────┘
                          ▼
                ┌─────────────────┐
                │  IntentClassifier│  🧠 Hybrid: keyword pre-filter
                │  (15 categories) │     + 1-NN embedding match
                └────────┬────────┘
                         ▼
                ┌─────────────────┐
                │  Decomposer     │  ✂️ Splits multi-part queries
                │  (optional)     │     into sub-problems
                └────────┬────────┘
                         ▼
                ┌─────────────────┐
                │   ModelBandit   │  🎰 Thompson sampling
                │  + Route Chain  │     with cost bonuses
                └────────┬────────┘
                         ▼
            ┌────────────┼────────────┐
            ▼            ▼            ▼
        ┌────────┐  ┌────────┐  ┌────────┐
        │ Model A │  │ Model B │  │ Model C │  🔀 Fusion modes:
        │ (free)  │  │ (cheap) │  │ (best)  │     fallback / race / critical
        └───┬────┘  └───┬────┘  └───┬────┘
            └────────────┼───────────┘
                         ▼
               ┌──────────────────┐
               │ QualityDiscriminator│  🏆 Re-ranks by relevance
               + ConsensusReRanker   │     + inter-model consensus
               └─────────┬──────────┘
                         ▼
               ┌──────────────────┐
               │   /chat response │
               └──────────────────┘
```

## API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/chat` | POST | Route a message — full pipeline |
| `/classify` | POST | Classify intent only (no model call) |
| `/models` | GET | List available models with costs |
| `/reload` | POST | Hot-reload `routes.json` without restart |
| `/feedback` | POST | Submit 👍/👎 feedback to train the bandit |
| `/bandit` | GET | View learned weights per category |
| `/analytics` | GET | Request stats per category and model |
| `/analytics/leaderboard` | GET | Which models are winning |
| `/feedback/summary` | GET | Aggregated feedback stats |
| `/config` | GET | Full current configuration |

## Routing Configuration

Edit `routes.json` to define model chains per category:

```json
{
  "routes": {
    "code": {
      "chain": ["deepseek-flash", "deepseek-pro", "qwen-coder:free"],
      "fusion": "race",
      "cost_bonus": 0.3
    },
    "creative": {
      "chain": ["deepseek-flash", "glm-5.2", "claude-sonnet"],
      "fusion": "race",
      "cost_bonus": 0.4
    }
  }
}
```

After editing: `curl -X POST http://127.0.0.1:19002/reload`

### Fusion Modes

- **`fallback`** — Try A, if it fails try B, then C. Safe default.
- **`race`** — Fire top 2 models in parallel, return fastest response. Best for speed.
- **`critical`** — Fire top 2 in parallel, discriminator picks the best. Best for quality.
- **`decomposed`** — Split multi-part query, route each sub-problem independently.

### Cost Bonus

The bandit has a `cost_bonus` (0.0–1.0) per route. Higher values make cheap models win more often. Set `0.0` for quality-first routes, `0.5` for budget routes.

## Auto-Discovery (Scout)

The included `scout.py` scrapes OpenRouter's model catalog and automatically adds:
- **Free models** ($0/M tokens) — added to a `free-test` race chain
- **Cheap models** (< $0.50/M) — added to a `cheap-test` chain
- **New arrivals** — flagged in scout output for manual review

The bandit explores new models via epsilon-greedy (15% exploration rate) and promotes winners.

```bash
python scout.py
# Suggested cron: 0 6 * * * (cd /path/to/model-router && python scout.py)
```

## Architecture

```
model-router/
├── server.py          # FastAPI server, 13+ endpoints
├── router.py          # Core routing: classify → decompose → bandit → fusion → discriminator
├── classifier.py      # Hybrid keyword + 1-NN embedding classifier (15 intents)
├── config.py          # JSON config loader with env-based API keys and hot-reload
├── routes.json        # Route definitions, model costs, fusion modes
├── providers/         # Provider wrappers (DeepSeek, OpenRouter, Anthropic)
├── cache.py           # LRU + TTL response cache
├── bandit.py          # Thompson-sampling bandit with epsilon-greedy + cost bonus
├── discriminator.py   # Quality re-ranker (relevance + consensus + length)
├── decomposer.py      # Multi-part query splitter
├── analytics.py       # SQLite-backed per-request tracking
├── scout.py           # OpenRouter model discoverer
└── .env.example       # API key template
```

## Provider Support

- **DeepSeek** — Native API (fastest, cheapest: ~$0.15/M)
- **OpenRouter** — 300+ models, unified billing
- **Anthropic** — Claude Sonnet for critical tasks
- **Custom** — Add your own in `providers/__init__.py`

API keys are loaded from environment variables (`DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, etc.)

## Learned Optimization

The bandit tracks per-category performance using Thompson sampling. When you submit feedback:

```
POST /feedback
{
  "request_id": "chatcmpl-router-1234",
  "score": 1      // 1 = 👍, 0 = 👎
}
```

...the bandit updates its priors. Over time, cheap-but-good models rise to the top of each category, and expensive-underperformers drop. Analytics are persisted in SQLite (`data/analytics.db`).

## License

MIT
