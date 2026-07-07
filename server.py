"""Aelox Hermes Model Router — FastAPI server
Listens on 127.0.0.1:19002. Classifies + routes + caches + hot-reloads.
Edit routes.json → POST /reload → zero-downtime config swap.
Built as the routing brain for Hermes Agent — but any OpenAI-compatible client can use it.
"""

import json
import os
import sys
import time
import importlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

import config as cfg
import classifier as classifier_module
from classifier import IntentClassifier
from cache import TTLCache
from router import RouterEngine
from providers import close_all
from analytics import Analytics
from bandit import ModelBandit


# ── Globals (set up during lifespan) ──
classifier: IntentClassifier | None = None
cache: TTLCache | None = None
router: RouterEngine | None = None
analytics: Analytics | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier, cache, router, analytics
    print("[ROUTER] Starting up...")

    cfg.reload_config()

    print("[ROUTER] Loading classifier...")
    classifier = IntentClassifier()

    cache = TTLCache(max_size=cfg.CACHE.get("max_size", 200),
                     ttl_seconds=cfg.CACHE.get("ttl_seconds", 300))

    print("[ROUTER] Initializing analytics...")
    analytics = Analytics()

    print("[ROUTER] Initializing bandit...")
    bandit = ModelBandit()

    router = RouterEngine(classifier, cache, analytics=analytics, bandit=bandit)
    print(f"[ROUTER] Ready on {cfg.SERVER.get('host','127.0.0.1')}:{cfg.SERVER.get('port',19002)}")

    yield

    print("[ROUTER] Shutting down...")
    await close_all()


app = FastAPI(
    title="Aelox Hermes Model Router",
    version="0.1.0",
    lifespan=lifespan,
)


# ── Request / Response models ──

class ChatRequest(BaseModel):
    messages: list[dict]
    force_category: str | None = None


class ChatResponse(BaseModel):
    response: str
    category: str
    confidence: float
    model_used: str
    fallback_used: bool
    cached: bool
    error: str | None = None


class StatsResponse(BaseModel):
    total_requests: int
    cache_hits: int
    cache_size: int
    cache_max: int
    by_category: dict
    by_model: dict
    fallbacks_used: int
    errors: int


# ── Endpoints ──

@app.get("/")
async def root():
    return {
        "service": "Aelox Hermes Model Router",
        "version": "0.1.0",
        "status": "running",
        "how_to_use": {
            "edit_routes": "Edit routes.json → POST /reload to apply",
            "add_model": "Add entry to routes.json 'models'",
            "swap_model_in_route": "Change 'chain' array in any route",
            "fallback_chain": "First in chain = primary, rest = fallbacks"
        },
        "endpoints": {
            "GET  /": "This page",
            "POST /chat": "Route a message through classifier + model chain",
            "POST /v1/chat/completions": "OpenAI-compatible endpoint",
            "POST /classify": "Just classify, don't call a model",
            "POST /reload": "Hot-reload routes.json (no restart needed)",
            "POST /cache/clear": "Clear response cache",
            "GET  /stats": "Routing statistics",
            "GET  /config": "Show current config",
            "GET  /analytics": "Analytics summary",
            "GET  /analytics/leaderboard": "Model performance rankings",
            "GET  /bandit": "Bandit learned weights",
            "POST /feedback": "Submit thumbs-up/down feedback",
            "GET  /v1/models": "OpenAI-compatible model list"
        }
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not router:
        raise HTTPException(500, "Router not initialized")

    if not request.messages:
        raise HTTPException(400, "No messages provided")

    result = await router.route(request.messages, force_category=request.force_category)
    return ChatResponse(**result)


# ── OpenAI-compatible endpoint (drop-in replacement for any OpenAI client) ──

class OpenAIRequest(BaseModel):
    model: str = "model-router"
    messages: list[dict]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None


class OpenAIResponseChoice(BaseModel):
    index: int = 0
    message: dict
    finish_reason: str = "stop"


class OpenAIResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str = "model-router"
    choices: list[OpenAIResponseChoice]
    usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


@app.post("/v1/chat/completions")
async def openai_chat(request: OpenAIRequest):
    """OpenAI-compatible chat completions endpoint. Routes through model router."""
    if not router:
        raise HTTPException(500, "Router not initialized")

    if not request.messages:
        raise HTTPException(400, "No messages provided")

    print(f"[OPENAI REQUEST] model={request.model} stream={request.stream} temp={request.temperature} max_tokens={request.max_tokens}")
    print(f"[OPENAI REQUEST] messages_count={len(request.messages)}")
    for i, m in enumerate(request.messages):
        role = m.get("role","?")
        content_preview = str(m.get("content","") or "")[:300]
        print(f"[OPENAI REQUEST] msg[{i}] role={role} content_len={len(str(m.get('content','') or ''))} preview={content_preview}")

    result = await router.route(request.messages)

    response_text = result.get("response", "")
    category = result.get("category", "general")
    model_used = result.get("model_used", "unknown")

    return OpenAIResponse(
        id=f"chatcmpl-router-{int(time.time())}",
        created=int(time.time()),
        model=model_used,
        choices=[
            OpenAIResponseChoice(
                index=0,
                message={"role": "assistant", "content": response_text},
                finish_reason="stop",
            )
        ],
        usage={
            "prompt_tokens": sum(len(m.get("content", "")) // 4 for m in request.messages),
            "completion_tokens": len(response_text) // 4,
            "total_tokens": (sum(len(m.get("content", "")) // 4 for m in request.messages) +
                            len(response_text) // 4),
        },
    )


# ── OpenAI-compatible model list (for client auto-discovery) ──

class OpenAIModel(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "model-router"


class OpenAIModelList(BaseModel):
    object: str = "list"
    data: list[OpenAIModel]


@app.get("/v1/models")
async def openai_models():
    """OpenAI-compatible model list. Returns the model-router model for discovery."""
    return OpenAIModelList(
        data=[
            OpenAIModel(
                id="model-router",
                created=1741036800,  # fixed timestamp
            )
        ]
    )


@app.post("/classify")
async def classify_only(request: ChatRequest):
    """Just classify a message without calling any model."""
    if not classifier:
        raise HTTPException(500, "Classifier not initialized")

    last_user_msg = ""
    for m in reversed(request.messages):
        if m["role"] == "user":
            last_user_msg = m["content"]
            break

    try:
        cfg.reload_config()
    except Exception:
        pass  # config load failure fine here

    cat, conf = classifier.classify(last_user_msg)
    route_info = cfg.ROUTES.get(cat, cfg.ROUTES.get("general", {}))
    return {
        "category": cat,
        "confidence": round(conf, 3),
        "chain": route_info.get("chain", []),
        "reason": route_info.get("reason", ""),
    }


@app.post("/reload")
async def reload_config():
    """Hot-reload routes.json. Edit the file, hit this endpoint."""
    try:
        cfg.reload_config()
    except Exception as e:
        raise HTTPException(400, f"Config reload failed: {e}")

    # Reload classifier (re-reads keyword rules + exemplars)
    global classifier
    importlib.reload(classifier_module)
    classifier = IntentClassifier()

    # Rebuild cache with new size if changed
    global cache
    cache = TTLCache(max_size=cfg.CACHE.get("max_size", 200),
                     ttl_seconds=cfg.CACHE.get("ttl_seconds", 300))

    # Rebuild router with new config
    global router
    router = RouterEngine(classifier, cache)

    return {
        "status": "ok",
        "models": len(cfg.MODELS),
        "routes": list(cfg.ROUTES.keys()),
        "message": "Config reloaded. Edit routes.json again and call this again anytime."
    }


@app.post("/cache/clear")
async def clear_cache():
    if cache:
        cache.clear()
    return {"status": "cache cleared"}


@app.get("/stats", response_model=StatsResponse)
async def stats():
    if not router or not cache:
        raise HTTPException(500, "Router not initialized")

    s = router.get_stats()
    c = cache.stats()
    return StatsResponse(
        total_requests=s["total_requests"],
        cache_hits=s["cache_hits"],
        cache_size=c["entries"],
        cache_max=c["max_size"],
        by_category=s["by_category"],
        by_model=s["by_model"],
        fallbacks_used=s["fallbacks_used"],
        errors=s["errors"],
    )


@app.get("/config")
async def show_config():
    """Show the current routing config — what goes where and why."""
    return {
        "models": cfg.MODELS,
        "routes": {k: {
            "chain": v["chain"],
            "fusion": v.get("fusion", "fallback"),
            "reason": v.get("reason", ""),
        } for k, v in cfg.ROUTES.items()},
        "server": cfg.SERVER,
        "cache": cfg.CACHE,
        "config_file": str(cfg.CONFIG_FILE),
    }


# ── Analytics Endpoints ──

@app.get("/analytics")
async def get_analytics(hours: int = 24):
    """Get analytics summary for the last N hours."""
    if not analytics:
        raise HTTPException(500, "Analytics not initialized")
    return analytics.get_stats(hours=hours)


@app.get("/bandit")
async def get_bandit_weights():
    """Show current bandit weights per category."""
    if not router or not router.bandit:
        raise HTTPException(500, "Bandit not initialized")
    return {
        "epsilon": round(router.bandit.epsilon, 3),
        "weights": router.bandit.stats(),
    }


class FeedbackRequest(BaseModel):
    messages: list[dict]
    feedback: int  # +1 (good), -1 (bad), 0 (neutral)


@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """Submit thumbs-up/down feedback to the bandit.
    Uses the last response's category and model from analytics.
    """
    if not router or not router.bandit:
        raise HTTPException(500, "Bandit not initialized")

    last_user_msg = ""
    for m in reversed(request.messages):
        if m["role"] == "user":
            last_user_msg = m["content"]
            break

    # Classify to find category
    cat, conf = router.classifier.classify(last_user_msg)
    route_config = __import__("config", fromlist=["ROUTES"]).ROUTES.get(cat, {})

    # Record feedback against the primary model in the chain
    chain = route_config.get("chain", [])
    if chain:
        for model_id in chain:
            router.bandit.record(cat, model_id, request.feedback > 0,
                                  feedback=request.feedback)

    return {
        "status": "recorded",
        "category": cat,
        "feedback": request.feedback,
        "message": "👍 Good" if request.feedback > 0 else "👎 Bad" if request.feedback < 0 else "Neutral",
    }


@app.get("/analytics/leaderboard")
async def model_leaderboard(hours: int = 72):
    """Rank models by success rate and speed per category."""
    if not analytics:
        raise HTTPException(500, "Analytics not initialized")
    return analytics.get_model_leaderboard(hours=hours)


@app.post("/analytics/prune")
async def prune_analytics(keep_hours: int = 168):
    """Delete old analytics records (default: keep 7 days)."""
    if not analytics:
        raise HTTPException(500, "Analytics not initialized")
    deleted = analytics.prune(keep_hours=keep_hours)
    return {"status": "pruned", "deleted": deleted, "kept_hours": keep_hours}


# ── Entry point ──
if __name__ == "__main__":
    host = cfg.SERVER.get("host", "127.0.0.1")
    port = cfg.SERVER.get("port", 19002)
    print(f"Starting Model Router on {host}:{port}")
    print(f"Edit {cfg.CONFIG_FILE} → POST /reload to apply changes")
    uvicorn.run(app, host=host, port=port, log_level="info")
