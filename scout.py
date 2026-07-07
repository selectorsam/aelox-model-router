#!/usr/bin/env python3
"""OpenRouter Model Scout — finds free & cheap models, updates routes.json.
Run:  python3 scout.py
Cron: 0 6 * * * (cd /path/to/model-router && python scout.py)
"""

import json
import time
import httpx
from pathlib import Path

ROUTES_FILE = Path(__file__).parent / "routes.json"
CACHE_FILE = Path(__file__).parent / "data" / "scout_cache.json"
MAX_FREE_SLOTS = 5  # Max free models to test at once
MAX_CHEAP_SLOTS = 3  # Max cheap models to test
BUDGET_CAP_INPUT = 0.50  # $/M tokens max for "cheap" input
BUDGET_CAP_OUTPUT = 2.00  # $/M tokens max for "cheap" output


def fetch_models():
    """Fetch all models from OpenRouter API."""
    with httpx.Client(timeout=15) as client:
        r = client.get("https://openrouter.ai/api/v1/models")
        r.raise_for_status()
        return r.json().get("data", [])


def analyze_models(models):
    """Categorize models by price and freshness."""
    free = []
    cheap = []
    new_arrivals = []

    for m in models:
        pricing = m.get("pricing", {})
        input_cost = float(pricing.get("prompt", "999"))
        output_cost = float(pricing.get("completion", "999"))
        created = m.get("created", 0)
        model_id = m.get("id", "")
        ctx = m.get("context_length", 0)

        # Skip special/internal models
        if any(x in model_id for x in ["free", "auto", "fusion", "router", "internal"]):
            if model_id == "openrouter/free":
                continue

        # Free models
        if input_cost == 0 and output_cost == 0:
            free.append({
                "id": model_id,
                "ctx": ctx,
                "name": m.get("name", model_id.split("/")[-1]),
            })

        # Cheap models (under budget cap)
        elif input_cost <= BUDGET_CAP_INPUT and output_cost <= BUDGET_CAP_OUTPUT:
            cheap.append({
                "id": model_id,
                "ctx": ctx,
                "input_cost": round(input_cost, 4),
                "output_cost": round(output_cost, 4),
                "name": m.get("name", model_id.split("/")[-1]),
            })

        # New arrivals (last 7 days)
        if created and (time.time() - created) < 7 * 86400:
            new_arrivals.append({
                "id": model_id,
                "ctx": ctx,
                "name": m.get("name", model_id.split("/")[-1]),
                "age_hours": round((time.time() - created) / 3600, 1),
            })

    return free, cheap, new_arrivals


def load_cache():
    """Load previous scout results."""
    if CACHE_FILE.exists():
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {"seen_models": [], "last_run": None}


def save_cache(seen_ids):
    """Save seen model IDs."""
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "w") as f:
        json.dump({"seen_models": seen_ids, "last_run": time.time()}, f)


def build_free_pool(free_models, seen_ids):
    """Build a free model pool, prioritizing unseen (new) models."""
    # Sort: unseen first, then by context length (larger = better)
    unseen = [m for m in free_models if m["id"] not in seen_ids]
    seen = [m for m in free_models if m["id"] in seen_ids]

    # Prioritize new models, cap at MAX_FREE_SLOTS
    pool = (unseen + seen)[:MAX_FREE_SLOTS]

    return [{"id": m["id"], "ctx": m["ctx"], "name": m["name"]} for m in pool]


def _make_safe_key(raw_id: str) -> str:
    """Convert an OpenRouter model ID (e.g. 'tencent/hy3:free') into a safe config key (e.g. 'tencent-hy3')."""
    key = raw_id.split(":")[0]  # strip :free suffix
    key = key.replace("/", "-").replace(".", "-").lower()
    # Ensure it starts with a letter
    if not key[0].isalpha():
        key = "m-" + key
    return key


def update_routes(free_pool, cheap_list, new_arrivals):
    """Update routes.json with the free pool and cheap model options."""
    with open(ROUTES_FILE) as f:
        config = json.load(f)

    # Ensure models dict exists
    if "models" not in config:
        config["models"] = {}

    # Generate config keys for discovered models and add to models dict
    def ensure_model_entry(raw_id: str, input_cost: float, ctx: int = 0):
        safe_key = _make_safe_key(raw_id)
        if safe_key not in config["models"]:
            config["models"][safe_key] = {
                "provider": "openrouter",
                "model": raw_id,
                "cost_per_1k": max(0.0, input_cost / 1000),  # per-token to per-1K
                "description": f"Auto-discovered — ${input_cost:.4f}/M input, ctx={ctx:,}",
            }
        return safe_key

    # Build free-test chain with proper config keys
    free_chain = []
    for m in free_pool:
        safe_key = ensure_model_entry(m["id"], 0.0, m.get("ctx", 0))
        free_chain.append(safe_key)

    # Update the free-test route
    config["routes"]["free-test"] = {
        "chain": free_chain,
        "fusion": "race",
        "reason": f"Auto-discovered free models ({len(free_pool)} active). Bandit tests & promotes."
    }

    # Build cheap-test chain with proper config keys
    if cheap_list:
        cheap_chain = []
        for m in cheap_list[:3]:
            input_cost = m.get("input_cost", 0.1)
            safe_key = ensure_model_entry(m["id"], input_cost, m.get("ctx", 0))
            cheap_chain.append(safe_key)
        config["routes"]["cheap-test"] = {
            "chain": cheap_chain,
            "fusion": "race",
            "reason": "Auto-discovered cheap models under $0.50/M"
        }

    # Add new arrivals notification
    if new_arrivals:
        config["scout"] = {
            "last_updated": time.time(),
            "new_models_found": [
                {"id": m["id"], "hours_ago": m["age_hours"]}
                for m in new_arrivals[:5]
            ]
        }

    with open(ROUTES_FILE, "w") as f:
        json.dump(config, f, indent=2)

    return len(free_pool)


def main():
    print("[SCOUT] Fetching OpenRouter models...")
    models = fetch_models()
    print(f"[SCOUT] Found {len(models)} models")

    free, cheap, new_arrivals = analyze_models(models)
    print(f"[SCOUT] Free: {len(free)}, Cheap: {len(cheap)}, New (7d): {len(new_arrivals)}")

    if new_arrivals:
        print("[SCOUT] New arrivals:")
        for m in new_arrivals[:5]:
            print(f"  🆕 {m['id']} ({m['age_hours']}h old, ctx={m['ctx']:,})")

    # Load cache and find genuinely new models
    cache = load_cache()
    seen_ids = cache.get("seen_models", [])

    truly_new = [m for m in new_arrivals if m["id"] not in seen_ids]
    if truly_new:
        print(f"[SCOUT] {len(truly_new)} truly new since last check!")
        for m in truly_new[:3]:
            print(f"  ✨ {m['id']}")

    free_pool = build_free_pool(free, seen_ids)
    print(f"[SCOUT] Free pool: {[m['id'] for m in free_pool]}")

    # Show cheap models under budget
    cheap_top = [m for m in cheap if m["input_cost"] < 0.15][:5]
    print(f"[SCOUT] Top cheap models:")
    for m in cheap_top:
        print(f"  💰 {m['id']} (${m['input_cost']:.4f}i/${m['output_cost']:.4f}o/M ctx={m['ctx']:,})")

    # Update routes.json
    count = update_routes(free_pool, cheap_top, new_arrivals)

    # Update seen models
    new_seen = set(seen_ids) | {m["id"] for m in free}
    save_cache(list(new_seen))

    print(f"[SCOUT] Done! {count} free models added to routes.json")
    print(f"[SCOUT] Next step: curl -X POST http://127.0.0.1:19002/reload")
    return {
        "free_found": len(free),
        "free_activated": count,
        "cheap_found": len(cheap),
        "new_arrivals": len(new_arrivals),
        "free_pool": [m["id"] for m in free_pool],
    }


if __name__ == "__main__":
    result = main()
    print(f"\nSummary: {json.dumps(result, indent=2)}")
