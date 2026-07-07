"""Configuration — loaded from routes.json for easy model swapping.
Edit routes.json and call POST /reload to apply changes without restarting.
"""

import os
import json
from pathlib import Path

CONFIG_FILE = Path(__file__).parent / "routes.json"

# ── Default config (written if routes.json doesn't exist) ──
DEFAULT_CONFIG = {
    "models": {
        "deepseek-flash": {
            "provider": "deepseek",
            "model": "deepseek-v4-flash",
            "cost_per_1k": 0.00015,
            "description": "$0.15/M — default workhorse"
        },
        "deepseek-pro": {
            "provider": "deepseek",
            "model": "deepseek-v4-pro",
            "cost_per_1k": 0.002,
            "description": "$2/M — stronger reasoning when needed"
        },
        "glm-5.2": {
            "provider": "openrouter",
            "model": "z-ai/glm-5.2",
            "cost_per_1k": 9.3e-07,
            "description": "$0.00/M — 1M context, flagship reasoning, free"
        },
        "nemotron-super": {
            "provider": "openrouter",
            "model": "nvidia/nemotron-3-super-120b-a12b:free",
            "cost_per_1k": 0.0,
            "description": "Free — 120B MoE, 1M context"
        },
    },
    "routes": {
        "code": {
            "chain": ["deepseek-flash", "deepseek-pro", "nemotron-super", "glm-5.2"],
            "fusion": "race",
            "reason": "DeepSeek Flash primary. Free models fallback."
        },
        "critical": {
            "chain": ["deepseek-pro", "deepseek-flash", "nemotron-super", "glm-5.2"],
            "fusion": "critical",
            "reason": "DeepSeek Pro for critical. Free fallbacks."
        },
        "creative": {
            "chain": ["deepseek-flash", "deepseek-pro", "glm-5.2", "nemotron-super"],
            "fusion": "race",
            "reason": "DeepSeek Flash primary. DeepSeek + free models."
        },
        "research": {
            "chain": ["deepseek-flash", "deepseek-pro", "nemotron-super", "glm-5.2"],
            "fusion": "race",
            "reason": "DeepSeek Flash research primary. OpenRouter fallbacks."
        },
        "quick": {
            "chain": ["deepseek-flash"],
            "fusion": "fallback",
            "reason": "DeepSeek Flash — fast and always works."
        },
        "system": {
            "chain": ["deepseek-flash"],
            "fusion": "fallback",
            "reason": "DeepSeek Flash for commands."
        },
        "general": {
            "chain": ["deepseek-flash", "deepseek-pro", "nemotron-super", "glm-5.2"],
            "fusion": "race",
            "reason": "DeepSeek Flash default. DeepSeek + free fallbacks."
        }
    },
    "server": {
        "host": "127.0.0.1",
        "port": 19002
    },
    "cache": {
        "max_size": 200,
        "ttl_seconds": 300
    }
}


def load_config() -> dict:
    """Load routes.json. Creates with defaults if missing."""
    if not CONFIG_FILE.exists():
        with open(CONFIG_FILE, "w") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
        print(f"[CONFIG] Created default: {CONFIG_FILE}")
        return dict(DEFAULT_CONFIG)

    with open(CONFIG_FILE) as f:
        cfg = json.load(f)
    print(f"[CONFIG] Loaded: {CONFIG_FILE}")
    return cfg


def save_config(cfg: dict):
    """Write config back to disk (for manual edits)."""
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)


MODELS = None
ROUTES = None
SERVER = None
CACHE = None


def reload_config():
    """Reload config from disk. Call this after editing routes.json."""
    global MODELS, ROUTES, SERVER, CACHE
    cfg = load_config()
    MODELS = cfg.get("models", {})
    ROUTES = cfg.get("routes", {})
    SERVER = cfg.get("server", {"host": "127.0.0.1", "port": 19002})
    CACHE = cfg.get("cache", {"max_size": 200, "ttl_seconds": 300})
    print(f"[CONFIG] Reloaded: {len(MODELS)} models, {len(ROUTES)} routes")
    return cfg


# ── Load on import ──
reload_config()


# ── API key helpers (loaded from env) ──
def get_api_key(provider: str) -> str:
    """Get API key for a provider from environment."""
    return os.environ.get(f"{provider.upper()}_API_KEY", "")
