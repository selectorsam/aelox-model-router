"""RL Bandit — learns optimal model ordering per category from outcomes.
Uses epsilon-greedy Thompson sampling with Beta priors.
Persistence via JSON file.
"""

import json
import math
import random
import time
from pathlib import Path
from collections import defaultdict

BANDIT_FILE = Path(__file__).parent / "data" / "bandit_weights.json"


class ModelBandit:
    """Thompson-sampling bandit per category.
    
    Each (category, model) has a Beta(alpha, beta) prior.
    Alpha = successes, Beta = failures.
    Samples from the posterior to rank models.
    """

    def __init__(self, epsilon: float = 0.15, decay: float = 0.995):
        self.epsilon = epsilon  # exploration rate
        self.decay = decay  # epsilon decay per update
        self._data: dict[str, dict[str, dict]] = {}  # category -> model -> {alpha, beta, avg_lat, n}
        self._load()

    def _path(self) -> str:
        return str(BANDIT_FILE)

    def _load(self):
        path = self._path()
        if Path(path).exists():
            with open(path) as f:
                self._data = json.load(f)
            print(f"[BANDIT] Loaded {sum(len(v) for v in self._data.values())} model stats")
        else:
            self._data = {}
            print("[BANDIT] No existing weights — starting fresh")

    def _save(self):
        Path(self._path()).parent.mkdir(parents=True, exist_ok=True)
        with open(self._path(), "w") as f:
            json.dump(self._data, f, indent=2)

    def record(self, category: str, model_id: str, success: bool,
               latency_ms: int = 0, cost: float = 0.0,
               feedback: int = 0):
        """Record an outcome. feedback: +1 (good), -1 (bad), 0 (neutral).
        Updates the Beta posterior.
        """
        if category not in self._data:
            self._data[category] = {}

        if model_id not in self._data[category]:
            self._data[category][model_id] = {"alpha": 1, "beta": 1, "avg_lat": 0, "n": 0}

        stats = self._data[category][model_id]

        # Beta update: success → alpha++, failure → beta++
        if success:
            stats["alpha"] += 1
        else:
            stats["beta"] += 1

        # Explicit feedback overrides
        if feedback > 0:
            stats["alpha"] += 2  # strong success signal
        elif feedback < 0:
            stats["beta"] += 2  # strong failure signal

        # Rolling latency average
        stats["avg_lat"] = ((stats["avg_lat"] * stats["n"]) + latency_ms) / (stats["n"] + 1)
        stats["n"] += 1

        # Decay epsilon slightly
        self.epsilon = max(0.02, self.epsilon * self.decay)

        self._save()

    def _sample_score(self, stats: dict) -> float:
        """Thompson sample from Beta distribution.
        Returns a score where higher = better.
        Penalizes high latency.
        """
        alpha = stats.get("alpha", 1)
        beta = stats.get("beta", 1)
        n = stats.get("n", 0)

        # Thompson sample from Beta
        score = random.betavariate(alpha, beta)

        # Latency penalty: penalize models > 10s average
        avg_lat = stats.get("avg_lat", 0)
        if avg_lat > 10000 and n > 5:
            lat_penalty = min(0.3, (avg_lat - 10000) / 50000)
            score -= lat_penalty

        return score

    def reorder_chain(self, category: str, chain: list[str], cost_bonus: float = 0.0) -> list[str]:
        """Reorder a chain based on learned scores.
        With probability epsilon, explore (random shuffle of bottom 2).
        Otherwise, sort by Thompson sample score descending.
        cost_bonus: extra promotion for cheap models (0-1 scale, higher = prefer cheap)
        """
        if category not in self._data or len(chain) <= 1:
            return chain

        # Score each model
        scored = []
        for model_id in chain:
            if model_id in self._data[category]:
                stats = self._data[category][model_id]
                score = self._sample_score(stats)
            else:
                score = random.random()  # unexplored model gets random score

            # Apply cost bonus: models with cost_per_1k < 0.001 get a boost
            from config import MODELS
            model_cfg = MODELS.get(model_id, {})
            cost = model_cfg.get("cost_per_1k", 0.001)
            # Cheaper = higher bonus (0.001 → +1.0, 0.01 → +0.1, 0.1 → +0.01)
            cost_factor = max(0.0, 1.0 - (cost * 1000))
            score += cost_factor * cost_bonus

            scored.append((score, model_id))

        # Sort by score descending
        scored.sort(key=lambda x: -x[0])
        reordered = [m for _, m in scored]

        # Exploration: with epsilon probability, swap last 2 or inject random
        if random.random() < self.epsilon and len(reordered) >= 2:
            # Swap bottom 2
            reordered[-1], reordered[-2] = reordered[-2], reordered[-1]

        return reordered

    def get_weights(self, category: str | None = None) -> dict:
        """Get current weights for display/debug."""
        if category and category in self._data:
            return self._data[category]
        return dict(self._data)

    def get_best_model(self, category: str, chain: list[str]) -> str | None:
        """Get the best model for a category based on mean of posterior."""
        best_score = -1
        best_model = None
        if category not in self._data:
            return chain[0] if chain else None

        for model_id in chain:
            if model_id in self._data[category]:
                stats = self._data[category][model_id]
                # Use mean of Beta = alpha / (alpha + beta)
                alpha = stats["alpha"]
                beta = stats["beta"]
                mean = alpha / (alpha + beta) if (alpha + beta) > 0 else 0.5
                if mean > best_score:
                    best_score = mean
                    best_model = model_id

        return best_model or (chain[0] if chain else None)

    def stats(self) -> dict:
        """Summary of all learned weights."""
        summary = {}
        for cat, models in self._data.items():
            summary[cat] = {}
            for model_id, stats in models.items():
                alpha = stats["alpha"]
                beta = stats["beta"]
                mean = alpha / (alpha + beta) if (alpha + beta) > 0 else 0.5
                summary[cat][model_id] = {
                    "success_rate": round(mean, 3),
                    "trials": stats["n"],
                    "avg_latency_ms": round(stats.get("avg_lat", 0)),
                }
        return summary
