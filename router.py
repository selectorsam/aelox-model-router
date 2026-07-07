"""Router engine — classifier + parallel fusion + fallback chains + analytics."""

import asyncio
import time
from config import ROUTES, MODELS
from cache import TTLCache
from classifier import IntentClassifier
from providers import call_model
from discriminator import QualityDiscriminator
from decomposer import decompose, is_complex


class RouterEngine:
    """Core routing logic: classify → parallel fusion → fallback chain on failure."""

    def __init__(self, classifier: IntentClassifier, cache: TTLCache, analytics=None, bandit=None):
        self.classifier = classifier
        self.cache = cache
        self.analytics = analytics
        self.bandit = bandit
        self.discriminator = QualityDiscriminator(classifier)  # Reuses the embedding model
        self.stats = {
            "total_requests": 0,
            "cache_hits": 0,
            "by_category": {},
            "by_model": {},
            "fallbacks_used": 0,
            "errors": 0,
            "fusion_used": 0,
        }

    def _estimate_cost(self, model_id: str, response_len: int) -> float:
        """Rough cost estimate based on response length."""
        cfg = MODELS.get(model_id, {})
        cost_per_1k = cfg.get("cost_per_1k", 0.00015)
        # Rough: output tokens ≈ response chars / 4
        output_tokens = response_len / 4
        return (output_tokens / 1000) * cost_per_1k

    def _record_analytics(self, *, category, model_used, fusion_mode,
                          latency_ms, success=True, cost=0.0, confidence=0.0,
                          fallback_used=False, cached=False, error=None,
                          query=""):
        if not self.analytics:
            return
        self.analytics.record(
            category=category,
            model_used=model_used,
            fusion_mode=fusion_mode,
            latency_ms=latency_ms,
            success=success,
            cost_estimate=cost,
            confidence=confidence,
            fallback_used=fallback_used,
            cached=cached,
            error=error,
            query_preview=query[:200],
        )

    async def route(self, messages: list[dict], force_category: str | None = None) -> dict:
        start_time = time.time()
        self.stats["total_requests"] += 1

        # Extract last user message
        last_user_msg = ""
        for m in reversed(messages):
            if m["role"] == "user":
                last_user_msg = m["content"]
                break

        # ── Decomposition: split complex queries into sub-problems ──
        sub_queries = decompose(last_user_msg)
        use_decomposition = len(sub_queries) > 1

        if use_decomposition:
            self.stats["fusion_used"] += 1  # reuse counter, multiple model calls
            # Route each sub-query independently
            sub_results = []
            for sub_q in sub_queries:
                sub_messages = messages.copy()
                sub_messages.append({"role": "user", "content": sub_q})
                # Recurse — each sub-query routes independently
                sub_result = await self.route(sub_messages, force_category)
                sub_results.append(sub_result)

            # Merge results
            merged_response = "\n\n---\n\n".join(
                f"**{r.get('category','general')}:** {r['response']}"
                for r in sub_results
            )
            merged_model = "+".join(r.get("model_used", "?") for r in sub_results)

            latency_ms = int((time.time() - start_time) * 1000)
            result = {
                "response": merged_response,
                "category": "+".join(r["category"] for r in sub_results),
                "confidence": round(confidence, 3),
                "model_used": f"decomposed:{merged_model}",
                "fusion_mode": "decomposed",
                "fallback_used": any(r.get("fallback_used", False) for r in sub_results),
                "cached": False,
            }
            self._record_analytics(category=result["category"],
                model_used=result["model_used"],
                fusion_mode="decomposed", latency_ms=latency_ms,
                confidence=confidence, query=last_user_msg)
            return result

        # Classify
        if force_category and force_category in ROUTES:
            category = force_category
            confidence = 1.0
        else:
            category, confidence = self.classifier.classify(last_user_msg)

        route_config = ROUTES.get(category, ROUTES["general"])
        chain = route_config["chain"]
        fusion_mode = route_config.get("fusion", "fallback")
        cost_bonus = route_config.get("cost_bonus", 0.0)

        self.stats["by_category"][category] = self.stats["by_category"].get(category, 0) + 1

        # ── Bandit: reorder chain based on learned weights ──
        if self.bandit:
            chain = self.bandit.reorder_chain(category, chain, cost_bonus)

        # ── FUSION MODE: "race" — fire top 2 in parallel, take fastest ──
        if fusion_mode == "race" and len(chain) >= 2:
            cached_result = self._check_cache(last_user_msg, chain[:2])
            if cached_result:
                self._record_analytics(**cached_result["_analytics"],
                                       query=last_user_msg)
                return {k: v for k, v in cached_result.items() if k != "_analytics"}

            tasks = {
                chain[0]: asyncio.create_task(call_model(messages, chain[0]), name=chain[0]),
                chain[1]: asyncio.create_task(call_model(messages, chain[1]), name=chain[1]),
            }
            self.stats["fusion_used"] += 1

            done, pending = await asyncio.wait(
                list(tasks.values()),
                return_when=asyncio.FIRST_COMPLETED,
            )

            for task in pending:
                task.cancel()

            winner_task = done.pop()
            winner_model = winner_task.get_name()
            try:
                response = winner_task.result()
            except Exception as e:
                self.stats["errors"] += 1
                winner_model = chain[1]
                try:
                    response = await call_model(messages, chain[1])
                except Exception as e2:
                    latency_ms = int((time.time() - start_time) * 1000)
                    result = {
                        "response": f"⚠️ Race fusion failed: {e2}",
                        "category": category, "confidence": round(confidence, 3),
                        "model_used": "none", "fusion_mode": "race",
                        "fallback_used": True, "cached": False, "error": str(e2),
                    }
                    self._record_analytics(category=category, model_used="none",
                        fusion_mode="race", latency_ms=latency_ms, success=False,
                        error=str(e2), query=last_user_msg)
                    if self.bandit:
                        self.bandit.record(category, winner_model, False, latency_ms)
                    return result

            cost = self._estimate_cost(winner_model, len(response))
            self.cache.set(last_user_msg, winner_model, response)
            self.stats["by_model"][winner_model] = self.stats["by_model"].get(winner_model, 0) + 1

            latency_ms = int((time.time() - start_time) * 1000)
            result = {
                "response": response, "category": category,
                "confidence": round(confidence, 3),
                "model_used": f"race:{winner_model}",
                "fusion_mode": "race", "fallback_used": False, "cached": False,
            }
            self._record_analytics(category=category, model_used=result["model_used"],
                fusion_mode="race", latency_ms=latency_ms, cost=cost,
                confidence=confidence, query=last_user_msg)
            if self.bandit:
                self.bandit.record(category, winner_model, True, latency_ms, cost)
            return result

        # ── FUSION MODE: "critical" — fire top 2, keep both ──
        if fusion_mode == "critical" and len(chain) >= 2:
            cached = self._check_cache(last_user_msg, chain[:2])
            if cached:
                self._record_analytics(**cached["_analytics"], query=last_user_msg)
                return {k: v for k, v in cached.items() if k != "_analytics"}

            results = await asyncio.gather(
                call_model(messages, chain[0]),
                call_model(messages, chain[1]),
                return_exceptions=True,
            )

            responses = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    self.stats["errors"] += 1
                else:
                    responses.append((chain[i], result))

            if not responses:
                for model_id in chain[2:]:
                    try:
                        resp = await call_model(messages, model_id)
                        responses.append((model_id, resp))
                        break
                    except Exception:
                        continue

            if not responses:
                latency_ms = int((time.time() - start_time) * 1000)
                result = {"response": "⚠️ All models failed.", "category": category,
                    "confidence": round(confidence, 3), "model_used": "none",
                    "fusion_mode": "critical", "fallback_used": True, "cached": False,
                    "error": "All models in chain failed"}
                self._record_analytics(category=category, model_used="none",
                    fusion_mode="critical", latency_ms=latency_ms, success=False,
                    error="All models in chain failed", query=last_user_msg)
                return result

            # ── Discriminator scores all candidates and picks best ──
            candidates = [(mid, resp) for mid, resp in responses]
            best_model, best_response, quality_score = self.discriminator.pick_best(
                last_user_msg, candidates
            )
            cost = self._estimate_cost(best_model, len(best_response))
            self.stats["by_model"][best_model] = self.stats["by_model"].get(best_model, 0) + 1
            self.cache.set(last_user_msg, best_model, best_response)

            latency_ms = int((time.time() - start_time) * 1000)
            result = {
                "response": best_response, "category": category,
                "confidence": round(confidence, 3),
                "model_used": f"critical:{best_model}",
                "fusion_mode": "critical", "fallback_used": len(responses) < 2,
                "cached": False,
            }
            self._record_analytics(category=category, model_used=result["model_used"],
                fusion_mode="critical", latency_ms=latency_ms, cost=cost,
                confidence=confidence, fallback_used=len(responses) < 2,
                query=last_user_msg)
            if self.bandit:
                self.bandit.record(category, best_model, True, latency_ms, cost)
            return result

        # ── STANDARD FALLBACK MODE ──
        used_fallback = False
        last_error = None

        for i, model_id in enumerate(chain):
            if i == 0:
                cached = self.cache.get(last_user_msg, model_id)
                if cached:
                    self.stats["cache_hits"] += 1
                    result = {
                        "response": cached, "category": category,
                        "confidence": round(confidence, 3),
                        "model_used": model_id,
                        "fusion_mode": "fallback", "fallback_used": False, "cached": True,
                    }
                    self._record_analytics(category=category, model_used=model_id,
                        fusion_mode="fallback", latency_ms=0,
                        cached=True, query=last_user_msg)
                    return result

            try:
                response = await call_model(messages, model_id)
            except Exception as e:
                last_error = str(e)
                self.stats["errors"] += 1
                if i < len(chain) - 1:
                    used_fallback = True
                    self.stats["fallbacks_used"] += 1
                    continue
                latency_ms = int((time.time() - start_time) * 1000)
                result = {
                    "response": f"⚠️ All models failed. Last error: {last_error}",
                    "category": category, "confidence": round(confidence, 3),
                    "model_used": model_id, "fusion_mode": "fallback",
                    "fallback_used": used_fallback, "cached": False, "error": last_error,
                }
                self._record_analytics(category=category, model_used=model_id,
                    fusion_mode="fallback", latency_ms=latency_ms, success=False,
                    error=last_error, query=last_user_msg)
                return result

            cost = self._estimate_cost(model_id, len(response))
            if i == 0:
                self.cache.set(last_user_msg, model_id, response)

            self.stats["by_model"][model_id] = self.stats["by_model"].get(model_id, 0) + 1

            latency_ms = int((time.time() - start_time) * 1000)
            result = {
                "response": response, "category": category,
                "confidence": round(confidence, 3),
                "model_used": model_id, "fusion_mode": "fallback",
                "fallback_used": used_fallback, "cached": False,
            }
            self._record_analytics(category=category, model_used=model_id,
                fusion_mode="fallback", latency_ms=latency_ms, cost=cost,
                confidence=confidence, fallback_used=used_fallback,
                query=last_user_msg)
            if self.bandit:
                self.bandit.record(category, model_id, True, latency_ms, cost)
            return result

        latency_ms = int((time.time() - start_time) * 1000)
        return {
            "response": "⚠️ Router error: exhausted all models.",
            "category": category, "confidence": round(confidence, 3),
            "model_used": "none", "fusion_mode": "fallback",
            "fallback_used": used_fallback, "cached": False,
            "error": str(last_error or "unknown"),
        }

    def _check_cache(self, msg: str, model_ids: list[str]) -> dict | None:
        for mid in model_ids:
            cached = self.cache.get(msg, mid)
            if cached:
                self.stats["cache_hits"] += 1
                return {
                    "response": cached, "category": "cached",
                    "confidence": 1.0, "model_used": f"cached:{mid}",
                    "fusion_mode": "fallback", "fallback_used": False,
                    "cached": True,
                    "_analytics": {
                        "category": "cached", "model_used": f"cached:{mid}",
                        "fusion_mode": "fallback", "latency_ms": 0,
                        "cached": True,
                    },
                }
        return None

    def get_stats(self) -> dict:
        return self.stats
