"""Cache layer — LRU dict with TTL expiry."""

import time
from collections import OrderedDict


class TTLCache:
    """Least-Recently-Used cache with time-to-live expiry.
    Thread-safe for single-process FastAPI (no locks needed for prototype).
    """

    def __init__(self, max_size: int = 200, ttl_seconds: int = 300):
        self.max_size = max_size
        self.ttl = ttl_seconds
        self._store: OrderedDict[str, tuple[float, str]] = OrderedDict()

    def _make_key(self, query: str, model_id: str) -> str:
        return f"{query}||{model_id}"

    def get(self, query: str, model_id: str) -> str | None:
        key = self._make_key(query, model_id)
        if key not in self._store:
            return None
        timestamp, response = self._store[key]
        if time.time() - timestamp > self.ttl:
            del self._store[key]
            return None
        # Move to end (most recently used)
        self._store.move_to_end(key)
        return response

    def set(self, query: str, model_id: str, response: str):
        key = self._make_key(query, model_id)
        self._store[key] = (time.time(), response)
        self._store.move_to_end(key)
        # Evict oldest if over size
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def clear(self):
        self._store.clear()

    @property
    def size(self) -> int:
        return len(self._store)

    def stats(self) -> dict:
        return {
            "entries": len(self._store),
            "max_size": self.max_size,
            "ttl_seconds": self.ttl,
        }
