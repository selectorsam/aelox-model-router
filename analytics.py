"""Analytics — SQLite-backed per-request tracking.
Records latency, cost, model performance per category.
"""

import os
import json
import time
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "data" / "analytics.db"


class Analytics:
    """Thread-safe analytics store. Creates DB on first use."""

    def __init__(self, db_path: str | Path = DB_PATH):
        self.db_path = str(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        conn = self._get_conn()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                category TEXT NOT NULL,
                model_used TEXT NOT NULL,
                fusion_mode TEXT DEFAULT 'fallback',
                latency_ms INTEGER NOT NULL,
                success INTEGER NOT NULL DEFAULT 1,
                cost_estimate REAL DEFAULT 0.0,
                confidence REAL DEFAULT 0.0,
                fallback_used INTEGER DEFAULT 0,
                cached INTEGER DEFAULT 0,
                error TEXT,
                query_preview TEXT
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_requests_timestamp ON requests(timestamp)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_requests_category ON requests(category)
        """)
        conn.commit()
        conn.close()

    def record(self, *, category: str, model_used: str, fusion_mode: str,
               latency_ms: int, success: bool, cost_estimate: float = 0.0,
               confidence: float = 0.0, fallback_used: bool = False,
               cached: bool = False, error: str | None = None,
               query_preview: str | None = None):
        conn = self._get_conn()
        conn.execute("""
            INSERT INTO requests
                (timestamp, category, model_used, fusion_mode, latency_ms,
                 success, cost_estimate, confidence, fallback_used, cached, error, query_preview)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            time.time(), category, model_used, fusion_mode, latency_ms,
            1 if success else 0, cost_estimate, confidence,
            1 if fallback_used else 0, 1 if cached else 0, error,
            (query_preview or "")[:200]
        ))
        conn.commit()
        conn.close()

    def get_stats(self, hours: int = 24) -> dict:
        """Get summary stats for the last N hours."""
        conn = self._get_conn()
        cutoff = time.time() - (hours * 3600)

        total = conn.execute(
            "SELECT COUNT(*) FROM requests WHERE timestamp > ?", (cutoff,)
        ).fetchone()[0]

        by_category = {}
        rows = conn.execute(
            "SELECT category, COUNT(*) as c, AVG(latency_ms) as avg_lat, "
            "SUM(success) as ok, SUM(CASE WHEN success=0 THEN 1 ELSE 0 END) as errs, "
            "SUM(cost_estimate) as cost "
            "FROM requests WHERE timestamp > ? GROUP BY category",
            (cutoff,)
        ).fetchall()
        for r in rows:
            by_category[r["category"]] = {
                "count": r["c"],
                "avg_latency_ms": round(r["avg_lat"] or 0),
                "success_rate": round((r["ok"] / r["c"] * 100) if r["c"] else 0, 1),
                "errors": r["errs"],
                "total_cost": round(r["cost"] or 0, 6),
            }

        by_model = {}
        rows = conn.execute(
            "SELECT model_used, COUNT(*) as c, AVG(latency_ms) as avg_lat, "
            "SUM(success) as ok, SUM(cost_estimate) as cost "
            "FROM requests WHERE timestamp > ? GROUP BY model_used",
            (cutoff,)
        ).fetchall()
        for r in rows:
            by_model[r["model_used"]] = {
                "count": r["c"],
                "avg_latency_ms": round(r["avg_lat"] or 0),
                "success_rate": round((r["ok"] / r["c"] * 100) if r["c"] else 0, 1),
                "total_cost": round(r["cost"] or 0, 6),
            }

        latest = conn.execute(
            "SELECT timestamp, category, model_used, latency_ms, success "
            "FROM requests ORDER BY id DESC LIMIT 10"
        ).fetchall()

        top_errors = conn.execute(
            "SELECT error, COUNT(*) as c FROM requests "
            "WHERE timestamp > ? AND success=0 AND error IS NOT NULL "
            "GROUP BY error ORDER BY c DESC LIMIT 5",
            (cutoff,)
        ).fetchall()

        conn.close()

        return {
            "period_hours": hours,
            "total_requests": total,
            "by_category": by_category,
            "by_model": by_model,
            "recent": [dict(r) for r in latest],
            "top_errors": [dict(e) for e in top_errors],
        }

    def get_model_leaderboard(self, hours: int = 72) -> list[dict]:
        """Rank models by success rate and speed per category."""
        conn = self._get_conn()
        cutoff = time.time() - (hours * 3600)

        rows = conn.execute("""
            SELECT model_used, category,
                   COUNT(*) as calls,
                   ROUND(AVG(latency_ms)) as avg_lat,
                   ROUND(CAST(SUM(success) AS REAL) / COUNT(*) * 100, 1) as success_pct,
                   ROUND(SUM(cost_estimate), 6) as total_cost
            FROM requests
            WHERE timestamp > ? AND cached=0
            GROUP BY model_used, category
            ORDER BY success_pct DESC, avg_lat ASC
        """, (cutoff,)).fetchall()

        conn.close()
        return [dict(r) for r in rows]

    def prune(self, keep_hours: int = 168):
        """Delete records older than keep_hours (default 7 days)."""
        conn = self._get_conn()
        cutoff = time.time() - (keep_hours * 3600)
        conn.execute("DELETE FROM requests WHERE timestamp < ?", (cutoff,))
        conn.commit()
        deleted = conn.total_changes
        conn.close()
        return deleted
