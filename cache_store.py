# -*- coding: utf-8 -*-
"""
Thread-safe SQLite persistent cache for OCS AI Bridge.
Supports image-aware cache keys, TTL, search, single-row edit, and single-row delete.
Zero third-party dependencies (Python stdlib only).
"""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional


class SQLiteCache:
    """Persistent, thread-safe SQLite cache with TTL and management CRUD."""

    def __init__(self, db_path: str = "data/cache.db", ttl_seconds: int = 2592000) -> None:
        self.db_path = db_path
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()

        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS qa_cache (
                cache_key TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                qtype TEXT NOT NULL,
                options TEXT NOT NULL,
                answer TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                created_at REAL NOT NULL,
                hits INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS usage_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                date_str TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                qtype TEXT NOT NULL,
                cached INTEGER NOT NULL DEFAULT 0,
                used_vision INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_created ON usage_logs(created_at);")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_date ON usage_logs(date_str);")
        self._conn.commit()

    @staticmethod
    def make_key(question: str, qtype: str, options: str, images: Optional[List[str]] = None) -> str:
        norm_q = " ".join(question.strip().split())
        norm_t = qtype.strip().lower()
        norm_o = "\n".join(line.strip() for line in options.strip().splitlines() if line.strip())
        img_sig = ""
        if images:
            img_hashes = [hashlib.sha256(img.encode("utf-8", errors="ignore")).hexdigest()[:16] for img in images]
            img_sig = "|img:" + ",".join(img_hashes)
        raw = f"{norm_q}|{norm_t}|{norm_o}{img_sig}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(
        self,
        question: str,
        qtype: str = "",
        options: str = "",
        images: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        key = self.make_key(question, qtype, options, images)
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT answer, provider, model, created_at FROM qa_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None

            answer, provider, model, created_at = row
            if self.ttl_seconds > 0 and (now - created_at) >= self.ttl_seconds:
                self._conn.execute("DELETE FROM qa_cache WHERE cache_key = ?", (key,))
                self._conn.commit()
                return None

            self._conn.execute(
                "UPDATE qa_cache SET hits = hits + 1 WHERE cache_key = ?",
                (key,),
            )
            self._conn.commit()
            return {
                "answer": answer,
                "provider": provider,
                "model": model,
                "cached": True,
            }

    def set(
        self,
        question: str,
        answer: str,
        qtype: str = "",
        options: str = "",
        provider: str = "",
        model: str = "",
        images: Optional[List[str]] = None,
    ) -> None:
        key = self.make_key(question, qtype, options, images)
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO qa_cache (cache_key, question, qtype, options, answer, provider, model, created_at, hits)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                    answer = excluded.answer,
                    provider = excluded.provider,
                    model = excluded.model,
                    created_at = excluded.created_at
                """,
                (key, question, qtype, options, answer, provider, model, now),
            )
            self._conn.commit()

    def list_entries(self, search: str = "", limit: int = 300) -> List[Dict[str, Any]]:
        kw = (search or "").strip()
        with self._lock:
            if kw:
                like = f"%{kw}%"
                rows = self._conn.execute(
                    """
                    SELECT cache_key, question, qtype, options, answer, provider, model, created_at, hits
                    FROM qa_cache
                    WHERE question LIKE ? OR answer LIKE ? OR options LIKE ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (like, like, like, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT cache_key, question, qtype, options, answer, provider, model, created_at, hits
                    FROM qa_cache
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        return [
            {
                "cache_key": r[0],
                "question": r[1],
                "qtype": r[2],
                "options": r[3],
                "answer": r[4],
                "provider": r[5],
                "model": r[6],
                "created_at": r[7],
                "hits": r[8],
            }
            for r in rows
        ]

    def update_answer(self, cache_key: str, new_answer: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE qa_cache SET answer = ?, created_at = ? WHERE cache_key = ?",
                (new_answer.strip(), time.time(), cache_key),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def delete_entry(self, cache_key: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM qa_cache WHERE cache_key = ?", (cache_key,))
            self._conn.commit()
            return cur.rowcount > 0

    def purge_expired(self) -> int:
        if self.ttl_seconds <= 0:
            return 0
        cutoff = time.time() - self.ttl_seconds
        with self._lock:
            cur = self._conn.execute("DELETE FROM qa_cache WHERE created_at <= ?", (cutoff,))
            self._conn.commit()
            return cur.rowcount

    def clear(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM qa_cache")
            self._conn.commit()
            return cur.rowcount

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(hits), 0) FROM qa_cache"
            ).fetchone()
            return {
                "entries": int(row[0]) if row else 0,
                "total_hits": int(row[1]) if row else 0,
            }

    def record_usage(
        self,
        provider: str,
        model: str,
        qtype: str = "",
        cached: bool = False,
        used_vision: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        latency_ms: int = 0,
        created_at: Optional[float] = None,
    ) -> None:
        ts = float(created_at if created_at is not None else time.time())
        date_str = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO usage_logs (
                    created_at, date_str, provider, model, qtype,
                    cached, used_vision, prompt_tokens, completion_tokens, total_tokens, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    date_str,
                    provider or "unknown",
                    model or "unknown",
                    qtype or "unknown",
                    1 if cached else 0,
                    1 if used_vision else 0,
                    int(prompt_tokens or 0),
                    int(completion_tokens or 0),
                    int(total_tokens or 0),
                    int(latency_ms or 0),
                ),
            )
            self._conn.commit()

    def import_from_log_if_empty(self, log_path: str) -> int:
        """One-time backfill from existing bridge.log when usage_logs is empty."""
        if not log_path or not os.path.exists(log_path):
            return 0
        with self._lock:
            cnt = self._conn.execute("SELECT COUNT(*) FROM usage_logs").fetchone()[0]
            if cnt > 0:
                return 0

        api_re = re.compile(
            r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \[INFO\] "
            r"\[([^/\]]+)/([^\]]+)\] \(([^)]+)\).*?\(([0-9.]+)s \| (\d+) Token\)"
        )
        cache_re = re.compile(
            r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \[INFO\] "
            r"\[缓存命中\] \(([^)]+)\).*?\(([0-9.]+)s"
        )

        rows_to_insert = []
        try:
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    m = api_re.match(line.strip())
                    if m:
                        dt = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                        ts = dt.timestamp()
                        date_str = dt.strftime("%Y-%m-%d")
                        prov = m.group(2).strip()
                        model = m.group(3).split("-> 实际:")[-1].strip()
                        qtype_raw = m.group(4).strip()
                        used_vis = 1 if "图" in qtype_raw else 0
                        qtype = qtype_raw.split("+")[0].split("(")[0].strip()
                        lat_ms = int(float(m.group(5)) * 1000)
                        tot = int(m.group(6))
                        rows_to_insert.append(
                            (ts, date_str, prov, model, qtype, 0, used_vis, 0, 0, tot, lat_ms)
                        )
                        continue
                    cm = cache_re.match(line.strip())
                    if cm:
                        dt = datetime.datetime.strptime(cm.group(1), "%Y-%m-%d %H:%M:%S")
                        ts = dt.timestamp()
                        date_str = dt.strftime("%Y-%m-%d")
                        qtype_raw = cm.group(2).strip()
                        qtype = qtype_raw.split("+")[0].strip()
                        lat_ms = int(float(cm.group(3)) * 1000)
                        rows_to_insert.append(
                            (ts, date_str, "cache", "cache", qtype, 1, 0, 0, 0, 0, lat_ms)
                        )
        except Exception:
            return 0

        if not rows_to_insert:
            return 0

        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO usage_logs (
                    created_at, date_str, provider, model, qtype,
                    cached, used_vision, prompt_tokens, completion_tokens, total_tokens, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            self._conn.commit()
        return len(rows_to_insert)

    def get_usage_summary(self, range_key: str = "30d", provider_filter: str = "") -> Dict[str, Any]:
        """
        Aggregate token usage & request metrics for time range:
        'today' | '24h' | '7d' | '14d' | '30d' | 'all'
        """
        now_dt = datetime.datetime.now()
        now_ts = now_dt.timestamp()
        today_start = now_dt.replace(hour=0, minute=0, second=0, microsecond=0)

        start_ts: Optional[float] = None
        days_window: Optional[int] = None
        if range_key == "today":
            start_ts = today_start.timestamp()
            days_window = 1
        elif range_key == "24h":
            start_ts = now_ts - 86400
            days_window = 2
        elif range_key == "7d":
            start_ts = (today_start - datetime.timedelta(days=6)).timestamp()
            days_window = 7
        elif range_key == "14d":
            start_ts = (today_start - datetime.timedelta(days=13)).timestamp()
            days_window = 14
        elif range_key == "30d":
            start_ts = (today_start - datetime.timedelta(days=29)).timestamp()
            days_window = 30

        where_clauses = []
        params: List[Any] = []
        if start_ts is not None:
            where_clauses.append("created_at >= ?")
            params.append(start_ts)
        if provider_filter and provider_filter != "全部":
            where_clauses.append("provider = ?")
            params.append(provider_filter)

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        with self._lock:
            agg = self._conn.execute(
                f"""
                SELECT
                    COUNT(*),
                    COALESCE(SUM(cached), 0),
                    COALESCE(SUM(prompt_tokens), 0),
                    COALESCE(SUM(completion_tokens), 0),
                    COALESCE(SUM(total_tokens), 0),
                    COALESCE(AVG(CASE WHEN cached = 0 AND latency_ms > 0 THEN latency_ms END), 0)
                FROM usage_logs
                {where_sql}
                """,
                params,
            ).fetchone()

            daily_rows = self._conn.execute(
                f"""
                SELECT
                    date_str,
                    COUNT(*),
                    COALESCE(SUM(cached), 0),
                    COALESCE(SUM(total_tokens), 0)
                FROM usage_logs
                {where_sql}
                GROUP BY date_str
                ORDER BY date_str ASC
                """,
                params,
            ).fetchall()

            model_rows = self._conn.execute(
                f"""
                SELECT
                    provider,
                    model,
                    COUNT(*),
                    COALESCE(SUM(cached), 0),
                    COALESCE(SUM(prompt_tokens), 0),
                    COALESCE(SUM(completion_tokens), 0),
                    COALESCE(SUM(total_tokens), 0)
                FROM usage_logs
                {where_sql}
                GROUP BY provider, model
                ORDER BY SUM(total_tokens) DESC, COUNT(*) DESC
                """,
                params,
            ).fetchall()

            prov_rows = self._conn.execute(
                "SELECT DISTINCT provider FROM usage_logs WHERE provider != 'cache' ORDER BY provider ASC"
            ).fetchall()

        total_reqs = int(agg[0] or 0)
        cache_hits = int(agg[1] or 0)
        prompt_tok = int(agg[2] or 0)
        comp_tok = int(agg[3] or 0)
        total_tok = int(agg[4] or 0)
        avg_lat_ms = int(agg[5] or 0)
        hit_rate = (cache_hits / total_reqs * 100.0) if total_reqs > 0 else 0.0

        daily_map = {
            r[0]: {"requests": int(r[1]), "cache_hits": int(r[2]), "tokens": int(r[3])}
            for r in daily_rows
        }

        daily_series: List[Dict[str, Any]] = []
        if days_window is not None:
            for offset in range(days_window - 1, -1, -1):
                d = (today_start - datetime.timedelta(days=offset)).strftime("%Y-%m-%d")
                item = daily_map.get(d, {"requests": 0, "cache_hits": 0, "tokens": 0})
                daily_series.append(
                    {
                        "full_date": d,
                        "label": d[5:].replace("-", "/"),
                        "requests": item["requests"],
                        "cache_hits": item["cache_hits"],
                        "tokens": item["tokens"],
                    }
                )
        else:
            for d, item in daily_map.items():
                daily_series.append(
                    {
                        "full_date": d,
                        "label": d[5:].replace("-", "/"),
                        "requests": item["requests"],
                        "cache_hits": item["cache_hits"],
                        "tokens": item["tokens"],
                    }
                )

        by_model = [
            {
                "provider": r[0],
                "model": r[1],
                "requests": int(r[2]),
                "cache_hits": int(r[3]),
                "prompt_tokens": int(r[4]),
                "completion_tokens": int(r[5]),
                "total_tokens": int(r[6]),
            }
            for r in model_rows
        ]

        return {
            "range": range_key,
            "total_requests": total_reqs,
            "api_requests": total_reqs - cache_hits,
            "cache_hits": cache_hits,
            "cache_hit_rate": round(hit_rate, 1),
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "total_tokens": total_tok,
            "avg_latency_ms": avg_lat_ms,
            "daily": daily_series,
            "by_model": by_model,
            "providers": [r[0] for r in prov_rows if r[0]],
        }

    def get_today_and_all_tokens(self) -> Dict[str, int]:
        today_str = datetime.datetime.now().strftime("%Y-%m-%d")
        with self._lock:
            t_row = self._conn.execute(
                "SELECT COALESCE(SUM(total_tokens), 0) FROM usage_logs WHERE date_str = ?",
                (today_str,),
            ).fetchone()
            a_row = self._conn.execute(
                "SELECT COALESCE(SUM(total_tokens), 0) FROM usage_logs"
            ).fetchone()
        return {
            "today_tokens": int(t_row[0] or 0) if t_row else 0,
            "all_tokens": int(a_row[0] or 0) if a_row else 0,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
