# -*- coding: utf-8 -*-
"""
Thread-safe SQLite persistent cache for OCS AI Bridge.
Supports image-aware cache keys, TTL, search, single-row edit, and single-row delete.
Zero third-party dependencies (Python stdlib only).
"""

from __future__ import annotations

import hashlib
import os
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

    def close(self) -> None:
        with self._lock:
            self._conn.close()
