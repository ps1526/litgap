"""A tiny SQLite-backed cache for API responses.

Academic APIs are rate-limited, so litgap caches raw search responses on
disk. Keys are opaque strings built by the source modules; values are JSON
payloads. Entries older than ``ttl_seconds`` are treated as missing.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

DEFAULT_TTL_SECONDS = 7 * 24 * 60 * 60  # one week


def default_cache_dir() -> Path:
    """Return (and create) the directory where the cache lives."""
    base = Path.home() / ".cache" / "litgap"
    base.mkdir(parents=True, exist_ok=True)
    return base


class Cache:
    """A persistent key/value cache with per-entry expiry."""

    def __init__(
        self,
        path: Path | None = None,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        enabled: bool = True,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.enabled = enabled
        self.path = path if path is not None else default_cache_dir() / "cache.db"
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS entries ("
            "key TEXT PRIMARY KEY, value TEXT NOT NULL, created_at REAL NOT NULL)"
        )
        self._conn.commit()

    def get(self, key: str) -> str | None:
        """Return the cached value for ``key`` if present and not expired."""
        if not self.enabled:
            return None
        row = self._conn.execute(
            "SELECT value, created_at FROM entries WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        value, created_at = row
        if time.time() - created_at > self.ttl_seconds:
            self._conn.execute("DELETE FROM entries WHERE key = ?", (key,))
            self._conn.commit()
            return None
        return str(value)

    def set(self, key: str, value: str) -> None:
        """Store ``value`` under ``key`` with the current timestamp."""
        if not self.enabled:
            return
        self._conn.execute(
            "INSERT OR REPLACE INTO entries (key, value, created_at) "
            "VALUES (?, ?, ?)",
            (key, value, time.time()),
        )
        self._conn.commit()

    def clear(self) -> int:
        """Delete all cached entries and return how many were removed."""
        cur = self._conn.execute("SELECT COUNT(*) FROM entries")
        count = int(cur.fetchone()[0])
        self._conn.execute("DELETE FROM entries")
        self._conn.commit()
        return count

    def info(self) -> dict[str, object]:
        """Return basic stats about the cache for the ``cache info`` command."""
        count = int(self._conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0])
        size = self.path.stat().st_size if self.path.exists() else 0
        return {"path": str(self.path), "entries": count, "size_bytes": size}

    def close(self) -> None:
        self._conn.close()
