"""Redis-first TTL cache with automatic thread-safe in-memory fallback."""

import json
import threading
import time
from typing import Any, Optional

from data_agent.config import get_settings


class CacheBackend:
    """
    Redis-first cache with automatic in-memory TTL fallback.

    Connects to REDIS_URL if reachable; otherwise transparently falls back to
    a thread-safe in-memory TTL cache so the application never fails offline.
    """

    def __init__(self, redis_url: Optional[str] = None):
        self._redis_url = redis_url or get_settings().redis_url
        self._lock = threading.Lock()
        self._memory: dict[str, tuple[float, str]] = {}
        self._redis_client = None
        self._last_error: Optional[str] = None
        self._init_redis()

    def _init_redis(self) -> None:
        try:
            import redis

            client = redis.Redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
            )
            client.ping()
            self._redis_client = client
            self._last_error = None
        except Exception as exc:
            self._redis_client = None
            self._last_error = str(exc)

    def get(self, key: str) -> Optional[Any]:
        if self._redis_client is not None:
            try:
                raw = self._redis_client.get(key)
                return None if raw is None else json.loads(raw)
            except Exception as exc:
                self._last_error = str(exc)

        with self._lock:
            entry = self._memory.get(key)
            if entry is None:
                return None
            expires_at, raw = entry
            if expires_at < time.time():
                del self._memory[key]
                return None
            return json.loads(raw)

    def set(self, key: str, value: Any, ttl_seconds: int = 300) -> None:
        serialized = json.dumps(value, default=str)
        if self._redis_client is not None:
            try:
                self._redis_client.setex(key, ttl_seconds, serialized)
                return
            except Exception as exc:
                self._last_error = str(exc)

        with self._lock:
            self._memory[key] = (time.time() + ttl_seconds, serialized)

    def delete(self, key: str) -> None:
        if self._redis_client is not None:
            try:
                self._redis_client.delete(key)
            except Exception as exc:
                self._last_error = str(exc)

        with self._lock:
            self._memory.pop(key, None)

    def clear_prefix(self, prefix: str) -> int:
        removed = 0
        if self._redis_client is not None:
            try:
                keys = list(self._redis_client.scan_iter(match=f"{prefix}*"))
                if keys:
                    removed += int(self._redis_client.delete(*keys))
            except Exception as exc:
                self._last_error = str(exc)

        with self._lock:
            mem_keys = [k for k in self._memory if k.startswith(prefix)]
            for key in mem_keys:
                del self._memory[key]
                removed += 1
        return removed

    def status(self) -> dict[str, Any]:
        if self._redis_client is not None:
            try:
                self._redis_client.ping()
                return {
                    "backend": "redis",
                    "connected": True,
                    "url": self._redis_url,
                    "fallback": False,
                }
            except Exception as exc:
                self._last_error = str(exc)

        with self._lock:
            now = time.time()
            active_keys = sum(1 for exp, _ in self._memory.values() if exp >= now)

        return {
            "backend": "memory",
            "connected": False,
            "url": self._redis_url,
            "fallback": True,
            "active_memory_keys": active_keys,
            "note": self._last_error or "Redis not reachable; using in-memory TTL cache",
        }


_cache_instance: Optional[CacheBackend] = None
_cache_lock = threading.Lock()


def get_cache() -> CacheBackend:
    """Return the singleton cache backend instance."""
    global _cache_instance
    if _cache_instance is None:
        with _cache_lock:
            if _cache_instance is None:
                _cache_instance = CacheBackend()
    return _cache_instance
