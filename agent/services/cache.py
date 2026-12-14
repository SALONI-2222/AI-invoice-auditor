"""Redis cache for recomputable values only (LLM / translation responses).

Redis is disposable by design: every function here swallows connection errors,
so flushing or losing Redis makes the system slower, never broken.
"""
from __future__ import annotations

import logging

import redis

from config.settings import get_settings

log = logging.getLogger(__name__)
_client: redis.Redis | None = None


def client() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.Redis.from_url(
            get_settings().redis_url, decode_responses=True, socket_timeout=2, socket_connect_timeout=2
        )
    return _client


def set_client(new_client: redis.Redis | None) -> None:
    """Used by tests to inject a fake Redis."""
    global _client
    _client = new_client


def cache_get(key: str) -> str | None:
    try:
        return client().get(key)
    except redis.RedisError as exc:
        log.warning("cache read skipped (%s)", exc)
        return None


def cache_set(key: str, value: str, ttl_seconds: int) -> None:
    try:
        client().set(key, value, ex=ttl_seconds)
    except redis.RedisError as exc:
        log.warning("cache write skipped (%s)", exc)


def ping() -> bool:
    try:
        return bool(client().ping())
    except redis.RedisError:
        return False
