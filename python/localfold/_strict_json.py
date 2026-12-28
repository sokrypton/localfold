"""Shared strict RFC 8259 JSON helpers for server and worker."""
import math


def sanitize_json(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_json(v) for v in value]
    if isinstance(value, tuple):
        return tuple(sanitize_json(v) for v in value)
    return value
