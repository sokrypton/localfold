"""Shared strict RFC 8259 JSON helpers for server and worker."""
import json
import math
import re


_JSON_STRING_OR_NONFINITE_RE = re.compile(
    r'("(?:\\.|[^"\\])*")|(?<![A-Za-z0-9_])([+-]?(?:nan|infinity|inf))(?![A-Za-z0-9_])',
    re.IGNORECASE,
)


def _replace_non_finite_token(match):
    if match.group(1) is not None:
        return match.group(1)
    return "null"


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


def loads_sanitized(text):
    """Parse JSON text, normalizing bare NaN/Infinity (including C lowercase nan/inf) to None."""
    try:
        return sanitize_json(json.loads(text))
    except ValueError:
        normalized = _JSON_STRING_OR_NONFINITE_RE.sub(_replace_non_finite_token, text)
        if normalized == text:
            raise
        return sanitize_json(json.loads(normalized))
