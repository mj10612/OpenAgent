"""Conversion of optional provider token counters."""

from __future__ import annotations

from typing import Any


def token_count(value: Any, fallback: int = 0) -> int:
    """Treat null as an omitted counter while preserving an explicit zero."""
    return fallback if value is None else int(value)
