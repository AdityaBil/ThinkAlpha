"""Small shared helpers with no pipeline-stage dependencies."""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime


def get_logger(name: str) -> logging.Logger:
    """Return a logger configured under the 'alpha' hierarchy."""
    logger = logging.getLogger(f"alpha.{name}")
    if not logging.getLogger("alpha").handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logging.getLogger("alpha").addHandler(handler)
        logging.getLogger("alpha").setLevel(logging.INFO)
    return logger


def log_event(logger: logging.Logger, level: int, event: str, **kwargs: object) -> None:
    """Emit a structured log message."""
    payload = {"event": event, **kwargs}
    msg = " | ".join(f"{k}={v}" for k, v in payload.items())
    logger.log(level, msg)


def stable_id(*parts: object) -> str:
    """Deterministic short id. Same inputs -> same id, across runs and machines."""
    h = hashlib.sha256("||".join(str(p) for p in parts).encode()).hexdigest()
    return h[:20]


def utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def to_utc(dt: datetime | str) -> datetime:
    """Normalize any datetime or ISO string to a timezone-aware UTC datetime."""
    if isinstance(dt, str):
        s = dt.replace("Z", "+00:00") if dt.endswith("Z") else dt
        d = datetime.fromisoformat(s)
    elif isinstance(dt, datetime):
        d = dt
    else:
        raise TypeError(f"Expected datetime or ISO string, got {type(dt)}")

    if d.tzinfo is None:
        return d.replace(tzinfo=UTC)
    return d.astimezone(UTC)


def ensure_utc(dt: datetime | str | None) -> datetime | None:
    """Convert to timezone-aware UTC if not None, else return None."""
    if dt is None:
        return None
    return to_utc(dt)


def estimate_tokens(text: str) -> int:
    """Cheap heuristic. Swap for tiktoken if you need precision."""
    return max(1, len(text) // 4)


_WS = re.compile(r"[ \t\r\f\v]+")
_NL = re.compile(r"\n{3,}")


def normalise_whitespace(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = _WS.sub(" ", text)
    return _NL.sub("\n\n", text).strip()


@contextmanager
def timed() -> Iterator[dict]:
    box: dict = {}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["ms"] = (time.perf_counter() - t0) * 1000


class RateLimiter:
    """Token-bucket-ish limiter. SEC will ban you without one."""

    def __init__(self, per_second: float) -> None:
        self.interval = 1.0 / per_second if per_second > 0 else 0.0
        self._last = 0.0

    def wait(self) -> None:
        if not self.interval:
            return
        delta = time.monotonic() - self._last
        if delta < self.interval:
            time.sleep(self.interval - delta)
        self._last = time.monotonic()
