"""Results of the last analyses, without the texts."""

import hashlib
import secrets
import time
from collections import OrderedDict
from collections.abc import Collection, Iterable
from threading import Lock
from typing import NamedTuple


class Span(NamedTuple):
    """Part of a text classified as PII. Positions are in characters (Unicode code points)."""

    start: int
    end: int
    label: str


# A few tens of MB at most. A result counts for one, plus one for each of its spans.
MAX_SIZE = 100_000


class Cache:
    """Keeps the position and the type of the PII, for the given time after their last use.

    The texts are only known by a hash, whose key is random and never leaves the memory: it can't
    be used to check from the outside if a text was analysed.
    """

    def __init__(self, seconds: float, max_size: int = MAX_SIZE) -> None:
        self.seconds = seconds
        self.max_size = max_size
        self.size = 0
        self._secret = secrets.token_bytes(32)
        # The least recently used first, which is also the first to expire.
        self._results: OrderedDict[bytes, tuple[float, tuple[Span, ...]]] = OrderedDict()
        self._lock = Lock()

    def key(self, text: str, labels: Collection[str]) -> bytes:
        # The names of the labels don't contain these separators.
        prefix = ",".join(sorted(set(labels))) + "\0"
        return hashlib.blake2b(
            prefix.encode() + text.encode(), key=self._secret, digest_size=32
        ).digest()

    def get(self, key: bytes) -> list[Span] | None:
        with self._lock:
            now = self._clean()
            if key not in self._results:
                return None
            _, spans = self._results.pop(key)
            self._results[key] = now, spans
            return list(spans)

    def put(self, key: bytes, spans: Iterable[Span]) -> None:
        spans = tuple(spans)
        with self._lock:
            now = self._clean()
            # Another request may have analysed the same text at the same time.
            if key in self._results:
                self._remove(key)
            # It would remove all the others.
            if 1 + len(spans) > self.max_size:
                return
            self._results[key] = now, spans
            self.size += 1 + len(spans)
            while self.size > self.max_size:
                self._remove(next(iter(self._results)))

    def _clean(self) -> float:
        """Remove the expired results, and return the current time."""
        now = time.monotonic()
        while self._results:
            key, (used, _) = next(iter(self._results.items()))
            if now - used < self.seconds:
                break
            self._remove(key)
        return now

    def _remove(self, key: bytes) -> None:
        _, spans = self._results.pop(key)
        self.size -= 1 + len(spans)
