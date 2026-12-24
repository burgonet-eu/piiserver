"""Tests of what is kept of the analyses, and for how long."""

from concurrent.futures import ThreadPoolExecutor

import pytest

import cache as cache_module
from app import Settings
from cache import Cache, Span

NAME = Span(0, 4, "NAME")


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(cache_module.time, "monotonic", lambda: now[0])
    return now


def put(cache, text, spans=()):
    key = cache.key(text, ["NAME"])
    cache.put(key, spans)
    return key


def test_expiration_after_the_last_use(clock):
    cache = Cache(10)
    old, used = put(cache, "old"), put(cache, "used", [NAME])
    clock[0] += 9
    assert cache.get(used) == [NAME]
    clock[0] += 9
    assert cache.get(used) == [NAME]
    # Also removed from the memory, without being asked for.
    assert old not in cache._results
    clock[0] += 10
    assert cache.get(used) is None
    assert (cache.size, len(cache._results)) == (0, 0)


def test_size():
    cache = Cache(10, max_size=6)
    first, second, third = (put(cache, text, [NAME]) for text in ("1", "2", "3"))
    assert cache.size == 6
    cache.get(first)
    fourth = put(cache, "4")
    # The least recently used is forgotten.
    assert [cache.get(key) for key in (first, second, third, fourth)] == [[NAME], None, [NAME], []]
    # A result larger than the cache doesn't remove the others.
    assert cache.get(put(cache, "5", [NAME] * 6)) is None
    assert cache.get(first) == [NAME]
    # The same text twice counts once.
    put(cache, "1", [NAME])
    assert cache.size == 5


def test_keys():
    cache = Cache(10)
    assert cache.key("é", ["NAME", "CITY"]) == cache.key("é", {"CITY", "NAME"})
    others = [("e", ["NAME", "CITY"]), ("é", ["NAME"]), ("é", ["CITY"])]
    assert cache.key("é", ["NAME", "CITY"]) not in [cache.key(*other) for other in others]
    # Without the random secret, the hash of a short text could be guessed.
    assert cache.key("é", ["NAME"]) != Cache(10).key("é", ["NAME"])


def test_the_texts_are_not_kept():
    cache = Cache(10)
    put(cache, "jean", [NAME])
    assert "jean" not in repr(vars(cache))


def test_concurrent_requests():
    cache = Cache(10, max_size=50)

    def work(number):
        for i in range(500):
            text = str((number * i) % 40)
            key = cache.key(text, ["NAME"])
            assert cache.get(key) in (None, [NAME])
            cache.put(key, [NAME])

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(8)))
    assert cache.size == 2 * len(cache._results) <= 50


def test_setting(monkeypatch):
    monkeypatch.delenv("PII_CACHE_SECONDS", raising=False)
    assert Settings().cache_seconds == 3600
    monkeypatch.setenv("PII_CACHE_SECONDS", "0")
    assert Settings().cache_seconds == 0
