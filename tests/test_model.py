"""Tests with the real model: `pytest -m model`."""

import pytest

import app as app_module
from detector import mask

pytestmark = pytest.mark.model

LOREM = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor. "


@pytest.fixture(scope="module")
def detector():
    return app_module.load_detector()


def test_detection(detector):
    assert detector.contains_pii("Your text here, my name is Jean-Claude Dusse")
    assert not detector.contains_pii("Your text here, Lorem ipsum dolor sit amet")
    assert not detector.contains_pii("")


def test_mask(detector):
    text = "Hello, my email is jean.dupont@gmail.com and I like skiing."
    assert mask(text, detector.find(text)) == "Hello, my email is [redacted] and I like skiing."


def test_long_text(detector):
    """PII is found and masked at the right place after the first window."""
    secret = "My email is jean.dupont@gmail.com."
    text = f"{LOREM * 40}\n\n{secret}  {LOREM * 5}"
    assert detector.contains_pii(text)
    expected = text.replace("jean.dupont@gmail.com", "[redacted]")
    assert mask(text, detector.find(text)) == expected
