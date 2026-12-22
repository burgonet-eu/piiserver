"""Tests with the real model: `pytest -m model`."""

import pytest

import app as app_module
from detector import mask, merge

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


def analyze(detector, texts, labels=None):
    return [
        [(text[span.start : span.end], span.entity) for span in merge(text, spans)]
        for text, spans in zip(texts, detector.find_all(texts, labels), strict=True)
    ]


def test_analyze(detector):
    """The texts are batched, and the offsets are right after emojis and accents."""
    email = ("jean.dupont@gmail.com", "EMAIL")
    texts = [
        "👨‍👩‍👧 Été à 日本: my email is jean.dupont@gmail.com.",
        "",
        f"{LOREM * 40}My email is jean.dupont@gmail.com.",
        "Lorem ipsum dolor sit amet",
    ]
    assert analyze(detector, texts) == [[email], [], [email], []]
    assert analyze(detector, texts, ["EMAIL"]) == [[email], [], [email], []]
    assert analyze(detector, texts, ["CITY"]) == [[], [], [], []]


def test_labels(detector):
    assert len(detector.labels) == 17
    assert {"CREDITCARDNUMBER", "CITY", "EMAIL", "GIVENNAME"} <= set(detector.labels)


def test_words_and_lines(detector):
    text = (
        "My name is Jean Dupont, I live at 12 rue de la Paix, 75002 Paris. My password is hunter2!x"
    )
    # The model only finds the `P` of `Paix`.
    assert mask(text, detector.find(text, ["STREET"])) == text.replace("Paix", "[redacted]")
    texts = ["a.martin@gmail.com\nb.durand@gmail.com"]
    assert analyze(detector, texts) == [
        [("a.martin@gmail.com", "EMAIL"), ("b.durand@gmail.com", "EMAIL")]
    ]
