"""Tests of the windowing and batching, with a tiny tokenizer and a stub model."""

import time

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing

import detector as detector_module
from detector import (
    STAND_IN,
    Detector,
    Span,
    _complete,
    find_cards,
    find_emails,
    find_formats,
    hide_emails,
    label_name,
    mask,
    merge,
)

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "jean", "paris", "edge"]
LABELS = ["O", "I-GIVENNAME", "I-CITY"]


class StubModel:
    """`edge` is a city at the beginning of a window, a name elsewhere."""

    labels = LABELS
    pad_id = 0

    def __init__(self):
        self.shapes = []
        self.tokenizer = Tokenizer(
            WordLevel({word: i for i, word in enumerate(VOCAB)}, unk_token="[UNK]")
        )
        self.tokenizer.pre_tokenizer = WhitespaceSplit()
        self.tokenizer.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
        )

    def logits(self, input_ids, attention_mask):
        assert np.array_equal(attention_mask, input_ids != 0)
        self.shapes.append(input_ids.shape)
        labels = np.zeros_like(input_ids)
        labels[input_ids == VOCAB.index("jean")] = 1
        labels[input_ids == VOCAB.index("paris")] = 2
        labels[input_ids == VOCAB.index("edge")] = 1
        labels[:, 1][input_ids[:, 1] == VOCAB.index("edge")] = 2
        # Like the real model, which may classify the special tokens: they must be ignored.
        for token in "[CLS]", "[SEP]", "[PAD]":
            labels[input_ids == VOCAB.index(token)] = 1
        return np.eye(len(LABELS))[labels]


@pytest.fixture
def detector(monkeypatch):
    # 6 words per window, the last 2 being repeated in the next one.
    monkeypatch.setattr(detector_module, "WINDOW_TOKENS", 8)
    monkeypatch.setattr(detector_module, "OVERLAP_TOKENS", 2)
    monkeypatch.setattr(detector_module, "BATCH_TOKENS", 16)
    return Detector(StubModel())


def test_labels(detector):
    assert detector.labels == ["CITY", "CREDITCARDNUMBER", "EMAIL", "GIVENNAME"]


def test_configured_labels(detector):
    text = "jean paris a@acme.com"
    city = Detector(StubModel(), ["CITY"])
    assert city.labels == ["CITY"]
    assert city.find(text) == [Span(5, 10, "CITY")]
    assert not city.contains_pii("jean a@acme.com")
    with pytest.raises(
        ValueError, match=r"Unknown labels: NOPE\. .*: CITY, CREDITCARDNUMBER, EMAIL, GIVENNAME"
    ):
        Detector(StubModel(), ["CITY", "NOPE"])


def test_label_names():
    assert label_name("B-PERSON_NAME") == label_name("I-PERSON_NAME") == "NAME"
    assert label_name("I-EMAIL_ADDRESS") == label_name("I-EMAIL") == "EMAIL"
    assert label_name("B-HEALTH_DATA") == "HEALTHDATA"
    assert label_name("O") == "O"


def test_labels_with_the_same_name():
    """The probabilities of B- and I- are added before being compared to those of O."""
    model = StubModel()
    model.labels = ["O", "B-PERSON_NAME", "I-PERSON_NAME", "B-HEALTH_DATA"]
    probabilities = np.array([0.4, 0.35, 0.25, 1e-9])
    model.logits = lambda input_ids, _: np.tile(np.log(probabilities), (*input_ids.shape, 1))
    named = Detector(model)
    assert named.labels == ["CREDITCARDNUMBER", "EMAIL", "NAME"]
    assert named.find("jean") == [Span(0, 4, "NAME")]
    assert Detector(model, ["HEALTHDATA"]).find("jean") == []


def test_find_all(detector):
    long_text = "👋 é " * 10 + "jean"
    texts = ["paris", "", long_text, "x jean", "  "]
    assert detector.find_all(texts) == [
        [Span(0, 5, "CITY")],
        [],
        [Span(40, 44, "GIVENNAME")],
        [Span(2, 6, "GIVENNAME")],
        [],
    ]
    # Windows of 8, 8, 8, 8 and 7 tokens, then 4 and 3: the empty texts are skipped.
    assert detector.model.shapes == [(2, 8), (2, 8), (2, 7), (1, 3)]
    assert detector.find_all([]) == []


def test_short_texts_are_batched(detector):
    detector.find_all(["jean"] * 10)
    assert detector.model.shapes == [(5, 3), (5, 3)]


def test_known_texts_are_not_analysed_again(detector):
    cached = Detector(detector.model, cache_seconds=60)
    shapes = detector.model.shapes
    texts = ["x jean", "paris a@acme.com", "", "x jean"]
    expected = detector.find_all(texts)
    shapes.clear()
    assert cached.find_all(texts) == expected
    # The same text twice in a request is analysed once.
    assert shapes == [(2, 4)]
    found = cached.find_all(texts)
    assert found == expected
    # The caller may change the lists.
    found[0].clear()
    assert cached.find_all(texts) == expected
    assert len(shapes) == 1
    # Only the new text, whatever its position
    assert cached.find_all(["paris", *texts]) == [[Span(0, 5, "CITY")], *expected]
    assert shapes[1:] == [(1, 3)]


def test_cache_depends_on_the_labels(detector):
    cached = Detector(detector.model, cache_seconds=60)
    text = "jean paris"
    assert cached.find(text, ["CITY"]) == [Span(5, 10, "CITY")]
    assert len(cached.find(text)) == 2
    assert cached.find(text, ["GIVENNAME"]) == [Span(0, 4, "GIVENNAME")]
    detector.model.shapes.clear()
    assert len(cached.find(text, ["GIVENNAME", "CITY"])) == 2
    assert len(cached.find(text, {"CITY", "GIVENNAME"})) == 2
    assert len(detector.model.shapes) == 1


def test_no_cache_by_default(detector):
    detector.find("jean")
    detector.find("jean")
    assert len(detector.model.shapes) == 2


def test_windows_disagree(detector):
    """A token of an overlap has one label, but is found whichever is requested."""
    text = "x x x x edge x x"
    token = (8, 12)
    assert detector.find(text) == [Span(*token, "GIVENNAME"), Span(*token, "CITY")]
    assert merge(text, detector.find(text)) == [Span(*token, "CITY")]
    for label in "CITY", "GIVENNAME":
        assert detector.contains_pii(text, [label])
        assert merge(text, detector.find(text, [label])) == [Span(*token, label)]


def test_contains_pii(detector):
    assert detector.contains_pii("x jean")
    assert not detector.contains_pii("x jean", ["CITY"])
    assert not detector.contains_pii("")


@pytest.mark.parametrize(
    ("text", "emails"),
    [
        ("Write to john.smith@example.com.", ["john.smith@example.com"]),
        ("<j+x@acme-corp.co.uk>,rené@école.fr", ["j+x@acme-corp.co.uk", "rené@école.fr"]),
        ("mailto:a_b%c@x.org?subject=hi", ["a_b%c@x.org"]),
        ("see a@acme.com-2 or a@acme.com.", ["a@acme.com", "a@acme.com"]),
        ("@app.get @ a@b a@localhost pkg@1.2.3 @", []),
        ("a@b@acme.com", ["b@acme.com"]),
    ],
)
def test_find_emails(text, emails):
    assert [text[start:end] for start, end, _ in find_emails(text)] == emails


@pytest.mark.parametrize(
    ("text", "cards"),
    [
        ("Card 4111 1111 1111 1111 exp 04/27", ["4111 1111 1111 1111"]),
        ("4111-1111-1111-1111, 5555555555554444.", ["4111-1111-1111-1111", "5555555555554444"]),
        ("3782 822463 10005 123", ["3782 822463 10005"]),
        # Wrong check digit, timestamp, longer number, part of a word
        ("4111 1111 1111 1112", []),
        ("1700000000000 41111111111111111111 x4111111111111111", []),
    ],
)
def test_find_cards(text, cards):
    assert [text[start:end] for start, end, _ in find_cards(text)] == cards


def test_card_in_an_email():
    text = "4111111111111111@x.fr 4111111111111111"
    labels = ["EMAIL", "CREDITCARDNUMBER"]
    assert find_formats(text, labels) == [Span(0, 21, "EMAIL"), Span(22, 38, "CREDITCARDNUMBER")]
    assert find_formats(text, ["CITY"]) == []


def test_cards_missed_by_the_model(detector):
    assert detector.contains_pii("x 4111 1111 1111 1111")
    assert not detector.contains_pii("x 4111 1111 1111 1111", ["CITY"])


@pytest.mark.parametrize(
    "text", ["a" * 10**6, "a@" * 10**6, "a@" + "a." * 10**6, "@" * 10**6, "4" * 10**6, "4 " * 10**6]
)
def test_formats_are_linear(text):
    start = time.perf_counter()
    assert find_formats(text, ["EMAIL", "CREDITCARDNUMBER"]) == []
    assert time.perf_counter() - start < 10


def test_emails_missed_by_the_model(detector):
    text = "x jean@acme.com paris"
    email = Span(2, 15, "EMAIL")
    assert detector.find(text) == [email, Span(16, 21, "CITY")]
    assert detector.find(text, ["EMAIL"]) == [email]
    assert detector.find(text, ["CITY"]) == [Span(16, 21, "CITY")]
    assert detector.contains_pii("x jean@acme.com")
    assert detector.contains_pii("x jean@acme.com", ["EMAIL"])
    assert not detector.contains_pii("x jean@acme.com", ["CITY"])


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("Été 👋 (jean@b.com), c@d.org\n", "Été 👋 (*), *\n"),
        ("a@b.com@c.org x", "* x"),
        ("x a@b.com", "x *"),
        ("no address: a@b, @c", "no address: a@b, @c"),
        ("", ""),
    ],
)
def test_hide_emails(text, hidden):
    result = hide_emails(text)
    assert result.text == hidden.replace("*", STAND_IN)
    # Each remaining character is found at its place.
    position = 0
    for char in hidden:
        if char == "*":
            for i in range(position, position + len(STAND_IN)):
                start, end = result.original(i, i + 1)
                assert start > end
            position += len(STAND_IN)
        else:
            start, end = result.original(position, position + 1)
            assert text[start:end] == char
            position += 1


def test_hidden_emails_around_a_span():
    text = "jean@b.com jean jean@b.com dupont jean@b.com"
    result = hide_emails(text)
    assert result.text == "a@b.co jean a@b.co dupont a@b.co"
    # Without the addresses at both ends, even if only a part of them is in the span
    for start, end in (0, len(result.text)), (3, 28):
        start, end = result.original(start, end)
        assert text[start:end] == " jean jean@b.com dupont "


def test_addresses_that_are_not_searched(detector):
    """The text is also analysed with them: they may contain something else, such as a password."""
    text = "jean a@acme.com paris"
    name, email, city = Span(0, 4, "GIVENNAME"), Span(5, 15, "EMAIL"), Span(16, 21, "CITY")
    assert detector.find(text) == [name, email, city]
    assert detector.model.shapes == [(1, 5)]
    detector.model.shapes.clear()
    assert detector.find(text, ["CITY"]) == [city]
    assert detector.model.shapes == [(2, 5)]


def test_emails_replace_their_pieces():
    text = "Hi jean@acme.com 7, a@x.fr,b@x.fr"
    emails = [Span(3, 16, "EMAIL"), Span(20, 26, "EMAIL"), Span(27, 33, "EMAIL")]
    # With the space before, like the real tokens
    pieces = [Span(2, 7, "GIVENNAME"), Span(8, 16, "CITY"), Span(12, 18, "ZIPCODE")]
    found = _complete(pieces, text, emails)
    assert found == [emails[0], Span(16, 18, "ZIPCODE"), *emails[1:]]
    assert mask(text, found, aggregate=False) == ("Hi [EMAIL] [ZIPCODE], [EMAIL],[EMAIL]")
    # A token over two addresses
    assert _complete([Span(22, 30, "CITY")], text, emails) == [
        *emails[:2],
        Span(26, 27, "CITY"),
        emails[2],
    ]
