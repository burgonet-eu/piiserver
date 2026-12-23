"""Tests of the windowing and batching, with a tiny tokenizer and a stub model."""

import time
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

import detector as detector_module
from detector import (
    Detector,
    Span,
    _complete,
    find_cards,
    find_emails,
    find_formats,
    label_name,
    mask,
    merge,
)

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "jean", "paris", "edge"]
ID2LABEL = {0: "O", 1: "I-GIVENNAME", 2: "I-CITY"}


class StubModel:
    """`edge` is a city at the beginning of a window, a name elsewhere."""

    config = SimpleNamespace(id2label=ID2LABEL)

    def __init__(self):
        self.shapes = []

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        assert torch.equal(attention_mask, (input_ids != 0).long())
        self.shapes.append(tuple(input_ids.shape))
        labels = torch.zeros_like(input_ids)
        labels[input_ids == VOCAB.index("jean")] = 1
        labels[input_ids == VOCAB.index("paris")] = 2
        labels[input_ids == VOCAB.index("edge")] = 1
        labels[:, 1][input_ids[:, 1] == VOCAB.index("edge")] = 2
        # Like the real model, which may classify the special tokens: they must be ignored.
        for token in "[CLS]", "[SEP]", "[PAD]":
            labels[input_ids == VOCAB.index(token)] = 1
        return SimpleNamespace(logits=torch.nn.functional.one_hot(labels, len(ID2LABEL)))


@pytest.fixture
def detector(monkeypatch):
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(VOCAB)}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )
    # 6 words per window, the last 2 being repeated in the next one.
    monkeypatch.setattr(detector_module, "WINDOW_TOKENS", 8)
    monkeypatch.setattr(detector_module, "OVERLAP_TOKENS", 2)
    monkeypatch.setattr(detector_module, "BATCH_TOKENS", 16)
    for name, value in (
        ("AutoTokenizer", tokenizer),
        ("AutoModelForTokenClassification", StubModel()),
    ):
        loader = SimpleNamespace(from_pretrained=lambda *_, value=value, **__: value)
        monkeypatch.setattr(detector_module, name, loader)
    return Detector("stub")


def test_labels(detector):
    assert detector.labels == ["CITY", "CREDITCARDNUMBER", "EMAIL", "GIVENNAME"]


def test_configured_labels(detector):
    text = "jean paris a@acme.com"
    city = Detector("stub", labels=["CITY"])
    assert city.labels == ["CITY"]
    assert city.find(text) == [Span(5, 10, "CITY")]
    assert not city.contains_pii("jean a@acme.com")
    with pytest.raises(
        ValueError, match=r"Unknown labels: NOPE\. .*: CITY, CREDITCARDNUMBER, EMAIL, GIVENNAME"
    ):
        Detector("stub", labels=["CITY", "NOPE"])


def test_label_names():
    assert label_name("B-PERSON_NAME") == label_name("I-PERSON_NAME") == "NAME"
    assert label_name("I-EMAIL_ADDRESS") == label_name("I-EMAIL") == "EMAIL"
    assert label_name("B-HEALTH_DATA") == "HEALTHDATA"
    assert label_name("O") == "O"


def test_labels_with_the_same_name(detector, monkeypatch):
    """The probabilities of B- and I- are added before being compared to those of O."""
    id2label = {0: "O", 1: "B-PERSON_NAME", 2: "I-PERSON_NAME", 3: "B-HEALTH_DATA"}
    probabilities = torch.tensor([0.4, 0.35, 0.25, 0.0])

    def model(input_ids, attention_mask):
        return SimpleNamespace(logits=probabilities.log().expand(*input_ids.shape, 4))

    model.config = SimpleNamespace(id2label=id2label)
    model.to = lambda device: SimpleNamespace(eval=lambda: model)
    loader = SimpleNamespace(from_pretrained=lambda *_, **__: model)
    monkeypatch.setattr(detector_module, "AutoModelForTokenClassification", loader)
    named = Detector("stub")
    assert named.labels == ["CREDITCARDNUMBER", "EMAIL", "NAME"]
    assert named.find("jean") == [Span(0, 4, "NAME")]
    assert Detector("stub", labels=["HEALTHDATA"]).find("jean") == []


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
