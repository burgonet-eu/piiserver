"""Tests of the windowing and batching, with a tiny tokenizer and a stub model."""

from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

import detector as detector_module
from detector import Detector, Span, merge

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
    assert detector.labels == ["CITY", "GIVENNAME"]


def test_find_all(detector):
    long_text = "👋 é " * 10 + "jean"
    texts = ["paris", "", long_text, "x jean", "  "]
    assert detector.find_all(texts) == [
        [Span(0, 5, "I-CITY")],
        [],
        [Span(40, 44, "I-GIVENNAME")],
        [Span(2, 6, "I-GIVENNAME")],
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
    assert detector.find(text) == [Span(*token, "I-GIVENNAME"), Span(*token, "I-CITY")]
    assert merge(text, detector.find(text)) == [Span(*token, "I-CITY")]
    for label in "CITY", "GIVENNAME":
        assert detector.contains_pii(text, [label])
        assert merge(text, detector.find(text, [label])) == [Span(*token, f"I-{label}")]


def test_contains_pii(detector):
    assert detector.contains_pii("x jean")
    assert not detector.contains_pii("x jean", ["CITY"])
    assert not detector.contains_pii("")
