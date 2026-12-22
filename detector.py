"""PII detection with a token classification model."""

from collections.abc import Iterable, Iterator
from threading import Lock
from typing import NamedTuple

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

# Context length of the model, including the 2 special tokens.
WINDOW_TOKENS = 256
# Tokens shared by consecutive windows, so that PII is never cut from its context.
OVERLAP_TOKENS = 32
BATCH_SIZE = 8


class Span(NamedTuple):
    """Part of a text, in characters, classified as PII."""

    start: int
    end: int
    label: str


class Detector:
    def __init__(self, model_name: str, revision: str | None = None) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model = AutoModelForTokenClassification.from_pretrained(model_name, revision=revision)
        self.model = model.to(self.device).eval()
        # Concurrent inferences would compete for the same cores.
        self._lock = Lock()

    def contains_pii(self, text: str) -> bool:
        return any(True for _ in self._classify(text))

    def find(self, text: str) -> list[Span]:
        return list(self._classify(text))

    def _classify(self, text: str) -> Iterator[Span]:
        """Yield the tokens classified as PII. Those in an overlap may be repeated."""
        encoded = self.tokenizer(
            text,
            max_length=WINDOW_TOKENS,
            truncation=True,
            stride=OVERLAP_TOKENS,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        for first in range(0, len(encoded["input_ids"]), BATCH_SIZE):
            batch = slice(first, first + BATCH_SIZE)
            with self._lock, torch.inference_mode():
                logits = self.model(
                    input_ids=encoded["input_ids"][batch].to(self.device),
                    attention_mask=encoded["attention_mask"][batch].to(self.device),
                ).logits
            for labels, offsets in zip(
                logits.argmax(-1).tolist(), encoded["offset_mapping"][batch].tolist(), strict=True
            ):
                for label_id, (start, end) in zip(labels, offsets, strict=True):
                    label = self.model.config.id2label[label_id]
                    # Special tokens have an empty span.
                    if start < end and label != "O":
                        yield Span(start, end, label)


def merge(text: str, spans: Iterable[Span], ignore_labels: bool) -> list[Span]:
    """Merge the spans that overlap, or are only separated by spaces.

    Spans with different labels are kept apart, unless `ignore_labels` is set.
    """
    merged: list[Span] = []
    for start, end, label in sorted(spans):
        # Tokens include the space before the word.
        while start < end and text[start].isspace():
            start += 1
        if merged:
            last = merged[-1]
            # In an overlap, both windows may classify a token differently.
            start = max(start, last.end)
            if start >= end:
                continue
            if (ignore_labels or label == last.label) and not text[last.end : start].strip():
                merged[-1] = Span(last.start, end, last.label)
                continue
        if start < end:
            merged.append(Span(start, end, label))
    return merged


def mask(text: str, spans: Iterable[Span], aggregate: bool = True) -> str:
    """Replace the spans by `[redacted]`, or by their label without `aggregate`."""
    parts = []
    position = 0
    for start, end, label in merge(text, spans, ignore_labels=aggregate):
        parts += [text[position:start], "[redacted]" if aggregate else f"[{label}]"]
        position = end
    return "".join([*parts, text[position:]])
