"""PII detection with a token classification model."""

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Collection, Iterable, Iterator, Sequence
from threading import Lock
from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForTokenClassification, AutoTokenizer

# Context length of the model, including the 2 special tokens.
WINDOW_TOKENS = 256
# Tokens shared by consecutive windows, so that PII is never cut from its context.
OVERLAP_TOKENS = 32
# Size of a batch, padding included: 8 full windows, or more shorter ones.
BATCH_TOKENS = 8 * WINDOW_TOKENS

# The model misses many email addresses, such as those of companies.
EMAIL = "I-EMAIL"
# What follows the @, up to the last part that can end a domain name.
EMAIL_DOMAIN = re.compile(r"[^\W_](?:[^\W_]|[.-])*\.[^\W\d_]{2,}")

LINE_BREAK = re.compile(r"[\n\v\f\r\x85\u2028\u2029]")
# Unicode names of the characters that don't make words delimited by spaces: spans are not
# extended over them, since it could take the whole sentence.
NOT_IN_WORDS = (
    "CJK",
    "IDEOGRAPHIC",
    "HIRAGANA",
    "KATAKANA",
    "HALFWIDTH KATAKANA",
    "BOPOMOFO",
    "THAI",
    "LAO",
    "KHMER",
    "MYANMAR",
    "TIBETAN",
    # Follows an emoji.
    "VARIATION SELECTOR",
)


class Span(NamedTuple):
    """Part of a text classified as PII. Positions are in characters (Unicode code points)."""

    start: int
    end: int
    label: str

    @property
    def entity(self) -> str:
        """Label without the prefix of the model."""
        return self.label.removeprefix("I-")


class Detector:
    def __init__(self, model_name: str, revision: str | None = None) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model = AutoModelForTokenClassification.from_pretrained(model_name, revision=revision)
        self.model = model.to(self.device).eval()
        labels = {label for label in model.config.id2label.values() if label != "O"} | {EMAIL}
        self.labels = sorted({Span(0, 0, label).entity for label in labels})
        # Concurrent inferences would compete for the same cores.
        self._lock = Lock()

    def contains_pii(self, text: str, labels: Collection[str] | None = None) -> bool:
        if _wants_emails(labels) and any(True for _ in find_emails(text)):
            return True
        return any(True for _ in self._classify([text], labels))

    def find(self, text: str, labels: Collection[str] | None = None) -> list[Span]:
        return self.find_all([text], labels)[0]

    def find_all(
        self, texts: Sequence[str], labels: Collection[str] | None = None
    ) -> list[list[Span]]:
        """Return the PII tokens and email addresses of each text, to be merged with `merge`."""
        found: list[list[Span]] = [[] for _ in texts]
        for index, span in self._classify(texts, labels):
            found[index].append(span)
        if _wants_emails(labels):
            found = [
                _complete_emails(text, spans) for text, spans in zip(texts, found, strict=True)
            ]
        return found

    def _classify(
        self, texts: Sequence[str], labels: Collection[str] | None
    ) -> Iterator[tuple[int, Span]]:
        """Yield the tokens classified as PII, with the index of their text.

        Tokens in an overlap may be repeated, with different labels if the windows disagree.
        Filtering the labels here, before merging, keeps a token if any window gave it a
        requested label: the other window can't hide it.
        """
        if not texts:
            return
        # The tokenizer isn't thread safe when its truncation settings change.
        with self._lock:
            encoded = self.tokenizer(
                list(texts),
                max_length=WINDOW_TOKENS,
                truncation=True,
                stride=OVERLAP_TOKENS,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
            )
        windows = [
            window
            for window in zip(
                encoded["overflow_to_sample_mapping"],
                encoded["input_ids"],
                encoded["offset_mapping"],
                strict=True,
            )
            # Special tokens have an empty span: skip the texts without any other token.
            if any(start < end for start, end in window[2])
        ]
        # Batch windows of similar lengths, whatever their text, to limit the padding.
        windows.sort(key=lambda window: len(window[1]), reverse=True)
        first = 0
        while first < len(windows):
            batch = windows[first : first + BATCH_TOKENS // len(windows[first][1])]
            first += len(batch)
            for (index, _, offsets), label_ids in zip(
                batch, self._predict([ids for _, ids, _ in batch]), strict=True
            ):
                # Shorter than the padded predictions.
                for label_id, (start, end) in zip(label_ids, offsets, strict=False):
                    span = Span(start, end, self.model.config.id2label[label_id])
                    if (
                        start < end
                        and span.label != "O"
                        and (labels is None or span.entity in labels)
                    ):
                        yield index, span

    def _predict(self, windows: list[list[int]]) -> list[list[int]]:
        """Return the label id of each token, including the padding."""
        input_ids = pad_sequence(
            [torch.tensor(ids) for ids in windows],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        attention_mask = pad_sequence(
            [torch.ones(len(ids), dtype=torch.long) for ids in windows], batch_first=True
        )
        with self._lock, torch.inference_mode():
            logits = self.model(
                input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device)
            ).logits
        return logits.argmax(-1).tolist()


def find_emails(text: str) -> Iterator[Span]:
    """Find the email addresses from their format.

    It starts from each @ since a regular expression for the whole address would take
    a quadratic time on a long text without spaces.
    """
    at = text.find("@")
    while at != -1:
        start = at
        while start and (text[start - 1].isalnum() or text[start - 1] in "._%+-"):
            start -= 1
        domain = EMAIL_DOMAIN.match(text, at + 1)
        if start < at and domain:
            yield Span(start, domain.end(), EMAIL)
        at = text.find("@", at + 1)


def _wants_emails(labels: Collection[str] | None) -> bool:
    return labels is None or Span(0, 0, EMAIL).entity in labels


def _complete_emails(text: str, spans: list[Span]) -> list[Span]:
    """Add the email addresses, and remove them from the tokens found by the model.

    Only a part of an address may have been found, with another label.
    """
    emails = list(find_emails(text))
    if not emails:
        return spans
    ends = [email.end for email in emails]
    kept = []
    for start, end, label in spans:
        # The addresses are sorted and don't overlap.
        for email in emails[bisect_right(ends, start) :]:
            if email.start >= end:
                break
            kept.append(Span(start, email.start, label))
            start = email.end
        kept.append(Span(start, end, label))
    # Tokens include the space before the word.
    return sorted([span for span in kept if text[span.start : span.end].strip()] + emails)


def merge(text: str, spans: Iterable[Span], ignore_labels: bool = False) -> list[Span]:
    """Merge the spans that overlap, or are only separated by spaces.

    Spans with different labels, or on different lines, are kept apart unless
    `ignore_labels` is set. The result is sorted, without overlaps nor surrounding
    spaces, and doesn't cut words.
    """
    merged = _join(text, spans, ignore_labels)
    extended: list[Span] = []
    for i, (start, end, label) in enumerate(merged):
        previous_end = extended[-1].end if extended else 0
        next_start = merged[i + 1].start if i + 1 < len(merged) else len(text)
        while start > previous_end and _inside_word(text, start):
            start -= 1
        while end < next_start and _inside_word(text, end):
            end += 1
        extended.append(Span(start, end, label))
    # Two parts of the same word may touch now.
    return _join(text, extended, ignore_labels)


def _join(text: str, spans: Iterable[Span], ignore_labels: bool) -> list[Span]:
    joined: list[Span] = []
    for start, end, label in sorted(spans):
        if joined:
            # In an overlap, both windows may classify a token differently.
            start = max(start, joined[-1].end)
        # Tokens include the space before the word.
        while start < end and text[start].isspace():
            start += 1
        while start < end and text[end - 1].isspace():
            end -= 1
        if start >= end:
            continue
        if joined:
            last = joined[-1]
            gap = text[last.end : start]
            if not gap.strip() and (
                ignore_labels or (label == last.label and not LINE_BREAK.search(gap))
            ):
                joined[-1] = Span(last.start, end, last.label)
                continue
        joined.append(Span(start, end, label))
    return joined


def _inside_word(text: str, position: int) -> bool:
    """Tell if the characters before and after this position belong to the same word."""
    before, after = text[position - 1], text[position]
    # A combining mark is never separated from its base, whatever the script.
    return unicodedata.category(after)[0] == "M" or (_in_word(before) and _in_word(after))


def _in_word(char: str) -> bool:
    category = unicodedata.category(char)
    return (category[0] in "LN" or category in ("Mn", "Mc")) and not unicodedata.name(
        char, ""
    ).startswith(NOT_IN_WORDS)


def mask(text: str, spans: Iterable[Span], aggregate: bool = True) -> str:
    """Replace the spans by `[redacted]`, or by their label without `aggregate`."""
    parts = []
    position = 0
    for start, end, label in merge(text, spans, ignore_labels=aggregate):
        parts += [text[position:start], "[redacted]" if aggregate else f"[{label}]"]
        position = end
    return "".join([*parts, text[position:]])
