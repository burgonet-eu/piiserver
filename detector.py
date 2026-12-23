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

# Also recognised by their format: the model may miss them, or only find a part of them.
EMAIL = "EMAIL"
CARD = "CREDITCARDNUMBER"
# What follows the @, up to the last part that can end a domain name.
EMAIL_DOMAIN = re.compile(r"[^\W_](?:[^\W_]|[.-])*\.[^\W\d_]{2,}")
# 14 to 16 digits, that may be separated.
CARD_NUMBER = re.compile(r"(?<!\w)[2-6][0-9]{3}(?:[ -]?[0-9]){10,12}(?!\w)")

# Names given to the labels of the default model: those of the previous one when they exist, since
# Burgonet Gateway and its configurations use them. The others only lose their underscores.
NAMES = {
    "PERSON_NAME": "NAME",
    "EMAIL_ADDRESS": EMAIL,
    "PHONE_NUMBER": "TELEPHONENUM",
    "POSTAL_ADDRESS": "ADDRESS",
    "LOCATION": "CITY",
    "DATE_OF_BIRTH": "DATEOFBIRTH",
    "PERSON_IDENTIFIER": "IDCARDNUM",
    "DOCUMENT_IDENTIFIER": "IDCARDNUM",
    "BANK_ACCOUNT_IDENTIFIER": "ACCOUNTNUM",
    "PAYMENT_CARD": CARD,
    "PAYMENT_CARD_SECURITY": CARD,
    "AUTH_SECRET": "PASSWORD",
    "ACCOUNT_IDENTIFIER": "USERNAME",
    "CONTACT_HANDLE": "USERNAME",
    "PERSON_ALIAS": "USERNAME",
}
# Labels of the previous default model that are now part of another one.
FORMER_NAMES = {
    "GIVENNAME": "NAME",
    "SURNAME": "NAME",
    "BUILDINGNUM": "ADDRESS",
    "STREET": "ADDRESS",
    "ZIPCODE": "ADDRESS",
    "DRIVERLICENSENUM": "IDCARDNUM",
    "SOCIALNUM": "IDCARDNUM",
    "TAXNUM": "IDCARDNUM",
}
# Only detected if the configuration asks for them: ordinary texts are full of them, or they don't
# identify a person by themselves.
OPTIONAL = {
    "BIOMETRICDATA",
    "CRIMINALOFFENCEDATA",
    "DATETIME",
    "DEVICEIDENTIFIER",
    "DOCUMENTREFERENCE",
    "ETHNICORIGIN",
    "FINANCIALAMOUNT",
    "GEOLOCATION",
    "HEALTHDATA",
    "IDENTIFYINGLINK",
    "IPADDRESS",
    "ORGANIZATIONIDENTIFIER",
    "ORGANIZATIONNAME",
    "PERSONATTRIBUTE",
    "PERSONROLEORTITLE",
    "POLITICALOPINION",
    "PROPERNAME",
    "RELIGIONORBELIEF",
    "SEXUALORIENTATION",
    "TRADEUNIONMEMBERSHIP",
    "URL",
    "VEHICLEIDENTIFIER",
}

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


class Detector:
    def __init__(
        self, model_name: str, revision: str | None = None, labels: Collection[str] | None = None
    ) -> None:
        """Detect the given labels, or all but the optional ones."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model = AutoModelForTokenClassification.from_pretrained(model_name, revision=revision)
        self.model = model.to(self.device).eval()
        names = {i: label_name(label) for i, label in model.config.id2label.items()}
        known = sorted({EMAIL, CARD, *names.values()} - {"O"})
        unknown = sorted(set(labels or []) - set(known))
        if unknown:
            raise ValueError(
                f"Unknown labels: {', '.join(unknown)}. Labels of the model: {', '.join(known)}"
            )
        # Those that are searched
        self.labels = sorted(set(labels) if labels else set(known) - OPTIONAL)
        # Several labels of the model may have the same name, such as B-X and I-X.
        self._names = ["O", *(name for name in known if name in names.values())]
        self._name_ids = torch.tensor(
            [self._names.index(names[i]) for i in range(len(names))], device=self.device
        )
        # Concurrent inferences would compete for the same cores.
        self._lock = Lock()

    def contains_pii(self, text: str, labels: Collection[str] | None = None) -> bool:
        labels = self.labels if labels is None else labels
        if find_formats(text, labels):
            return True
        return any(True for _ in self._classify([text], labels))

    def find(self, text: str, labels: Collection[str] | None = None) -> list[Span]:
        return self.find_all([text], labels)[0]

    def find_all(
        self, texts: Sequence[str], labels: Collection[str] | None = None
    ) -> list[list[Span]]:
        """Return the PII of each text, in pieces to be merged with `merge`."""
        labels = self.labels if labels is None else labels
        found: list[list[Span]] = [[] for _ in texts]
        for index, span in self._classify(texts, labels):
            found[index].append(span)
        return [
            _complete(spans, text, find_formats(text, labels))
            for text, spans in zip(texts, found, strict=True)
        ]

    def _classify(
        self, texts: Sequence[str], labels: Collection[str]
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
            for (index, _, offsets), name_ids in zip(
                batch, self._predict([ids for _, ids, _ in batch]), strict=True
            ):
                # Shorter than the padded predictions.
                for name_id, (start, end) in zip(name_ids, offsets, strict=False):
                    name = self._names[name_id]
                    if start < end and name != "O" and name in labels:
                        yield index, Span(start, end, name)

    def _predict(self, windows: list[list[int]]) -> list[list[int]]:
        """Return the index in `_names` of each token, including the padding."""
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
            probabilities = logits.float().softmax(-1)
            # The model may hesitate between the beginning and the inside of the same PII.
            by_name = probabilities.new_zeros(*input_ids.shape, len(self._names))
            by_name.index_add_(-1, self._name_ids, probabilities)
        return by_name.argmax(-1).tolist()


def label_name(label: str) -> str:
    """Name of a label of the model, without its prefix."""
    name = re.sub("^[BI]-", "", label)
    return NAMES.get(name, name.replace("_", ""))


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


def find_cards(text: str) -> Iterator[Span]:
    """Find the payment card numbers from their format and their check digit."""
    for match in CARD_NUMBER.finditer(text):
        digits = [int(char) for char in match[0] if char.isdigit()][::-1]
        if sum(digits[::2] + [sum(divmod(2 * digit, 10)) for digit in digits[1::2]]) % 10 == 0:
            yield Span(*match.span(), CARD)


def find_formats(text: str, labels: Collection[str]) -> list[Span]:
    """Find the PII recognised without the model, sorted and without overlaps."""
    emails = list(find_emails(text)) if EMAIL in labels else []
    cards = find_cards(text) if CARD in labels else ()
    ends = [email.end for email in emails]
    found = emails.copy()
    for card in cards:
        following = bisect_right(ends, card.start)
        if following == len(ends) or card.end <= emails[following].start:
            found.append(card)
    return sorted(found)


def _complete(spans: list[Span], text: str, formats: list[Span]) -> list[Span]:
    """Add the PII recognised by their format, and remove them from the tokens of the model.

    Only a part of them may have been found, with another label.
    """
    if not formats:
        return spans
    ends = [found.end for found in formats]
    kept = []
    for start, end, label in spans:
        for found in formats[bisect_right(ends, start) :]:
            if found.start >= end:
                break
            kept.append(Span(start, found.start, label))
            start = found.end
        kept.append(Span(start, end, label))
    # Tokens include the space before the word.
    return sorted([span for span in kept if text[span.start : span.end].strip()] + formats)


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
