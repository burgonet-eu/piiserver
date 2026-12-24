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
        [(text[span.start : span.end], span.label) for span in merge(text, spans)]
        for text, spans in zip(texts, detector.find_all(texts, labels), strict=True)
    ]


def test_analyze(detector):
    """The texts are batched, and the offsets are right after emojis and accents."""
    email = ("jean.dupont@gmail.com", "EMAIL")
    texts = [
        "👨‍👩‍👧 Été à la plage, 今日は天気がいいです。 My email is jean.dupont@gmail.com.",
        "",
        f"{LOREM * 40}My email is jean.dupont@gmail.com.",
        "Lorem ipsum dolor sit amet",
    ]
    assert analyze(detector, texts) == [[email], [], [email], []]
    assert analyze(detector, texts, ["EMAIL"]) == [[email], [], [email], []]
    assert analyze(detector, texts, ["CITY"]) == [[], [], [], []]


def test_labels(detector):
    # Burgonet Gateway needs EMAIL, and its configurations use the others.
    assert detector.labels == [
        "ACCOUNTNUM",
        "ADDRESS",
        "CITY",
        "CREDITCARDNUMBER",
        "DATEOFBIRTH",
        "EMAIL",
        "IDCARDNUM",
        "NAME",
        "PASSWORD",
        "TELEPHONENUM",
        "USERNAME",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "My name is Jean Dupont, I live at 12 rue de la Paix, 75002 Paris. "
            "My password is hunter2!x",
            "My name is [NAME], I live at [ADDRESS]. My password is [PASSWORD]",
        ),
        (
            "IBAN FR76 3000 6000 0112 3456 7890 189, tél. 06 12 34 56 78",
            "IBAN [ACCOUNTNUM], tél. [TELEPHONENUM]",
        ),
        ("John Smith and Marie Dupont called.", "[NAME] and [NAME] called."),
        # The model only finds a part of it.
        ("Carte 4111 1111 1111 1111 exp 04/27", "Carte [CREDITCARDNUMBER] exp 04/27"),
    ],
)
def test_types(detector, text, expected):
    assert mask(text, detector.find(text), aggregate=False) == expected


@pytest.mark.parametrize(
    "template",
    [
        "Write to {name} ({email}) to thank her.",
        "Contact: {name} <{email}>",
        "Ma cliente est {name}, {email}.",
        "{email} belongs to {name}.",
    ],
)
def test_names_next_to_emails(detector, template):
    names = ["Marie Martin", "John Smith", "Lukas Weber", "Giulia Rossi"]
    emails = [name.lower().replace(" ", ".") + "@example.org" for name in names]
    texts = [
        template.format(name=name, email=email) for name, email in zip(names, emails, strict=True)
    ]
    for name, email, found in zip(names, emails, analyze(detector, texts), strict=True):
        assert sorted(found) == sorted([(name, "NAME"), (email, "EMAIL")])


def test_password_in_an_address(detector):
    """Found even if the email addresses are allowed, although it looks like one."""
    text = "postgres://admin:S3cretPw9@db.acme.com/prod"
    assert any("S3cretPw9" in found for found, _ in analyze(detector, [text])[0])
    assert any("S3cretPw9" in found for found, _ in analyze(detector, [text], ["PASSWORD"])[0])


@pytest.mark.parametrize(
    "text",
    [
        "def f(x):\n    return x * 2  # TODO",
        "SELECT id, name FROM users WHERE id = 10;",
        "The meeting with Acme Corp is on Monday at 10am, budget 25 000 €",
        "Version 5.27.1, commit 31dec30, port 8080, error 404",
    ],
)
def test_no_false_alarm(detector, text):
    assert detector.find(text) == []


def test_lines(detector):
    texts = ["a.martin@gmail.com\nb.durand@gmail.com"]
    assert analyze(detector, texts) == [
        [("a.martin@gmail.com", "EMAIL"), ("b.durand@gmail.com", "EMAIL")]
    ]
