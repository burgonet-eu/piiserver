"""Tests of the API and of the masking, without the model."""

import base64
import json
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as app_module
from detector import Span, mask, merge


class FakeDetector:
    """Classifies the words starting with `pii` as names, and `city` as cities."""

    model = SimpleNamespace(device="fake")
    labels = ("CITY", "GIVENNAME")

    def find(self, text, labels=None):
        found = [
            Span(*m.span(), "GIVENNAME" if m[1] else "CITY")
            # Like the real tokens, with the space before the word.
            for m in re.finditer(r"\s?(?:(pii\w*)|city\w*)", text)
        ]
        return [span for span in found if labels is None or span.label in labels]

    def find_all(self, texts, labels=None):
        return [self.find(text, labels) for text in texts]

    def contains_pii(self, text, labels=None):
        return bool(self.find(text, labels))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "load_detector", FakeDetector)
    with TestClient(app_module.app) as client:
        yield client


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def test_health(client):
    assert client.get("/health").json() == {"status": "OK"}


@pytest.mark.parametrize(
    ("path", "encode"), [("/check-pii", str), ("/check-pii-base64", lambda t: b64(t.encode()))]
)
def test_check(client, path, encode):
    clean = client.post(path, json={"text": encode("été")})
    assert clean.status_code == 200
    assert clean.json() == {"status": "OK", "message": "No PII detected"}
    found = client.post(path, json={"text": encode("a pii")})
    assert found.status_code == 400
    assert found.json() == {"detail": "PII detected in input"}


@pytest.mark.parametrize("text", ["not base64!", b64(b"\xff\xfe")])
def test_invalid_base64(client, text):
    assert client.post("/check-pii-base64", json={"text": text}).status_code == 422


def test_mask(client):
    text = "I am pii_one, hi"
    body = client.post("/mask-pii", json={"text": text}).json()
    assert body == {
        "status": "OK",
        "original_text": text,
        "masked_text": "I am [redacted], hi",
        "aggregate_redaction": True,
    }
    body = client.post("/mask-pii?aggregate_redaction=false", json={"text": text}).json()
    assert body["masked_text"] == "I am [GIVENNAME], hi"


def test_mask_merges_adjacent_spans():
    text = "I am Jean Dusse, ok"
    # Tokens include the space before the word, and are repeated in overlaps.
    spans = [Span(4, 9, "FIRST"), Span(9, 12, "LAST"), Span(12, 15, "LAST"), Span(9, 12, "FIRST")]
    assert mask(text, spans) == "I am [redacted], ok"
    assert mask(text, spans[:3], aggregate=False) == "I am [FIRST] [LAST], ok"
    assert mask(text, []) == text


def test_merge_strips_spaces_and_keeps_combining_characters():
    text = " Be\u0301a  \n x"
    # The tokenizer leaves out the decomposed accent.
    assert merge(text, [Span(0, 3, "A"), Span(4, 7, "A")]) == [Span(1, 5, "A")]
    assert merge("Rene\u0301", [Span(0, 4, "A")]) == [Span(0, 5, "A")]
    assert merge("  ", [Span(0, 2, "A")]) == []


def test_analyze(client):
    texts = ["Été 👨‍👩‍👧 日本 pii_é  pii2 city!", "", "nothing", "pii"]
    response = client.post("/analyze", json={"texts": texts})
    assert response.status_code == 200
    # Positions are code points: the family emoji counts for 5.
    assert response.json() == {
        "results": [
            {
                "spans": [
                    {"start": 13, "end": 24, "label": "GIVENNAME"},
                    {"start": 25, "end": 29, "label": "CITY"},
                ]
            },
            {"spans": []},
            {"spans": []},
            {"spans": [{"start": 0, "end": 3, "label": "GIVENNAME"}]},
        ]
    }
    assert texts[0][13:24] == "pii_é  pii2"
    assert client.post("/analyze", json={"texts": []}).json() == {"results": []}


def test_analyze_labels(client):
    body = {"texts": ["pii city pii"], "labels": ["CITY"]}
    assert client.post("/analyze", json=body).json() == {
        "results": [{"spans": [{"start": 4, "end": 8, "label": "CITY"}]}]
    }


def test_labels(client):
    assert client.get("/labels").json() == {"labels": ["CITY", "GIVENNAME"]}


@pytest.mark.parametrize("path", ["/analyze", "/check-pii", "/check-pii-base64", "/mask-pii"])
def test_invalid_labels(client, path):
    body = {"text": "", "texts": []}
    response = client.post(path, json=body | {"labels": ["CITY", "I-CITY", "NOPE"]})
    assert response.status_code == 422
    assert response.json() == {
        "detail": "Unknown labels: I-CITY, NOPE. Valid labels: CITY, GIVENNAME"
    }
    assert client.post(path, json=body | {"labels": []}).status_code == 422


@pytest.mark.parametrize(
    ("path", "encode"), [("/check-pii", str), ("/check-pii-base64", lambda t: b64(t.encode()))]
)
def test_check_labels(client, path, encode):
    body = {"text": encode("a city")}
    assert client.post(path, json=body | {"labels": ["GIVENNAME"]}).status_code == 200
    assert client.post(path, json=body | {"labels": ["CITY"]}).status_code == 400


def test_former_labels(client):
    """The names of the previous model are accepted, if their new one is detected."""
    detector = app_module.app.state.detector
    body = {"text": "city", "labels": ["CITY", "SURNAME"]}
    assert client.post("/check-pii", json=body).status_code == 422
    detector.labels = ("CITY", "NAME")
    assert client.post("/check-pii", json=body).status_code == 400
    assert client.post("/check-pii", json=body | {"labels": ["SURNAME"]}).status_code == 200


def test_mask_labels(client):
    body = {"text": "pii1 city pii2", "labels": ["CITY"]}
    assert client.post("/mask-pii", json=body).json()["masked_text"] == "pii1 [redacted] pii2"


def test_body_too_large(client):
    limit = app_module.Settings().max_body_size
    # About 1000 pages.
    assert client.post("/check-pii", json={"text": "x" * 3_000_000}).status_code == 200
    body = b'{"text": "' + b"x" * limit + b'"}'
    headers = {"Content-Type": "application/json"}
    # With a Content-Length, then chunked.
    for content in body, iter([body[:100], body[100:]]):
        response = client.post("/check-pii", content=content, headers=headers)
        assert response.status_code == 413
        assert response.json() == {
            "detail": f"Request body larger than {limit} bytes (MAX_BODY_SIZE)"
        }


@pytest.mark.parametrize("path", ["/analyze", "/check-pii", "/check-pii-base64", "/mask-pii"])
def test_unpaired_surrogate(client, path):
    def post(body):
        # Escaped in ASCII by `json.dumps`, which httpx doesn't do.
        headers = {"Content-Type": "application/json"}
        return client.post(path, content=json.dumps(body), headers=headers)

    valid = {"text": "", "texts": []}
    response = post({"text": "a \ud800", "texts": ["", "a \ud800"]})
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "unpaired_surrogate"
    assert post(valid | {"labels": ["\udc00"]}).status_code == 422
    # Repeated in the errors of FastAPI.
    assert post({"text": ["\ud800"], "texts": "\ud800"}).status_code == 422
    assert post({"\ud800": ""}).status_code == 422
    # A pair is valid.
    emoji = b64("👋".encode()) if path == "/check-pii-base64" else "👋"
    assert post({"text": emoji, "texts": [emoji]}).status_code == 200


def test_validation_error_format(client):
    response = client.post("/check-pii", json={"text": 1})
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {
        "detail": [
            {
                "type": "string_type",
                "loc": ["body", "text"],
                "msg": "Input should be a valid string",
                "input": 1,
            }
        ]
    }


def test_line_breaks():
    text = "a@x.fr\n b@x.fr  c@x.fr"
    spans = [Span(0, 6, "EMAIL"), Span(7, 14, "EMAIL"), Span(15, 22, "EMAIL")]
    assert merge(text, spans) == [Span(0, 6, "EMAIL"), Span(8, 22, "EMAIL")]
    assert mask(text, spans, aggregate=False) == "[EMAIL]\n [EMAIL]"
    assert mask(text, spans) == "[redacted]"


@pytest.mark.parametrize(
    ("text", "found", "expected"),
    [
        ("rue de la Paix, 2", ["la P"], ["la Paix"]),
        ("l'été2024!", ["t"], ["été2024"]),
        ("jean.dupont@x.fr", ["upon"], ["dupont"]),
        # Decomposed accents.
        ("xRene\u0301e y", ["ene"], ["xRene\u0301e"]),
        ("हिन्दी में", ["न"], ["हिन्दी"]),
        # Punctuation doesn't touch a word.
        ("Paris, (Lyon)", [", ("], [", ("]),
        # No spaces between the words: only the combining marks are added.
        ("私は田中太郎です", ["田中"], ["田中"]),
        ("ผมชื่อสมชายครับ", ["ช"], ["ชื่"]),
        # A change to such a script ends a word.
        ("私はJeanです", ["ea"], ["Jean"]),
        ("김철수는 학생", ["철"], ["김철수는"]),
        ("❤\ufe0fJean👋🏽", ["ea"], ["Jean"]),
        # Both parts of the word.
        ("Jean-Dupont", ["J", "n"], ["Jean"]),
    ],
)
def test_words_are_not_cut(text, found, expected):
    def span(part):
        return Span(text.index(part), text.index(part) + len(part), "A")

    assert merge(text, map(span, found)) == [span(part) for part in expected]


def test_words_are_shared_between_labels():
    text = "xJeanyDupontz"
    spans = [Span(1, 5, "FIRST"), Span(6, 12, "LAST")]
    assert merge(text, spans) == [Span(0, 6, "FIRST"), Span(6, 13, "LAST")]
    assert mask(text, spans) == "[redacted]"


def test_no_usage_data_is_sent():
    """ONNX Runtime reads it when it is imported, which models.py must do after."""
    code = (
        "import os, sys, app;"
        "print(os.environ['ORT_DISABLE_TELEMETRY'], 'onnxruntime' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["1", "False"]
