"""Tests of the API and of the masking, without the model."""

import base64
import re

import pytest
from fastapi.testclient import TestClient

import app as app_module
from detector import Span, mask


class FakeDetector:
    """Classifies the words starting with `pii` as PII."""

    device = "fake"

    def find(self, text):
        return [Span(*m.span(), "I-GIVENNAME") for m in re.finditer(r"pii\w*", text)]

    def contains_pii(self, text):
        return bool(self.find(text))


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
    assert body["masked_text"] == "I am [I-GIVENNAME], hi"


def test_mask_merges_adjacent_spans():
    text = "I am Jean Dusse, ok"
    # Tokens include the space before the word, and are repeated in overlaps.
    spans = [Span(4, 9, "FIRST"), Span(9, 12, "LAST"), Span(12, 15, "LAST"), Span(9, 12, "FIRST")]
    assert mask(text, spans) == "I am [redacted], ok"
    assert mask(text, spans[:3], aggregate=False) == "I am [FIRST] [LAST], ok"
    assert mask(text, []) == text
