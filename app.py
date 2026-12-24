"""HTTP service detecting and masking Personally Identifiable Information (PII)."""

import base64
import binascii
import json
import logging
import os
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from pydantic import AfterValidator, BaseModel, Field
from pydantic_core import PydanticCustomError
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from detector import FORMER_NAMES, Detector, mask, merge
from models import DEFAULT_MODEL, DEFAULT_REVISION, load_model

logger = logging.getLogger("uvicorn.error")


class Settings:
    """Read from the environment when the server starts."""

    def __init__(self) -> None:
        self.model = os.getenv("PII_MODEL", DEFAULT_MODEL)
        # The default model is pinned, so that an update can't change the results.
        default_revision = DEFAULT_REVISION if self.model == DEFAULT_MODEL else None
        self.revision = os.getenv("PII_MODEL_REVISION", default_revision)
        # Types of PII to detect, separated by commas.
        self.labels = [name for name in re.split(r"[,\s]+", os.getenv("PII_LABELS", "")) if name]
        # Time during which a result is kept after its last use. 0 to keep nothing.
        self.cache_seconds = float(os.getenv("PII_CACHE_SECONDS", "3600"))
        self.host = os.getenv("HOST", "0.0.0.0")
        self.port = int(os.getenv("PORT", "8000"))
        # In bytes. Hundreds of pages, even with non-ASCII characters escaped in JSON.
        self.max_body_size = int(os.getenv("MAX_BODY_SIZE", "10000000"))


def load_detector() -> Detector:
    settings = Settings()
    return Detector(
        load_model(settings.model, settings.revision), settings.labels, settings.cache_seconds
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.detector = load_detector()
    logger.info("PII detection model loaded on %s", app.state.detector.model.device)
    yield


class BodyLimit:
    """Middleware refusing the large requests before they are held in memory.

    Unlike the `max_body_size` of FastAPI, it always answers in JSON and gives the limit.
    """

    def __init__(self, app: ASGIApp, max_size: int) -> None:
        self.app = app
        self.max_size = max_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        # The header may be missing: the bytes received are counted too.
        declared = int(Headers(scope=scope).get("content-length", 0))
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive() if declared <= self.max_size else {}
            received += len(message.get("body", b""))
            if max(declared, received) > self.max_size:
                detail = f"Request body larger than {self.max_size} bytes (MAX_BODY_SIZE)"
                raise HTTPException(status_code=413, detail=detail)
            return message

        await self.app(scope, limited_receive, send)


app = FastAPI(title="Piiserver", version="0.6.0", lifespan=lifespan)
app.add_middleware(BodyLimit, max_size=Settings().max_body_size)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> Response:
    """Same answer as FastAPI, which fails if the input has unpaired surrogates."""
    content = json.dumps(
        {"detail": jsonable_encoder(exc.errors())}, ensure_ascii=False, separators=(",", ":")
    )
    return Response(content.encode(errors="replace"), 422, media_type="application/json")


def get_detector(request: Request) -> Detector:
    return request.app.state.detector


DetectorDep = Annotated[Detector, Depends(get_detector)]


def check_unicode(text: str) -> str:
    """Refuse the unpaired surrogates, valid in JSON but impossible to encode."""
    try:
        text.encode()
    except UnicodeEncodeError as e:
        raise PydanticCustomError("unpaired_surrogate", "Unpaired surrogate in the text") from e
    return text


Text = Annotated[str, AfterValidator(check_unicode)]


class LabelFilter(BaseModel):
    # An empty list would silently disable the detection.
    labels: list[Text] | None = Field(
        default=None, min_length=1, description="Only detect these types of PII (default: all)"
    )


class TextInput(LabelFilter):
    text: Text


class AnalyzeInput(LabelFilter):
    texts: list[Text]


class PiiSpan(BaseModel):
    start: int = Field(description="Position of the first character, in Unicode code points")
    end: int = Field(description="Position after the last character, in Unicode code points")
    label: str


class TextAnalysis(BaseModel):
    spans: list[PiiSpan]


class AnalyzeResult(BaseModel):
    results: list[TextAnalysis]


class Labels(BaseModel):
    labels: list[str]


class CheckResult(BaseModel):
    status: str = "OK"
    message: str = "No PII detected"


class MaskResult(BaseModel):
    status: str = "OK"
    original_text: str
    masked_text: str
    aggregate_redaction: bool


class Health(BaseModel):
    status: str = "OK"


def searched_labels(body: LabelFilter, detector: Detector) -> set[str] | None:
    if body.labels is None:
        return None
    labels = {
        label if label in detector.labels else FORMER_NAMES.get(label, label)
        for label in body.labels
    }
    unknown = sorted(labels - set(detector.labels))
    if unknown:
        detail = f"Unknown labels: {', '.join(unknown)}. Valid labels: {', '.join(detector.labels)}"
        raise HTTPException(status_code=422, detail=detail)
    return labels


def check(text: str, body: TextInput, detector: Detector) -> CheckResult:
    if detector.contains_pii(text, searched_labels(body, detector)):
        raise HTTPException(status_code=400, detail="PII detected in input")
    return CheckResult()


# The endpoints running the model are not `async`: FastAPI runs them in a thread,
# and the server keeps answering during the inference.


@app.post("/check-pii")
def check_pii(body: TextInput, detector: DetectorDep) -> CheckResult:
    """Answer 200 if the text contains no PII, 400 otherwise."""
    return check(body.text, body, detector)


@app.post("/check-pii-base64")
def check_pii_base64(body: TextInput, detector: DetectorDep) -> CheckResult:
    """Same as `/check-pii`, for a base64 encoded UTF-8 text."""
    try:
        text = base64.b64decode(body.text, validate=True).decode("utf-8")
    except (binascii.Error, ValueError) as e:
        raise HTTPException(status_code=422, detail="Invalid base64 or UTF-8 text") from e
    return check(text, body, detector)


@app.post("/mask-pii")
def mask_pii(
    body: TextInput, detector: DetectorDep, aggregate_redaction: bool = True
) -> MaskResult:
    """Replace the PII by `[redacted]`, or by its type without `aggregate_redaction`."""
    spans = detector.find(body.text, searched_labels(body, detector))
    return MaskResult(
        original_text=body.text,
        masked_text=mask(body.text, spans, aggregate_redaction),
        aggregate_redaction=aggregate_redaction,
    )


@app.post("/analyze")
def analyze(body: AnalyzeInput, detector: DetectorDep) -> AnalyzeResult:
    """Return the position and type of the PII of each text, in the same order.

    Positions count Unicode code points: neither UTF-8 bytes nor UTF-16 code units.
    """
    found = detector.find_all(body.texts, searched_labels(body, detector))
    return AnalyzeResult(
        results=[
            TextAnalysis(
                spans=[
                    PiiSpan(start=span.start, end=span.end, label=span.label)
                    for span in merge(text, spans)
                ]
            )
            for text, spans in zip(body.texts, found, strict=True)
        ]
    )


@app.get("/labels")
async def list_labels(detector: DetectorDep) -> Labels:
    """Return the types of PII that are detected."""
    return Labels(labels=detector.labels)


@app.get("/health")
async def health_check() -> Health:
    return Health()


if __name__ == "__main__":
    import uvicorn

    settings = Settings()
    uvicorn.run(app, host=settings.host, port=settings.port)
