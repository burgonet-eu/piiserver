"""HTTP service detecting and masking Personally Identifiable Information (PII)."""

import base64
import binascii
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel

from detector import Detector, mask

logger = logging.getLogger("uvicorn.error")


class Settings:
    """Read from the environment when the server starts."""

    def __init__(self) -> None:
        self.model = os.getenv("PII_MODEL", "iiiorg/piiranha-v1-detect-personal-information")
        # The default model is pinned, so that an update can't change the results.
        default_revision = None
        if "PII_MODEL" not in os.environ:
            default_revision = "255acde67a2f34cf452eb42e365b24d2957352fc"
        self.revision = os.getenv("PII_MODEL_REVISION", default_revision)
        self.host = os.getenv("HOST", "0.0.0.0")
        self.port = int(os.getenv("PORT", "8000"))


def load_detector() -> Detector:
    settings = Settings()
    return Detector(settings.model, settings.revision)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.detector = load_detector()
    logger.info("PII detection model loaded on %s", app.state.detector.device)
    yield


app = FastAPI(title="Piiranha Server", version="0.2.0", lifespan=lifespan)


def get_detector(request: Request) -> Detector:
    return request.app.state.detector


DetectorDep = Annotated[Detector, Depends(get_detector)]


class TextInput(BaseModel):
    text: str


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


def check(text: str, detector: Detector) -> CheckResult:
    if detector.contains_pii(text):
        raise HTTPException(status_code=400, detail="PII detected in input")
    return CheckResult()


# The endpoints running the model are not `async`: FastAPI runs them in a thread,
# and the server keeps answering during the inference.


@app.post("/check-pii")
def check_pii(body: TextInput, detector: DetectorDep) -> CheckResult:
    """Answer 200 if the text contains no PII, 400 otherwise."""
    return check(body.text, detector)


@app.post("/check-pii-base64")
def check_pii_base64(body: TextInput, detector: DetectorDep) -> CheckResult:
    """Same as `/check-pii`, for a base64 encoded UTF-8 text."""
    try:
        text = base64.b64decode(body.text, validate=True).decode("utf-8")
    except (binascii.Error, ValueError) as e:
        raise HTTPException(status_code=422, detail="Invalid base64 or UTF-8 text") from e
    return check(text, detector)


@app.post("/mask-pii")
def mask_pii(
    body: TextInput, detector: DetectorDep, aggregate_redaction: bool = True
) -> MaskResult:
    """Replace the PII by `[redacted]`, or by its type without `aggregate_redaction`."""
    spans = detector.find(body.text)
    return MaskResult(
        original_text=body.text,
        masked_text=mask(body.text, spans, aggregate_redaction),
        aggregate_redaction=aggregate_redaction,
    )


@app.get("/health")
async def health_check() -> Health:
    return Health()


if __name__ == "__main__":
    import uvicorn

    settings = Settings()
    uvicorn.run(app, host=settings.host, port=settings.port)
