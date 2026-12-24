FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_HTTP_TIMEOUT=300 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/hf_data \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock ./
# `gpu` installs PyTorch and the NVIDIA libraries, which take several GB.
ARG TORCH=cpu
RUN uv sync --locked --no-default-groups --group "$TORCH" --no-cache

# The model is part of the image: the container doesn't need Internet access.
# It is downloaded before the rest of the code, to be kept when only this code changes.
COPY models.py ./
RUN python -c "import models as m; m.load_model(m.DEFAULT_MODEL, m.DEFAULT_REVISION)"
COPY app.py cache.py detector.py ./
ENV HF_HUB_OFFLINE=1

RUN useradd --system --no-create-home piiserver
USER piiserver

EXPOSE 8000
HEALTHCHECK --start-period=60s CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health')"]

ENTRYPOINT ["python", "app.py"]
