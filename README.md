# Piiranha Server - PII Detection and Masking Service

![PII-Ranha Logo](logo.png)

[Version française](README.fr.md)


A FastAPI-based service for detecting and masking Personally Identifiable Information (PII) in text using the PII-Ranha model.

## Features

- PII Detection: Check if text contains any PII
- PII Masking: Mask detected PII with either aggregated or detailed redaction
- Health Check: Verify service status
- Token Chunking: Handles long texts by splitting into overlapping 256-token windows

## Run it 

```bash
  docker run -p 8000:8000 ghcr.io/burgonet-eu/piiserver
```

## Examples

```bash
% curl -X POST "http://localhost:8000/check-pii" -i  \
-H "Content-Type: application/json" \
-d '{"text":"Your text here, my name is Jean-Claude Dusse"}'
HTTP/1.1 400 Bad Request
date: Thu, 16 Jan 2025 11:40:49 GMT
server: uvicorn
content-length: 34
content-type: application/json

{"detail":"PII detected in input"}
```
```bash
% curl -X POST "http://localhost:8000/check-pii" -i \
-H "Content-Type: application/json" \
-d '{"text":"Your text here, Lorem ipsum dolor sit amet, consectetur adipiscing elit"}'
HTTP/1.1 200 OK
date: Thu, 16 Jan 2025 11:40:07 GMT
server: uvicorn
content-length: 43
content-type: application/json

{"status":"OK","message":"No PII detected"}
```



## API Endpoints

### Check PII
`POST /check-pii`
- Request body: `{"text": "your text here"}`
- Returns: 200 if no PII detected, 400 if PII detected

### Check PII (base64)
`POST /check-pii-base64`
- Same as `/check-pii`, with the text encoded in base64 (422 if it is invalid)

### Mask PII
`POST /mask-pii`
- Request body: `{"text": "your text here"}`
- Optional query param: `aggregate_redaction=true|false` (default: true)
- Returns: Original and masked text

### Health Check
`GET /health`
- Returns: Service status

## Running the Service

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv run app.py
```

The service will be available at `http://localhost:8000`. The model (1.1 GB) is downloaded on first start.

It is configured with environment variables:

| Variable | Default | Description |
|---|---|---|
| `HOST`, `PORT` | `0.0.0.0`, `8000` | Listening address |
| `PII_MODEL` | `iiiorg/piiranha-v1-detect-personal-information` | Hugging Face model, or local directory |
| `PII_MODEL_REVISION` | pinned for the default model | Revision of the model |

The examples of [Burgonet Gateway](https://github.com/burgonet-eu/gateway) expect the service on port 8001: `PORT=8001 uv run app.py`.

## Testing with curl

Check for PII:
```bash
curl -X POST "http://localhost:8000/check-pii" -H "Content-Type: application/json" -d '{"text":"Your text here"}'
```

Mask PII:
```bash
curl -X POST "http://localhost:8000/mask-pii" -H "Content-Type: application/json" -d '{"text":"Your text here"}'
```

## Development

```bash
uv run pytest -m "not model"   # without the model
uv run pytest
uv run ruff check && uv run ruff format --check
```

The service uses the [PII-Ranha](https://huggingface.co/iiiorg/piiranha-v1-detect-personal-information) model from Hugging Face. This model is licensed under CC BY-NC-ND 4.0, which excludes commercial use.


## Author & Enterprise Support

**Author**: Sébastien Campion 

Sébastien Campion - sebastien.campion@foss4.eu

**Note**: This project is under active development. Please report any issues or feature requests through the issue tracker.

## License

This project is licensed under the GNU Affero General Public License v3.0 - see the [LICENSE](LICENSE) file for details.
