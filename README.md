# Piiserver - PII Detection and Masking Service

![PII-Ranha Logo](logo.png)

[Version française](README.fr.md)


A FastAPI-based service for detecting and masking Personally Identifiable Information (PII) in text, in the 24 official languages of the European Union.

> [Burgonet Gateway](https://github.com/burgonet-eu/gateway) no longer needs this service: since its version 0.10, it detects the PII itself, with the same model. It can still use this one, [with a GPU or another model](https://burgonet-eu.github.io/gateway/pii-protection/#another-service).

## Features

- PII Detection: Check if text contains any PII
- PII Masking: Mask detected PII with either aggregated or detailed redaction
- PII Analysis: Get the position and type of the PII in several texts
- Health Check: Verify service status
- Token Chunking: Handles long texts by splitting into overlapping 256-token windows

## Run it 

```bash
  docker run -p 8000:8000 ghcr.io/burgonet-eu/piiserver
```

This image, for x86 and ARM, only uses the processor, with a compressed version of the model. With an NVIDIA GPU, use the one with PyTorch and the NVIDIA libraries, which is several GB larger and only for x86:

```bash
  docker run --gpus all -p 8000:8000 ghcr.io/burgonet-eu/piiserver:latest-gpu
```

To build them: `docker build .`, or `docker build --build-arg TORCH=gpu .`

## Limits

The detection is statistical, and **misses some PII**. In a small test with short sentences in English and French, the default model masked 34 of 40 full names, or 35 with PyTorch. Dates of birth are often taken for ordinary dates, which are not detected by default. Don't rely on it alone to keep personal data from leaving.

Email addresses and payment card numbers are also recognised by their format, whatever the model finds. This includes what looks like one, such as `git@github.com`.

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

### Analyze
`POST /analyze`
- Request body: `{"texts": ["first text", "second text"], "labels": ["NAME", "EMAIL"]}` (`labels` is optional, see [below](#filter-by-type))
- Returns: the PII of each text, in the same order

```bash
% curl -X POST "http://localhost:8000/analyze" \
-H "Content-Type: application/json" \
-d '{"texts":["Été 👋 jean.dupont@gmail.com", "Lorem ipsum"]}'
{"results":[{"spans":[{"start":6,"end":27,"label":"EMAIL"}]},{"spans":[]}]}
```

The spans are sorted, don't overlap, and exclude the surrounding spaces. Consecutive PII of the same type make a single span if they are only separated by spaces, but not by line breaks.

A span never cuts a word: it is extended to all the adjacent letters, digits and combining marks, up to the next span. Scripts written without spaces (Chinese, Japanese, Thai, Lao, Khmer, Burmese, Tibetan) are an exception: it could take a whole sentence, so spans are not extended over their letters. `/mask-pii` follows the same rules, but `[redacted]` also covers consecutive PII of different types or lines.

**`start` (included) and `end` (excluded) count Unicode code points**, like the indices of a Python string: neither UTF-8 bytes (Rust, Go) nor UTF-16 code units (JavaScript, Java). In Rust, convert them with `text.char_indices()`, or use `text.chars().skip(start).take(end - start)`; don't slice `&text[start..end]`.

### Labels
`GET /labels`
- Returns: the types of PII that are detected, `{"labels": ["ACCOUNTNUM", "ADDRESS", "CITY", ...]}`

By default:

| Type | Content |
|---|---|
| `NAME` | Names of people |
| `EMAIL` | Email addresses |
| `TELEPHONENUM` | Phone numbers |
| `ADDRESS` | Postal addresses |
| `CITY` | Cities, countries and other places, outside of an address |
| `DATEOFBIRTH` | Dates of birth |
| `IDCARDNUM` | Numbers of identity documents, social security, driving licences... |
| `ACCOUNTNUM` | Bank accounts |
| `CREDITCARDNUMBER` | Payment cards and their security codes |
| `PASSWORD` | Passwords, keys and other secrets |
| `USERNAME` | User names and customer accounts |

The model also knows these types, which are common in ordinary texts or don't identify a person by themselves: `BIOMETRICDATA`, `CRIMINALOFFENCEDATA`, `DATETIME`, `DEVICEIDENTIFIER`, `DOCUMENTREFERENCE`, `ETHNICORIGIN`, `FINANCIALAMOUNT`, `GEOLOCATION`, `HEALTHDATA`, `IDENTIFYINGLINK`, `IPADDRESS`, `ORGANIZATIONIDENTIFIER`, `ORGANIZATIONNAME`, `PERSONATTRIBUTE`, `PERSONROLEORTITLE`, `POLITICALOPINION`, `PROPERNAME`, `RELIGIONORBELIEF`, `SEXUALORIENTATION`, `TRADEUNIONMEMBERSHIP`, `URL`, `VEHICLEIDENTIFIER`. To detect some of them, set `PII_LABELS` to the whole list of types to detect:

```bash
PII_LABELS="NAME,EMAIL,HEALTHDATA" uv run app.py
```

### Filter by type
`/analyze`, `/check-pii`, `/check-pii-base64` and `/mask-pii` accept an optional `labels` list in the request body, to ignore the other types of PII. For example, to block credit card numbers but let cities through:

```bash
curl -X POST "http://localhost:8000/check-pii" -H "Content-Type: application/json" \
-d '{"text":"I live in Paris", "labels":["CREDITCARDNUMBER"]}'
```

The names of the previous versions are accepted here: `GIVENNAME` and `SURNAME` mean `NAME`, `STREET`, `BUILDINGNUM` and `ZIPCODE` mean `ADDRESS`, and `SOCIALNUM`, `TAXNUM` and `DRIVERLICENSENUM` mean `IDCARDNUM`.

An unknown label, or an empty list, is refused with a 422. So is a text with an unpaired surrogate, such as `"\ud800"`, on all endpoints.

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

This uses [ONNX Runtime](https://onnxruntime.ai/) and the compressed version of the default model, on the processor. For an NVIDIA GPU, or for another model, use PyTorch: `uv run --group gpu app.py`. On Linux, it installs the NVIDIA libraries, which take several GB. Both find almost the same PII, but not exactly.

The service will be available at `http://localhost:8000`. The model is downloaded on first start: 0.3 GB, or 1.2 GB for PyTorch.

It is configured with environment variables:

| Variable | Default | Description |
|---|---|---|
| `HOST`, `PORT` | `0.0.0.0`, `8000` | Listening address |
| `PII_MODEL` | `bardsai/eu-pii-anonimization-multilang-v3` | Hugging Face model, or local directory. Others than the default one need PyTorch |
| `PII_MODEL_REVISION` | pinned for the default model | Revision of the model |
| `PII_LABELS` | [see above](#labels) | Types of PII to detect, separated by commas |
| `PII_CACHE_SECONDS` | `3600` | Time during which a [result is kept](#cache) after its last use, `0` to keep nothing |
| `MAX_BODY_SIZE` | `10000000` | Maximum size of a request, in bytes. Larger ones get a 413 |

The default `MAX_BODY_SIZE` accepts documents of several hundred pages. The processing time is proportional to the length of the text: lower the limit if long requests would block the others for too long.

The examples of [Burgonet Gateway](https://github.com/burgonet-eu/gateway) expect the service on port 8001: `PORT=8001 uv run app.py`.

### Cache

An assistant sends the whole conversation again at each message. `/analyze` and `/mask-pii` therefore remember the result of the texts already analysed, and only analyse the new ones.

Only the position and the type of the PII are kept, in memory, with a hash of the text whose key is random and changes at each start: neither the texts nor the PII. The size is limited, and the results that have not been used for the longest time are forgotten first.

Someone who sends exactly the same text as another user gets a faster answer, and could deduce that it had already been analysed. If this matters to you, set `PII_CACHE_SECONDS=0`.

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

The service uses the [EU PII Anonimization v3](https://huggingface.co/bardsai/eu-pii-anonimization-multilang-v3) model of bards.ai, from Hugging Face, licensed under Apache 2.0. The previous one still works, but its licence (CC BY-NC-ND 4.0) excludes commercial use: `PII_MODEL=iiiorg/piiranha-v1-detect-personal-information uv run --group gpu app.py`.


## Author & Enterprise Support

**Author**: Sébastien Campion 

Sébastien Campion - sebastien.campion@foss4.eu

**Note**: This project is under active development. Please report any issues or feature requests through the issue tracker.

## License

This project is licensed under the GNU Affero General Public License v3.0 - see the [LICENSE](LICENSE) file for details.
