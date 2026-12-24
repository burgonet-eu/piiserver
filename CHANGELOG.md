# Changelog

## [0.6.0] - 2026-12-23

⚠️ Upgrade notes
- Without a GPU, the default model is now used in its compressed version, with ONNX Runtime instead of PyTorch. It finds almost the same PII: in a small test, 34 of 40 full names instead of 35
- **Another `PII_MODEL` needs PyTorch**: use the image `latest-gpu`, which also works without a GPU, or `uv run --group gpu app.py`
- `uv run app.py` no longer uses the GPU: add `--group gpu`

✨ New Features
- The Docker image without GPU is also published for ARM processors (`arm64`), such as those of Apple
- `/analyze` and `/mask-pii` remember the results of the texts already analysed: in a conversation, only the new messages are. Neither the texts nor the PII are kept. See `PII_CACHE_SECONDS` in the [README](README.md#cache)

🐛 Fixes
- Names next to an email address that contains them, such as `Marie Martin (marie.martin@example.org)`, were almost never found. In a small test, 60 of 60 are now found instead of 9

🔒 Privacy
- The usage data that ONNX Runtime sends to Microsoft by default is turned off

🔧 Technical Changes
- The Docker image without GPU is 3 times smaller: 1.1 GB instead of 3.8 GB
- Short texts are analysed about twice as fast on the processor

## [0.5.0] - 2026-12-23

⚠️ Upgrade notes
- New default model, which finds much more PII: more texts are refused by `/check-pii`. To keep the previous one: `PII_MODEL=iiiorg/piiranha-v1-detect-personal-information`, with `PII_MODEL_REVISION=255acde67a2f34cf452eb42e365b24d2957352fc`
- Some types are grouped: `GIVENNAME` and `SURNAME` are now `NAME`, `STREET`, `BUILDINGNUM` and `ZIPCODE` are `ADDRESS`, `SOCIALNUM`, `TAXNUM` and `DRIVERLICENSENUM` are `IDCARDNUM`. The requests can still use the former names, but **Burgonet Gateway doesn't start if the `types` of its configuration contain them**: replace them
- With `aggregate_redaction=false`, the types have no `I-` prefix any more: `[EMAIL]` instead of `[I-EMAIL]`

✨ New Features
- Default model [bardsai/eu-pii-anonimization-multilang-v3](https://huggingface.co/bardsai/eu-pii-anonimization-multilang-v3), for the 24 official languages of the European Union, under the Apache 2.0 licence, which allows commercial use. In a small test, it masks 35 of 40 full names instead of 7
- `PII_LABELS`: types of PII to detect, including new ones such as `HEALTHDATA` or `IPADDRESS`
- Payment card numbers are also recognised by their format and check digit, on every endpoint

## [0.4.0] - 2026-12-22

⚠️ Upgrade notes
- The Docker image no longer contains the NVIDIA libraries. **With a GPU, use the tag `latest-gpu`**, or build it with `--build-arg TORCH=gpu`
- More texts are refused by `/check-pii`: those with an email address that the model missed, or something that looks like one, such as `git@github.com`

✨ New Features
- Email addresses are also recognised by their format, on every endpoint: the model misses many of them, such as those of companies. `EMAIL` is always in `/labels`, even with another model

🐛 Fixes
- An email address found by pieces is a single `EMAIL`, instead of several types

## [0.3.0] - 2026-12-22

✨ New Features
- `POST /analyze`: position and type of the PII of several texts
- `GET /labels`: types of PII that can be detected
- Optional `labels` filter on every detection endpoint, to only look for some types of PII
- `MAX_BODY_SIZE`: larger requests are refused with a 413 (10 MB by default)

🐛 Fixes
- Words are no longer partly masked: `rue de la [I-STREET]aix` is now `rue de la [I-STREET]`
- With `aggregate_redaction=false`, values of the same type on different lines are kept apart
- Texts with unpaired surrogates are refused with a 422 instead of failing with a 500

## [0.2.0] - 2026-12-22

⚠️ Upgrade notes
- `piiranha_server.py` is removed: use `app.py`, with `PORT=8001` to keep its port
- `requirements.txt` is replaced by `pyproject.toml` and `uv.lock`: run the service with `uv run app.py`
- The model is downloaded from Hugging Face by default. To use a local copy, set `PII_MODEL=./models`
- Python 3.11 or later is required

🐛 Fixes
- `/mask-pii` masked the wrong characters after the first 256 tokens
- The Docker image can be built again. It includes the model and doesn't run as root
- Invalid base64 is refused with a 422 instead of failing with a 500
- The server keeps answering during the detection

🔧 Technical Changes
- transformers 5, torch 2.16, and all other dependencies updated
- Configuration with environment variables, and pinned revision of the model
- Tests, and a CI running them and publishing the Docker image on version tags
