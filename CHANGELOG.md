# Changelog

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
