"""Token classification models, run with ONNX Runtime or PyTorch."""

import json
import os
from importlib.util import find_spec
from pathlib import Path
from typing import Protocol

import numpy as np
from tokenizers import Tokenizer

# ONNX Runtime sends usage data to Microsoft by default. Read when it is imported.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

DEFAULT_MODEL = "bardsai/eu-pii-anonimization-multilang-v3"
DEFAULT_REVISION = "091984b5fbce4c161abc4776ed0f4e3206e1b374"
# Compressed version of the default model, four times smaller.
ONNX_FILE = "onnx/model_quantized.onnx"


class Model(Protocol):
    device: str
    tokenizer: Tokenizer
    pad_id: int
    # Labels, by position in the logits
    labels: list[str]

    def logits(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        """Return the scores of the labels for each token of each sequence."""


class OnnxModel:
    """Compressed model, for the processor."""

    device = "cpu"

    def __init__(self, name: str, revision: str | None = None) -> None:
        import onnxruntime

        config = json.loads(_file(name, "config.json", revision).read_text())
        self.labels = _sorted_labels(config["id2label"])
        self.pad_id = config["pad_token_id"]
        self.tokenizer = Tokenizer.from_file(str(_file(name, "tokenizer.json", revision)))
        self._session = onnxruntime.InferenceSession(
            _file(name, ONNX_FILE, revision), providers=["CPUExecutionProvider"]
        )

    def logits(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        return self._session.run(None, inputs)[0]


class TorchModel:
    """Any model of Hugging Face, on an NVIDIA GPU if there is one."""

    def __init__(self, name: str, revision: str | None = None) -> None:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.tokenizer = tokenizer.backend_tokenizer
        self.pad_id = tokenizer.pad_token_id
        model = AutoModelForTokenClassification.from_pretrained(name, revision=revision)
        self._model = model.to(self.device).eval()
        self.labels = _sorted_labels(model.config.id2label)

    def logits(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        with self._torch.inference_mode():
            output = self._model(
                input_ids=self._torch.from_numpy(input_ids).to(self.device),
                attention_mask=self._torch.from_numpy(attention_mask).to(self.device),
            )
        return output.logits.float().cpu().numpy()


def load_model(name: str, revision: str | None = None) -> Model:
    """Use PyTorch if it is installed, or else the compressed version of the default model."""
    if find_spec("torch"):
        return TorchModel(name, revision)
    if name == DEFAULT_MODEL or (Path(name) / ONNX_FILE).is_file():
        return OnnxModel(name, revision)
    raise RuntimeError(f"PyTorch is needed for the model {name}: uv run --group gpu app.py")


def _file(name: str, file: str, revision: str | None) -> Path:
    if Path(name).is_dir():
        return Path(name) / file
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(name, file, revision=revision))


def _sorted_labels(id2label: dict) -> list[str]:
    return [label for _, label in sorted(id2label.items(), key=lambda item: int(item[0]))]
