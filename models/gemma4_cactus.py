import json
import subprocess
import sys
from pathlib import Path

from omegaconf import DictConfig

# src/cactus.py resolves libcactus.dylib relative to its own __file__. When the
# package is installed into the uv venv via `uv add --path`, __file__ points
# into the venv and the relative lookup breaks. Inserting the brew libexec path
# at the front of sys.path forces Python to load src/cactus.py from its original
# brew location, where the relative path resolves correctly.
_BREW_PREFIX = subprocess.check_output(
    ["brew", "--prefix", "cactus-compute/cactus/cactus"], text=True
).strip()
sys.path.insert(0, str(Path(_BREW_PREFIX) / "libexec" / "python"))

from src.cactus import cactus_complete, cactus_destroy, cactus_init  # noqa: E402

from .base import LocalModel


def _weights_dir() -> Path:
    return Path(_BREW_PREFIX) / "libexec" / "weights"


class Gemma4CactusModel(LocalModel):
    def __init__(self, cfg: DictConfig) -> None:
        model_id: str = cfg.gemma.model_id
        slug = model_id.split("/")[-1].lower()
        weights = _weights_dir() / slug

        if not weights.exists():
            raise FileNotFoundError(
                f"Gemma 4 weights not found at {weights}\n"
                f"Run: cactus download {model_id}"
            )

        print(f"[gemma] loading {model_id}...")
        self._handle = cactus_init(str(weights), None, False)
        self._options = json.dumps({
            "temperature": cfg.gemma.temperature,
            "max_tokens": cfg.gemma.max_tokens,
        })

    def _complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        response_str = cactus_complete(
            self._handle,
            json.dumps(messages),
            self._options,
            json.dumps(tools) if tools is not None else None,
            callback=None,
        )
        return json.loads(response_str)

    def close(self) -> None:
        cactus_destroy(self._handle)
