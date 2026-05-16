import os

# Must be set before any huggingface_hub import so mlx_whisper skips the
# per-call network freshness check and reads directly from the local cache.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from pathlib import Path
from omegaconf import OmegaConf
from agent.pipeline import VoicePipeline
from models.gemma4_cactus import Gemma4CactusModel


def main() -> None:
    cfg = OmegaConf.load(Path(__file__).parent / "config.yaml")
    with Gemma4CactusModel(cfg) as model:
        pipeline = VoicePipeline(cfg, model=model)
        try:
            pipeline.run()
        except KeyboardInterrupt:
            print("\n[voice agent] stopped.")


if __name__ == "__main__":
    main()
