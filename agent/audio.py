import wave
import struct
import numpy as np
import sounddevice as sd
from omegaconf import DictConfig
from pathlib import Path


def _load_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    if n_channels == 2:
        data = data.reshape(-1, 2).mean(axis=1)

    return data, sample_rate


def _beep(sample_rate: int) -> np.ndarray:
    t = np.linspace(0, 0.3, int(0.3 * sample_rate), dtype=np.float32)
    return 0.5 * np.sin(2 * np.pi * 880 * t)


def play_ding(cfg: DictConfig) -> None:
    ding_path = Path(cfg.assets.ding)
    if ding_path.exists():
        data, sr = _load_wav(str(ding_path))
    else:
        data = _beep(cfg.audio.sample_rate)
        sr = cfg.audio.sample_rate

    sd.play(data, sr)
    sd.wait()
