import queue
import time
from enum import Enum, auto
from typing import TYPE_CHECKING

import mlx_whisper
import numpy as np
import sounddevice as sd
from omegaconf import DictConfig

from .audio import play_ding
from .vad import VADDetector

if TYPE_CHECKING:
    from models.base import LocalModel


class State(Enum):
    PASSIVE = auto()
    RECORDING = auto()
    TRANSCRIBING = auto()
    COOLDOWN = auto()


class VoicePipeline:
    def __init__(self, cfg: DictConfig, model: "LocalModel | None" = None) -> None:
        self.cfg = cfg
        self._model = model
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._state = State.PASSIVE

        self._sr = cfg.audio.sample_rate
        self._chunk_samples = int(cfg.audio.chunk_duration * self._sr)
        self._window_samples = int(cfg.wake_word.window_duration * self._sr)

        self._passive_buf = np.zeros(self._window_samples, dtype=np.float32)
        self._rec_chunks: list[np.ndarray] = []
        self._rec_start = 0.0

        self._vad = VADDetector(cfg)

    # ------------------------------------------------------------------
    # Audio capture callback (runs in sounddevice thread)
    # ------------------------------------------------------------------

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        self._queue.put(indata[:, 0].copy())

    # ------------------------------------------------------------------
    # Wake word helpers
    # ------------------------------------------------------------------

    def _is_wake_word(self, text: str) -> bool:
        t = text.lower()
        return any(p in t for p in self.cfg.wake_word.phrases)

    def _transcribe(self, audio: np.ndarray, model: str) -> str:
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=model,
            language=self.cfg.audio.language,
        )
        return result.get("text", "")

    # ------------------------------------------------------------------
    # Per-state processing
    # ------------------------------------------------------------------

    def _on_passive(self, chunk: np.ndarray) -> None:
        # Roll buffer and append new chunk
        self._passive_buf = np.roll(self._passive_buf, -len(chunk))
        self._passive_buf[-len(chunk) :] = chunk

        text = self._transcribe(self._passive_buf, self.cfg.wake_word.model)
        print(f"[passive] {text.strip():<60}", end="\r", flush=True)

        if self._is_wake_word(text):
            print(f"\n[wake word] '{text.strip()}'")
            play_ding(self.cfg)
            self._state = State.RECORDING
            self._rec_chunks = []
            self._rec_start = time.monotonic()
            self._vad.reset()

    def _on_recording(self, chunk: np.ndarray) -> None:
        self._rec_chunks.append(chunk)
        elapsed = time.monotonic() - self._rec_start

        timed_out = elapsed >= self.cfg.recording.max_duration
        speech_ended = self._vad.is_speech_ended(chunk)

        if timed_out:
            print(f"\n[timeout at {elapsed:.1f}s]")
        elif speech_ended:
            print(f"\n[end of speech at {elapsed:.1f}s]")

        if timed_out or speech_ended:
            self._state = State.TRANSCRIBING

    def _do_transcribe_and_cooldown(self) -> None:
        audio = np.concatenate(self._rec_chunks)
        print("[transcribing...]")
        text = self._transcribe(audio, self.cfg.recording.model)
        print(f"[command] {text.strip()}")

        if self._model is not None:
            print("[gemma] thinking...")
            response = self._model.complete([{"role": "user", "content": text.strip()}])
            print("response:", response)
            content = response.get("content") or ""
            tool_calls = response.get("tool_calls")
            model_response = response.get("response")
            if content:
                print(f"[gemma] {content}")
            if model_response:
                print(f"[gemma response] {model_response}")
            if tool_calls:
                print(f"[gemma tools] {tool_calls}")

        # Cooldown: drain queue then reset passive buffer
        time.sleep(self.cfg.pipeline.cooldown)
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        self._passive_buf = np.zeros(self._window_samples, dtype=np.float32)
        self._state = State.PASSIVE
        print("[passive listening resumed]")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        print("[voice agent] listening for wake word...")

        with sd.InputStream(
            samplerate=self._sr,
            channels=1,
            dtype="float32",
            blocksize=self._chunk_samples,
            callback=self._callback,
        ):
            while True:
                try:
                    chunk = self._queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                if self._state == State.PASSIVE:
                    self._on_passive(chunk)

                elif self._state == State.RECORDING:
                    self._on_recording(chunk)
                    if self._state == State.TRANSCRIBING:
                        self._do_transcribe_and_cooldown()
