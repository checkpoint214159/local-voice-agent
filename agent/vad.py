from collections import deque
import numpy as np
import webrtcvad
from omegaconf import DictConfig


class VADDetector:
    FRAME_MS = 30  # webrtcvad supports 10, 20, or 30ms frames

    def __init__(self, cfg: DictConfig) -> None:
        self._vad = webrtcvad.Vad(cfg.recording.vad_aggressiveness)
        self._sample_rate = cfg.audio.sample_rate
        self._frame_samples = int(self._sample_rate * self.FRAME_MS / 1000)  # 480 @ 16kHz

        silence_frames = int(cfg.recording.silence_duration * 1000 / self.FRAME_MS)
        self._window: deque[bool] = deque(maxlen=silence_frames)
        self._speech_started = False

    def reset(self) -> None:
        self._window.clear()
        self._speech_started = False

    def is_speech_ended(self, chunk: np.ndarray) -> bool:
        """Feed a float32 audio chunk; returns True when end-of-speech is detected."""
        for i in range(0, len(chunk) - self._frame_samples + 1, self._frame_samples):
            frame = chunk[i : i + self._frame_samples]
            pcm = (np.clip(frame, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            try:
                is_speech = self._vad.is_speech(pcm, self._sample_rate)
            except Exception:
                is_speech = False

            self._window.append(is_speech)
            if is_speech:
                self._speech_started = True

        # Only signal end-of-speech once the user has actually spoken
        if self._speech_started and len(self._window) == self._window.maxlen:
            return not any(self._window)

        return False
