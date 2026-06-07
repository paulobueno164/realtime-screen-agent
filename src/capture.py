"""
Captura de tela em tempo real: MSS + ring buffer + thread.
Conforme Fase 1 - PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import mss
import numpy as np
from PIL import Image


@dataclass
class Frame:
    """Frame capturado: RGB numpy array + timestamp."""
    rgb: np.ndarray  # (H, W, 3) uint8
    timestamp: float


class RingBuffer:
    """Buffer circular de frames (por tempo em segundos)."""

    def __init__(self, max_seconds: float, fps: float):
        self.max_seconds = max_seconds
        self.fps = fps
        self.max_frames = max(1, int(max_seconds * fps))
        self._deque: deque[Frame] = deque(maxlen=self.max_frames)
        self._lock = threading.Lock()

    def push(self, frame: Frame) -> None:
        with self._lock:
            self._deque.append(frame)

    def get_latest(self) -> Optional[Frame]:
        with self._lock:
            return self._deque[-1] if self._deque else None

    def get_all(self) -> list[Frame]:
        with self._lock:
            return list(self._deque)

    def clear(self) -> None:
        with self._lock:
            self._deque.clear()


class ScreenCapture:
    """
    Captura de tela em thread com FPS e resolução configuráveis.
    Usa MSS (cross-platform). Saída RGB já no tamanho desejado (width x height).
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: float = 12.0,
        ring_buffer_seconds: float = 2.0,
        monitor: int = 0,
    ):
        self.width = width
        self.height = height
        self.fps = fps
        self.interval = 1.0 / fps if fps > 0 else 0.1
        self.monitor = monitor
        self._buffer = RingBuffer(ring_buffer_seconds, fps)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._mss: Optional[mss.mss] = None

    def _capture_loop(self) -> None:
        with mss.mss() as sct:
            self._mss = sct
            mon = sct.monitors[self.monitor]
            # Captura região do monitor; depois redimensionamos
            while self._running:
                t0 = time.perf_counter()
                shot = sct.grab(mon)
                # mss retorna BGRA; converter para RGB e resize
                img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                img = img.resize((self.width, self.height), Image.Resampling.BILINEAR)
                rgb = np.array(img)
                frame = Frame(rgb=rgb, timestamp=t0)
                self._buffer.push(frame)
                elapsed = time.perf_counter() - t0
                sleep_time = self.interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_latest_frame(self) -> Optional[Frame]:
        return self._buffer.get_latest()

    def get_buffer(self) -> RingBuffer:
        return self._buffer

    @property
    def is_running(self) -> bool:
        return self._running
