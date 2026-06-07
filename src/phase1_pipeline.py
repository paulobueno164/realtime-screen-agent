"""
Pipeline Fase 1: Captura -> amostragem -> embedding -> detecção de mudança.
Produz stream de (mudou: bool, embedding quando mudou).
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .capture import Frame, ScreenCapture
from .change_detection import ChangeDetector
from .embedding import EmbeddingExtractor, EmbeddingExtractorOnnx


@dataclass
class Phase1Output:
    """Saída de um ciclo: mudou ou não, embedding (quando mudou) e métricas para afinagem."""
    changed: bool
    embedding: Optional[np.ndarray] = None
    timestamp: float = 0.0
    capture_latency_ms: float = 0.0
    embed_latency_ms: float = 0.0
    similarity: Optional[float] = None  # cosine sim com frame anterior
    pixel_diff: Optional[float] = None  # max diff pixel (multi-escala/região)


class Phase1Pipeline:
    """
    Orquestra captura, amostragem, embedding e detecção de mudança.
    Uso: start(); em loop chamar tick() ou consumir callback.
    """

    def __init__(
        self,
        capture: ScreenCapture,
        extractor: EmbeddingExtractor,
        change_detector: ChangeDetector,
        sample_interval: float,
        on_output: Optional[Callable[[Phase1Output], None]] = None,
    ):
        self.capture = capture
        self.extractor = extractor
        self.change_detector = change_detector
        self.sample_interval = sample_interval  # segundos entre amostras para o pipeline
        self.on_output = on_output
        self._last_sample_time = 0.0
        self._running = False

    def start(self) -> None:
        self.capture.start()
        self._last_sample_time = time.perf_counter()
        self._running = True

    def stop(self) -> None:
        self._running = False
        self.capture.stop()

    def tick(self) -> Optional[Phase1Output]:
        """
        Executa um ciclo: pega último frame (se passou sample_interval),
        extrai embedding, verifica mudança. Retorna Phase1Output ou None se não era hora de amostrar.
        """
        if not self._running:
            return None
        now = time.perf_counter()
        if now - self._last_sample_time < self.sample_interval:
            return None
        self._last_sample_time = now

        t0_capture = time.perf_counter()
        frame = self.capture.get_latest_frame()
        capture_latency_ms = (time.perf_counter() - t0_capture) * 1000
        if frame is None:
            return None

        t0 = time.perf_counter()
        embedding = self.extractor.encode(frame.rgb)
        embed_latency_ms = (time.perf_counter() - t0) * 1000

        changed = self.change_detector.update(embedding, frame_rgb=frame.rgb)
        out = Phase1Output(
            changed=changed,
            embedding=embedding,
            timestamp=now,
            capture_latency_ms=capture_latency_ms,
            embed_latency_ms=embed_latency_ms,
            similarity=getattr(self.change_detector, "last_similarity", None),
            pixel_diff=getattr(self.change_detector, "last_pixel_diff", None),
        )
        if self.on_output:
            self.on_output(out)
        return out


def _get_monitor_size(monitor: int = 0) -> tuple[int, int]:
    """Retorna (width, height) do monitor. Usado quando capture.width/height são null (tela real)."""
    try:
        with __import__("mss").mss() as sct:
            mon = sct.monitors[monitor]
            return (mon["width"], mon["height"])
    except Exception:
        return (1280, 720)


def build_phase1_from_config(config: dict) -> Phase1Pipeline:
    """Constrói Phase1Pipeline a partir do dict de configuração. Se phase6.encoder_onnx_path estiver definido, usa encoder ONNX."""
    cap_cfg = config.get("capture", {})
    pipe_cfg = config.get("pipeline", {})
    emb_cfg = config.get("embedding", {})
    phase6_cfg = config.get("phase6", {})
    encoder_onnx_path = phase6_cfg.get("encoder_onnx_path") or None
    if isinstance(encoder_onnx_path, str):
        encoder_onnx_path = encoder_onnx_path.strip() or None

    monitor = cap_cfg.get("monitor", 0)
    cap_w = cap_cfg.get("width")
    cap_h = cap_cfg.get("height")
    if cap_w is None or cap_h is None:
        cap_w, cap_h = _get_monitor_size(monitor)

    capture = ScreenCapture(
        width=cap_w,
        height=cap_h,
        fps=cap_cfg.get("fps", 12),
        ring_buffer_seconds=cap_cfg.get("ring_buffer_seconds", 2),
        monitor=monitor,
    )
    if encoder_onnx_path:
        trt_cfg = phase6_cfg.get("tensorrt", {}) or {}
        use_tensorrt_ep = trt_cfg.get("use_tensorrt_ep", False)
        extractor = EmbeddingExtractorOnnx(
            onnx_path=encoder_onnx_path,
            model_id=emb_cfg.get("model_id", "google/siglip-base-patch16-224"),
            device=pipe_cfg.get("embed_device", "cuda"),
            image_size=emb_cfg.get("image_size"),
            use_tensorrt_ep=use_tensorrt_ep,
            trt_fp16=trt_cfg.get("trt_fp16", True),
            trt_int8=trt_cfg.get("trt_int8", False),
            trt_engine_cache_path=trt_cfg.get("trt_engine_cache_path") or None,
            trt_max_workspace_size=int(trt_cfg.get("trt_max_workspace_size", 2**31)),
        )
    else:
        extractor = EmbeddingExtractor(
            model_id=emb_cfg.get("model_id", "google/siglip-base-patch16-224"),
            device=pipe_cfg.get("embed_device", "cuda"),
            image_size=emb_cfg.get("image_size"),
        )
    change_cfg = pipe_cfg.get("change_detection", {})
    pixel_scales = change_cfg.get("pixel_scales")
    change_detector = ChangeDetector(
        threshold=change_cfg.get("threshold", pipe_cfg.get("change_threshold", 0.99)),
        use_pixel_diff=change_cfg.get("use_pixel_diff", True),
        pixel_scale=change_cfg.get("pixel_scale", 64),
        pixel_threshold=change_cfg.get("pixel_threshold", 2.0),
        pixel_scales=pixel_scales,
        region_grid=change_cfg.get("region_grid", 4),
    )
    sample_fps = pipe_cfg.get("sample_fps", 3)
    sample_interval = 1.0 / sample_fps if sample_fps > 0 else 1.0

    return Phase1Pipeline(
        capture=capture,
        extractor=extractor,
        change_detector=change_detector,
        sample_interval=sample_interval,
    )
