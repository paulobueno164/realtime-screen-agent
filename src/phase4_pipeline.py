"""
Pipeline Fase 4: OCR e detecção de UI sob demanda.
Enriquece o contexto (state_id, ocr_text, ui_elements) para decisão/validação.
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (Fase 4).
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from .ocr import OCRRunner
from .ui_detection import UIDetector

logger = logging.getLogger(__name__)


@dataclass
class Phase4Output:
    """Resumo estruturado para FSM ou validação: estado + texto OCR + elementos de UI."""
    state_id: str
    ocr_text: Optional[str] = None
    ui_elements: Optional[List[Dict[str, Any]]] = None
    timestamp: float = 0.0
    ocr_latency_ms: float = 0.0
    ui_latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "state_id": self.state_id,
            "ocr_text": self.ocr_text,
            "ui_elements": self.ui_elements,
            "timestamp": self.timestamp,
            "ocr_latency_ms": self.ocr_latency_ms,
            "ui_latency_ms": self.ui_latency_ms,
        }


class Phase4Enricher:
    """
    Executa OCR e/ou detecção de UI quando o estado está na lista configurada.
    Uso: enrich(state_id, frame_rgb, timeout_seconds=...) -> Phase4Output.
    """

    def __init__(
        self,
        ocr_runner: Optional[OCRRunner] = None,
        ui_detector: Optional[UIDetector] = None,
        ocr_state_ids: Optional[List[str]] = None,
        ui_state_ids: Optional[List[str]] = None,
        enrich_timeout_seconds: Optional[float] = None,
    ):
        """
        ocr_state_ids: estados em que rodar OCR (None = todos; [] = nenhum).
        ui_state_ids: estados em que rodar detecção de UI (None = todos; [] = nenhum).
        enrich_timeout_seconds: timeout para enrich (None = sem limite).
        """
        self.ocr_runner = ocr_runner
        self.ui_detector = ui_detector
        self.ocr_state_ids = ocr_state_ids
        self.ui_state_ids = ui_state_ids
        self.enrich_timeout_seconds = enrich_timeout_seconds
        self._executor = (
            ThreadPoolExecutor(max_workers=1)
            if (enrich_timeout_seconds is not None and enrich_timeout_seconds > 0)
            else None
        )

    def _should_run_ocr(self, state_id: str) -> bool:
        if self.ocr_runner is None:
            return False
        if self.ocr_state_ids is None:
            return True
        return state_id in self.ocr_state_ids

    def _should_run_ui(self, state_id: str) -> bool:
        if self.ui_detector is None:
            return False
        if self.ui_state_ids is None:
            return True
        return state_id in self.ui_state_ids

    def _enrich_sync(
        self,
        state_id: str,
        frame_rgb: np.ndarray,
        timestamp: float,
    ) -> Phase4Output:
        """Execução interna sem timeout."""
        out = Phase4Output(state_id=state_id, timestamp=timestamp)
        if self._should_run_ocr(state_id):
            t0 = time.perf_counter()
            out.ocr_text = self.ocr_runner.run(frame_rgb)
            out.ocr_latency_ms = (time.perf_counter() - t0) * 1000
        if self._should_run_ui(state_id):
            t0 = time.perf_counter()
            out.ui_elements = self.ui_detector.run(frame_rgb)
            out.ui_latency_ms = (time.perf_counter() - t0) * 1000
        return out

    def enrich(
        self,
        state_id: str,
        frame_rgb: np.ndarray,
        timestamp: float = 0.0,
        timeout_seconds: Optional[float] = None,
    ) -> Phase4Output:
        """
        Executa OCR e/ou UI detection conforme estado. Retorna resumo estruturado.
        Se timeout_seconds (ou self.enrich_timeout_seconds) for estourado, retorna output com campos vazios.
        """
        timeout = timeout_seconds if timeout_seconds is not None else self.enrich_timeout_seconds
        if timeout is not None and timeout > 0 and self._executor is not None:
            try:
                future = self._executor.submit(self._enrich_sync, state_id, frame_rgb, timestamp)
                return future.result(timeout=timeout)
            except FuturesTimeoutError:
                logger.warning("phase4 enrich timeout (%.1fs); retornando contexto vazio", timeout)
                return Phase4Output(state_id=state_id, timestamp=timestamp)
        return self._enrich_sync(state_id, frame_rgb, timestamp)


def build_phase4_from_config(config: dict) -> Optional[Phase4Enricher]:
    """
    Constrói Phase4Enricher a partir da seção phase4 do config.
    Retorna None se phase4 não existir ou enabled=false.
    """
    phase4 = config.get("phase4", {})
    if not phase4.get("enabled", False):
        return None

    ocr_cfg = phase4.get("ocr", {})
    ui_cfg = phase4.get("ui_detection", {})
    device = phase4.get("device", config.get("pipeline", {}).get("embed_device", "cuda"))

    ocr_runner = None
    if ocr_cfg.get("enabled", False):
        ocr_runner = OCRRunner(
            model_id=ocr_cfg.get("model_id", "microsoft/trocr-base-printed"),
            device=device,
            max_size=ocr_cfg.get("max_size", 512),
            max_tokens=ocr_cfg.get("max_tokens", 64),
        )

    ui_detector = None
    if ui_cfg.get("enabled", False):
        ui_detector = UIDetector(
            model_id=ui_cfg.get("model_id", "racineai/UI-DETR-1"),
            device=device,
            score_threshold=ui_cfg.get("score_threshold", 0.35),
        )

    if ocr_runner is None and ui_detector is None:
        return None

    return Phase4Enricher(
        ocr_runner=ocr_runner,
        ui_detector=ui_detector,
        ocr_state_ids=ocr_cfg.get("state_ids"),
        ui_state_ids=ui_cfg.get("state_ids"),
        enrich_timeout_seconds=phase4.get("enrich_timeout_seconds"),
    )
