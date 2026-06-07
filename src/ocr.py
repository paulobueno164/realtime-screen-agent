"""
OCR sob demanda (Fase 4). TrOCR: frame ou região → texto.
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (4.1, 3.2).
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class OCRRunner:
    """
    OCR com TrOCR (microsoft/trocr-base-printed).
    Uso: run(frame_rgb) ou run(frame_rgb, region=(x, y, w, h)) para região.
    """

    def __init__(
        self,
        model_id: str = "microsoft/trocr-base-printed",
        device: str = "cuda",
        max_size: int = 512,
        max_tokens: int = 64,
    ):
        self.model_id = model_id
        self.device = device
        self.max_size = max_size
        self.max_tokens = max_tokens
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            dev = self.device if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
            logger.info("Carregando OCR %s em %s", self.model_id, dev)
            self._processor = TrOCRProcessor.from_pretrained(self.model_id)
            self._model = VisionEncoderDecoderModel.from_pretrained(self.model_id).to(dev)
            self._model.eval()
            self._device = dev
        except Exception as e:
            logger.exception("Falha ao carregar OCR: %s", e)
            raise

    def _crop_region(self, rgb: np.ndarray, region: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
        if region is None:
            return rgb
        x, y, w, h = region
        H, W = rgb.shape[:2]
        x1 = max(0, min(x, W - 1))
        y1 = max(0, min(y, H - 1))
        x2 = max(x1 + 1, min(x + w, W))
        y2 = max(y1 + 1, min(y + h, H))
        return rgb[y1:y2, x1:x2]

    def _resize_for_trocr(self, rgb: np.ndarray) -> Image.Image:
        """Reduz imagem para tamanho aceitável pelo TrOCR (evita OOM)."""
        pil = Image.fromarray(rgb.astype(np.uint8))
        w, h = pil.size
        if max(w, h) <= self.max_size:
            return pil
        scale = self.max_size / max(w, h)
        nw, nh = int(w * scale), int(h * scale)
        return pil.resize((nw, nh), Image.Resampling.BILINEAR)

    def run(
        self,
        frame_rgb: np.ndarray,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> str:
        """
        Executa OCR no frame (ou na região). Retorna texto reconhecido.
        TrOCR é otimizado para linha de texto; em tela cheia o resultado pode ser parcial.
        """
        self._ensure_loaded()
        cropped = self._crop_region(frame_rgb, region)
        pil = self._resize_for_trocr(cropped)
        try:
            import torch
            pixel_values = self._processor(images=pil, return_tensors="pt").pixel_values.to(self._device)
            with torch.no_grad():
                generated_ids = self._model.generate(pixel_values, max_new_tokens=self.max_tokens)
            text = self._processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            return text or ""
        except Exception as e:
            logger.warning("OCR falhou: %s", e)
            return ""
