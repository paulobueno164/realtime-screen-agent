"""
Detecção de elementos de UI sob demanda (Fase 4). Frame → bboxes + labels.
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (4.3, 3.3).
Suporta modelos DETR-compatíveis (ex.: racineai/UI-DETR-1) via transformers.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _pil_from_rgb(rgb: np.ndarray) -> Image.Image:
    return Image.fromarray(rgb.astype(np.uint8))


class UIDetector:
    """
    Detecção de elementos de UI (botões, links, etc.).
    Uso: run(frame_rgb) -> lista de {bbox, label, score}.
    bbox em coordenadas da imagem (x_min, y_min, x_max, y_max) ou (x_center, y_center, w, h) conforme o modelo.
    """

    def __init__(
        self,
        model_id: str = "racineai/UI-DETR-1",
        device: str = "cuda",
        score_threshold: float = 0.35,
    ):
        self.model_id = model_id
        self.device = device
        self.score_threshold = score_threshold
        self._model = None
        self._processor = None
        self._device = None
        self._pipeline = None  # cache do pipeline (fallback)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
            dev = self.device if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
            logger.info("Carregando UI detection %s em %s", self.model_id, dev)
            self._processor = AutoImageProcessor.from_pretrained(self.model_id)
            self._model = AutoModelForObjectDetection.from_pretrained(self.model_id).to(dev)
            self._model.eval()
            self._device = dev
        except Exception as e:
            logger.warning("UI-DETR não carregou (%s). Detecção de UI desativada.", e)
            self._model = None
            self._processor = None

    def run(self, frame_rgb: np.ndarray) -> List[Dict[str, Any]]:
        """
        Executa detecção no frame. Retorna lista de dicts com bbox, label, score.
        bbox: [x_min, y_min, x_max, y_max] em pixels (coordenadas da imagem).
        """
        self._ensure_loaded()
        if self._model is None:
            return []
        pil = _pil_from_rgb(frame_rgb)
        try:
            import torch
            inputs = self._processor(images=pil, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
            # Post-process: format depends on model (DETR returns logits + pred_boxes)
            # AutoModelForObjectDetection often has post_process
            if hasattr(outputs, "logits") and hasattr(outputs, "pred_boxes"):
                return self._parse_detr_output(outputs, pil.size)
            if hasattr(self._model, "post_process") and callable(getattr(self._model, "post_process")):
                processed = self._model.post_process(outputs, torch.tensor([[pil.size[1], pil.size[0]]]).to(self._device))
                return self._boxes_from_post_process(processed, pil.size)
            # Fallback: pipeline-style
            return self._run_via_pipeline(pil)
        except Exception as e:
            logger.warning("UI detection falhou: %s", e)
            return []

    def _parse_detr_output(self, outputs: Any, size: tuple) -> List[Dict[str, Any]]:
        """Converte logits + pred_boxes (normalizados 0-1 ou cxcywh) em lista de bbox, label, score."""
        import torch
        w, h = size
        logits = outputs.logits[0]  # (num_queries, num_classes)
        boxes = outputs.pred_boxes[0]  # (num_queries, 4) - geralmente cx cy w h normalizado
        probs = logits.softmax(-1)
        scores, labels = probs.max(-1)
        out = []
        for i in range(len(scores)):
            if scores[i].item() < self.score_threshold:
                continue
            box = boxes[i].cpu().numpy()
            if box.shape[0] >= 4:
                cx, cy, bw, bh = box[0], box[1], box[2], box[3]
                x_min = (cx - bw / 2) * w
                y_min = (cy - bh / 2) * h
                x_max = (cx + bw / 2) * w
                y_max = (cy + bh / 2) * h
            else:
                x_min, y_min, x_max, y_max = box[0] * w, box[1] * h, box[2] * w, box[3] * h
            label = str(labels[i].item())
            if hasattr(self._model, "config") and getattr(self._model.config, "id2label", None):
                label = self._model.config.id2label.get(labels[i].item(), label)
            out.append({
                "bbox": [float(x_min), float(y_min), float(x_max), float(y_max)],
                "label": label,
                "score": float(scores[i].item()),
            })
        return out

    def _boxes_from_post_process(self, processed: list, size: tuple) -> List[Dict[str, Any]]:
        w, h = size
        out = []
        for batch in processed:
            for i in range(batch["scores"].shape[0]):
                if batch["scores"][i].item() < self.score_threshold:
                    continue
                box = batch["boxes"][i].cpu().numpy()
                if len(box) >= 4:
                    out.append({
                        "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                        "label": batch.get("labels")[i].item() if batch.get("labels") is not None else "",
                        "score": float(batch["scores"][i].item()),
                    })
        return out

    def _run_via_pipeline(self, pil: Image.Image) -> List[Dict[str, Any]]:
        """Fallback usando pipeline de object-detection (cacheado)."""
        try:
            if self._pipeline is None:
                from transformers import pipeline
                import torch
                dev = 0 if self._device == "cuda" and torch.cuda.is_available() else -1
                self._pipeline = pipeline("object-detection", model=self.model_id, device=dev)
            results = self._pipeline(pil, threshold=self.score_threshold)
            out = []
            for r in results:
                box = r.get("box", {})
                x_min = box.get("xmin", 0)
                y_min = box.get("ymin", 0)
                x_max = box.get("xmax", 0)
                y_max = box.get("ymax", 0)
                out.append({
                    "bbox": [x_min, y_min, x_max, y_max],
                    "label": r.get("label", ""),
                    "score": float(r.get("score", 0)),
                })
            return out
        except Exception as e:
            logger.warning("Pipeline object-detection falhou: %s", e)
            return []
