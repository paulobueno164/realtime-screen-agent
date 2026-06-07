"""
VLM do agente (Fase 6.3): carregamento configurável com backend transformers (4-bit opcional) ou Ollama.
Expõe run(prompt, image_rgb) -> str para o loop do agente (Fase 7).
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md sec. 3.5.1 e Fase 6.3.
"""
from __future__ import annotations

import base64
import io
import logging
from typing import Optional, Protocol

import numpy as np

logger = logging.getLogger(__name__)


class AgentVLM(Protocol):
    """Interface: run(prompt, image_rgb) -> str."""

    def run(self, prompt: str, image_rgb: np.ndarray) -> str:
        ...


class TransformersAgentVLM:
    """Backend transformers: usa VLMPlanner (HF) com opção de 4-bit (bitsandbytes)."""

    def __init__(self, vlm_planner):
        self._vlm = vlm_planner

    def run(self, prompt: str, image_rgb: np.ndarray) -> str:
        return self._vlm.run(prompt, image_rgb)

    def preload(self) -> None:
        """Carrega o modelo na memória para evitar lentidão no primeiro passo."""
        self._vlm._ensure_loaded()


class OllamaAgentVLM:
    """Backend Ollama: envia imagem (base64) + prompt para /api/chat (stream=false)."""

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://localhost:11434",
        image_max_size: Optional[int] = 384,
        max_new_tokens: int = 128,
        timeout_seconds: int = 120,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.image_max_size = image_max_size
        self.max_new_tokens = max_new_tokens
        self.timeout_seconds = timeout_seconds

    def run(self, prompt: str, image_rgb: np.ndarray) -> str:
        import requests
        from PIL import Image

        pil = Image.fromarray(image_rgb.astype(np.uint8))
        if self.image_max_size is not None:
            w, h = pil.size
            if max(w, h) > self.image_max_size:
                scale = self.image_max_size / max(w, h)
                pil = pil.resize(
                    (int(w * scale), int(h * scale)),
                    Image.Resampling.BILINEAR,
                )
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [b64],
                }
            ],
            "stream": False,
            "options": {"num_predict": self.max_new_tokens},
        }
        try:
            r = requests.post(url, json=payload, timeout=self.timeout_seconds)
            r.raise_for_status()
            data = r.json()
            msg = data.get("message", {})
            return (msg.get("content") or "").strip()
        except Exception as e:
            logger.warning("Ollama request falhou: %s", e)
            return ""


def build_agent_vlm_from_config(config: dict) -> AgentVLM:
    """
    Constrói o VLM do agente a partir de config phase7.vlm (Fase 6.3).
    Backend: transformers (VLMPlanner, opcional 4-bit) ou ollama.
    """
    phase7 = config.get("phase7", {})
    vlm_cfg = phase7.get("vlm", {})
    backend = (vlm_cfg.get("backend") or "transformers").lower().strip()

    if backend == "ollama":
        model_name = vlm_cfg.get("ollama_model_name") or "smolvlm2:latest"
        return OllamaAgentVLM(
            model_name=model_name,
            base_url=vlm_cfg.get("ollama_base_url", "http://localhost:11434"),
            image_max_size=vlm_cfg.get("image_max_size"),
            max_new_tokens=vlm_cfg.get("max_new_tokens", 128),
            timeout_seconds=vlm_cfg.get("ollama_timeout_seconds", 120),
        )
    # transformers (padrão)
    from .vlm import VLMPlanner

    device = vlm_cfg.get("device", config.get("pipeline", {}).get("embed_device", "cuda"))
    model_id = vlm_cfg.get("model_id", "HuggingFaceTB/SmolVLM-500M-Instruct")
    quant = vlm_cfg.get("quantization")
    load_in_4bit = quant == "4bit" or quant == "4-bit"

    vlm = VLMPlanner(
        model_id=model_id,
        device=device,
        max_new_tokens=vlm_cfg.get("max_new_tokens", 128),
        image_max_size=vlm_cfg.get("image_max_size"),
        use_flash_attention=vlm_cfg.get("use_flash_attention", False),
        load_in_4bit=load_in_4bit,
    )
    return TransformersAgentVLM(vlm)
