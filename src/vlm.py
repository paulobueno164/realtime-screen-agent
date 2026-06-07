"""
VLM (Vision Language Model) para planejamento sob demanda (Fase 5).
Imagem + pergunta → texto. SmolVLM2 ou compatível.
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (5.1, 5.3).
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _rgb_to_pil(rgb: np.ndarray) -> Image.Image:
    return Image.fromarray(rgb.astype(np.uint8))


class VLMPlanner:
    """
    VLM para análise de tela: imagem + prompt → texto.
    Uso: run(prompt, image_rgb) -> resposta em texto.
    """

    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        device: str = "cuda",
        max_new_tokens: int = 128,
        image_max_size: Optional[int] = 512,
        use_flash_attention: bool = False,
        load_in_4bit: bool = False,
    ):
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.image_max_size = image_max_size
        self.use_flash_attention = use_flash_attention
        self.load_in_4bit = load_in_4bit
        self._processor = None
        self._model = None
        self._device = None

    def _is_qwen2_vl(self) -> bool:
        mid = (self.model_id or "").lower()
        return "qwen2-vl" in mid or "qwen2_vl" in mid

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
            dev = self.device if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
            logger.info("Carregando VLM %s em %s (4bit=%s)", self.model_id, dev, self.load_in_4bit)
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            kwargs: dict = {}
            if self.load_in_4bit and dev == "cuda":
                try:
                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_quant_type="nf4",
                    )
                except Exception as e:
                    logger.warning("bitsandbytes 4-bit indisponível, usando FP16: %s", e)
                    kwargs["torch_dtype"] = torch.bfloat16
            else:
                kwargs["torch_dtype"] = torch.bfloat16 if dev == "cuda" else torch.float32
            if dev == "cuda" and self.use_flash_attention and not kwargs.get("quantization_config"):
                try:
                    kwargs["attn_implementation"] = "flash_attention_2"
                except Exception:
                    pass
            if self._is_qwen2_vl():
                from transformers import Qwen2VLForConditionalGeneration
                kwargs["device_map"] = "auto" if dev == "cuda" else None
                self._model = Qwen2VLForConditionalGeneration.from_pretrained(self.model_id, **kwargs)
                self._device = next(self._model.parameters()).device if dev == "cuda" else dev
            else:
                try:
                    self._model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kwargs)
                except (OSError, ValueError) as _e:
                    try:
                        from transformers import AutoModelForVision2Seq
                        self._model = AutoModelForVision2Seq.from_pretrained(self.model_id, **kwargs)
                    except Exception:
                        raise _e
                if not kwargs.get("quantization_config"):
                    self._model = self._model.to(dev)
                self._device = dev
            self._model.eval()
        except Exception as e:
            logger.exception("Falha ao carregar VLM: %s", e)
            raise

    def _prepare_image(self, rgb: np.ndarray) -> Image.Image:
        pil = _rgb_to_pil(rgb)
        if self.image_max_size is not None:
            w, h = pil.size
            if max(w, h) > self.image_max_size:
                scale = self.image_max_size / max(w, h)
                nw, nh = int(w * scale), int(h * scale)
                pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
        return pil

    def run(self, prompt: str, image_rgb: np.ndarray) -> str:
        """
        Envia imagem + prompt ao VLM e retorna o texto gerado.
        Usa chat template com imagem local (arquivo temporário).
        """
        import time
        self._ensure_loaded()
        pil = self._prepare_image(image_rgb)
        t0 = time.perf_counter()
        try:
            import torch
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                pil.save(f.name)
                path = f.name
            try:
                conversation = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "path": path},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                inputs = self._processor.apply_chat_template(
                    conversation,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                is_cuda = getattr(self._device, "type", None) == "cuda" or self._device == "cuda"
                dtype = torch.bfloat16 if is_cuda else torch.float32
                for k in list(inputs.keys()):
                    if hasattr(inputs[k], "to"):
                        if k == "pixel_values":
                            inputs[k] = inputs[k].to(self._device, dtype=dtype)
                        else:
                            inputs[k] = inputs[k].to(self._device)
                pad_id = getattr(self._model.config, "pad_token_id", None) or getattr(self._model.config, "eos_token_id", None)
                from transformers import GenerationConfig
                gen_config = GenerationConfig(
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
                gen_kwargs = {"generation_config": gen_config}
                with torch.no_grad():
                    generated_ids = self._model.generate(**inputs, **gen_kwargs)
                input_length = inputs["input_ids"].shape[1]
                new_ids = generated_ids[:, input_length:]
                out = self._processor.batch_decode(new_ids, skip_special_tokens=True)[0].strip()
                latency_ms = (time.perf_counter() - t0) * 1000
                logger.debug("VLM latência=%.0fms resposta_len=%s", latency_ms, len(out))
                return out or ""
            finally:
                Path(path).unlink(missing_ok=True)
        except Exception as e:
            logger.warning("VLM run falhou: %s", e)
            return ""
