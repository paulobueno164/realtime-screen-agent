"""
Extração de embeddings visuais com SigLIP (ou CLIP).
Frame -> pré-processamento -> vetor 768-d (SigLIP base).
Suporta PyTorch, ONNX (Fase 6.1) e TensorRT/INT8 via ONNX Runtime (Fase 6.2).
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoImageProcessor


def _normalize_embedding(emb: np.ndarray) -> np.ndarray:
    """(dim,) ou (1, dim) -> (dim,) float32 L2-normalizado."""
    emb = np.asarray(emb, dtype=np.float32).squeeze()
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb.astype(np.float32)


class EmbeddingExtractorOnnx:
    """
    Extrai embedding usando encoder exportado em ONNX (onnxruntime).
    Usa o mesmo pré-processamento (AutoImageProcessor) do modelo Hugging Face.
    Fase 6.2: opcionalmente usa TensorRT EP (use_tensorrt_ep) com FP16 e INT8.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        model_id: str = "google/siglip-base-patch16-224",
        device: str = "cuda",
        image_size: Optional[int] = None,
        *,
        use_tensorrt_ep: bool = False,
        trt_fp16: bool = True,
        trt_int8: bool = False,
        trt_engine_cache_path: Optional[str] = None,
        trt_max_workspace_size: int = 2**31,
    ):
        self.onnx_path = Path(onnx_path)
        self.model_id = model_id
        self._image_size = image_size or 224
        self._use_tensorrt_ep = use_tensorrt_ep and device == "cuda"
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("Instale onnxruntime: pip install onnxruntime ou onnxruntime-gpu")

        if self._use_tensorrt_ep:
            trt_opts: dict = {
                "device_id": 0,
                "trt_fp16_enable": 1 if trt_fp16 else 0,
                "trt_int8_enable": 1 if trt_int8 else 0,
                "trt_max_workspace_size": trt_max_workspace_size,
            }
            if trt_engine_cache_path:
                trt_opts["trt_engine_cache_enable"] = 1
                trt_opts["trt_engine_cache_path"] = str(trt_engine_cache_path)
            providers = [
                ("TensorrtExecutionProvider", trt_opts),
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]

        self._session = ort.InferenceSession(
            str(self.onnx_path),
            providers=providers,
        )
        self._input_name = self._session.get_inputs()[0].name
        out_shape = self._session.get_outputs()[0].shape
        self._embedding_dim = out_shape[-1] if out_shape else 768

        self._processor = AutoImageProcessor.from_pretrained(model_id)

    def _frame_to_pil(self, frame: np.ndarray) -> Image.Image:
        return Image.fromarray(frame.astype(np.uint8))

    def encode(self, frame: np.ndarray) -> np.ndarray:
        pil = self._frame_to_pil(frame)
        inputs = self._processor(images=pil, return_tensors="pt")
        pixel_values = inputs["pixel_values"].numpy().astype(np.float32)
        out = self._session.run(None, {self._input_name: pixel_values})[0]
        return _normalize_embedding(out)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def __repr__(self) -> str:
        backend = "TensorRT" if self._use_tensorrt_ep else "ONNX"
        return f"EmbeddingExtractorOnnx(onnx={self.onnx_path.name}, backend={backend}, dim={self.embedding_dim})"


class EmbeddingExtractor:
    """
    Extrai embedding de imagem com modelo vision (SigLIP recomendado).
    Pré-processamento: resize + normalização conforme o modelo.
    """

    def __init__(
        self,
        model_id: str = "google/siglip-base-patch16-224",
        device: str = "cuda",
        image_size: Optional[int] = None,
    ):
        self.model_id = model_id
        self.device = device if torch.cuda.is_available() else "cpu"
        # AutoImageProcessor evita carregar tokenizer (só imagem para embedding)
        self._processor = AutoImageProcessor.from_pretrained(model_id)
        self._model = AutoModel.from_pretrained(model_id).to(self.device)
        self._model.eval()
        self._image_size = image_size or 224

    def _frame_to_pil(self, frame: np.ndarray) -> Image.Image:
        """Converte array RGB (H,W,3) em PIL Image."""
        return Image.fromarray(frame.astype(np.uint8))

    @torch.no_grad()
    def encode(self, frame: np.ndarray) -> np.ndarray:
        """
        Frame RGB (H,W,3) -> vetor 1D numpy (768 para SigLIP base).
        Retorna vetor normalizado (L2) para uso em cosine similarity.
        """
        pil = self._frame_to_pil(frame)
        # Só preprocessamento de imagem (sem tokenizer)
        inputs = self._processor(images=pil, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        # SigLIP: usar vision encoder diretamente para não precisar de input_ids
        if hasattr(self._model, "get_image_features"):
            out = self._model.get_image_features(pixel_values)
        else:
            vision = getattr(self._model, "vision_model", self._model)
            out = vision(pixel_values)
        # Extrair tensor: pode ser BaseModelOutputWithPooling ou tensor
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            emb_t = out.pooler_output
        elif hasattr(out, "last_hidden_state"):
            emb_t = out.last_hidden_state[:, 0]
        else:
            emb_t = out
        if hasattr(self._model, "visual_projection") and emb_t is not out:
            emb_t = self._model.visual_projection(emb_t)
        emb = emb_t.cpu().float().numpy()
        return _normalize_embedding(emb)

    @property
    def embedding_dim(self) -> int:
        """Dimensão do vetor de saída."""
        cfg = self._model.config
        return getattr(cfg, "projection_dim", None) or getattr(
            getattr(cfg, "vision_config", None), "projection_dim", 768
        )

    def __repr__(self) -> str:
        return f"EmbeddingExtractor(model={self.model_id}, device={self.device}, dim={self.embedding_dim})"
